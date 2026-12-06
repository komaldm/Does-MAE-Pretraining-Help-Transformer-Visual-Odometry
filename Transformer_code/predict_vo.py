
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from vo_data import (KITTIWindows, make_transform, read_poses, denormalize_label, normalize_label,
                     vector_to_relative, matrix_to_vector, LABEL_STD)
from vo_model import build_vo_model


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint_path", required=True)
    p.add_argument("--checkpoint", default="checkpoint_best")
    p.add_argument("--sequences", nargs="+", default=["01", "03", "04", "05", "06", "07", "10"])
    p.add_argument("--data_dir", default=None, help="default: value used for training")
    p.add_argument("--gt_dir", default=None, help="default: value used for training")
    p.add_argument("--align", choices=["7dof", "6dof", "scale", "none"], default="7dof")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--timing_clips", type=int, default=1100,
                   help="clips used to measure inference speed at batch size 1 (the paper used 1100); 0 = skip")
    p.add_argument("--tta_flip", action="store_true",
                   help="average each prediction with the prediction on the mirrored clip")
    p.add_argument("--val_check", action="store_true",
                   help="print validation RMSE with and without flip TTA before testing")
    return p.parse_args()


# ---------------------------------------------------------------- flip test-time augmentation
S_FLIP = np.diag([-1.0, 1.0, 1.0, 1.0])


def unmirror(pred_normalized):
    """Normalized predictions on mirrored clips -> normalized predictions for the original clips."""
    shape = pred_normalized.shape
    v = denormalize_label(pred_normalized.reshape(-1, 6))
    back = np.stack([matrix_to_vector(S_FLIP @ vector_to_relative(x) @ S_FLIP) for x in v])
    return normalize_label(back).reshape(shape).astype(np.float32)


@torch.no_grad()
def predict(model, loader, device, tta_flip):
    """Normalized predictions (n_clips, (w-1)*6) and labels (empty if the loader has none)."""
    preds, labels = [], []
    for imgs, y in loader:
        imgs = imgs.to(device).float()
        p = model(imgs).float().cpu().numpy()
        if tta_flip:
            p_m = unmirror(model(imgs.flip(-1)).float().cpu().numpy())
            p = 0.5 * (p + p_m)
        preds.append(p)
        labels.append(y.numpy())
    return np.concatenate(preds), np.concatenate(labels)


def val_rmse(model, cfg, tf, data_dir, gt_dir, device, a, tta_flip):
    ds = KITTIWindows(data_dir, gt_dir, cfg["train_sequences"], cfg["window_size"], cfg["overlap"], tf,
                      camera_id=cfg["camera_id"], part="val", val_frac=cfg.get("val_frac", 0.1))
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers)
    p, y = predict(model, loader, device, tta_flip)
    err = (p - y).reshape(-1, 6) * LABEL_STD
    return (float(np.sqrt((err[:, 3:] ** 2).mean())),
            float(np.degrees(np.sqrt((err[:, :3] ** 2).mean()))))


# ---------------------------------------------------------------- trajectory
def windows_to_pairs(pred, n_frames, window_size, overlap):
    """(n_windows, w-1, 6) normalized predictions -> (n_frames-1, 6), averaging overlaps."""
    stride = window_size - overlap
    acc, cnt = np.zeros((n_frames - 1, 6)), np.zeros(n_frames - 1)
    for w, start in enumerate(range(0, n_frames - window_size + 1, stride)):
        acc[start:start + window_size - 1] += pred[w]
        cnt[start:start + window_size - 1] += 1
    if (cnt == 0).any():
        raise ValueError("some frame pairs are not covered by any window")
    return acc / cnt[:, None]


def compose(pairs_normalized):
    """Relative 6-vectors -> absolute (N, 4, 4) poses with frame 0 at the identity."""
    T = [np.eye(4)]
    for v in denormalize_label(pairs_normalized):
        T.append(T[-1] @ vector_to_relative(v))
    return np.stack(T)


# ---------------------------------------------------------------- metrics
def umeyama(src, dst, with_scale):
    """s, R, t minimizing ||dst - (s R src + t)||, src/dst (N, 3)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / xs.var(0).sum() if with_scale else 1.0
    return s, R, mu_d - s * R @ mu_s


def align(pred, gt, mode):
    if mode == "none":
        return pred
    out = pred.copy()
    if mode == "scale":
        s = np.sum(gt[:, :3, 3] * pred[:, :3, 3]) / np.sum(pred[:, :3, 3] ** 2)
        out[:, :3, 3] *= s
        return out
    s, R, t = umeyama(pred[:, :3, 3], gt[:, :3, 3], with_scale=mode == "7dof")
    out[:, :3, :3] = R @ pred[:, :3, :3]
    out[:, :3, 3] = (s * (R @ pred[:, :3, 3].T)).T + t
    return out


def rot_angle(R):
    return np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))


def kitti_segment_errors(gt, pred, lengths=(100, 200, 300, 400, 500, 600, 700, 800), step=10):
    """KITTI devkit: mean translation error (%) and rotation error (deg/100 m) over segments."""
    dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=1))])
    errs = []
    for first in range(0, len(gt), step):
        for length in lengths:
            ahead = np.nonzero(dist > dist[first] + length)[0]
            if len(ahead) == 0:
                continue
            last = ahead[0]
            d_gt = np.linalg.inv(gt[first]) @ gt[last]
            d_pr = np.linalg.inv(pred[first]) @ pred[last]
            e = np.linalg.inv(d_pr) @ d_gt
            errs.append((np.linalg.norm(e[:3, 3]) / length, rot_angle(e[:3, :3]) / length))
    if not errs:
        return float("nan"), float("nan")
    errs = np.asarray(errs)
    return errs[:, 0].mean() * 100, np.degrees(errs[:, 1].mean()) * 100


def evaluate_trajectory(gt, pred, mode):
    pred_a = align(pred, gt, mode)
    t_err, r_err = kitti_segment_errors(gt, pred_a)
    ate = np.sqrt(np.mean(np.sum((gt[:, :3, 3] - pred_a[:, :3, 3]) ** 2, axis=1)))
    rel_gt = np.linalg.inv(gt[:-1]) @ gt[1:]
    rel_pr = np.linalg.inv(pred_a[:-1]) @ pred_a[1:]
    e = np.linalg.inv(rel_pr) @ rel_gt
    rpe_t = np.mean(np.linalg.norm(e[:, :3, 3], axis=1))
    rpe_r = np.degrees(np.mean([rot_angle(x[:3, :3]) for x in e]))
    return {"t_err_%": t_err, "r_err_deg_per_100m": r_err, "ATE_m": ate, "RPE_m": rpe_t, "RPE_deg": rpe_r}, pred_a


def save_kitti(poses, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savetxt(path, poses[:, :3, :].reshape(len(poses), 12), fmt="%.6e")


def plot(gt, pred, seq, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.figure(figsize=(6, 6))
    plt.plot(gt[:, 0, 3], gt[:, 2, 3], "r", label="ground truth")
    plt.plot(pred[:, 0, 3], pred[:, 2, 3], "b", label="estimated")
    plt.plot(gt[0, 0, 3], gt[0, 2, 3], "ko", label="start")
    plt.axis("equal"); plt.grid(True); plt.legend()
    plt.xlabel("x [m]"); plt.ylabel("z [m]"); plt.title(f"Sequence {seq}")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()



# ---------------------------------------------------------------- speed
@torch.no_grad()
def measure_speed(model, clips, device, dtype=None, warmup=30):
    """Inference time per clip at batch size 1, model only (as Table III of the paper):
    the clip is already on the device; pre-processing and data loading are excluded."""
    times = []
    for i in range(warmup + len(clips)):
        x = clips[i % len(clips)].unsqueeze(0).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000)
    t = np.asarray(times)
    return {"ms_mean": float(t.mean()), "ms_std": float(t.std()), "fps": float(1000 / t.mean())}


def main():
    a = get_args()
    with open(os.path.join(a.checkpoint_path, "args.txt")) as f:
        cfg = json.load(f)
    data_dir, gt_dir = a.data_dir or cfg["data_dir"], a.gt_dir or cfg["gt_dir"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, _ = build_vo_model("scratch", cfg["model_size"], cfg["img_size"], cfg["patch_size"],
                              cfg["window_size"], attn_drop=0.0, drop_path=0.0, verbose=False)
    ckpt = torch.load(os.path.join(a.checkpoint_path, f"{a.checkpoint}.pth"), map_location="cpu",
                      weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    print(f"[model] {cfg['variant']} | {a.checkpoint} (epoch {ckpt['epoch']}) | device {device}"
          f"{' | flip TTA' if a.tta_flip else ''}")

    out_dir = os.path.join(a.checkpoint_path, a.checkpoint + ("_tta" if a.tta_flip else ""))
    tf = make_transform(cfg["img_size"], cfg["norm"])
    if a.val_check:
        for tta in (False, True):
            t, r = val_rmse(model, cfg, tf, data_dir, gt_dir, device, a, tta)
            print(f"[val {'flip TTA' if tta else 'plain   '}] trans RMSE {t * 100:.2f} cm | rot RMSE {r:.4f} deg")
    rows = []
    for seq in a.sequences:
        ds = KITTIWindows(data_dir, gt_dir, [seq], cfg["window_size"], cfg["overlap"], tf,
                          camera_id=cfg["camera_id"], part="all", with_labels=False)
        loader = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers)
        pred, _ = predict(model, loader, device, a.tta_flip)
        pred = pred.reshape(-1, cfg["window_size"] - 1, 6)
        os.makedirs(out_dir, exist_ok=True)
        np.save(os.path.join(out_dir, f"pred_poses_{seq}.npy"), pred)

        n_frames = len(ds.frames[seq])
        traj = compose(windows_to_pairs(pred, n_frames, cfg["window_size"], cfg["overlap"]))
        save_kitti(traj, os.path.join(out_dir, "pred_poses", f"{seq}.txt"))
        gt_file = os.path.join(gt_dir, f"{seq}.txt")
        if not os.path.exists(gt_file):
            print(f"[seq {seq}] {n_frames} frames, no ground truth -> trajectory saved only")
            continue
        gt = read_poses(gt_dir, seq)
        gt = np.linalg.inv(gt[0]) @ gt                         # frame 0 at the identity
        m, traj_a = evaluate_trajectory(gt, traj, a.align)
        plot(gt, traj_a, seq, os.path.join(out_dir, "plots", f"pred_traj_{seq}.png"))
        rows.append({"sequence": seq, **m})
        print(f"[seq {seq}] t_err {m['t_err_%']:.2f} % | r_err {m['r_err_deg_per_100m']:.2f} deg/100m | "
              f"ATE {m['ATE_m']:.2f} m | RPE {m['RPE_m']:.4f} m, {m['RPE_deg']:.4f} deg")

    if rows:
        keys = [k for k in rows[0] if k != "sequence"]
        rows.append({"sequence": "mean", **{k: float(np.nanmean([r[k] for r in rows])) for k in keys}})
        with open(os.path.join(out_dir, "results.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["sequence"] + keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
        mean = rows[-1]
        print(f"[mean, align {a.align}] t_err {mean['t_err_%']:.2f} % | r_err {mean['r_err_deg_per_100m']:.2f} "
              f"deg/100m | ATE {mean['ATE_m']:.2f} m")

    # ---- speed and size
    summary = {"variant": cfg["variant"], "checkpoint": a.checkpoint, "epoch": int(ckpt["epoch"]),
               "align": a.align, "sequences": a.sequences, "tta_flip": a.tta_flip,
               "params_total_M": sum(p.numel() for p in model.parameters()) / 1e6,
               "frozen_blocks": cfg.get("freeze_blocks", 0), "device": str(device)}
    if device.type == "cuda":
        summary["gpu"] = torch.cuda.get_device_name(device)
    if rows:
        summary["mean"] = {k: v for k, v in rows[-1].items() if k != "sequence"}
    if a.timing_clips > 0:
        ds = KITTIWindows(data_dir, gt_dir, [a.sequences[0]], cfg["window_size"], cfg["overlap"], tf,
                          camera_id=cfg["camera_id"], part="all", with_labels=False)
        clips = [ds[i][0] for i in range(min(a.timing_clips, len(ds)))]
        summary["speed_fp32"] = measure_speed(model, clips, device)
        s32 = summary["speed_fp32"]
        line = f"[speed] fp32: {s32['ms_mean']:.2f} +- {s32['ms_std']:.2f} ms per clip = {s32['fps']:.1f} FPS"
        if device.type == "cuda":
            summary["speed_fp16"] = measure_speed(model, clips, device, torch.float16)
            s16 = summary["speed_fp16"]
            line += f" | fp16: {s16['ms_mean']:.2f} ms = {s16['fps']:.1f} FPS"
        print(line + f" | {len(clips)} clips, batch 1, model only | {summary.get('gpu', 'cpu')}")
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"[saved] {out_dir}/results.csv and summary.json")


if __name__ == "__main__":
    main()