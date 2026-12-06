
import argparse
import csv
import json
import math
import os
import pickle
import random
import time

import numpy as np
import torch

from vo_data import KITTIWindows, make_transform, LABEL_STD
from vo_model import build_vo_model, param_groups, SIZES, VARIANTS


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--init_path", default=None, help="encoder checkpoint for imagenet_mae / kitti_mae")
    p.add_argument("--model_size", choices=list(SIZES), default="base")
    p.add_argument("--data_dir", default="data/sequences_jpg")
    p.add_argument("--gt_dir", default="data/poses")
    p.add_argument("--camera_id", default="2")
    p.add_argument("--train_sequences", nargs="+", default=["00", "02", "08", "09"])
    p.add_argument("--val_frac", type=float, default=0.1, help="last fraction of each sequence used for validation")
    p.add_argument("--img_size", type=int, nargs=2, default=[192, 640])
    p.add_argument("--patch_size", type=int, default=16)
    p.add_argument("--window_size", type=int, default=2)
    p.add_argument("--overlap", type=int, default=1)
    p.add_argument("--norm", choices=["imagenet", "kitti"], default="imagenet",
                   help="image normalization; pretrained encoders expect imagenet")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    p.add_argument("--lr", type=float, default=3e-5, help="peak LR of new layers and the last block")
    p.add_argument("--min_lr", type=float, default=1e-6)
    p.add_argument("--warmup_epochs", type=float, default=5)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--layer_decay", type=float, default=None,
                   help="LR decay per block for pretrained layers (default 0.75 pretrained, 1.0 scratch)")
    p.add_argument("--clip_grad", type=float, default=1.0)
    p.add_argument("--attn_drop", type=float, default=0.1)
    p.add_argument("--drop_path", type=float, default=0.2)
    p.add_argument("--aug_flip", type=float, default=0.5, help="probability of a mirrored training window (0 = off)")
    p.add_argument("--aug_jitter", type=float, default=0.2, help="colour jitter strength, same for both frames (0 = off)")
    p.add_argument("--scratch_init", choices=["matched", "repo"], default="matched",
                   help="scratch only: matched = same fixed sin-cos positions and zero temporal_fc as the MAE "
                        "variant; repo = the original TSformer-VO initialization")
    p.add_argument("--freeze_blocks", type=int, default=0,
                   help="pretrained variants: keep the patch embedding and the spatial parts of the first N "
                        "blocks frozen at the pretrained weights (temporal parts always train)")
    p.add_argument("--balance_turns", type=float, default=0.0,
                   help="oversample sharp-turn windows; 0 = off, 0.5 = square-root rebalancing, 1 = uniform over turn bins")
    p.add_argument("--patience", type=int, default=0, help="stop after N epochs without a better val loss (0 = off)")
    p.add_argument("--angle_weight", type=float, default=None, help="weight of the angle terms in the loss")
    p.add_argument("--amp", choices=["auto", "fp16", "bf16", "off"], default="auto")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=2023)
    p.add_argument("--checkpoint_path", required=True)
    p.add_argument("--resume", action="store_true", help="continue from checkpoint_last.pth")
    p.add_argument("--max_steps", type=int, default=0, help="debug: stop each epoch after N steps")
    return p.parse_args()


def pick_amp(mode, device):
    if device.type != "cuda" or mode == "off":
        return None
    if mode == "auto":
        mode = "bf16" if torch.cuda.get_device_capability(device)[0] >= 8 else "fp16"
    return torch.bfloat16 if mode == "bf16" else torch.float16


def compute_loss(pred, y, window_size, angle_weight):
    if angle_weight is None:
        return torch.nn.functional.mse_loss(pred, y)
    pred, y = pred.view(-1, window_size - 1, 6), y.view(-1, window_size - 1, 6)
    return angle_weight * torch.nn.functional.mse_loss(pred[..., :3], y[..., :3]) + \
        torch.nn.functional.mse_loss(pred[..., 3:], y[..., 3:])


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype, args):
    model.eval()
    std = torch.tensor(LABEL_STD, device=device, dtype=torch.float32)
    loss_sum, sq_t, sq_r, n = 0.0, 0.0, 0.0, 0
    for imgs, y in loader:
        imgs, y = imgs.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            pred = model(imgs)
        pred = pred.float()
        loss_sum += compute_loss(pred, y, args.window_size, args.angle_weight).item() * len(y)
        err = (pred - y).view(-1, 6) * std                    # unnormalized error per frame pair
        sq_r += (err[:, :3] ** 2).sum().item()
        sq_t += (err[:, 3:] ** 2).sum().item()
        n += err.shape[0]
    return {"val_loss": loss_sum / len(loader.dataset),
            "val_trans_rmse_m": math.sqrt(sq_t / (3 * n)),
            "val_rot_rmse_deg": math.degrees(math.sqrt(sq_r / (3 * n)))}


def lr_factor(step, total, warmup, min_ratio):
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def save_args(args, model):
    """args.pkl / args.txt in the original format (+ our fields) so plot_results.py keeps working."""
    dim, heads = SIZES[args.model_size]
    d = dict(vars(args))
    d["model_params"] = {"dim": dim, "image_size": tuple(args.img_size), "patch_size": args.patch_size,
                         "attention_type": "divided_space_time", "num_frames": args.window_size,
                         "num_classes": 6 * (args.window_size - 1), "depth": 12, "heads": heads,
                         "dim_head": 64, "attn_dropout": args.attn_drop, "ff_dropout": args.drop_path,
                         "time_only": False}
    d["bsize"] = args.batch_size
    with open(os.path.join(args.checkpoint_path, "args.pkl"), "wb") as f:
        pickle.dump(d, f)
    with open(os.path.join(args.checkpoint_path, "args.txt"), "w") as f:
        f.write(json.dumps(d, indent=2))


def main():
    args = get_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    os.makedirs(args.checkpoint_path, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = pick_amp(args.amp, device)
    if args.layer_decay is None:
        args.layer_decay = 1.0 if args.variant == "scratch" else 0.75
    if args.variant != "scratch" and args.norm != "imagenet":
        print("[warn] pretrained encoders were trained with ImageNet normalization; --norm kitti is a mismatch")

    tf = make_transform(args.img_size, args.norm)
    common = dict(data_dir=args.data_dir, gt_dir=args.gt_dir, sequences=args.train_sequences,
                  window_size=args.window_size, overlap=args.overlap, transform=tf,
                  camera_id=args.camera_id, val_frac=args.val_frac)
    train_set = KITTIWindows(part="train", flip_p=args.aug_flip, jitter=args.aug_jitter, **common)
    val_set = KITTIWindows(part="val", **common)
    loader_kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda",
                     persistent_workers=args.workers > 0)
    sampler = None
    if args.balance_turns > 0:
        w, bins = train_set.turn_balance_weights(args.balance_turns)
        names = ["<0.5", "0.5-1", "1-2", "2-3", ">3"]
        nat = np.bincount(bins, minlength=5) / len(bins)
        bal = np.bincount(bins, weights=w, minlength=5)
        print("[balance] share of windows per turn rate (deg/frame), natural -> sampled: " + " | ".join(
            f"{n}: {a:.1%} -> {b:.1%}" for n, a, b in zip(names, nat, bal)))
        sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                                         num_samples=len(train_set), replacement=True)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=sampler is None,
                                               sampler=sampler, drop_last=True, **loader_kw)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=2 * args.batch_size, shuffle=False, **loader_kw)

    model, pretrained_keys = build_vo_model(args.variant, args.model_size, args.img_size, args.patch_size,
                                            args.window_size, args.init_path, args.attn_drop, args.drop_path,
                                            matched_init=args.scratch_init == "matched")
    if args.freeze_blocks:
        if args.variant == "scratch":
            print(f"[note] scratch with --freeze_blocks {args.freeze_blocks}: the frozen blocks keep their RANDOM "
                  "weights (control run with exactly the trainable blocks of the MAE run)")
        for name, prm in model.named_parameters():
            parts = name.split(".")
            if name.startswith(("patch_embed", "cls_token", "pos_embed")) or (
                    parts[0] == "blocks" and int(parts[1]) < args.freeze_blocks
                    and parts[2] in ("norm1", "attn", "norm2", "mlp")):
                prm.requires_grad_(False)
    model.to(device)
    optimizer = torch.optim.AdamW(param_groups(model, pretrained_keys, args.weight_decay, args.layer_decay),
                                  lr=args.lr, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    steps_per_epoch = max(1, len(train_loader) // args.accum)
    if args.max_steps:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)
    total_steps, warmup_steps = args.epochs * steps_per_epoch, int(args.warmup_epochs * steps_per_epoch)
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[data] train windows {len(train_set)} | val windows {len(val_set)} | "
          f"sequences {args.train_sequences} | val = last {args.val_frac:.0%} of each")
    print(f"[model] TSformer-VO {args.model_size}, {n_params / 1e6:.1f}M params, {n_train / 1e6:.1f}M trained | variant {args.variant} | "
          f"layer decay {args.layer_decay} | amp {amp_dtype} | device {device}")
    print(f"[reg] lr {args.lr} | drop path {args.drop_path} | weight decay {args.weight_decay} | "
          f"flip {args.aug_flip} | colour jitter {args.aug_jitter} | frozen blocks {args.freeze_blocks} | "
          f"balance turns {args.balance_turns} | "
          f"scratch init {args.scratch_init if args.variant == 'scratch' else '-'} | "
          f"patience {args.patience or 'off'}")

    start_epoch, best_val, step, best_epoch = 1, float("inf"), 0, 0
    metrics_path = os.path.join(args.checkpoint_path, "metrics.csv")
    last_path = os.path.join(args.checkpoint_path, "checkpoint_last.pth")
    if args.resume and os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scaler") and scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch, best_val = ckpt["epoch"] + 1, ckpt["best_val"]
        step = ckpt["epoch"] * steps_per_epoch
        best_epoch = ckpt.get("best_epoch", ckpt["epoch"])
        print(f"[resume] epoch {ckpt['epoch']} | best val {best_val:.5f}")
        del ckpt                                   # free the CPU copy of model + optimizer
    else:
        save_args(args, model)
        with open(metrics_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "val_trans_rmse_m",
                                    "val_rot_rmse_deg", "lr", "epoch_min"])
        v = evaluate(model, val_loader, device, amp_dtype, args)        # starting point
        print(f"[ep 0] start | val loss {v['val_loss']:.4f}")
        with open(metrics_path, "a", newline="") as f:
            csv.writer(f).writerow([0, "", f"{v['val_loss']:.6f}", f"{v['val_trans_rmse_m']:.5f}",
                                    f"{v['val_rot_rmse_deg']:.5f}", 0, 0])

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0, loss_sum, seen = time.time(), 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for it, (imgs, y) in enumerate(train_loader):
            if args.max_steps and it >= args.max_steps * args.accum:
                break
            imgs, y = imgs.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                pred = model(imgs)
            loss = compute_loss(pred.float(), y, args.window_size, args.angle_weight)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch} step {it}")
            scaler.scale(loss / args.accum).backward()
            loss_sum += loss.item() * len(y); seen += len(y)
            if (it + 1) % args.accum == 0:
                f = lr_factor(step, total_steps, warmup_steps, args.min_lr / args.lr)
                for g in optimizer.param_groups:
                    g["lr"] = args.lr * g["lr_scale"] * f
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
                scaler.step(optimizer); scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step += 1
        train_loss = loss_sum / max(1, seen)
        v = evaluate(model, val_loader, device, amp_dtype, args)
        minutes = (time.time() - t0) / 60
        lr_now = args.lr * lr_factor(max(0, step - 1), total_steps, warmup_steps, args.min_lr / args.lr)

        state = {"epoch": epoch, "model_state_dict": model.state_dict(),
                 "optimizer_state_dict": optimizer.state_dict(),
                 "scaler": scaler.state_dict() if scaler.is_enabled() else None, "best_val": best_val}
        tag = ""
        if v["val_loss"] < best_val:
            best_val = state["best_val"] = v["val_loss"]
            state["best_epoch"] = epoch
            torch.save(state, os.path.join(args.checkpoint_path, "checkpoint_best.pth"))
            tag, best_epoch = " *best*", epoch
        if epoch % 20 == 0:
            torch.save(state, os.path.join(args.checkpoint_path, f"checkpoint_e{epoch}.pth"))
        state["best_epoch"] = best_epoch if tag == "" else epoch
        torch.save(state, last_path)
        with open(metrics_path, "a", newline="") as fh:
            csv.writer(fh).writerow([epoch, f"{train_loss:.6f}", f"{v['val_loss']:.6f}",
                                     f"{v['val_trans_rmse_m']:.5f}", f"{v['val_rot_rmse_deg']:.5f}",
                                     f"{lr_now:.3e}", f"{minutes:.1f}"])
        print(f"[ep {epoch}] train {train_loss:.4f} | val {v['val_loss']:.4f} | "
              f"trans RMSE {v['val_trans_rmse_m'] * 100:.2f} cm | rot RMSE {v['val_rot_rmse_deg']:.3f} deg | "
              f"lr {lr_now:.2e} | {minutes:.1f} min{tag}")
        # patience starts counting only after warm-up: while the LR is still rising, a temporary
        # rise of the validation loss is expected and is not a reason to stop
        counted_from = max(best_epoch, math.ceil(args.warmup_epochs))
        if args.patience and best_epoch and epoch - counted_from >= args.patience:
            print(f"[stop] no better val loss for {epoch - best_epoch} epochs "
                  f"({args.patience} after warm-up); best was epoch {best_epoch}")
            break


if __name__ == "__main__":
    main()
