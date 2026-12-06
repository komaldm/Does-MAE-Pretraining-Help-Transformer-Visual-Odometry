
import glob
import os

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as TF

from pose_utils import rotation_to_euler, euler_to_rotation

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
KITTI_MEAN, KITTI_STD = (0.34721234, 0.36705238, 0.36066107), (0.30737526, 0.31515116, 0.32020183)

# label statistics of the original repo (plot_results.py undoes exactly these)
MEAN_ANGLES = np.array([1.7061e-5, 9.5582e-4, -5.5258e-5])
STD_ANGLES = np.array([2.8256e-3, 1.7771e-2, 3.2326e-3])
MEAN_T = np.array([-8.6736e-5, -1.6038e-2, 9.0033e-1])
STD_T = np.array([2.5584e-2, 1.8545e-2, 3.0352e-1])
LABEL_MEAN = np.concatenate([MEAN_ANGLES, MEAN_T])
LABEL_STD = np.concatenate([STD_ANGLES, STD_T])


def make_transform(img_size, norm="imagenet"):
    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if norm == "imagenet" else (KITTI_MEAN, KITTI_STD)
    return transforms.Compose([transforms.Resize(tuple(img_size)), transforms.ToTensor(),
                               transforms.Normalize(mean, std)])


def list_frames(data_dir, sequence, camera_id="2"):
    folder = os.path.join(data_dir, sequence, f"image_{camera_id}")
    frames = sorted(glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.png")))
    if not frames:
        raise FileNotFoundError(f"no .jpg/.png frames in {folder}")
    return frames


def read_poses(gt_dir, sequence):
    """(N, 4, 4) absolute poses from a KITTI pose file."""
    p = np.loadtxt(os.path.join(gt_dir, f"{sequence}.txt")).reshape(-1, 3, 4)
    bottom = np.tile(np.array([[[0., 0., 0., 1.]]]), (len(p), 1, 1))
    return np.concatenate([p, bottom], axis=1)


def relative_to_vector(T_prev, T_next):
    """Relative pose prev->next as the repo's 6-vector [z, y, x angles, tx, ty, tz] (unnormalized)."""
    rel = np.linalg.inv(T_prev) @ T_next
    return np.array(list(rotation_to_euler(rel[:3, :3], seq="zyx")) + list(rel[:3, 3]))


def matrix_to_vector(T):
    """4x4 relative pose -> [z, y, x angles, tx, ty, tz] (unnormalized)."""
    return np.array(list(rotation_to_euler(T[:3, :3], seq="zyx")) + list(T[:3, 3]))


def vector_to_relative(v):
    """Inverse of relative_to_vector (unnormalized input)."""
    T = np.eye(4)
    T[:3, :3] = np.asarray(euler_to_rotation(v[0], v[1], v[2], seq="zyx"))
    T[:3, 3] = v[3:]
    return T


def normalize_label(v):
    return (v - LABEL_MEAN) / LABEL_STD


def denormalize_label(v):
    return np.asarray(v) * LABEL_STD + LABEL_MEAN


class KITTIWindows(torch.utils.data.Dataset):
    """Windows of `window_size` frames; consecutive windows start `window_size - overlap` apart.

    part = "all"   -> every window of the sequence (same windows as the original loader)
           "train" -> windows inside the first (1 - val_frac) of each sequence
           "val"   -> windows inside the last val_frac of each sequence (no shared frame)
    Returns imgs (C, T, H, W) float32 and y ((T-1)*6,) float32 normalized labels.
    """

    def __init__(self, data_dir, gt_dir, sequences, window_size=2, overlap=1, transform=None,
                 camera_id="2", part="all", val_frac=0.1, with_labels=True, flip_p=0.0, jitter=0.0):
        stride = window_size - overlap
        if stride < 1:
            raise ValueError("overlap must be smaller than window_size")
        self.window_size, self.transform, self.with_labels = window_size, transform, with_labels
        # augmentation (training only): same colour change for all frames of a window, and a
        # horizontal mirror of images + poses. Mirroring the world in x maps a relative pose T
        # to S T S with S = diag(-1, 1, 1): tx, the y-rotation and the z-rotation change sign.
        self.flip_p, self.jitter = flip_p, jitter
        self.frames, self.labels, self.rel, self.items = {}, {}, {}, []
        for seq in sequences:
            frames = list_frames(data_dir, seq, camera_id)
            self.frames[seq] = frames
            if with_labels:
                poses = read_poses(gt_dir, seq)
                if len(poses) != len(frames):
                    raise ValueError(f"sequence {seq}: {len(frames)} frames but {len(poses)} poses")
                rel_T = np.stack([np.linalg.inv(poses[i]) @ poses[i + 1] for i in range(len(poses) - 1)])
                rel = np.stack([matrix_to_vector(T) for T in rel_T])
                self.labels[seq] = normalize_label(rel).astype(np.float32)
                if flip_p > 0:
                    S = np.diag([-1.0, 1.0, 1.0, 1.0])
                    mirrored = np.stack([matrix_to_vector(S @ T @ S) for T in rel_T])
                    self.rel[seq] = normalize_label(mirrored).astype(np.float32)
            n = len(frames)
            cut = n if part == "all" else int(round(n * (1.0 - val_frac)))
            lo, hi = {"all": (0, n), "train": (0, cut), "val": (cut, n)}[part]
            self.items += [(seq, s) for s in range(lo, hi - window_size + 1, stride)]
        if not self.items:
            raise ValueError(f"no windows for part={part} in sequences {sequences}")

    def __len__(self):
        return len(self.items)

    def turn_rates(self):
        """Largest |yaw change| (deg per frame) inside each window."""
        out = np.empty(len(self.items))
        for i, (seq, s) in enumerate(self.items):
            yaw = denormalize_label(self.labels[seq][s:s + self.window_size - 1])[:, 1]
            out[i] = np.degrees(np.abs(yaw)).max()
        return out

    def turn_balance_weights(self, alpha=0.5, edges=(0.5, 1.0, 2.0, 3.0)):
        """Sampling weights that show sharp turns more often. Windows are binned by turn rate
        (deg/frame: <0.5, 0.5-1, 1-2, 2-3, >3); each bin gets weight (1 / bin frequency)^alpha.
        alpha = 0 keeps the natural distribution, alpha = 1 makes all bins equally frequent."""
        bins = np.digitize(self.turn_rates(), edges)
        freq = np.bincount(bins, minlength=len(edges) + 1) / len(bins)
        w = (1.0 / np.maximum(freq[bins], 1e-12)) ** alpha
        return w / w.sum(), bins

    def _colour_jitter(self, pil_imgs):
        j = self.jitter
        order, b, c, s, h = transforms.ColorJitter.get_params((1 - j, 1 + j), (1 - j, 1 + j),
                                                              (1 - j, 1 + j), (-j / 4, j / 4))
        out = []
        for img in pil_imgs:                       # identical parameters for every frame
            for fn in order:
                if fn == 0:
                    img = TF.adjust_brightness(img, b)
                elif fn == 1:
                    img = TF.adjust_contrast(img, c)
                elif fn == 2:
                    img = TF.adjust_saturation(img, s)
                else:
                    img = TF.adjust_hue(img, h)
            out.append(img)
        return out

    def __getitem__(self, idx):
        seq, s = self.items[idx]
        pil = [Image.open(f).convert("RGB") for f in self.frames[seq][s:s + self.window_size]]
        if self.jitter > 0:
            pil = self._colour_jitter(pil)
        imgs = torch.stack([self.transform(im) for im in pil], dim=1)   # C T H W
        flip = self.flip_p > 0 and torch.rand(1).item() < self.flip_p
        if flip:
            imgs = imgs.flip(-1)
        if not self.with_labels:
            return imgs, torch.zeros(0)
        table = self.rel[seq] if flip else self.labels[seq]
        y = torch.from_numpy(table[s:s + self.window_size - 1].reshape(-1))
        return imgs, y
