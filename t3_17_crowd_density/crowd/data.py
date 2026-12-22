"""ShanghaiTech crowd dataset: head points (.mat) -> density maps whose sum is the count."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import scipy.io


def find_part(root, part="B"):
    """Return (train_dir, test_dir) for part_A / part_B, wherever the Kaggle upload nests them."""
    root = Path(root)
    for d in sorted(root.rglob(f"part_{part}*")):
        if d.is_dir():
            tr = [p for p in d.iterdir() if p.is_dir() and p.name.startswith("train")]
            te = [p for p in d.iterdir() if p.is_dir() and p.name.startswith("test")]
            if tr and te:
                return tr[0], te[0]
    raise FileNotFoundError(f"part_{part} with train/test folders not found under {root}")


def read_points(mat_path) -> np.ndarray:
    m = scipy.io.loadmat(str(mat_path))
    return np.asarray(m["image_info"][0, 0][0, 0][0], np.float32).reshape(-1, 2)


def pairs(split_dir):
    """[(image_path, gt_mat_path)] for one split."""
    split_dir = Path(split_dir)
    out = []
    for img in sorted((split_dir / "images").glob("*.jpg"), key=lambda p: int("".join(filter(str.isdigit, p.stem)) or 0)):
        gt = split_dir / "ground-truth" / f"GT_{img.stem}.mat"
        if gt.exists():
            out.append((img, gt))
    return out


def density_map(shape_hw, points, sigma=4.0) -> np.ndarray:
    """One unit-mass Gaussian per head (fixed sigma suits Part B's sparse crowds)."""
    h, w = shape_hw
    d = np.zeros((h, w), np.float32)
    for x, y in points:
        xi, yi = min(int(x), w - 1), min(int(y), h - 1)
        if xi >= 0 and yi >= 0:
            d[yi, xi] += 1
    k = int(6 * sigma) | 1
    d = cv2.GaussianBlur(d, (k, k), sigma, borderType=cv2.BORDER_CONSTANT)
    s = d.sum()
    return d * (len(points) / s) if s > 0 else d


def downsample_sum(d: np.ndarray, f=8) -> np.ndarray:
    """Shrink by f while keeping the total count (sum-pool)."""
    h, w = d.shape[0] // f * f, d.shape[1] // f * f
    return d[:h, :w].reshape(h // f, f, w // f, f).sum((1, 3))
