"""Image-folder discovery, group-aware stratified splits, and a PyTorch dataset."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def find_class_root(root: str | Path, min_classes: int = 2) -> Path:
    """The folder whose sub-folders are the classes (each holding images directly).

    Kaggle uploads often nest the data a level or two deeper, or ship it twice;
    the first match in sorted order is used."""
    root = Path(root)
    for d in [root, *sorted(p for p in root.rglob("*") if p.is_dir())]:
        subs = [s for s in sorted(d.iterdir()) if s.is_dir()]
        with_imgs = [s for s in subs if any(f.suffix.lower() in IMG_EXT for f in s.iterdir() if f.is_file())]
        if len(with_imgs) >= min_classes and len(with_imgs) == len(subs):
            return d
    raise FileNotFoundError(f"No folder of class sub-folders under {root}")


def list_images(class_root: Path, keep: Callable[[str], bool] | None = None):
    """[(path, class_name)] for every image under class_root/<class>/."""
    items = []
    for cdir in sorted(p for p in Path(class_root).iterdir() if p.is_dir()):
        if keep and not keep(cdir.name):
            continue
        items += [(f, cdir.name) for f in sorted(cdir.iterdir()) if f.suffix.lower() in IMG_EXT]
    return items


def stratified_group_split(labels, groups=None, val=0.15, test=0.15, seed=42):
    """Index lists (train, val, test). Groups (e.g. one patient) never span splits;
    groups are dealt out per class so each split keeps the class mix."""
    rng = random.Random(seed)
    groups = groups if groups is not None else list(range(len(labels)))
    by_class = defaultdict(lambda: defaultdict(list))
    for i, (y, g) in enumerate(zip(labels, groups)):
        by_class[y][g].append(i)
    tr, va, te = [], [], []
    for y in sorted(by_class):
        gs = sorted(by_class[y])
        rng.shuffle(gs)
        n = len(gs)
        n_te, n_va = round(n * test), round(n * val)
        for k, g in enumerate(gs):
            (te if k < n_te else va if k < n_te + n_va else tr).extend(by_class[y][g])
    return tr, va, te


class ImageList:
    """Minimal torch-style dataset over (path, label_index) pairs."""

    def __init__(self, paths, labels, transform, mode: str = "RGB"):
        self.paths, self.labels, self.transform, self.mode = list(paths), list(labels), transform, mode

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert(self.mode)
        return self.transform(img), int(self.labels[i])


class ArrayList:
    """Dataset over an in-memory uint8 array of images (N, H, W[, C])."""

    def __init__(self, images: np.ndarray, labels, transform):
        self.images, self.labels, self.transform = images, list(labels), transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(Image.fromarray(self.images[i])), int(self.labels[i])
