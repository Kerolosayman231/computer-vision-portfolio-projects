"""AHCD (Arabic Handwritten Characters Dataset): 28 letters, 32x32 grayscale, CSV."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LETTERS = "ا ب ت ث ج ح خ د ذ ر ز س ش ص ض ط ظ ع غ ف ق ك ل م ن ه و ي".split()
NAMES = ["alef", "beh", "teh", "theh", "jeem", "hah", "khah", "dal", "thal", "reh", "zain", "seen", "sheen", "sad",
         "dad", "tah", "zah", "ain", "ghain", "feh", "qaf", "kaf", "lam", "meem", "noon", "heh", "waw", "yeh"]


def _find(root: Path, *keys):
    hits = [p for p in root.rglob("*.csv") if all(k in p.name.lower() for k in keys)]
    if not hits:
        raise FileNotFoundError(f"no CSV with {keys} under {root}")
    return sorted(hits, key=lambda p: len(str(p)))[0]


def load(root) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns uint8 images (N,32,32), white ink on black, upright, and 0-based labels.

    The CSV rows store each image column by column, so every row is reshaped and transposed."""
    root = Path(root)

    def imgs(p):
        a = pd.read_csv(p, header=None).to_numpy(np.uint8)
        return a.reshape(-1, 32, 32).transpose(0, 2, 1).copy()

    def labs(p):
        return pd.read_csv(p, header=None).to_numpy().ravel().astype(int) - 1

    return (imgs(_find(root, "train", "image")), labs(_find(root, "train", "label")),
            imgs(_find(root, "test", "image")), labs(_find(root, "test", "label")))
