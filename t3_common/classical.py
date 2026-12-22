"""Classical colour + texture features for a kNN baseline (Week 11)."""

from __future__ import annotations

import cv2
import numpy as np


def lbp_hist(gray: np.ndarray) -> np.ndarray:
    """Uniform 8-neighbour local binary patterns: a histogram of micro-texture."""
    g = gray.astype(np.int16)
    c = g[1:-1, 1:-1]
    shifts = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    code = np.zeros_like(c, dtype=np.uint8)
    bits = []
    for k, (dy, dx) in enumerate(shifts):
        b = (g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx] >= c).astype(np.uint8)
        bits.append(b)
        code |= b << k
    transitions = sum((bits[k] != bits[(k + 1) % 8]).astype(np.uint8) for k in range(8))
    ones = sum(bits)
    lab = np.where(transitions <= 2, ones, 9)  # 0..8 uniform patterns, 9 = everything else
    h = np.bincount(lab.ravel(), minlength=10).astype(np.float32)
    return h / h.sum()


def colour_texture(img_bgr: np.ndarray, size: int = 128) -> np.ndarray:
    img = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    h = h / h.sum()
    return np.concatenate([h, lbp_hist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))])


def knn_baseline(Xtr, ytr, Xte, k: int = 5):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k, weights="distance")).fit(Xtr, ytr)
    return clf.predict_proba(Xte)
