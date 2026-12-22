"""Rendered test photos: coins of the right sizes and colours on a plain background,
with an ArUco reference marker, uneven light and noise. The ground truth is known."""

from __future__ import annotations

import cv2
import numpy as np

from .counter import ARUCO_DICT, DENOMINATIONS

BASE = {"silver": (175, 178, 182), "brass": (60, 165, 205)}  # BGR


def _disc(img, x, y, r, colour, rng):
    cv2.circle(img, (x, y), r, tuple(int(c) for c in colour), -1, cv2.LINE_AA)
    # raised rim + a little embossed texture
    cv2.circle(img, (x, y), r - 2, tuple(int(max(0, c - 35)) for c in colour), 2, cv2.LINE_AA)
    for _ in range(6):
        a, b = rng.uniform(0, 2 * np.pi, 2)
        p1 = (int(x + 0.5 * r * np.cos(a)), int(y + 0.5 * r * np.sin(a)))
        p2 = (int(x + 0.5 * r * np.cos(b)), int(y + 0.5 * r * np.sin(b)))
        cv2.line(img, p1, p2, tuple(int(max(0, c - 25)) for c in colour), 2, cv2.LINE_AA)


def render(counts: dict, px_per_mm: float = 6.0, marker_mm: float = 40.0, size=(1100, 1500), seed=0):
    rng = np.random.default_rng(seed)
    h, w = size
    img = np.full((h, w, 3), (215, 225, 230), np.uint8)
    m = int(marker_mm * px_per_mm)
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), 7, m)
    pad = int(0.15 * m)
    tile = cv2.copyMakeBorder(marker, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    img[30:30 + tile.shape[0], 30:30 + tile.shape[1]] = tile[..., None]
    placed, truth = [], []
    for label, n in counts.items():
        r = int(DENOMINATIONS[label]["diameter_mm"] / 2 * px_per_mm)
        for _ in range(n):
            for _try in range(500):
                x, y = int(rng.integers(r + 10, w - r - 10)), int(rng.integers(r + 10, h - r - 10))
                if x < 60 + tile.shape[1] + r and y < 60 + tile.shape[0] + r:
                    continue
                if all(np.hypot(x - px, y - py) > r + pr + 12 for px, py, pr in placed):
                    break
            placed.append((x, y, r))
            truth.append((x, y, label))
            cv2.circle(img, (x + 4, y + 5), r, (150, 160, 165), -1, cv2.LINE_AA)  # soft shadow
            look = DENOMINATIONS[label]["look"]
            if look == "bimetal":
                _disc(img, x, y, r, BASE["brass"], rng)
                _disc(img, x, y, int(r * 0.68), BASE["silver"], rng)
            else:
                _disc(img, x, y, r, BASE[look], rng)
    yy, xx = np.mgrid[:h, :w]
    light = 0.8 + 0.3 * (xx / w) * (1 - 0.3 * yy / h)  # uneven lighting
    img = np.clip(img * light[..., None] + rng.normal(0, 5, img.shape), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0), truth
