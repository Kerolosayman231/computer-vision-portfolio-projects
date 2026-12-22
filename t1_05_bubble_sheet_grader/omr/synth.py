"""Simulated phone photos of filled sheets, with known answers, for testing."""

from __future__ import annotations

import cv2
import numpy as np

from .template import OPTIONS, Layout, render


def fill_sheet(answers: list[str], layout: Layout = Layout(), rng=None, faint: set = frozenset(),
               double: set = frozenset()) -> np.ndarray:
    """Pencil marks: answers[q] in 'ABCDE' or '' (blank). ``faint`` questions get a light
    half-mark; ``double`` questions get a second full mark."""
    rng = rng or np.random.default_rng(0)
    sheet = render(layout)
    for q, a in enumerate(answers):
        if not a:
            continue
        marks = [(OPTIONS.index(a), 1.0)]
        if q in double:
            marks.append((int((OPTIONS.index(a) + 1 + rng.integers(0, 4)) % 5), 1.0))
        for o, strength in marks:
            x, y = layout.centre(q, o)
            jitter = rng.normal(0, 2, 2).astype(int)
            r = int(layout.bubble_r * rng.uniform(0.85, 1.05))
            tone = int(rng.uniform(25, 70)) if q not in faint else int(rng.uniform(150, 175))
            axes = (r, int(r * rng.uniform(0.8, 1.0))) if q not in faint else (int(r * 0.6), int(r * 0.4))
            cv2.ellipse(sheet, (x + jitter[0], y + jitter[1]), axes, rng.uniform(0, 180), 0, 360, tone, -1, cv2.LINE_AA)
    return sheet


def photograph(sheet: np.ndarray, rng=None, out_size=(1500, 1150)) -> np.ndarray:
    """Place the sheet on a desk under a tilted camera, with uneven light, blur and noise."""
    rng = rng or np.random.default_rng(0)
    h, w = sheet.shape
    ow, oh = out_size[1], out_size[0]
    s = min(ow / w, oh / h) * rng.uniform(0.75, 0.9)
    cx, cy = ow / 2 + rng.uniform(-30, 30), oh / 2 + rng.uniform(-30, 30)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    base = np.float32([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]) * s
    ang = np.deg2rad(rng.uniform(-8, 8))
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    dst = (base @ R.T + [cx, cy] + rng.normal(0, 18, (4, 2))).astype(np.float32)  # perspective tilt
    M = cv2.getPerspectiveTransform(src, dst)
    desk = np.full((oh, ow), int(rng.uniform(70, 110)), np.uint8)
    photo = cv2.warpPerspective(sheet, M, (ow, oh), dst=desk, borderMode=cv2.BORDER_TRANSPARENT)
    yy, xx = np.mgrid[:oh, :ow]
    light = 0.65 + 0.4 * (xx / ow) * rng.uniform(0.6, 1) + 0.15 * np.sin(yy / oh * np.pi)  # shadow + gradient
    photo = np.clip(photo * light + rng.normal(0, 6, photo.shape), 0, 255).astype(np.uint8)
    photo = cv2.GaussianBlur(photo, (3, 3), rng.uniform(0.3, 1.0))
    return cv2.cvtColor(photo, cv2.COLOR_GRAY2BGR)
