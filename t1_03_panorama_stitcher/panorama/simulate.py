"""Make a test sweep: views of a wide picture from a virtual camera that turns in place.

A camera that only rotates sees views related by homographies H = K R K^-1,
exactly the case panorama stitching assumes. This gives sweeps with a known
answer for tests and for the bundled demo; real photos go in through main.py.
"""

from __future__ import annotations

import cv2
import numpy as np


def rotation_y(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def sweep(scene: np.ndarray, n: int = 4, step_deg: float = 12.0, out_w: int = 480, out_h: int = 360,
          f: float = 520.0) -> list[np.ndarray]:
    """``n`` views of ``scene``, turning ``step_deg`` degrees between shots.

    The scene is treated as a flat picture at distance f in front of the middle view."""
    H, W = scene.shape[:2]
    K_out = np.array([[f, 0, out_w / 2], [0, f, out_h / 2], [0, 0, 1]])
    s = H / out_h  # scene pixels per output pixel at the middle view
    K_scene = np.array([[f * s, 0, W / 2], [0, f * s, H / 2], [0, 0, 1]])
    views = []
    angles = (np.arange(n) - (n - 1) / 2) * step_deg
    for a in angles:
        # scene pixel -> ray -> rotate into this camera -> output pixel
        M = K_out @ rotation_y(-a) @ np.linalg.inv(K_scene)
        views.append(cv2.warpPerspective(scene, M, (out_w, out_h), borderMode=cv2.BORDER_CONSTANT))
    return views
