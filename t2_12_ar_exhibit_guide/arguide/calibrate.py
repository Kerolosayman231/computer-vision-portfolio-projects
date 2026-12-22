"""One-time camera calibration from chessboard photos (Zhang's method, Week 9)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def calibrate(paths, pattern=(9, 6), square_mm: float = 25.0):
    """Returns (K, dist, rms_px, image_size, n_used)."""
    obj = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    obj[:, :2] = np.mgrid[:pattern[0], :pattern[1]].T.reshape(-1, 2) * square_mm
    objpts, imgpts, size = [], [], None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for p in paths:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        ok, corners = cv2.findChessboardCorners(g, pattern)
        if not ok:
            continue
        corners = cv2.cornerSubPix(g, corners, (11, 11), (-1, -1), crit)
        objpts.append(obj)
        imgpts.append(corners)
        size = g.shape[::-1]
    if len(objpts) < 3:
        raise RuntimeError("need at least 3 photos where the whole chessboard is visible")
    rms, K, dist, _, _ = cv2.calibrateCamera(objpts, imgpts, size, None, None)
    return K, dist, float(rms), size, len(objpts)


def save(path, K, dist, size):
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
    fs.write("K", K)
    fs.write("dist", dist)
    fs.write("width", int(size[0]))
    fs.write("height", int(size[1]))
    fs.release()


def load(path):
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    K, dist = fs.getNode("K").mat(), fs.getNode("dist").mat()
    size = (int(fs.getNode("width").real()), int(fs.getNode("height").real()))
    fs.release()
    if K is None:
        raise FileNotFoundError(path)
    return K, dist, size


def scale_intrinsics(K, from_size, to_size):
    """Calibration at one resolution, video at another: scale fx, fy, cx, cy."""
    sx, sy = to_size[0] / from_size[0], to_size[1] / from_size[1]
    K2 = K.copy()
    K2[0] *= sx
    K2[1] *= sy
    return K2
