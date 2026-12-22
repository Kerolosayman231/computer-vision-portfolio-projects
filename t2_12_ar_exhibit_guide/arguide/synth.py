"""Simulated camera footage of printed markers on a wall, with the true pose known.

Each frame is rendered with the calibrated intrinsics K: the marker's 3D corners
are projected with a chosen (rvec, tvec) and the marker image is warped there.
Pose errors can then be measured exactly."""

from __future__ import annotations

import cv2
import numpy as np

from .ar import ARUCO_DICT, marker_object_points


def render(K, size, marker_ids, poses, size_mm=50.0, background=None, noise=4.0, rng=None):
    rng = rng or np.random.default_rng(0)
    w, h = size
    frame = (cv2.resize(background, (w, h)) if background is not None
             else np.full((h, w, 3), 170, np.uint8)).copy()
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    for mid, (rvec, tvec) in zip(marker_ids, poses):
        m = cv2.aruco.generateImageMarker(d, mid, 300)
        pad = 50  # white border, as when printed
        tile = cv2.cvtColor(cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255), cv2.COLOR_GRAY2BGR)
        s = size_mm / 2 * (400 / 300)  # the border extends the printed square
        obj = np.float32([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])
        img_pts, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [400, 0], [400, 400], [0, 400]]), img_pts.reshape(4, 2).astype(np.float32))
        warped = cv2.warpPerspective(tile, H, (w, h))
        mask = cv2.warpPerspective(np.full((400, 400), 255, np.uint8), H, (w, h)) > 0
        frame[mask] = warped[mask]
    frame = np.clip(frame.astype(np.float32) + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(frame, (3, 3), 0.6)


def orbit_poses(n=60, dist_mm=600.0):
    """A camera walking around a marker: yaw -40..40 deg, pitch wobble, distance 45-75 cm."""
    poses = []
    for t in np.linspace(0, 1, n):
        yaw = np.deg2rad(-40 + 80 * t)
        pitch = np.deg2rad(15 * np.sin(2 * np.pi * t))
        R = cv2.Rodrigues(np.array([pitch, yaw, 0.0]))[0]
        R = R @ cv2.Rodrigues(np.array([np.pi, 0, 0.0]))[0]  # marker faces the camera
        tvec = np.array([[40 * np.sin(3 * t)], [20 * np.cos(2 * t)], [dist_mm * (0.75 + 0.5 * t)]])
        poses.append((cv2.Rodrigues(R)[0], tvec))
    return poses
