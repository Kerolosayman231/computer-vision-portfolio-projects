"""Marker-based AR: detect an ArUco marker, solve its pose, draw an info card anchored to it.

Pose: solvePnP with the IPPE_SQUARE solver (made for one planar square) gives the
marker's rotation and translation in camera coordinates. Any point on the marker's
plane - such as the corners of an info card beside it - can then be projected into
the image, so the card sticks to the marker as the camera moves.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

ARUCO_DICT = cv2.aruco.DICT_4X4_50

# One entry per marker id: what the guide shows for that exhibit.
EXHIBITS = {
    0: ("Main Library", "Opened 1996 | 3 floors | Open 8:00-20:00"),
    1: ("Engineering Lab B2", "CSE381 Computer Vision labs | Sun & Tue"),
    2: ("Statue of Ramses II", "19th Dynasty, c. 1250 BC | Red granite"),
    3: ("Tutankhamun Mask", "Gold, lapis lazuli | 54 cm tall"),
}


@dataclass
class Detection:
    id: int
    corners: np.ndarray   # 4x2 image points
    rvec: np.ndarray
    tvec: np.ndarray      # mm, camera frame

    @property
    def distance_mm(self) -> float:
        return float(np.linalg.norm(self.tvec))


def marker_object_points(size_mm: float) -> np.ndarray:
    s = size_mm / 2  # IPPE_SQUARE order: TL, TR, BR, BL in the marker plane (z = 0)
    return np.float32([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])


def detect(frame: np.ndarray, K, dist, size_mm: float = 50.0) -> list[Detection]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), params)
    corners, ids, _ = det.detectMarkers(gray)
    out = []
    if ids is None:
        return out
    obj = marker_object_points(size_mm)
    for c, i in zip(corners, ids.ravel()):
        ok, rvec, tvec = cv2.solvePnP(obj, c.reshape(4, 2), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            out.append(Detection(int(i), c.reshape(4, 2), rvec, tvec))
    return out


def _card(title: str, body: str, w=600, h=260) -> np.ndarray:
    card = np.full((h, w, 3), (40, 30, 20), np.uint8)
    cv2.rectangle(card, (0, 0), (w - 1, h - 1), (0, 200, 255), 6)
    cv2.putText(card, title, (24, 80), cv2.FONT_HERSHEY_DUPLEX, 1.5, (255, 255, 255), 2, cv2.LINE_AA)
    for k, line in enumerate(body.split(" | ")):
        cv2.putText(card, line, (24, 140 + 45 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 230, 255), 2, cv2.LINE_AA)
    return card


def draw(frame: np.ndarray, dets: list[Detection], K, dist, size_mm: float = 50.0, exhibits=EXHIBITS) -> np.ndarray:
    out = frame.copy()
    s = size_mm / 2
    for d in dets:
        cv2.drawFrameAxes(out, K, dist, d.rvec, d.tvec, size_mm * 0.6, 3)
        title, body = exhibits.get(d.id, (f"Marker {d.id}", "No content registered"))
        card = _card(title, body)
        # The card lies in the marker's plane, to its right: 2.4 x 1.04 marker sizes.
        x0, x1, y0, y1 = s * 1.3, s * 1.3 + 4.8 * s, s, s - 2.08 * s
        quad3d = np.float32([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]])
        quad, _ = cv2.projectPoints(quad3d, d.rvec, d.tvec, K, dist)
        quad = quad.reshape(4, 2).astype(np.float32)
        ch, cw = card.shape[:2]
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]]), quad)
        warped = cv2.warpPerspective(card, H, (out.shape[1], out.shape[0]))
        mask = cv2.warpPerspective(np.full((ch, cw), 255, np.uint8), H, (out.shape[1], out.shape[0]))
        out[mask > 0] = cv2.addWeighted(out, 0.15, warped, 0.85, 0)[mask > 0]
        cv2.putText(out, f"{d.distance_mm / 10:.0f} cm", tuple(d.corners[3].astype(int) + [0, 28]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    return out
