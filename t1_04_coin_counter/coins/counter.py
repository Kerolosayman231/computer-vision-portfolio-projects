"""Count Egyptian coins in one overhead photo and add up their value.

Scale: a printed ArUco marker of known side length lies in the frame, so pixel
sizes convert to millimetres. Coins: Gaussian blur -> HoughCircles -> radius in mm
-> nearest denomination. Stretch goal: a colour check separates coins whose
sizes are close - 50 PT is brass all over, 25 PT is silver-grey all over, and the
1 EGP coin is bimetallic (silver centre, golden ring).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Current circulation coins (diameter in mm, value in EGP).
DENOMINATIONS = {
    "25 PT": {"diameter_mm": 21.0, "value": 0.25, "look": "silver"},
    "50 PT": {"diameter_mm": 23.0, "value": 0.50, "look": "brass"},
    "1 EGP": {"diameter_mm": 25.0, "value": 1.00, "look": "bimetal"},
}
ARUCO_DICT = cv2.aruco.DICT_4X4_50


@dataclass
class Coin:
    x: int
    y: int
    r_px: float
    diameter_mm: float
    look: str
    label: str
    value: float


def mm_per_pixel(img: np.ndarray, marker_mm: float) -> tuple[float, np.ndarray]:
    """Scale from the ArUco marker's mean side length. Returns (mm/px, marker corners)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        raise RuntimeError("No ArUco reference marker found (print data/marker.png at the stated size)")
    c = corners[0].reshape(4, 2)
    side_px = np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)])
    return marker_mm / side_px, c


def find_circles(img: np.ndarray, mm_px: float, marker=None, param2: int = 30):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if marker is not None:  # hide the marker so its corners cannot become circles
        cv2.fillConvexPoly(gray, cv2.convexHull(marker.astype(np.int32)), int(np.median(gray)))
    blur = cv2.GaussianBlur(gray, (9, 9), 2)
    rmin = int(17 / 2 / mm_px)   # smallest plausible coin: 17 mm
    rmax = int(29 / 2 / mm_px)   # largest: 29 mm
    c = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1, minDist=int(1.6 * rmin), param1=100,
                         param2=param2, minRadius=rmin, maxRadius=rmax)
    return [] if c is None else [(int(x), int(y), float(r)) for x, y, r in c[0]]


def refine_radius(gray: np.ndarray, x: int, y: int, r: float) -> float:
    """Hough radii are quantised; take the strongest edge along 32 rays near r instead."""
    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    radii = []
    for a in np.linspace(0, 2 * np.pi, 32, endpoint=False):
        rs = np.linspace(0.8 * r, 1.2 * r, 40)
        xs = np.clip((x + rs * np.cos(a)).astype(int), 0, gray.shape[1] - 1)
        ys = np.clip((y + rs * np.sin(a)).astype(int), 0, gray.shape[0] - 1)
        radial = gx[ys, xs] * np.cos(a) + gy[ys, xs] * np.sin(a)
        radii.append(rs[np.argmax(np.abs(radial))])
    return float(np.median(radii))


def coin_look(img: np.ndarray, x: int, y: int, r: float) -> str:
    """silver / brass / bimetal from the saturation of the centre vs the outer ring."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    yy, xx = np.ogrid[:img.shape[0], :img.shape[1]]
    d = np.hypot(xx - x, yy - y)
    centre = hsv[d < 0.45 * r][:, 1].mean()
    ring = hsv[(d > 0.72 * r) & (d < 0.9 * r)][:, 1].mean()
    if ring > 70 and centre < 55:
        return "bimetal"
    return "brass" if (centre + ring) / 2 > 70 else "silver"


def classify(d_mm: float, look: str, use_colour: bool = True) -> str:
    by_size = sorted(DENOMINATIONS, key=lambda k: abs(DENOMINATIONS[k]["diameter_mm"] - d_mm))
    if not use_colour:
        return by_size[0]
    # Prefer the closest size whose colour also agrees; fall back to size alone.
    for k in by_size[:2]:
        if DENOMINATIONS[k]["look"] == look:
            return k
    return by_size[0]


def count_coins(img: np.ndarray, marker_mm: float = 40.0, use_colour: bool = True, param2: int = 30):
    mm_px, marker = mm_per_pixel(img, marker_mm)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    coins = []
    for x, y, r in find_circles(img, mm_px, marker, param2):
        r = refine_radius(gray, x, y, r)
        d = 2 * r * mm_px
        look = coin_look(img, x, y, r)
        lab = classify(d, look, use_colour)
        coins.append(Coin(x, y, r, round(float(d), 2), look, lab, DENOMINATIONS[lab]["value"]))
    return coins, mm_px, marker


def summary(coins) -> dict:
    counts = {k: sum(c.label == k for c in coins) for k in DENOMINATIONS}
    return {"coins": len(coins), "by_denomination": counts, "total_egp": round(sum(c.value for c in coins), 2)}


def draw(img, coins, marker=None) -> np.ndarray:
    out = img.copy()
    colours = {"25 PT": (200, 200, 200), "50 PT": (0, 200, 255), "1 EGP": (0, 255, 0)}
    for c in coins:
        cv2.circle(out, (c.x, c.y), int(c.r_px), colours[c.label], 3)
        cv2.putText(out, c.label, (c.x - 28, c.y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, c.label, (c.x - 28, c.y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    if marker is not None:
        cv2.polylines(out, [marker.astype(np.int32)], True, (255, 0, 255), 3)
    s = summary(coins)
    cv2.putText(out, f"{s['coins']} coins = {s['total_egp']:.2f} EGP", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(out, f"{s['coins']} coins = {s['total_egp']:.2f} EGP", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                (255, 255, 255), 2, cv2.LINE_AA)
    return out
