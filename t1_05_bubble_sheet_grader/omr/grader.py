"""Grade a photographed sheet.

1. Find the 4 ArUco corner markers -> homography -> rectified sheet (inverse warp).
2. Ink mask: divide out the paper brightness (shadows, uneven light), threshold.
3. Bubble contours: external contours of the right size and roundness. Each is
   snapped to the nearest template position, which also tells us when the
   contour search missed bubbles (it then falls back to the template grid).
4. Fill ratio = share of dark pixels inside each bubble's inner disk.
5. Decide per question: one clear mark -> answer; two or more marks ->
   MULTIPLE; a faint mark -> AMBIGUOUS (both flagged for manual review, the
   brief's stretch goal); no mark -> BLANK.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .template import ARUCO_DICT, H, OPTIONS, W, Layout, marker_corners

FILLED, FAINT = 0.55, 0.30


@dataclass
class SheetResult:
    answers: list[str]                    # "A".."E", "BLANK", "MULTIPLE", "AMBIGUOUS"
    fill: np.ndarray                      # n_questions x 5 fill ratios
    rectified: np.ndarray
    bubbles_found: int
    flags: list[int] = field(default_factory=list)  # question indices needing review


def rectify(photo: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY) if photo.ndim == 3 else photo
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    found = {} if ids is None else {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}
    if not all(k in found for k in range(4)):
        raise RuntimeError(f"Need corner markers 0-3, found {sorted(found)}")
    # Each marker contributes its own outer corner (TL of 0, TR of 1, BR of 2, BL of 3).
    src = np.float32([found[0][0], found[1][1], found[2][2], found[3][3]])
    Hm = cv2.getPerspectiveTransform(src, marker_corners())
    return cv2.warpPerspective(gray, Hm, (W, H), flags=cv2.INTER_LINEAR)


def ink_mask(sheet: np.ndarray) -> np.ndarray:
    """Dark ink after flattening the light: estimate the paper's brightness with a
    morphological closing (it erases marks smaller than the kernel), divide it out,
    then threshold. A plain adaptive threshold with a window near the bubble size
    hollows out large filled marks, because their centre looks like background."""
    paper = cv2.morphologyEx(sheet, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))
    paper = cv2.GaussianBlur(paper, (0, 0), 9).astype(np.float32) + 1
    flat = sheet.astype(np.float32) / paper
    return ((flat < 0.72) * 255).astype(np.uint8)


def find_bubbles(binary: np.ndarray, layout: Layout) -> dict[tuple[int, int], tuple[float, float]]:
    """Contour search, snapped to template slots: {(question, option): (x, y)}."""
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    r = layout.bubble_r
    slots = {(q, o): layout.centre(q, o) for q in range(layout.n_questions) for o in range(len(OPTIONS))}
    pts = np.array(list(slots.values()), np.float32)
    keys = list(slots)
    found = {}
    for c in cnts:
        area = cv2.contourArea(c)
        per = cv2.arcLength(c, True)
        if not (0.5 * np.pi * r * r < area < 1.8 * np.pi * r * r) or per == 0:
            continue
        if 4 * np.pi * area / per ** 2 < 0.6:  # circularity
            continue
        (x, y), _ = cv2.minEnclosingCircle(c)
        d = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
        k = int(d.argmin())
        if d[k] < 0.8 * r:
            found[keys[k]] = (x, y)
    return found


def fill_ratio(binary: np.ndarray, x: float, y: float, r: float) -> float:
    rr = int(0.65 * r)  # inner disk only: the printed outline must not count
    x, y = int(round(x)), int(round(y))
    patch = binary[y - rr:y + rr + 1, x - rr:x + rr + 1]
    yy, xx = np.ogrid[-rr:rr + 1, -rr:rr + 1]
    disk = xx * xx + yy * yy <= rr * rr
    return float((patch[disk] > 0).mean())


def decide(f: np.ndarray) -> str:
    order = np.argsort(f)[::-1]
    top, second = f[order[0]], f[order[1]]
    if top >= FILLED and second >= FILLED:
        return "MULTIPLE"
    if top >= FILLED:
        return "AMBIGUOUS" if second >= FAINT else OPTIONS[order[0]]
    if top >= FAINT:
        return "AMBIGUOUS"
    return "BLANK"


def grade_photo(photo: np.ndarray, layout: Layout = Layout()) -> SheetResult:
    sheet = rectify(photo)
    binary = ink_mask(sheet)
    found = find_bubbles(binary, layout)
    fill = np.zeros((layout.n_questions, len(OPTIONS)))
    for q in range(layout.n_questions):
        for o in range(len(OPTIONS)):
            x, y = found.get((q, o), layout.centre(q, o))
            fill[q, o] = fill_ratio(binary, x, y, layout.bubble_r)
    answers = [decide(fill[q]) for q in range(layout.n_questions)]
    flags = [q for q, a in enumerate(answers) if a in ("MULTIPLE", "AMBIGUOUS")]
    return SheetResult(answers, fill, sheet, len(found), flags)


def score(answers: list[str], key: str) -> int:
    return sum(a == k for a, k in zip(answers, key))


def item_analysis(all_answers: list[list[str]], key: str) -> list[dict]:
    """Facility = share of students right on each question. Discrimination = facility
    in the top 27% of students minus facility in the bottom 27% (by total score)."""
    A = np.array([[a == k for a, k in zip(ans, key)] for ans in all_answers], float)
    totals = A.sum(1)
    n = max(1, int(round(0.27 * len(A))))
    idx = np.argsort(totals)
    low, high = A[idx[:n]], A[idx[-n:]]
    return [{"question": q + 1, "key": key[q], "facility": round(float(A[:, q].mean()), 3),
             "discrimination": round(float(high[:, q].mean() - low[:, q].mean()), 3)} for q in range(A.shape[1])]


def annotate(res: SheetResult, key: str, layout: Layout = Layout()) -> np.ndarray:
    out = cv2.cvtColor(res.rectified, cv2.COLOR_GRAY2BGR)
    for q, a in enumerate(res.answers):
        k = OPTIONS.index(key[q])
        x, y = layout.centre(q, k)
        if a == key[q]:
            cv2.circle(out, (x, y), layout.bubble_r + 6, (0, 170, 0), 3)
        else:
            cv2.circle(out, (x, y), layout.bubble_r + 6, (0, 0, 255), 3)
        if q in res.flags:
            x0, y0 = layout.centre(q, 4)
            cv2.putText(out, a[:4], (x0 + 30, y0 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)
    cv2.putText(out, f"Score {score(res.answers, key)}/{len(key)}  review: {len(res.flags)}", (380, 1690),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (200, 0, 0), 3)
    return out
