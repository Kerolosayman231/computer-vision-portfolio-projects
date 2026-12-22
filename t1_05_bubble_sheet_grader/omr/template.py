"""The answer-sheet template: A4 at 150 dpi, four ArUco corner markers, a 2-column
grid of questions with options A-E. The layout is computed, so the printable sheet
and the grader always agree."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

W, H = 1240, 1754            # A4 at 150 dpi
MARKER = 110                 # px
ARUCO_DICT = cv2.aruco.DICT_4X4_50
OPTIONS = "ABCDE"


@dataclass(frozen=True)
class Layout:
    n_questions: int = 40
    columns: int = 2
    top: int = 330
    row_gap: int = 62
    bubble_r: int = 17
    option_gap: int = 58
    col_x: tuple = (230, 760)

    def rows_per_col(self) -> int:
        return int(np.ceil(self.n_questions / self.columns))

    def centre(self, q: int, o: int) -> tuple[int, int]:
        col, row = divmod(q, self.rows_per_col())
        return self.col_x[col] + o * self.option_gap, self.top + row * self.row_gap


def marker_corners() -> np.ndarray:
    """Outer corner of each marker in sheet coordinates: TL, TR, BR, BL (ids 0-3)."""
    m = 40
    return np.float32([[m, m], [W - m, m], [W - m, H - m], [m, H - m]])


def render(layout: Layout = Layout(), title: str = "CSE381 Quiz") -> np.ndarray:
    sheet = np.full((H, W), 255, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    m = 40
    spots = [(m, m), (W - m - MARKER, m), (W - m - MARKER, H - m - MARKER), (m, H - m - MARKER)]
    for i, (x, y) in enumerate(spots):
        sheet[y:y + MARKER, x:x + MARKER] = cv2.aruco.generateImageMarker(d, i, MARKER)
    cv2.putText(sheet, title, (400, 110), cv2.FONT_HERSHEY_DUPLEX, 1.4, 0, 2, cv2.LINE_AA)
    cv2.putText(sheet, "Name: ______________________   ID: __________", (200, 210),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, 0, 2, cv2.LINE_AA)
    cv2.putText(sheet, "Fill one bubble per question completely.", (330, 265),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, 60, 1, cv2.LINE_AA)
    for q in range(layout.n_questions):
        x0, y0 = layout.centre(q, 0)
        cv2.putText(sheet, f"{q + 1:>2}", (x0 - 85, y0 + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2, cv2.LINE_AA)
        for o, ch in enumerate(OPTIONS):
            x, y = layout.centre(q, o)
            cv2.circle(sheet, (x, y), layout.bubble_r, 0, 2, cv2.LINE_AA)
            cv2.putText(sheet, ch, (x - 7, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 120, 1, cv2.LINE_AA)
    return sheet
