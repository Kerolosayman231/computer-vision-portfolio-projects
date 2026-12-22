"""From letters to words: render a right-to-left strip of handwritten letters, segment it
with connected components (dots merged into their letter), and read it back."""

from __future__ import annotations

import cv2
import numpy as np

from .data import LETTERS


def compose(letter_imgs, rng, gap=(2, 7)) -> np.ndarray:
    """Letters placed right to left (Arabic order) with random gaps and baseline jitter."""
    h = 44
    pieces = []
    for im in letter_imgs:
        canvas = np.zeros((h, 32), np.uint8)
        dy = int(rng.integers(0, h - 32 + 1))
        canvas[dy:dy + 32] = im
        pieces.append(canvas)
        pieces.append(np.zeros((h, int(rng.integers(*gap))), np.uint8))
    strip = np.hstack(pieces[::-1])  # reverse so the first letter ends up on the right
    return np.pad(strip, ((4, 4), (6, 6)))


def segment(strip: np.ndarray, thr: int = 60, min_area: int = 6):
    """Bounding boxes of letters, right to left. Components that overlap horizontally
    (a letter and its dots) are merged into one box."""
    _, bw = cv2.threshold(strip, thr, 255, cv2.THRESH_BINARY)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    boxes = sorted([list(st[i, :4]) for i in range(1, n) if st[i, 4] >= min_area], key=lambda b: b[0])
    merged = []
    for x, y, w, h in boxes:
        if merged:
            mx, my, mw, mh = merged[-1]
            overlap = min(mx + mw, x + w) - max(mx, x)
            if overlap > -1 and overlap >= 0.3 * min(w, mw) or (overlap > -2 and (w < 8 or mw < 8)):
                nx, ny = min(mx, x), min(my, y)
                merged[-1] = [nx, ny, max(mx + mw, x + w) - nx, max(my + mh, y + h) - ny]
                continue
        merged.append([x, y, w, h])
    return merged[::-1]


def crop_letter(strip: np.ndarray, box) -> np.ndarray:
    """Crop a box and centre it in a 32x32 tile without changing the letter's scale."""
    x, y, w, h = box
    im = strip[y:y + h, x:x + w]
    s = max(w, h, 32)
    tile = np.zeros((s, s), np.uint8)
    tile[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = im
    return cv2.resize(tile, (32, 32), interpolation=cv2.INTER_AREA) if s != 32 else tile


def read(strip, classify) -> str:
    boxes = segment(strip)
    if not boxes:
        return ""
    tiles = np.stack([crop_letter(strip, b) for b in boxes])
    return "".join(LETTERS[i] for i in classify(tiles).argmax(1))


def edit_distance(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


def evaluate_words(X, y, classify, n_words=300, seed=0):
    """Word accuracy and character error rate on strips built from held-out test letters."""
    rng = np.random.default_rng(seed)
    exact, edits, chars, seg_ok, examples = 0, 0, 0, 0, []
    for k in range(n_words):
        idx = rng.choice(len(X), int(rng.integers(3, 7)), replace=False)
        truth = "".join(LETTERS[i] for i in y[idx])
        strip = compose(X[idx], rng)
        pred = read(strip, classify)
        exact += pred == truth
        seg_ok += len(pred) == len(truth)
        edits += edit_distance(pred, truth)
        chars += len(truth)
        if k < 6:
            examples.append((strip, truth, pred))
    return {"words": n_words, "word_accuracy": round(exact / n_words, 4),
            "segmentation_count_correct": round(seg_ok / n_words, 4),
            "character_error_rate": round(edits / chars, 4)}, examples
