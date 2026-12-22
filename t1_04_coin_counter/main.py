"""Egyptian coin counter.

    python main.py marker                       # data/marker.png: print it so the black square is 40 mm wide
    python main.py count photo.jpg --marker-mm 40
    python main.py evaluate                     # rendered test set: size only vs size + colour
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from coins.counter import ARUCO_DICT, DENOMINATIONS, count_coins, draw, summary
from coins.synth import render


def cmd_marker(a):
    m = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), 7, 400)
    out = cv2.copyMakeBorder(m, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, out)
    print(f"{a.out}: print it and measure the black square; pass that size as --marker-mm")


def cmd_count(a):
    img = cv2.imread(a.image)
    coins, mm_px, marker = count_coins(img, a.marker_mm, not a.size_only, a.param2)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), draw(img, coins, marker))
    print(json.dumps({**summary(coins), "mm_per_px": round(mm_px, 4),
                      "coins_detail": [c.__dict__ for c in coins]}, indent=2, default=float))


def match(coins, truth, tol_px=15):
    """Compare detections to ground truth: (correct labels, missed, false alarms)."""
    used, correct = set(), 0
    for x, y, lab in truth:
        best = min(((np.hypot(c.x - x, c.y - y), i) for i, c in enumerate(coins) if i not in used), default=None)
        if best and best[0] < tol_px:
            used.add(best[1])
            correct += coins[best[1]].label == lab
    return correct, len(truth) - len(used), len(coins) - len(used)


def cmd_evaluate(a):
    rng = np.random.default_rng(0)
    rows = {"size only": [0, 0, 0, 0, 0], "size + colour": [0, 0, 0, 0, 0]}  # correct, missed, false, coins, exact totals
    for i in range(a.n):
        counts = {k: int(rng.integers(1, 6)) for k in DENOMINATIONS}
        ppm = float(rng.uniform(4.5, 7.5))  # camera height varies
        img, truth = render(counts, px_per_mm=ppm, seed=i)
        true_total = sum(DENOMINATIONS[l]["value"] for *_, l in truth)
        for name, colour in (("size only", False), ("size + colour", True)):
            coins, _, _ = count_coins(img, 40.0, colour)
            c, m, f = match(coins, truth)
            r = rows[name]
            r[0] += c; r[1] += m; r[2] += f; r[3] += len(truth)
            r[4] += abs(summary(coins)["total_egp"] - true_total) < 1e-6
        if i == 0:
            Path("outputs").mkdir(exist_ok=True)
            cv2.imwrite("outputs/example.jpg", draw(img, count_coins(img)[0], count_coins(img)[2]))
    res = {k: {"denomination_accuracy": round(v[0] / v[3], 4), "missed": v[1], "false_alarms": v[2],
               "exact_total": f"{v[4]}/{a.n}"} for k, v in rows.items()}
    print(json.dumps(res, indent=2))
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/evaluation.json").write_text(json.dumps(res, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Egyptian coin counter")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("marker"); p.add_argument("--out", default="data/marker.png"); p.set_defaults(fn=cmd_marker)
    p = sub.add_parser("count"); p.add_argument("image"); p.add_argument("--marker-mm", type=float, default=40.0)
    p.add_argument("--size-only", action="store_true"); p.add_argument("--param2", type=int, default=30)
    p.add_argument("--out", default="outputs/counted.jpg"); p.set_defaults(fn=cmd_count)
    p = sub.add_parser("evaluate"); p.add_argument("--n", type=int, default=30); p.set_defaults(fn=cmd_evaluate)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
