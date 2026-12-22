"""Chest X-ray pneumonia classifier (research/education only, not for diagnosis).
Train: python main.py train --data <folder containing chest_xray/>"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cxr import pipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", default="outputs")
    t.add_argument("--arch", default="efficientnet_b0")
    t.add_argument("--epochs-ft", type=int, default=6)
    a = ap.parse_args()
    pipeline.run(a.data, a.out, a.arch, epochs_ft=a.epochs_ft)


if __name__ == "__main__":
    main()
