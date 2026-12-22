"""Arabic handwritten letter recognition (AHCD).
Train: python main.py train --data <folder with the AHCD csv files>"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ahcd import pipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", default="outputs")
    t.add_argument("--epochs-cnn", type=int, default=20)
    t.add_argument("--epochs-resnet", type=int, default=10)
    a = ap.parse_args()
    pipeline.run(a.data, a.out, a.epochs_cnn, a.epochs_resnet)


if __name__ == "__main__":
    main()
