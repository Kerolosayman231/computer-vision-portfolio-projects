"""Crowd counting with density maps (ShanghaiTech).
Train: python main.py train --data <ShanghaiTech folder> [--part B]
Count: python main.py count --model outputs/best.pt photo.jpg"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import torch  # noqa: E402

from crowd import pipeline  # noqa: E402
from crowd.model import CSRNetLite  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--part", default="B")
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--out", default="outputs")
    c = sub.add_parser("count")
    c.add_argument("--model", default="outputs/best.pt")
    c.add_argument("images", nargs="+")
    a = ap.parse_args()
    if a.cmd == "train":
        pipeline.run(a.data, a.out, a.part, a.epochs)
        return
    m = CSRNetLite(pretrained=False)
    m.load_state_dict(torch.load(a.model, map_location="cpu"))
    m.eval()
    for f in a.images:
        rgb = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        rgb = rgb[: rgb.shape[0] // 8 * 8, : rgb.shape[1] // 8 * 8]
        with torch.no_grad():
            d = m(pipeline.norm(rgb)[None]).clamp_min(0)[0].numpy()
        n = float(d.sum())
        out = Path(f).with_name(Path(f).stem + "_density.jpg")
        cv2.imwrite(str(out), pipeline.overlay(rgb, d, n, pipeline.level(n / (rgb.shape[0] * rgb.shape[1] / 1e6))))
        print(f"{f}: ~{n:.0f} people -> {out}")


if __name__ == "__main__":
    main()
