"""Leaf disease detector. Train: python main.py train --data <PlantVillage folder>
Predict: python main.py predict --model outputs/best.pt leaf.jpg"""

import argparse
import json

import torch
from PIL import Image

from leaf import pipeline as P
from t3_common import explain
from t3_common import models as M


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", default="outputs")
    t.add_argument("--arch", default="efficientnet_b0")
    t.add_argument("--epochs-head", type=int, default=2)
    t.add_argument("--epochs-ft", type=int, default=4)
    t.add_argument("--max-per-class", type=int)
    t.add_argument("--batch", type=int, default=64)
    p = sub.add_parser("predict")
    p.add_argument("--model", default="outputs/best.pt")
    p.add_argument("images", nargs="+")
    a = ap.parse_args()
    if a.cmd == "train":
        P.run(a.data, a.out, a.arch, a.epochs_head, a.epochs_ft, a.max_per_class, batch=a.batch)
        return
    model, ck = M.load(a.model)
    _, ev = P.tfms()
    for f in a.images:
        x = ev(Image.open(f).convert("RGB"))[None]
        with torch.no_grad():
            pr = torch.softmax(model(x), 1)[0]
        top = pr.topk(3)
        cam, _, _ = explain.grad_cam(model, x)
        print(json.dumps({"image": f, "top3": [(P.pretty(ck["classes"][i]), round(float(v), 3))
                                                for v, i in zip(top.values, top.indices)],
                          "attention_peak_xy": [int(v) for v in divmod(int(cam.argmax()), cam.shape[1])][::-1]}))


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    main()
