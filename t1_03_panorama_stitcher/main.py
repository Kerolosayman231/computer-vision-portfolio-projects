"""Stitch 2+ overlapping photos into one panorama (any input order).

    python main.py stitch data/*.jpg --out outputs/panorama.jpg
    python main.py demo                    # simulated 4-shot sweep + the bundled 2-photo street pair
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from panorama.simulate import sweep
from panorama.stitch import crop_to_content, stitch


def _load(paths, max_side):
    imgs = []
    for p in paths:
        im = cv2.imread(str(p))
        if im is None:
            raise FileNotFoundError(p)
        s = min(1.0, max_side / max(im.shape[:2]))
        imgs.append(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im)
    return imgs


def report(pano, names):
    rows = [{"pair": f"{names[p.i]} - {names[p.j]}", "matches": p.matches, "inliers": p.inliers,
             "inlier_ratio": round(p.inlier_ratio, 3),
             "reproj_px": None if np.isnan(p.reproj_px) else round(p.reproj_px, 3)}
            for p in pano.pairs if p.inliers]
    return {"reference": names[pano.reference], "left_to_right": [names[k] for k in pano.order],
            "linked_pairs": [f"{names[a]}-{names[b]}" for a, b in pano.tree_edges],
            "pairs": rows, "size": list(pano.image.shape[:2])}


def run(images, names, out: Path, f=None):
    pano = stitch(images, cylindrical_f=f)
    img = crop_to_content(pano.image)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    rep = report(pano, names)
    out.with_suffix(".json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description="N-image panorama stitcher")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stitch")
    s.add_argument("images", nargs="+")
    s.add_argument("--out", default="outputs/panorama.jpg")
    s.add_argument("--max-side", type=int, default=1400)
    s.add_argument("--cylindrical", type=float, default=None, help="focal length in px: warp to a cylinder first (wide sweeps)")
    d = sub.add_parser("demo")
    d.add_argument("--data", default="data")
    a = ap.parse_args(argv)

    if a.cmd == "stitch":
        imgs = _load(a.images, a.max_side)
        run(imgs, [Path(p).name for p in a.images], Path(a.out), a.cylindrical)
    else:
        data = Path(a.data)
        scene = cv2.imread(str(data / "castle_wide.jpg"))
        views = sweep(scene, n=4, step_deg=7, out_w=400, out_h=300)
        shuffled = [3, 0, 2, 1]  # deliberately out of order
        Path("outputs").mkdir(exist_ok=True)
        for k in shuffled:
            cv2.imwrite(f"outputs/sweep_view{k}.jpg", views[k])
        run([views[k] for k in shuffled], [f"view{k}" for k in shuffled], Path("outputs/demo_sweep.jpg"))
        street = _load([data / "leuvenA.jpg", data / "leuvenB.jpg"], 1400)
        run(street, ["leuvenA", "leuvenB"], Path("outputs/demo_street.jpg"))


if __name__ == "__main__":
    main()
