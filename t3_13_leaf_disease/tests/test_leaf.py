"""End-to-end smoke test on tiny synthetic 'leaves' (no download, CPU, ~20 s)."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))

from leaf import pipeline as P  # noqa: E402


def make_leaves(root: Path, n=24):
    rng = np.random.default_rng(0)
    spec = {"Tomato___healthy": None, "Tomato___Early_blight": (40, 60, 90), "Tomato___Leaf_Mold": (60, 160, 200)}
    for cls, spot in spec.items():
        d = root / "plantvillage" / "color" / cls
        d.mkdir(parents=True)
        for i in range(n):
            img = np.full((96, 96, 3), 235, np.uint8)
            cv2.ellipse(img, (48, 48), (38, 26), int(rng.integers(0, 180)), 0, 360, (40, 150, 50), -1)
            if spot:
                for _ in range(8):
                    cv2.circle(img, tuple(int(v) for v in rng.integers(25, 71, 2)), int(rng.integers(3, 7)), spot, -1)
            cv2.imwrite(str(d / f"leaf{i:03d}___RS_{i}.jpg"), img)


def test_find_colour_copy(tmp_path):
    make_leaves(tmp_path, 4)
    (tmp_path / "plantvillage" / "grayscale" / "x").mkdir(parents=True)
    assert P.find_dataset(tmp_path).name == "color"


def test_pretty_names():
    assert P.pretty("Corn_(maize)___Common_rust_") == "Corn (maize) – Common rust"


def test_train_pipeline_runs(tmp_path):
    make_leaves(tmp_path)
    res = P.run(tmp_path, tmp_path / "out", arch="mobilenet_v3_small", epochs_head=1, epochs_ft=1, knn_per_class=20,
                batch=8, workers=0, size=64, pretrained=False, log=lambda *_: None)
    assert res["classes"] == 3 and res["knn_baseline"]["accuracy"] > 0.8
    for f in ("best.pt", "confusion.png", "history.png", "gradcam.jpg", "results.json"):
        assert (tmp_path / "out" / f).exists()
    assert json.loads((tmp_path / "out" / "results.json").read_text())["split"]["test"] > 0
