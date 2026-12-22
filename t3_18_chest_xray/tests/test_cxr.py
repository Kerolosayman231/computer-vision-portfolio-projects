import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cxr import pipeline as P  # noqa: E402


def make(root):
    rng = np.random.default_rng(0)
    names = {"NORMAL": ["IM-0{:03d}-0001.jpeg", "NORMAL2-IM-1{:03d}-0001.jpeg"],
             "PNEUMONIA": ["person{}_bacteria_1.jpeg", "person{}_virus_2.jpeg"]}
    for split, n in (("train", 10), ("val", 2), ("test", 4)):
        for c, pats in names.items():
            d = root / "chest_xray" / split / c
            d.mkdir(parents=True)
            for i in range(n):
                img = np.full((80, 80), 30, np.uint8)
                cv2.ellipse(img, (25, 40), (12, 28), 0, 0, 360, 90, -1)
                cv2.ellipse(img, (55, 40), (12, 28), 0, 0, 360, 90, -1)
                if c == "PNEUMONIA":
                    cv2.circle(img, (int(rng.integers(20, 60)), int(rng.integers(25, 55))), 9, 200, -1)
                num = i + (100 if split == "test" else 0) + (50 if split == "val" else 0)
                cv2.imwrite(str(d / pats[i % 2].format(num)), img)
    (root / "__MACOSX" / "chest_xray").mkdir(parents=True)


def test_patient_ids():
    assert P.patient(Path("person12_bacteria_45.jpeg")) == "P:person12"
    assert P.patient(Path("NORMAL2-IM-1427-0001.jpeg")) == "N:1427"
    assert P.patient(Path("IM-0115-0001.jpeg")) == "N:0115"
    assert P.subtype(Path("person3_virus_1.jpeg")) == "virus"


def test_finds_root_and_skips_macosx(tmp_path):
    make(tmp_path)
    assert P.find_root(tmp_path) == tmp_path / "chest_xray"


def test_pipeline_end_to_end(tmp_path):
    make(tmp_path)
    res = P.run(tmp_path, tmp_path / "out", arch="mobilenet_v3_small", epochs_head=1, epochs_ft=1, batch=8, workers=0,
                size=64, pretrained=False, log=lambda *_: None)
    assert res["patients_shared_between_train_and_val"] == 0
    assert res["split"]["test"] == 8
    for f in ("best.pt", "roc.png", "confusion.png", "explanations.jpg", "results.json"):
        assert (tmp_path / "out" / f).exists()
