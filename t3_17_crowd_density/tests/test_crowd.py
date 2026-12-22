import sys
from pathlib import Path

import cv2
import numpy as np
import scipy.io

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crowd import data, pipeline  # noqa: E402


def make_part(root, n_train=6, n_test=3):
    rng = np.random.default_rng(0)
    for split, n in (("train_data", n_train), ("test_data", n_test)):
        (root / "ShanghaiTech" / "part_B" / split / "images").mkdir(parents=True)
        (root / "ShanghaiTech" / "part_B" / split / "ground-truth").mkdir(parents=True)
        for i in range(1, n + 1):
            img = np.full((128, 160, 3), 120, np.uint8)
            k = int(rng.integers(5, 40))
            pts = np.c_[rng.uniform(5, 155, k), rng.uniform(5, 123, k)].astype(np.float64)
            for x, y in pts:
                cv2.circle(img, (int(x), int(y)), 3, (20, 20, 20), -1)
            cv2.imwrite(str(root / "ShanghaiTech/part_B" / split / "images" / f"IMG_{i}.jpg"), img)
            info = np.empty((1, 1), dtype=object)
            rec = np.zeros((1, 1), dtype=[("location", "O"), ("number", "O")])
            rec[0, 0] = (pts, np.array([[k]]))
            info[0, 0] = rec
            scipy.io.savemat(str(root / "ShanghaiTech/part_B" / split / "ground-truth" / f"GT_IMG_{i}.mat"), {"image_info": info})


def test_density_map_sums_to_count():
    pts = np.array([[10, 10], [50.5, 40.2], [0, 0], [99, 79]], np.float32)
    d = data.density_map((80, 104), pts)
    assert abs(d.sum() - 4) < 1e-3
    assert abs(data.downsample_sum(d).sum() - 4) < 1e-3


def test_reads_shanghaitech_layout(tmp_path):
    make_part(tmp_path, 2, 1)
    tr, te = data.find_part(tmp_path, "B")
    items = data.pairs(tr)
    assert len(items) == 2 and data.read_points(items[0][1]).shape[1] == 2


def test_levels():
    assert [pipeline.level(v, 100, 200) for v in (50, 150, 300)] == [0, 1, 2]


def test_pipeline_end_to_end(tmp_path):
    make_part(tmp_path)
    res = pipeline.run(tmp_path, tmp_path / "out", epochs=2, crop=64, batch=2, pretrained=False, log=lambda *_: None)
    assert res["csrnet_lite"]["mae"] >= 0 and "classical_baseline" in res
    for f in ("best.pt", "density_examples.jpg", "pred_vs_true.png", "results.json"):
        assert (tmp_path / "out" / f).exists()
