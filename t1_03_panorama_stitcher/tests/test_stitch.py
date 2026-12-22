import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from panorama.simulate import sweep  # noqa: E402
from panorama.stitch import crop_to_content, stitch  # noqa: E402


def wide_scene(w=2400, h=700, seed=0):
    rng = np.random.default_rng(seed)
    img = cv2.resize(rng.integers(0, 255, (14, 48, 3), dtype=np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(500):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.circle(img, (x, y), int(rng.integers(3, 14)), c, -1)
        cv2.rectangle(img, (x, y), (x + int(rng.integers(6, 30)), y + int(rng.integers(6, 30))), c, 2)
    return img


def test_four_shuffled_views_are_ordered_and_stitched():
    views = sweep(wide_scene(), n=4, step_deg=12)
    order = [2, 0, 3, 1]
    pano = stitch([views[k] for k in order])
    assert [order[k] for k in pano.order] == [0, 1, 2, 3]  # recovered left-to-right
    assert len(pano.tree_edges) == 3
    assert all(p.reproj_px < 2 for p in pano.pairs if p.inliers)
    img = crop_to_content(pano.image)
    assert img.shape[1] > 1.8 * views[0].shape[1]


def test_unrelated_image_is_left_out():
    views = sweep(wide_scene(), n=3, step_deg=12)
    noise = np.random.default_rng(1).integers(0, 255, views[0].shape, dtype=np.uint8)
    pano = stitch(views + [noise])
    assert 3 not in pano.order and len(pano.order) == 3
