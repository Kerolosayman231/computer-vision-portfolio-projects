import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ahcd import data, pipeline, words  # noqa: E402


def glyph(c, rng):
    """A crude synthetic 'letter' per class: a stroke shape plus 0-3 dots above or below."""
    im = np.zeros((32, 32), np.uint8)
    shape = c % 4
    if shape == 0:
        cv2.line(im, (16, 5), (16, 24), 255, 3)
    elif shape == 1:
        cv2.ellipse(im, (16, 16), (11, 6), 0, 0, 180, 255, 3)
    elif shape == 2:
        cv2.circle(im, (16, 16), 7, 255, 3)
    else:
        cv2.line(im, (6, 20), (26, 12), 255, 3)
    dots = (c // 4) % 4
    for k in range(dots):
        cv2.circle(im, (11 + 5 * k, 4 if c % 2 else 28), 1, 255, -1)
    M = cv2.getRotationMatrix2D((16, 16), float(rng.uniform(-6, 6)), 1.0)
    return cv2.warpAffine(im, M, (32, 32))


def write_csvs(root, n_per=12):
    rng = np.random.default_rng(1)
    for split, n in (("Train", n_per), ("Test", n_per // 2)):
        X = np.stack([glyph(c, rng) for c in range(28) for _ in range(n)])
        y = np.repeat(np.arange(1, 29), n)
        flat = X.transpose(0, 2, 1).reshape(len(X), -1)  # stored column-major like the real CSVs
        np.savetxt(root / f"csv{split}Images 13440x1024.csv", flat, fmt="%d", delimiter=",")
        np.savetxt(root / f"csv{split}Label 13440x1.csv", y, fmt="%d")


def test_load_undoes_transpose(tmp_path):
    write_csvs(tmp_path, 2)
    Xtr, ytr, Xte, yte = data.load(tmp_path)
    assert Xtr.shape == (56, 32, 32) and ytr.min() == 0 and ytr.max() == 27
    assert Xtr[0][5:24, 15:18].mean() > 150  # class 0 is a vertical stroke, upright after loading


def test_segmentation_counts_letters():
    rng = np.random.default_rng(0)
    tiles = [glyph(c, rng) for c in (0, 5, 10, 15, 22)]
    strip = words.compose(tiles, rng, gap=(4, 8))
    assert len(words.segment(strip)) == 5


def test_edit_distance():
    assert words.edit_distance("كتاب", "كتب") == 1 and words.edit_distance("", "ab") == 2


def test_pipeline_end_to_end(tmp_path):
    write_csvs(tmp_path)
    res = pipeline.run(tmp_path, tmp_path / "out", epochs_cnn=3, epochs_resnet=1, n_words=20, pretrained=False,
                       log=lambda *_: None)
    assert set(res["models"]) == {"kNN on HOG", "CNN from scratch", "ResNet18 transfer"}
    assert res["models"]["kNN on HOG"]["test_accuracy"] > 0.5
    for f in ("best.pt", "letter_strings.png", "letters.png", "results.json"):
        assert (tmp_path / "out" / f).exists()
