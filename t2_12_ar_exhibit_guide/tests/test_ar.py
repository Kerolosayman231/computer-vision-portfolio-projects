import glob
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arguide.ar import detect, draw  # noqa: E402
from arguide.calibrate import calibrate, scale_intrinsics  # noqa: E402
from arguide.synth import orbit_poses, render  # noqa: E402


def test_calibration_on_bundled_chessboards():
    K, dist, rms, size, n = calibrate(sorted(glob.glob(str(ROOT / "data/calibration/*.jpg"))))
    assert n >= 10 and rms < 1.0 and size == (640, 480)
    assert abs(K[0, 0] - K[1, 1]) < 10  # square pixels


def test_pose_is_recovered_within_a_few_percent():
    K = np.array([[536.0, 0, 320], [0, 536.0, 240], [0, 0, 1]])
    for rv, tv in orbit_poses(8)[1:-1]:
        frame = render(K, (640, 480), [1], [(rv, tv)])
        d = detect(frame, K, np.zeros(5))
        assert len(d) == 1 and d[0].id == 1
        assert np.linalg.norm(d[0].tvec - tv) / np.linalg.norm(tv) < 0.04
        assert draw(frame, d, K, np.zeros(5)).shape == frame.shape


def test_intrinsics_scale_with_resolution():
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    K2 = scale_intrinsics(K, (640, 480), (1280, 960))
    assert K2[0, 0] == 1000 and K2[1, 2] == 480
