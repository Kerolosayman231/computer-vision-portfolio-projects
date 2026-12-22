import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isp.pipeline import add_sensor_noise, simulate_raw, stages  # noqa: E402


def smooth(h=120, w=160):
    yy, xx = np.mgrid[:h, :w] / 100.0
    return np.stack([0.5 + 0.3 * np.sin(xx * 3), 0.5 + 0.3 * np.cos(yy * 2), 0.4 + 0.2 * np.sin(xx + yy)], 2).astype(np.float32)


def test_all_stages_and_psnr():
    imgs, info = stages(smooth())
    assert len(imgs) == 5 and all(i.shape == (120, 160, 3) for i in imgs)
    assert info["demosaic_psnr_db"] > 30


def test_gray_world_inverts_the_cast():
    _, info = stages(smooth(), cast=(1.25, 1.0, 0.8))
    r, g, b = info["wb_gains_rgb"]
    assert r < 1 < b


def test_raw_input_and_noise():
    raw = simulate_raw(np.power(smooth(), 2.2))
    imgs, info = stages(None, raw=raw)
    assert "demosaic_psnr_db" not in info and imgs[-1].max() <= 1
    noisy = add_sensor_noise(raw, 10)
    assert np.std(noisy - raw) > 5


def test_app_runs():
    import app

    out, gallery, info = app.run((smooth() * 255).astype(np.uint8), None, app.STAGES[2], 0.5, "white-patch", "opencv", 4)
    assert out.shape[2] == 3 and len(gallery) == 5
