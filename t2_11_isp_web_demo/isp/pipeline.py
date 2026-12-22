"""Lab 9: a mini image signal processor (ISP), from simulated RAW to a viewable image.

RAW (Bayer RGGB, 14-bit, black level 64) -> black-level subtraction + normalisation
-> bilinear demosaicing -> gray-world white balance -> gamma 1/2.2.
"""

from __future__ import annotations

import cv2
import numpy as np

BLACK_LEVEL = 64
WHITE_LEVEL = 16383  # 14-bit sensor


def bayer_masks(h: int, w: int) -> dict[str, np.ndarray]:
    """Which pixels carry which colour in an RGGB mosaic."""
    r = np.zeros((h, w), np.float32)
    g = np.zeros((h, w), np.float32)
    b = np.zeros((h, w), np.float32)
    r[0::2, 0::2] = 1
    g[0::2, 1::2] = 1
    g[1::2, 0::2] = 1
    b[1::2, 1::2] = 1
    return {"R": r, "G": g, "B": b}


def simulate_raw(rgb01: np.ndarray, black: int = BLACK_LEVEL, white: int = WHITE_LEVEL) -> np.ndarray:
    """Turn an RGB image in [0, 1] into the single-channel RAW a sensor would record."""
    h, w = rgb01.shape[:2]
    h, w = h - h % 2, w - w % 2  # RGGB works in 2x2 blocks
    rgb01 = rgb01[:h, :w]
    m = bayer_masks(h, w)
    mosaic = rgb01[..., 0] * m["R"] + rgb01[..., 1] * m["G"] + rgb01[..., 2] * m["B"]
    return (mosaic * (white - black) + black).astype(np.float32)


def normalize_raw(raw: np.ndarray, black: int = BLACK_LEVEL, white: int = WHITE_LEVEL) -> np.ndarray:
    """Subtract the black level once, then scale to [0, 1]."""
    return np.clip((raw - black) / (white - black), 0, 1).astype(np.float32)


def demosaic_bilinear(mosaic01: np.ndarray) -> np.ndarray:
    """Fill each colour plane from its known neighbours (normalised convolution).

    Dividing the blurred plane by the blurred mask averages only the pixels that
    actually carry that colour. Masks come from the Bayer positions, not from
    ``value > 0``, so true black pixels are not mistaken for missing ones."""
    h, w = mosaic01.shape
    k = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4.0
    planes = []
    for c, m in bayer_masks(h, w).items():
        num = cv2.filter2D(mosaic01 * m, -1, k, borderType=cv2.BORDER_REFLECT)
        den = cv2.filter2D(m, -1, k, borderType=cv2.BORDER_REFLECT)
        planes.append(num / (den + 1e-8))
    return np.clip(np.stack(planes, axis=2), 0, 1)


def demosaic_opencv(mosaic01: np.ndarray) -> np.ndarray:
    """OpenCV's demosaicing for comparison.

    OpenCV names Bayer patterns by the 2x2 block starting at pixel (1, 1), not
    (0, 0). So our RGGB data is OpenCV's "BG" pattern: BayerBG2RGB returns RGB.
    (BayerRG2BGR also yields RGB order here - an easy pair of mistakes that cancel.)"""
    rgb = cv2.cvtColor((mosaic01 * 65535).astype(np.uint16), cv2.COLOR_BayerBG2RGB)
    return rgb.astype(np.float32) / 65535.0


def gray_world(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale R and B so all channel means equal the green mean (assume the scene is grey on average)."""
    means = rgb.reshape(-1, 3).mean(0)
    gains = means[1] / np.maximum(means, 1e-8)
    return np.clip(rgb * gains, 0, 1), gains


def gamma_encode(rgb: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    return np.clip(rgb, 0, 1) ** (1 / gamma)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)


def run_pipeline(rgb01: np.ndarray, cast=(1.0, 1.0, 1.0)) -> dict:
    """Full ISP on a simulated capture of an ordinary (gamma-encoded) photo.

    The photo is first linearised (x ** 2.2), because a sensor records linear light;
    the final gamma step undoes that. ``cast`` tints the light before capture
    (e.g. (1.25, 1.0, 0.8) = warm light) so white balance has something to fix.
    PSNR compares each demosaic with the linear scene it came from."""
    scene = np.clip(np.power(rgb01, 2.2) * np.array(cast, np.float32), 0, 1)
    raw = simulate_raw(scene)
    mosaic = normalize_raw(raw)
    ref = scene[:mosaic.shape[0], :mosaic.shape[1]]
    ours = demosaic_bilinear(mosaic)
    cv = demosaic_opencv(mosaic)
    wb, gains = gray_world(ours)
    return {
        "raw": raw, "mosaic": mosaic, "demosaic": ours, "demosaic_opencv": cv,
        "white_balanced": wb, "wb_gains": gains, "final": gamma_encode(wb),
        "psnr_ours_db": psnr(ours, ref), "psnr_opencv_db": psnr(cv, ref),
    }


# --------------------------------------------------------------------------- #
# Extras for the web demo
# --------------------------------------------------------------------------- #
def white_patch(rgb: np.ndarray, pct: float = 99.0) -> tuple[np.ndarray, np.ndarray]:
    """Scale each channel so its brightest pixels (99th percentile) become white."""
    top = np.percentile(rgb.reshape(-1, 3), pct, axis=0)
    gains = top.max() / np.maximum(top, 1e-8)
    return np.clip(rgb * gains, 0, 1), gains


def add_sensor_noise(raw: np.ndarray, iso_gain: float, rng=None) -> np.ndarray:
    """Shot noise (Poisson, grows with signal) + read noise (Gaussian), in sensor units."""
    rng = rng or np.random.default_rng(0)
    if iso_gain <= 0:
        return raw
    signal = np.clip(raw - BLACK_LEVEL, 0, None) / iso_gain
    noisy = rng.poisson(signal).astype(np.float32) * iso_gain + BLACK_LEVEL
    return np.clip(noisy + rng.normal(0, 3 * iso_gain, raw.shape), 0, WHITE_LEVEL).astype(np.float32)


def bayer_false_colour(mosaic01: np.ndarray) -> np.ndarray:
    """Show the mosaic as the sensor sees it: each pixel only in its own colour."""
    h, w = mosaic01.shape
    out = np.zeros((h, w, 3), np.float32)
    for i, (c, m) in enumerate(bayer_masks(h, w).items()):
        out[..., i] = mosaic01 * m
    return out


STAGES = ["1. RAW mosaic (as recorded)", "2. Black level removed", "3. Demosaiced",
          "4. White balanced", "5. Gamma encoded (final)"]


def stages(rgb01: np.ndarray, cast=(1.25, 1.0, 0.8), wb: str = "gray-world", demosaic: str = "bilinear",
           iso_gain: float = 0.0, raw: np.ndarray | None = None) -> tuple[list[np.ndarray], dict]:
    """Every intermediate image (RGB, [0, 1]) plus numbers for the side panel.

    ``raw`` (an RGGB mosaic in sensor units) skips the simulation."""
    if raw is None:
        scene = np.clip(np.power(rgb01, 2.2) * np.array(cast, np.float32), 0, 1)
        raw = simulate_raw(scene)
        ref = scene[:raw.shape[0], :raw.shape[1]]
    else:
        ref = None
    raw = add_sensor_noise(raw, iso_gain)
    mosaic = normalize_raw(raw)
    raw_view = (raw - raw.min()) / max(float(raw.max() - raw.min()), 1e-6)
    dem = demosaic_bilinear(mosaic) if demosaic == "bilinear" else demosaic_opencv(mosaic)
    if wb == "gray-world":
        bal, gains = gray_world(dem)
    elif wb == "white-patch":
        bal, gains = white_patch(dem)
    else:
        bal, gains = dem, np.ones(3)
    final = gamma_encode(bal)
    info = {"size": f"{mosaic.shape[1]}x{mosaic.shape[0]}", "black_level": BLACK_LEVEL, "white_level": WHITE_LEVEL,
            "wb_gains_rgb": [round(float(g), 3) for g in gains]}
    if ref is not None:
        info["demosaic_psnr_db"] = round(psnr(dem, ref), 2)
    return [bayer_false_colour(raw_view), bayer_false_colour(mosaic), dem, bal, final], info
