"""Build-your-own-ISP: upload a photo (or a RAW mosaic) and step through each stage.

    python app.py      # http://127.0.0.1:7860
"""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import numpy as np

from isp.pipeline import STAGES, stages

SAMPLES = sorted(str(p) for p in Path("data").glob("*.jpg"))


def load_raw(file) -> np.ndarray | None:
    """A RAW mosaic as .npy, or a 16-bit single-channel PNG (RGGB, sensor units)."""
    if file is None:
        return None
    p = Path(file if isinstance(file, str) else file.name)
    if p.suffix == ".npy":
        return np.load(p).astype(np.float32)
    import cv2

    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 2:
        raise gr.Error("RAW file must be a single-channel 16-bit PNG or a .npy mosaic")
    return img.astype(np.float32)


def run(image, raw_file, stage, warm, wb, demosaic, iso):
    raw = load_raw(raw_file)
    if image is None and raw is None:
        raise gr.Error("Upload a photo, pick a sample, or upload a RAW mosaic.")
    rgb = None if image is None else image[..., :3].astype(np.float32) / 255.0
    if rgb is not None and max(rgb.shape[:2]) > 1400:
        import cv2

        s = 1400 / max(rgb.shape[:2])
        rgb = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cast = (1 + 0.5 * warm, 1.0, 1 - 0.4 * warm)
    imgs, info = stages(rgb if rgb is not None else np.zeros((2, 2, 3), np.float32), cast, wb, demosaic, iso, raw)
    to8 = [(np.clip(i, 0, 1) * 255).astype(np.uint8) for i in imgs]
    k = STAGES.index(stage)
    return to8[k], [(im, name) for im, name in zip(to8, STAGES)], info


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Build-your-own ISP") as demo:
        gr.Markdown("# Build-your-own ISP\nHow a camera turns sensor counts into a photo: "
                    "Bayer RAW → black level → demosaic → white balance → gamma. "
                    "A photo you upload is first turned into a simulated 14-bit RAW capture.")
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(type="numpy", label="Photo")
                if SAMPLES:
                    gr.Examples(SAMPLES, inputs=image)
                raw_file = gr.File(label="...or a RAW mosaic (.npy / 16-bit PNG, RGGB)")
                stage = gr.Radio(STAGES, value=STAGES[-1], label="Show stage")
                warm = gr.Slider(-1, 1, value=0.5, step=0.05, label="Light colour (−1 cool … +1 warm)")
                wb = gr.Radio(["gray-world", "white-patch", "none"], value="gray-world", label="White balance")
                dem = gr.Radio(["bilinear", "opencv"], value="bilinear", label="Demosaic")
                iso = gr.Slider(0, 20, value=0, step=1, label="Sensor noise (ISO gain)")
            with gr.Column(scale=2):
                out = gr.Image(label="Selected stage")
                info = gr.JSON(label="Numbers")
                gallery = gr.Gallery(label="All stages", columns=5, height=220)
        inputs = [image, raw_file, stage, warm, wb, dem, iso]
        for c in inputs:
            c.change(run, inputs, [out, gallery, info])
    return demo


if __name__ == "__main__":
    build_ui().launch()
