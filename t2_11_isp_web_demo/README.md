# Build-Your-Own-ISP Web Demo (catalog #11, Tier 2)

A small web app that shows how a camera turns sensor counts into a photo. Upload any photo, or pick one of the samples, and the app turns it into a simulated 14-bit Bayer RAW capture. Then step through every stage of the image signal processor: black-level removal, demosaicing, white balance and gamma. Controls change the light colour, the white-balance method, the demosaic algorithm and the sensor noise, and every stage updates live. It builds on Lab 9's mini-ISP.

![every stage](assets/stages.jpg)

**Result:** the bilinear demosaic written from scratch reaches **33.4 dB PSNR** on the sample, against 33.8 dB for OpenCV's. Under a simulated warm light (R × 1.25, B × 0.8), gray-world white balance estimates gains of R × 0.85 and B × 1.35, close to the ideal 0.80 and 1.25. Raising sensor noise to ISO gain 16 costs 1.3 dB.

## What the app shows

| Control | What it changes |
|---|---|
| Show stage | the image at stage 1–5, plus a gallery of all five |
| Light colour | the tint of the light before capture (cool ↔ warm), which is what white balance must undo |
| White balance | **gray-world** (scene averages to grey), **white-patch** (brightest pixels are white) or none |
| Demosaic | bilinear from scratch vs OpenCV |
| Sensor noise | Poisson shot noise + Gaussian read noise, scaled by ISO gain |
| RAW upload | a real RGGB mosaic (`.npy` or 16-bit PNG) skips the simulation |

The side panel shows the white-balance gains and the demosaic PSNR against the true scene.

## Pipeline (`isp/pipeline.py`)

1. Linearise the photo (x^2.2), tint it with the light colour, and sample it through an RGGB Bayer pattern into sensor units (black level 64, white 16,383).
2. Subtract the black level and normalise to [0, 1].
3. Bilinear demosaic by normalised convolution. The masks come from the Bayer positions, never from pixel values.
4. White balance: gray-world or white-patch.
5. Gamma 1/2.2.

## How to run

```bash
pip install -r requirements.txt
pytest -q
python app.py           # http://127.0.0.1:7860
```

It runs as-is on a free Hugging Face Space (Gradio SDK). Sample photos are from the [OpenCV repository](https://github.com/opencv/opencv/tree/4.x/samples/data) (Apache 2.0).

## What I learned
Separating the stages made each bug visible where it happens. Seen as false-colour Bayer, a wrong pattern name is obvious at stage 1, long before the colours go strange at the end. Comparing gray-world and white-patch live showed that white balance is a guess about the scene, not a measurement: each method fails on the scenes that break its assumption.

Python · NumPy · OpenCV · Gradio. CSE381 Computer Vision, MSA University.
