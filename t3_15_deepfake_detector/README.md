# Deepfake / Face-Swap Frame Detector

Decides whether a video of a face is **real or manipulated** (deepfake, face-swap,
face reenactment). It samples frames, finds and crops the face in each one, scores
every face with a transfer-learned CNN, and combines the frame scores into one
video verdict. Grad-CAM and occlusion maps show *where* on the face the model found
its evidence. A classical Fourier-spectrum baseline is included, so the CNN's gain
is measured against a simpler model rather than just claimed.

**Why:** face-swap videos are cheap to make and are used for fraud, impersonation
and misinformation. Detection is an active research problem and the department's
deepfake-detection research theme. This project builds the standard pipeline end to
end and evaluates it honestly: identity-disjoint splits, video-level metrics and
balanced accuracy on imbalanced data.

<!-- TODO: record a ~20 s GIF of app.py running, save it as assets/demo.gif,
     then replace this comment with:  ![demo](assets/demo.gif)  -->

## Result

**Video-level ROC-AUC 0.92 for the CNN vs 0.73 for the FFT baseline** (DFDC sample, test set with no identities shared with training).

| Model | Frame AUC | Frame bal. acc | Video AUC (mean prob) | Video bal. acc (majority vote) |
|---|---|---|---|---|
| Baseline: FFT spectrum + logistic regression | 0.685 | 0.630 | 0.727 | 0.668 |
| CNN: EfficientNet-B0, transfer learning | **0.909** | **0.843** | **0.920** | **0.893** |

<p>
  <img src="assets/roc.png" width="380" alt="ROC curves: CNN frame and video level vs baseline">
  <img src="assets/confusion_video.png" width="300" alt="Video-level confusion matrix of the CNN">
</p>

At the video level, the CNN caught all 49 fake test videos and called 3 of the 14 real ones fake. Two-stage training mattered most: with the backbone frozen, validation video AUC stayed at about 0.67. Unfreezing the last three blocks raised it to 0.98 within five epochs.

**Setup:** DFDC `train_sample_videos` (400 videos, 16 frames each, 6,399 face crops), split by identity into train / val / test = 275 / 62 / 63 videos. Training took about 11 minutes on a Kaggle T4.
**Caveat:** the test set is small (14 real videos), so these numbers are noisy. A larger run on FaceForensics++ is planned.

Grad-CAM and occlusion panels are produced by `python main.py explain`. They are not included here because they show faces from the dataset, and the DFDC rules forbid redistributing its data.

## How it works

```mermaid
flowchart LR
    V[video] --> S[sample N frames<br/>evenly]
    S --> D[face detection<br/>YuNet / Haar]
    D --> C[square crop<br/>+30% margin, 224 px]
    C --> M[CNN<br/>ImageNet backbone + new head]
    M --> P[P fake per frame]
    P --> A[video verdict<br/>majority vote]
    M --> X[Grad-CAM +<br/>occlusion map]
```

| Stage | What | Course link |
|---|---|---|
| Frame sampling + face crop | evenly spaced frames; OpenCV YuNet detector (Haar cascade fallback); if a frame has no detection, the previous box is reused | Weeks 1–4 |
| Classical baseline | azimuthally averaged log power spectrum (up-sampling in face-swap pipelines leaves a high-frequency signature) + YCrCb colour statistics → logistic regression / SVM / kNN | Weeks 4, 11 |
| CNN | EfficientNet-B0 (or MobileNetV2 / ResNet). Stage 1: frozen backbone, train the head. Stage 2: unfreeze the last 3 blocks at a 10× lower LR | Week 12 |
| Video verdict | majority vote over frames, plus mean probability for AUC | — |
| Evaluation | confusion matrix, precision/recall, balanced accuracy, ROC-AUC at frame **and** video level | Week 11 |
| Explainability | Grad-CAM on the last conv stage + occlusion sensitivity map | Week 12 |

### Evaluation choices
- **Identity-disjoint split.** In DFDC, every fake is made from an original video of
  the same actor. Splitting frames or videos at random puts that actor's face in both
  train and test, and accuracy goes up for the wrong reason. Here, each fake is grouped
  with its original (in FF++, each source/target pair forms one group), and whole groups
  are assigned to train, val or test.
- **Class imbalance.** DFDC has about 5 fakes per real video, so a model that always
  answers "fake" already gets ~83% accuracy. Training uses a class-balanced sampler, and
  results are reported as balanced accuracy and ROC-AUC rather than plain accuracy.
- **Model selection** uses validation *video-level* AUC, because the output is one verdict per video.

## How to run

Python 3.12+ (see `requirements.txt`).

```bash
git clone https://github.com/Kerolosayman231/computer-vision-portfolio-projects
cd computer-vision-portfolio-projects/t3_15_deepfake_detector
pip install -r requirements.txt
pytest -q                                                   # ~30 s end-to-end test on synthetic data
python main.py prepare --dataset dfdc --root /path/to/train_sample_videos --out data/dfdc
python main.py baseline --manifest data/dfdc/manifest.csv --out runs/baseline
python main.py train    --manifest data/dfdc/manifest.csv --out runs/effnet
python main.py evaluate --manifest data/dfdc/manifest.csv --checkpoint runs/effnet/best.pt --baseline-preds runs/baseline/test_predictions.csv --out runs/effnet/eval
python main.py predict  my_clip.mp4 --checkpoint runs/effnet/best.pt --panel
python app.py --checkpoint runs/effnet/best.pt              # web demo on http://127.0.0.1:7860
```

*This project is also kept as its own repo, [computer-vision-project](https://github.com/Kerolosayman231/computer-vision-project), which is the copy the Kaggle notebook clones.*

**No GPU?** Open `notebooks/train_kaggle.ipynb` on Kaggle (free GPU) and *Run all*. It
runs the same commands and packages the results into `results.zip`.

## Data

No data is committed to this repo. Supported layouts (`--dataset`):

| `--dataset` | Source | Access |
|---|---|---|
| `dfdc` | [Deepfake Detection Challenge](https://www.kaggle.com/c/deepfake-detection-challenge) (Kaggle). Any folder with `metadata.json` + mp4s | accept the competition rules on Kaggle |
| `ffpp` | [FaceForensics++](https://github.com/ondyari/FaceForensics), `--compression c23 --methods Deepfakes FaceSwap ...` | request via the authors' form, non-commercial research use |
| `folder` | your own `real/` and `fake/` folders of videos, images, or per-video frame folders | — |

## Project structure

```
deepfake_detector/
  faces.py       frame sampling, YuNet/Haar face detection, square cropping
  data.py        dataset listers (DFDC / FF++ / folder), face extraction, group-aware split
  dataset.py     PyTorch dataset, augmentations, class-balanced sampler
  baseline.py    FFT-spectrum + colour features, scikit-learn classifiers
  model.py       transfer-learning models, freezing, checkpoints
  train.py       two-stage training loop
  inference.py   batch + single-file prediction
  metrics.py     frame/video metrics, ROC + confusion plots, results table
  explain.py     Grad-CAM, occlusion maps, explanation panels
main.py          CLI: prepare | split | baseline | train | evaluate | explain | predict
app.py           Gradio demo (Hugging Face Spaces ready)
notebooks/       Kaggle training notebook
tests/           synthetic-data end-to-end tests
```

## Limitations
- Detectors trained on one dataset often lose much of their accuracy on fakes from
  newer generation methods. Treat the output as a course demo, not forensic evidence.
- Each frame is classified on its own. Temporal cues, such as flicker between frames,
  are not modelled.
- Face detection fails on profile views and very small faces. Those frames are skipped.

## What I learned
Splitting the data by identity, not by frame, was the step that made the numbers trustworthy: a random frame split lets the model recognise actors instead of artifacts. Freezing the backbone alone plateaued at about 0.67 validation AUC, and unfreezing the last three blocks lifted it to 0.98, which showed me that pretrained ImageNet features are a starting point, not the whole answer, for forensic cues.

## Built with
Python · PyTorch · torchvision · OpenCV · scikit-learn · Gradio. CSE381 Computer Vision, MSA University.
