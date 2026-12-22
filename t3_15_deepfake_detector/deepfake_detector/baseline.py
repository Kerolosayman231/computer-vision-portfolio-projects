"""Classical baseline: frequency-spectrum features + a linear/kNN classifier.

Generators and face-swap blending up-sample images, which leaves periodic
artifacts that show up as an unusual high-frequency tail in the Fourier
spectrum (Durall et al., CVPR 2020, "Watch your up-convolution"). The feature
is the azimuthally averaged log power spectrum of the grey face crop - a 1-D
curve of energy vs. spatial frequency - so the whole baseline is plain NumPy +
scikit-learn, no deep learning.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm


def radial_spectrum(gray: np.ndarray, size: int = 128, n_bins: int | None = None) -> np.ndarray:
    """Azimuthally averaged log-magnitude spectrum of a square grey image."""
    g = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    g -= g.mean()
    g *= np.outer(np.hanning(size), np.hanning(size)).astype(np.float32)  # reduce edge leakage
    mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g))))
    c = size // 2
    yy, xx = np.indices(mag.shape)
    r = np.hypot(yy - c, xx - c).astype(int)
    n_bins = n_bins or c
    r = np.clip(r, 0, n_bins - 1)
    sums = np.bincount(r.ravel(), weights=mag.ravel(), minlength=n_bins)
    counts = np.bincount(r.ravel(), minlength=n_bins)
    prof = sums / np.maximum(counts, 1)
    return prof / (prof.max() + 1e-8)  # scale-invariant shape of the curve


def color_stats(bgr: np.ndarray) -> np.ndarray:
    """Mean/std per YCrCb channel - blending often leaves a skin-tone seam."""
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).reshape(-1, 3).astype(np.float32) / 255.0
    return np.concatenate([ycc.mean(0), ycc.std(0)])


def features_for(paths, root: str | Path) -> np.ndarray:
    root = Path(root)
    feats = []
    for p in tqdm(paths, desc="spectrum features", leave=False):
        bgr = cv2.imread(str(root / p))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        feats.append(np.concatenate([radial_spectrum(gray), color_stats(bgr)]))
    return np.stack(feats)


def make_classifier(kind: str = "logreg"):
    if kind == "logreg":
        clf = LogisticRegression(max_iter=5000, class_weight="balanced")
    elif kind == "svm":
        clf = SVC(kernel="rbf", probability=True, class_weight="balanced", C=3.0)
    elif kind == "knn":
        clf = KNeighborsClassifier(n_neighbors=15, weights="distance")
    else:
        raise ValueError("kind must be logreg | svm | knn")
    return make_pipeline(StandardScaler(), clf)


def train_baseline(df: pd.DataFrame, root: str | Path, kind: str = "logreg",
                   max_train: int | None = 20000, seed: int = 42):
    train = df[df["split"] == "train"]
    if max_train and len(train) > max_train:  # SVM/kNN scale badly; subsample per class
        k = max_train // 2
        train = pd.concat([d.sample(min(len(d), k), random_state=seed) for _, d in train.groupby("label")])
    X = features_for(train["path"], root)
    model = make_classifier(kind).fit(X, train["label"].values)
    return model


def predict_baseline(model, df: pd.DataFrame, root: str | Path) -> np.ndarray:
    return model.predict_proba(features_for(df["path"], root))[:, 1]


def save(model, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load(path: str | Path):
    return joblib.load(path)
