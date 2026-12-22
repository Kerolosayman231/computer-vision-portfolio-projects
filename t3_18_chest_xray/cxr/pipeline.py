"""Pneumonia vs normal chest X-ray classifier with patient-grouped splits,
class-imbalance handling, a validation-tuned threshold, and occlusion / Grad-CAM maps.

Research and education only: this is not a medical device and must not be used for diagnosis."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from t3_common import data, explain, metrics, train  # noqa: E402
from t3_common import models as M  # noqa: E402

CLASSES = ["NORMAL", "PNEUMONIA"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def tfms(size=224):
    tr = T.Compose([T.Resize(int(size * 1.1)), T.RandomAffine(7, translate=(0.05, 0.05), scale=(0.92, 1.08)),
                    T.CenterCrop(size), T.ColorJitter(0.15, 0.15), T.ToTensor(), T.Normalize(MEAN, STD)])
    ev = T.Compose([T.Resize(int(size * 1.1)), T.CenterCrop(size), T.ToTensor(), T.Normalize(MEAN, STD)])
    return tr, ev  # no horizontal flip: the heart sits on the left, a flip makes an impossible chest


def find_root(root) -> Path:
    """The chest_xray folder with train/ and test/ (each NORMAL + PNEUMONIA); skips __MACOSX copies."""
    for d in [Path(root), *sorted(Path(root).rglob("*"))]:
        if d.is_dir() and "__MACOSX" not in d.parts and all((d / s / c).is_dir() for s in ("train", "test") for c in CLASSES):
            return d
    raise FileNotFoundError(f"chest_xray/train|test/NORMAL|PNEUMONIA not found under {root}")


def patient(path: Path) -> str:
    """person123_bacteria_45.jpeg -> P:person123 ; NORMAL2-IM-1427-0001.jpeg -> N:1427 ; IM-0115-0001.jpeg -> N:0115"""
    n = path.name
    m = re.match(r"(person\d+)_", n)
    if m:
        return "P:" + m.group(1)
    m = re.search(r"IM-(\d+)", n)
    return "N:" + (m.group(1) if m else path.stem)


def subtype(path: Path) -> str:
    n = path.name.lower()
    return "bacteria" if "bacteria" in n else "virus" if "virus" in n else "normal"


def run(root, out, arch="efficientnet_b0", epochs_head=2, epochs_ft=6, batch=32, workers=2, size=224,
        pretrained=True, log=print):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    base = find_root(root)
    pool = []
    for s in ("train", "val"):
        if (base / s).is_dir():
            pool += data.list_images(base / s, keep=lambda c: c in CLASSES)
    test = data.list_images(base / "test", keep=lambda c: c in CLASSES)
    paths = [p for p, _ in pool]
    y = [CLASSES.index(c) for _, c in pool]
    # The official val folder holds only 16 images, so train+val are pooled and re-split by patient.
    tr, va, _ = data.stratified_group_split(y, [patient(p) for p in paths], val=0.12, test=0.0)
    leak = {patient(paths[i]) for i in tr} & {patient(paths[i]) for i in va}
    counts = np.bincount([y[i] for i in tr], minlength=2)
    weights = (counts.sum() / (2 * counts)).tolist()
    log({"train": len(tr), "val": len(va), "test": len(test), "train_counts": counts.tolist(),
         "class_weights": [round(w, 3) for w in weights], "patients_in_both": len(leak)})

    ttr, tev = tfms(size)
    ds = lambda ps, ys, t: data.ImageList(ps, ys, t)  # noqa: E731
    model = M.build(arch, 2, pretrained)
    best, hist = train.fit(model, ds([paths[i] for i in tr], [y[i] for i in tr], ttr),
                           ds([paths[i] for i in va], [y[i] for i in va], tev), out, CLASSES, epochs_head, epochs_ft,
                           batch=batch, workers=workers, class_weights=weights, log=log)
    model, _ = M.load(best, train.device())

    pv, yv = train.predict(model, DataLoader(ds([paths[i] for i in va], [y[i] for i in va], tev), batch_size=64, num_workers=workers))
    thr = metrics.youden_threshold(yv, pv[:, 1])
    tpaths = [p for p, _ in test]
    yt_list = [CLASSES.index(c) for _, c in test]
    pt, yt = train.predict(model, DataLoader(ds(tpaths, yt_list, tev), batch_size=64, num_workers=workers))
    at_half = metrics.binary_at_threshold(yt, pt[:, 1], 0.5)
    at_tuned = metrics.binary_at_threshold(yt, pt[:, 1], thr)
    auc = metrics.classification_report_dict(yt, pt, CLASSES).get("roc_auc")
    sub = {}
    for s in ("normal", "bacteria", "virus"):
        idx = [k for k, p in enumerate(tpaths) if subtype(p) == s]
        if idx:
            hit = (pt[idx, 1] >= thr).astype(int) == yt[idx]
            sub[s] = {"n": len(idx), "correct_rate": round(float(hit.mean()), 4)}

    from sklearn.metrics import roc_curve
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fpr, tpr, _ = roc_curve(yt, pt[:, 1])
    fig, ax = plt.subplots(figsize=(4.2, 4), dpi=130)
    ax.plot(fpr, tpr, label=f"AUC {auc:.3f}" if auc else "ROC")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.scatter([1 - at_tuned["specificity"]], [at_tuned["sensitivity"]], c="red", zorder=3, label=f"threshold {thr:.2f} (val)")
    ax.set_xlabel("1 - specificity")
    ax.set_ylabel("sensitivity")
    ax.legend(loc="lower right")
    ax.set_title("Official test set")
    fig.tight_layout()
    fig.savefig(out / "roc.png")
    plt.close(fig)
    metrics.plot_confusion(yt, (pt[:, 1] >= thr).astype(int), CLASSES, out / "confusion.png", f"threshold {thr:.2f}", normalize=False)
    metrics.plot_history(hist, out / "history.png", "Chest X-ray training")

    # explanation maps: occlusion (model-agnostic) and Grad-CAM, for a few test images
    pick = [k for k in range(len(tpaths)) if (pt[k, 1] >= thr) == yt[k]][:: max(1, len(tpaths) // 4)][:3]
    pick += [k for k in range(len(tpaths)) if (pt[k, 1] >= thr) != yt[k]][:1]
    rows = []
    for k in pick:
        g = np.array(Image.open(tpaths[k]).convert("RGB").resize((size, size)))
        x = tev(Image.fromarray(g))[None].to(train.device())
        occ = explain.occlusion(model, x, 1, patch=size // 7, stride=size // 14)
        cam, _, _ = explain.grad_cam(model, x, 1)
        tile = np.hstack([g, explain.overlay(g, occ), explain.overlay(g, cam)])
        tile = cv2.copyMakeBorder(tile, 0, 22, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        txt = f"true {CLASSES[yt[k]]} ({subtype(tpaths[k])})  p(pneumonia)={pt[k, 1]:.2f}  | image / occlusion / Grad-CAM"
        cv2.putText(tile, txt, (4, size + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
        rows.append(tile)
    if rows:
        cv2.imwrite(str(out / "explanations.jpg"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))

    res = {"dataset": str(base), "arch": arch, "split": {"train": len(tr), "val": len(va), "test": len(test)},
           "patients_shared_between_train_and_val": len(leak), "class_weights": weights, "roc_auc": auc,
           "test_at_0.5": at_half, "val_tuned_threshold": round(thr, 3), "test_at_tuned_threshold": at_tuned,
           "by_subtype_at_tuned_threshold": sub, "history": hist}
    (out / "results.json").write_text(json.dumps(res, indent=2))
    log({k: res[k] for k in ("roc_auc", "test_at_0.5", "test_at_tuned_threshold")})
    return res
