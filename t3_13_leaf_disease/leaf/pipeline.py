"""PlantVillage leaf-disease classifier: classical kNN baseline vs transfer learning."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from t3_common import classical, data, explain, metrics, train  # noqa: E402
from t3_common import models as M  # noqa: E402

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def tfms(size=224):
    tr = T.Compose([T.RandomResizedCrop(size, scale=(0.7, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                    T.ColorJitter(0.2, 0.2, 0.2, 0.02), T.ToTensor(), T.Normalize(MEAN, STD)])
    ev = T.Compose([T.Resize(int(size * 1.14)), T.CenterCrop(size), T.ToTensor(), T.Normalize(MEAN, STD)])
    return tr, ev


def find_dataset(root):
    """PlantVillage ships colour / grayscale / segmented copies; use the colour one."""
    root = Path(root)
    for cand in sorted(root.rglob("*")):
        if cand.is_dir() and cand.name.lower() == "color":
            return data.find_class_root(cand)
    return data.find_class_root(root)


def pretty(c: str) -> str:
    plant, _, disease = c.partition("___")
    return f"{plant.replace('_', ' ').replace(',', '')} – {disease.replace('_', ' ').strip() or c}"


def run(root, out, arch="efficientnet_b0", epochs_head=2, epochs_ft=4, max_per_class=None, knn_per_class=150,
        batch=64, workers=2, size=224, seed=42, pretrained=True, log=print):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    croot = find_dataset(root)
    items = data.list_images(croot)
    classes = sorted({c for _, c in items})
    rng = np.random.default_rng(seed)
    if max_per_class:
        keep = []
        for c in classes:
            idx = [i for i, (_, cc) in enumerate(items) if cc == c]
            keep += list(rng.permutation(idx)[:max_per_class])
        items = [items[i] for i in sorted(keep)]
    paths = [p for p, _ in items]
    y = [classes.index(c) for _, c in items]
    # PlantVillage has several photos of the same leaf; file names carry a leaf id before "___".
    groups = [f"{c}/{Path(p).stem.split('___')[0]}" for p, c in zip(paths, [c for _, c in items])]
    tr, va, te = data.stratified_group_split(y, groups, seed=seed)
    log({"classes": len(classes), "images": len(paths), "train": len(tr), "val": len(va), "test": len(te)})

    # ---- classical baseline: HSV colour histogram + LBP texture, kNN
    def feats(idx):
        return np.stack([classical.colour_texture(cv2.imread(str(paths[i]))) for i in idx])
    tr_k = [i for c in range(len(classes)) for i in [j for j in tr if y[j] == c][:knn_per_class]]
    pk = classical.knn_baseline(feats(tr_k), [y[i] for i in tr_k], feats(te))
    full = np.zeros((len(te), len(classes)))
    full[:, :pk.shape[1]] = pk
    base = metrics.classification_report_dict(np.array([y[i] for i in te]), full, classes)
    log({"knn_test_acc": base["accuracy"], "knn_macro_f1": base["macro_f1"]})

    # ---- transfer learning
    ttr, tev = tfms(size)
    ds = lambda idx, t: data.ImageList([paths[i] for i in idx], [y[i] for i in idx], t)  # noqa: E731
    model = M.build(arch, len(classes), pretrained)
    best, hist = train.fit(model, ds(tr, ttr), ds(va, tev), out, classes, epochs_head, epochs_ft, batch=batch,
                           workers=workers, log=log)
    model, _ = M.load(best, train.device())
    from torch.utils.data import DataLoader
    probs, yt = train.predict(model, DataLoader(ds(te, tev), batch_size=batch * 2, num_workers=workers))
    rep = metrics.classification_report_dict(yt, probs, classes)
    metrics.plot_confusion(yt, probs.argmax(1), classes, out / "confusion.png", f"{arch} – test set")
    metrics.plot_history(hist, out / "history.png", "PlantVillage transfer learning")

    # ---- Grad-CAM on a few test leaves (correct and wrong)
    pred = probs.argmax(1)
    wrong = [k for k in range(len(te)) if pred[k] != yt[k]][:3]
    right = [k for k in range(len(te)) if pred[k] == yt[k]][:: max(1, len(te) // 5)][: 6 - len(wrong)]
    tiles = []
    for k in right + wrong:
        img = cv2.cvtColor(cv2.resize(cv2.imread(str(paths[te[k]])), (size, size)), cv2.COLOR_BGR2RGB)
        x = tev(__import__("PIL.Image", fromlist=["Image"]).fromarray(img))[None].to(train.device())
        cam, cls, p = explain.grad_cam(model, x)
        t = explain.overlay(img, cam)
        ok = (0, 160, 0) if cls == yt[k] else (200, 0, 0)
        t = cv2.copyMakeBorder(t, 0, 34, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(t, f"pred: {pretty(classes[cls])[:30]} {p:.2f}", (4, size + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, ok, 1, cv2.LINE_AA)
        cv2.putText(t, f"true: {pretty(classes[yt[k]])[:30]}", (4, size + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(t)
    if tiles:
        cv2.imwrite(str(out / "gradcam.jpg"), cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))

    worst = sorted(rep["per_class"].items(), key=lambda kv: kv[1]["f1"])[:5]
    res = {"dataset": str(croot), "arch": arch, "split": {"train": len(tr), "val": len(va), "test": len(te)},
           "classes": len(classes), "knn_baseline": {k: base[k] for k in ("accuracy", "macro_f1")},
           "transfer": {k: rep[k] for k in ("accuracy", "balanced_accuracy", "macro_f1")},
           "gain_accuracy_points": round(100 * (rep["accuracy"] - base["accuracy"]), 1),
           "hardest_classes": {pretty(c): v for c, v in worst}, "per_class": rep["per_class"], "history": hist}
    (out / "results.json").write_text(json.dumps(res, indent=2))
    log({k: res[k] for k in ("knn_baseline", "transfer", "gain_accuracy_points")})
    return res
