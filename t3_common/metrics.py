"""Classification metrics and plots (Week 11)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


def classification_report_dict(y, probs, classes) -> dict:
    pred = probs.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(len(classes)), average=None, zero_division=0)
    out = {
        "n": int(len(y)),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
        "per_class": {c: {"precision": round(float(p[i]), 3), "recall": round(float(r[i]), 3),
                          "f1": round(float(f[i]), 3), "support": int(s[i])} for i, c in enumerate(classes)},
    }
    if len(classes) == 2 and len(set(y)) == 2:
        out["roc_auc"] = round(float(roc_auc_score(y, probs[:, 1])), 4)
    return out


def binary_at_threshold(y, p_pos, thr) -> dict:
    pred = (p_pos >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    return {"threshold": round(float(thr), 3), "sensitivity": round(float(sens), 4), "specificity": round(float(spec), 4),
            "precision": round(float(prec), 4), "f1": round(float(2 * prec * sens / max(prec + sens, 1e-9)), 4),
            "accuracy": round(float((tp + tn) / len(y)), 4), "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]]}


def youden_threshold(y, p_pos) -> float:
    fpr, tpr, thr = roc_curve(y, p_pos)
    t = float(thr[np.argmax(tpr - fpr)])
    return t if np.isfinite(t) else 0.5  # roc_curve's first threshold is +inf


def plot_confusion(y, pred, classes, path, title="", normalize=True):
    cm = confusion_matrix(y, pred, labels=range(len(classes))).astype(float)
    if normalize:
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    n = len(classes)
    fig, ax = plt.subplots(figsize=(max(4, 0.45 * n + 2.5), max(3.5, 0.45 * n + 2)), dpi=130)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    if n <= 20:
        for (i, j), v in np.ndenumerate(cm):
            if v > 0.005:
                ax.text(j, i, f"{v:.2f}" if normalize else int(v), ha="center", va="center", fontsize=7,
                        color="white" if v > 0.5 * cm.max() else "black")
    ax.set_xticks(range(n), classes, rotation=90, fontsize=7)
    ax.set_yticks(range(n), classes, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_history(hist, path, title=""):
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), dpi=120)
    ax[0].plot(ep, [h["train_loss"] for h in hist], marker="o")
    ax[0].set_title("training loss")
    ax[1].plot(ep, [h["val_acc"] for h in hist], marker="o", label="val accuracy")
    ax[1].plot(ep, [h["val_macro_f1"] for h in hist], marker="s", label="val macro-F1")
    ax[1].legend()
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
