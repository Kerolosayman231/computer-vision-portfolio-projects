"""Train and compare the three recognisers, then evaluate letter strings."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from . import data, models, words


def split_val(y, frac=0.1, seed=0):
    rng = np.random.default_rng(seed)
    va = np.concatenate([rng.permutation(np.where(y == c)[0])[: max(1, int(frac * (y == c).sum()))] for c in np.unique(y)])
    tr = np.setdiff1d(np.arange(len(y)), va)
    return tr, va


def run(root, out, epochs_cnn=20, epochs_resnet=10, n_words=300, pretrained=True, log=print, limit=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    Xtr_all, ytr_all, Xte, yte = data.load(root)
    if limit:
        Xtr_all, ytr_all = Xtr_all[:limit], ytr_all[:limit]
    tr, va = split_val(ytr_all)
    Xtr, ytr, Xva, yva = Xtr_all[tr], ytr_all[tr], Xtr_all[va], ytr_all[va]
    log({"train": len(Xtr), "val": len(Xva), "test": len(Xte)})
    res = {"split": {"train": len(Xtr), "val": len(Xva), "test": len(Xte)}, "models": {}}

    from sklearn.neighbors import KNeighborsClassifier
    knn = KNeighborsClassifier(n_neighbors=3, weights="distance").fit(models.hog(Xtr), ytr)
    pk = knn.predict(models.hog(Xte))
    res["models"]["kNN on HOG"] = {"test_accuracy": round(float((pk == yte).mean()), 4)}
    log(res["models"])

    trained = {}
    for name, m, ep, lr in (("CNN from scratch", models.SmallCNN(), epochs_cnn, 3e-3),
                            ("ResNet18 transfer", models.ResNetLetters(pretrained=pretrained), epochs_resnet, 1e-3)):
        torch.manual_seed(0)
        m, hist = models.fit(m, Xtr, ytr, Xva, yva, epochs=ep, lr=lr, log=log)
        p = models.predict(m, Xte)
        res["models"][name] = {"test_accuracy": round(float((p.argmax(1) == yte).mean()), 4),
                               "params_millions": round(sum(q.numel() for q in m.parameters()) / 1e6, 2), "history": hist}
        trained[name] = (m, p)
        log({name: res["models"][name]["test_accuracy"]})
    best = max(trained, key=lambda k: res["models"][k]["test_accuracy"])
    model, probs = trained[best]
    torch.save({"name": best, "state_dict": model.state_dict()}, out / "best.pt")

    # most confused pairs, e.g. letters that differ only by dots
    pred = probs.argmax(1)
    cm = np.zeros((28, 28), int)
    np.add.at(cm, (yte, pred), 1)
    off = [(int(cm[i, j] + cm[j, i]), data.NAMES[i], data.NAMES[j]) for i in range(28) for j in range(i + 1, 28)]
    res["most_confused_pairs"] = [{"pair": f"{a} / {b}", "errors": n} for n, a, b in sorted(off, reverse=True)[:5]]
    res["per_letter_accuracy"] = {data.NAMES[c]: round(float((pred[yte == c] == c).mean()), 3) for c in range(28)}
    res["best_model"] = best

    wres, ex = words.evaluate_words(Xte, yte, lambda t: models.predict(model, t), n_words=n_words)
    res["letter_strings"] = wres
    log(wres)
    rows = []
    for strip, truth, guess in ex:
        s = cv2.cvtColor(255 - cv2.resize(strip, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        for x, y, w, h in words.segment(strip):
            cv2.rectangle(s, (3 * x, 3 * y), (3 * (x + w), 3 * (y + h)), (0, 160, 0) if truth == guess else (0, 0, 220), 1)
        rows.append(cv2.copyMakeBorder(s, 4, 4, 4, 600 - s.shape[1] if s.shape[1] < 600 else 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    w = max(r.shape[1] for r in rows)
    cv2.imwrite(str(out / "letter_strings.png"), np.vstack([cv2.copyMakeBorder(r, 0, 0, 0, w - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]))
    (out / "letter_strings.txt").write_text("\n".join(f"truth: {t}   read: {g}" for _, t, g in ex), encoding="utf-8")

    grid = np.vstack([np.hstack([255 - Xte[np.where(yte == c)[0][k]] for c in range(r * 7, r * 7 + 7)])
                      for r in range(4) for k in range(1)])
    cv2.imwrite(str(out / "letters.png"), cv2.resize(grid, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res
