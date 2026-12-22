"""Two-stage transfer learning (Week 12): frozen backbone + new head, then fine-tune
the last blocks at a lower learning rate. Best epoch = highest validation macro-F1."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from . import models as M
from .metrics import classification_report_dict


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict(model, loader, dev=None):
    dev = dev or next(model.parameters()).device
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        out = model(x.to(dev, non_blocking=True)).float()
        probs.append(torch.softmax(out, 1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def fit(model, train_ds, val_ds, out_dir, classes, epochs_head=2, epochs_ft=4, unfreeze_last=3,
        lr_head=1e-3, lr_ft=1e-4, batch=64, workers=2, class_weights=None, log=print):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device()
    model.to(dev)
    tl = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=workers, pin_memory=dev.type == "cuda",
                    drop_last=len(train_ds) > batch)
    vl = DataLoader(val_ds, batch_size=batch * 2, shuffle=False, num_workers=workers)
    w = None if class_weights is None else torch.tensor(class_weights, dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, hist, ep = -1.0, [], 0
    for stage, n, unf, lr in (("head", epochs_head, 0, lr_head), ("finetune", epochs_ft, unfreeze_last, lr_ft)):
        if n <= 0:
            continue
        M.set_trainable(model, unf)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=n * len(tl))
        for _ in range(n):
            ep += 1
            t0 = time.time()
            model.train()
            M.frozen_bn_eval(model)
            tot, seen = 0.0, 0
            for x, y in tl:
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(dev.type, enabled=amp):
                    loss = loss_fn(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot += loss.item() * len(y)
                seen += len(y)
            p, yv = predict(model, vl, dev)
            rep = classification_report_dict(yv, p, classes)
            row = {"epoch": ep, "stage": stage, "train_loss": round(tot / max(seen, 1), 4),
                   "val_acc": rep["accuracy"], "val_macro_f1": rep["macro_f1"], "sec": round(time.time() - t0, 1)}
            hist.append(row)
            log(row)
            if rep["macro_f1"] > best:
                best = rep["macro_f1"]
                M.save(model, out_dir / "best.pt", classes=list(classes), epoch=ep)
    pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)
    return out_dir / "best.pt", hist
