"""Train CSRNet-lite on ShanghaiTech, compare with a classical regression baseline,
and render density heatmaps with crowd-level labels."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from . import data
from .model import CSRNetLite

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
LEVELS = ((0, "safe", (40, 170, 40)), (1, "caution", (0, 170, 240)), (2, "overcrowded", (40, 40, 220)))


def level(people_per_mpx, caution=120, over=250):
    """Crowd level from density per megapixel of image (thresholds chosen on the training counts)."""
    return 2 if people_per_mpx >= over else 1 if people_per_mpx >= caution else 0


def norm(rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy())


class Crowd(Dataset):
    def __init__(self, items, crop=None, scale=1.0, sigma=4.0, seed=0):
        self.items, self.crop, self.scale, self.sigma = items, crop, scale, sigma
        self.cache = {}
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.items)

    def load(self, i):
        if i not in self.cache:
            img_p, gt_p = self.items[i]
            img = cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB)
            pts = data.read_points(gt_p)
            if self.scale != 1.0:
                img = cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
                pts = pts * self.scale
            h, w = img.shape[0] // 8 * 8, img.shape[1] // 8 * 8
            self.cache[i] = (img[:h, :w], data.density_map((h, w), pts, self.sigma), len(pts))
        return self.cache[i]

    def __getitem__(self, i):
        img, den, n = self.load(i)
        if self.crop:
            c = self.crop
            y, x = self.rng.randrange(0, img.shape[0] - c + 1, 8), self.rng.randrange(0, img.shape[1] - c + 1, 8)
            img, den = img[y:y + c, x:x + c], den[y:y + c, x:x + c]
            if self.rng.random() < 0.5:
                img, den = img[:, ::-1], den[:, ::-1]
        return norm(img), torch.from_numpy(data.downsample_sum(np.ascontiguousarray(den))), torch.tensor(float(n))


def handcrafted(rgb):
    """Classical cues that grow with crowd size: edge density, corner count, foreground texture."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    e = cv2.Canny(g, 80, 160)
    corners = len(cv2.FastFeatureDetector_create(25).detect(g))
    lap = cv2.Laplacian(g, cv2.CV_32F).var()
    return [e.mean() / 255, corners / 1000, np.sqrt(lap) / 100]


@torch.no_grad()
def evaluate(model, ds, dev):
    model.eval()
    preds, gts, maps = [], [], []
    for i in range(len(ds)):
        x, _, n = ds[i]
        d = model(x[None].to(dev)).clamp_min(0)[0].cpu().numpy()
        preds.append(float(d.sum()))
        gts.append(float(n))
        maps.append(d)
    p, g = np.array(preds), np.array(gts)
    return {"mae": round(float(np.abs(p - g).mean()), 2), "rmse": round(float(np.sqrt(((p - g) ** 2).mean())), 2)}, p, g, maps


def overlay(rgb, dmap, count, lvl):
    h, w = rgb.shape[:2]
    d = cv2.resize(dmap, (w, h), interpolation=cv2.INTER_CUBIC)
    d = np.clip(d / (np.percentile(d, 99.5) + 1e-6), 0, 1)
    heat = cv2.applyColorMap((d * 255).astype(np.uint8), cv2.COLORMAP_JET)
    out = cv2.addWeighted(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0.55, heat, 0.45, 0)
    _, name, col = LEVELS[lvl]
    cv2.rectangle(out, (0, 0), (w, 34), (255, 255, 255), -1)
    cv2.putText(out, f"~{count:.0f} people", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(out, name.upper(), (w - 190, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
    return out


def run(root, out, part="B", epochs=60, crop=256, batch=8, lr=1e-5 * 10, scale=1.0, pretrained=True,
        workers=2, limit=None, log=print):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tr_dir, te_dir = data.find_part(root, part)
    tr_items, te_items = data.pairs(tr_dir), data.pairs(te_dir)
    if limit:
        tr_items, te_items = tr_items[:limit], te_items[:limit]
    rng = random.Random(0)
    shuffled = tr_items[:]
    rng.shuffle(shuffled)
    n_val = max(1, len(shuffled) // 10)
    va_items, tr_items = shuffled[:n_val], shuffled[n_val:]
    log({"part": part, "train": len(tr_items), "val": len(va_items), "test": len(te_items)})
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- classical baseline: linear regression from image-level features to count
    from sklearn.linear_model import RidgeCV

    def feats(items):
        X, y = [], []
        for img_p, gt_p in items:
            rgb = cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB)
            if scale != 1.0:
                rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            X.append(handcrafted(rgb))
            y.append(len(data.read_points(gt_p)))
        return np.array(X), np.array(y, float)

    Xb, yb = feats(tr_items + va_items)
    Xt, yt = feats(te_items)
    reg = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Xb, yb)
    pb = reg.predict(Xt).clip(0)
    base = {"mae": round(float(np.abs(pb - yt).mean()), 2), "rmse": round(float(np.sqrt(((pb - yt) ** 2).mean())), 2)}
    log({"baseline": base})

    # ---- CSRNet-lite
    model = CSRNetLite(pretrained).to(dev)
    tr_ds = Crowd(tr_items, crop=crop, scale=scale)
    va_ds, te_ds = Crowd(va_items, scale=scale), Crowd(te_items, scale=scale)
    tl = DataLoader(tr_ds, batch_size=batch, shuffle=True, num_workers=0, drop_last=len(tr_ds) > batch)
    opt = torch.optim.Adam([{"params": model.front.parameters(), "lr": lr * 0.1}, {"params": model.back.parameters()}], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    mse = nn.MSELoss(reduction="sum")
    best, hist = 1e9, []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tot = 0.0
        for x, d, _ in tl:
            x, d = x.to(dev), d.to(dev)
            opt.zero_grad(set_to_none=True)
            pred = model(x)
            # pixel loss on the density map + a small whole-crop count loss
            loss = mse(pred * 100, d * 100) / len(x) + 0.1 * ((pred.sum((1, 2)) - d.sum((1, 2))).abs().mean())
            loss.backward()
            opt.step()
            tot += loss.item()
        sched.step()
        vm, *_ = evaluate(model, va_ds, dev)
        hist.append({"epoch": ep, "loss": round(tot / max(len(tl), 1), 3), "val_mae": vm["mae"], "sec": round(time.time() - t0, 1)})
        log(hist[-1])
        if vm["mae"] < best:
            best = vm["mae"]
            torch.save(model.state_dict(), out / "best.pt")
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    tm, p, g, maps = evaluate(model, te_ds, dev)

    # crowd-level thresholds from the training counts per megapixel (33rd / 80th percentiles)
    mpx = [(tr_ds.load(i)[0].shape[0] * tr_ds.load(i)[0].shape[1]) / 1e6 for i in range(len(tr_ds))]
    dens = np.array([tr_ds.load(i)[2] / m for i, m in enumerate(mpx)])
    caution, over = float(np.percentile(dens, 33)), float(np.percentile(dens, 80))
    lv = lambda n, img: level(n / (img.shape[0] * img.shape[1] / 1e6), caution, over)  # noqa: E731
    true_lv = np.array([lv(g[i], te_ds.load(i)[0]) for i in range(len(te_ds))])
    pred_lv = np.array([lv(p[i], te_ds.load(i)[0]) for i in range(len(te_ds))])

    order = np.argsort(g)
    pick = [order[int(q * (len(order) - 1))] for q in (0.1, 0.5, 0.9)]
    tiles = []
    for i in pick:
        img = te_ds.load(i)[0]
        t = overlay(img, maps[i], p[i], pred_lv[i])
        cv2.putText(t, f"true {g[i]:.0f}", (8, t.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(cv2.resize(t, (512, int(512 * t.shape[0] / t.shape[1]))))
    hmin = min(t.shape[0] for t in tiles)
    cv2.imwrite(str(out / "density_examples.jpg"), np.hstack([t[:hmin] for t in tiles]), [cv2.IMWRITE_JPEG_QUALITY, 88])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.4, 4.2), dpi=130)
    ax.scatter(g, p, s=12, alpha=0.7, label="CSRNet-lite")
    ax.scatter(yt, pb, s=10, alpha=0.5, marker="x", label="classical baseline")
    m = max(g.max(), p.max()) * 1.05
    ax.plot([0, m], [0, m], "k--", lw=1)
    ax.set_xlabel("true count")
    ax.set_ylabel("predicted count")
    ax.legend()
    ax.set_title(f"ShanghaiTech part {part} test")
    fig.tight_layout()
    fig.savefig(out / "pred_vs_true.png")
    plt.close(fig)

    res = {"part": part, "split": {"train": len(tr_items), "val": len(va_items), "test": len(te_items)},
           "test_count_range": [int(g.min()), int(g.max())], "classical_baseline": base, "csrnet_lite": tm,
           "mae_reduction_pct": round(100 * (1 - tm["mae"] / max(base["mae"], 1e-9)), 1),
           "crowd_level_thresholds_people_per_mpx": {"caution": round(caution, 1), "overcrowded": round(over, 1)},
           "crowd_level_accuracy": round(float((true_lv == pred_lv).mean()), 4), "history": hist}
    (out / "results.json").write_text(json.dumps(res, indent=2))
    log({k: res[k] for k in ("classical_baseline", "csrnet_lite", "crowd_level_accuracy")})
    return res
