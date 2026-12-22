"""Three recognisers of increasing power: kNN on HOG, a small CNN from scratch, ResNet18 transfer."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import nn
from torchvision import models

_HOG = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)


def hog(images: np.ndarray) -> np.ndarray:
    return np.stack([_HOG.compute(im).ravel() for im in images])


class SmallCNN(nn.Module):
    """~0.3 M parameters: three conv blocks with batch-norm, then global pooling."""

    def __init__(self, n=28):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True), nn.MaxPool2d(2))

        self.f = nn.Sequential(blk(1, 32), blk(32, 64), blk(64, 128))
        self.h = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n))

    def forward(self, x):
        return self.h(self.f(x))


class ResNetLetters(nn.Module):
    """ImageNet ResNet18; the 1-channel 32x32 letter is upsampled to 64x64 and repeated to 3 channels."""

    def __init__(self, n=28, pretrained=True):
        super().__init__()
        self.m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        self.m.fc = nn.Linear(512, n)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = nn.functional.interpolate(x, size=64, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
        return self.m((x - self.mean) / self.std)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Small random affine (±10°, ±10 % scale, ±2 px shift): handwriting varies, letters must not flip."""
    n = x.shape[0]
    ang = (torch.rand(n, device=x.device) - 0.5) * (np.pi / 9)
    sc = 1 + (torch.rand(n, device=x.device) - 0.5) * 0.2
    th = torch.zeros(n, 2, 3, device=x.device)
    th[:, 0, 0] = torch.cos(ang) / sc
    th[:, 0, 1] = -torch.sin(ang) / sc
    th[:, 1, 0] = torch.sin(ang) / sc
    th[:, 1, 1] = torch.cos(ang) / sc
    th[:, :, 2] = (torch.rand(n, 2, device=x.device) - 0.5) * 0.25
    grid = nn.functional.affine_grid(th, x.shape, align_corners=False)
    return nn.functional.grid_sample(x, grid, align_corners=False)


def to_tensor(images: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(images).float().div(255).unsqueeze(1)


def fit(model, Xtr, ytr, Xva, yva, epochs=15, lr=2e-3, batch=128, log=print):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    Xtr_t, ytr_t = to_tensor(Xtr), torch.as_tensor(ytr)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(Xtr) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    best, best_state, hist = -1, None, []
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot = 0.0
        for k in range(0, len(Xtr), batch):
            idx = perm[k:k + batch]
            x, y = augment(Xtr_t[idx].to(dev)), ytr_t[idx].to(dev)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        acc = float((predict(model, Xva).argmax(1) == yva).mean())
        hist.append({"epoch": ep, "train_loss": round(tot / len(Xtr), 4), "val_acc": round(acc, 4)})
        log(hist[-1])
        if acc > best:
            best, best_state = acc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, hist


@torch.no_grad()
def predict(model, X: np.ndarray, batch=512) -> np.ndarray:
    dev = next(model.parameters()).device
    model.eval()
    out = [torch.softmax(model(to_tensor(X[k:k + batch]).to(dev)), 1).cpu().numpy() for k in range(0, len(X), batch)]
    return np.concatenate(out)
