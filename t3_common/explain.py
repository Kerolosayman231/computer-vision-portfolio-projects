"""Grad-CAM and occlusion maps for any class of a multi-class model (Week 12)."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from .models import blocks


def grad_cam(model, x: torch.Tensor, cls: int | None = None):
    """x: (1, C, H, W) already normalised. Returns (heat HxW in [0,1], class, prob)."""
    model.eval()
    store = {}
    layer = blocks(model)[-1]

    def hook(_m, _i, o):
        store["a"] = o
        o.register_hook(lambda g: store.__setitem__("g", g))

    h = layer.register_forward_hook(hook)
    try:
        x = x.clone().requires_grad_(True)
        with torch.enable_grad():
            out = model(x)
            cls = int(out.argmax(1)) if cls is None else cls
            model.zero_grad(set_to_none=True)
            out[0, cls].backward()
    finally:
        h.remove()
    a, g = store["a"][0].detach(), store["g"][0].detach()
    cam = torch.relu((g.mean((1, 2))[:, None, None] * a).sum(0)).cpu().numpy()
    cam = cv2.resize(cam, (x.shape[3], x.shape[2]))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    prob = float(torch.softmax(out.detach(), 1)[0, cls])
    return cam, cls, prob


@torch.no_grad()
def occlusion(model, x: torch.Tensor, cls: int, patch: int = 32, stride: int = 16, batch: int = 64):
    model.eval()
    base = float(torch.softmax(model(x), 1)[0, cls])
    _, _, H, W = x.shape
    coords = [(i, j) for i in range(0, H - patch + 1, stride) for j in range(0, W - patch + 1, stride)]
    heat, cnt = np.zeros((H, W)), np.zeros((H, W))
    for k in range(0, len(coords), batch):
        chunk = coords[k:k + batch]
        xb = x.repeat(len(chunk), 1, 1, 1)
        for n, (i, j) in enumerate(chunk):
            xb[n, :, i:i + patch, j:j + patch] = 0
        p = torch.softmax(model(xb), 1)[:, cls].cpu().numpy()
        for (i, j), v in zip(chunk, p):
            heat[i:i + patch, j:j + patch] += base - v
            cnt[i:i + patch, j:j + patch] += 1
    heat = np.clip(heat / np.maximum(cnt, 1), 0, None)
    return heat / (heat.max() + 1e-8)


def overlay(rgb_uint8: np.ndarray, heat: np.ndarray, alpha=0.45) -> np.ndarray:
    heat = cv2.resize(heat, (rgb_uint8.shape[1], rgb_uint8.shape[0]))
    col = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return (rgb_uint8 * (1 - alpha) + col * alpha).astype(np.uint8)
