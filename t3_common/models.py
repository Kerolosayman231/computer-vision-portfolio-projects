"""ImageNet backbones with a new head, partial unfreezing, and Grad-CAM targets."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models

ARCHS = {
    "efficientnet_b0": (models.efficientnet_b0, "EfficientNet_B0_Weights"),
    "resnet18": (models.resnet18, "ResNet18_Weights"),
    "resnet50": (models.resnet50, "ResNet50_Weights"),
    "mobilenet_v3_small": (models.mobilenet_v3_small, "MobileNet_V3_Small_Weights"),
}


def build(arch: str, n_classes: int, pretrained: bool = True, dropout: float = 0.2) -> nn.Module:
    ctor, w = ARCHS[arch]
    m = ctor(weights=getattr(models, w).DEFAULT if pretrained else None)
    if arch.startswith("resnet"):
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, n_classes))
    else:
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    m.arch = arch
    return m


def blocks(m):
    if m.arch.startswith("resnet"):
        return [nn.Sequential(m.conv1, m.bn1), m.layer1, m.layer2, m.layer3, m.layer4]
    return list(m.features)


def head(m):
    return m.fc if m.arch.startswith("resnet") else m.classifier


def set_trainable(m, unfreeze_last: int = 0):
    for p in m.parameters():
        p.requires_grad = False
    for p in head(m).parameters():
        p.requires_grad = True
    for b in (blocks(m)[-unfreeze_last:] if unfreeze_last else []):
        for p in b.parameters():
            p.requires_grad = True


def frozen_bn_eval(m):
    for mod in m.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in mod.parameters(recurse=False)):
            mod.eval()


def save(m, path, **meta):
    torch.save({"arch": m.arch, "state_dict": m.state_dict(), **meta}, path)


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = build(ck["arch"], len(ck["classes"]), pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck
