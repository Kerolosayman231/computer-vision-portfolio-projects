"""CSRNet-lite: VGG16 front end (first 10 conv layers, ImageNet) + dilated back end,
predicting a density map at 1/8 resolution."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class CSRNetLite(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT if pretrained else None)
        self.front = nn.Sequential(*list(vgg.features.children())[:23])  # conv4_3 + ReLU, stride 8

        def dil(i, o):
            return [nn.Conv2d(i, o, 3, padding=2, dilation=2), nn.ReLU(True)]

        self.back = nn.Sequential(*dil(512, 256), *dil(256, 128), *dil(128, 64), nn.Conv2d(64, 1, 1))

    def forward(self, x):
        return self.back(self.front(x)).squeeze(1)
