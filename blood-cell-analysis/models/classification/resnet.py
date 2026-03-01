from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
from torchvision import models

from models.base import BaseModel


class ResNetClassifier(BaseModel):
    """ResNet-based blood-cell classifier with a replaced FC head."""

    def __init__(
        self,
        arch: Literal["resnet18", "resnet34", "resnet50"] = "resnet50",
        num_classes: int = 8,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        weights_map = {
            "resnet18": models.ResNet18_Weights.DEFAULT,
            "resnet34": models.ResNet34_Weights.DEFAULT,
            "resnet50": models.ResNet50_Weights.DEFAULT,
        }
        if arch not in weights_map:
            raise ValueError(f"Unsupported arch: {arch}. Choose from {list(weights_map)}")

        weights = weights_map[arch] if pretrained else None
        backbone: nn.Module = getattr(models, arch)(weights=weights)
        in_features: int = backbone.fc.in_features
        backbone.fc = nn.Linear(in_features, num_classes)
        self.backbone = backbone
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
