from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
from torchvision import models

from models.base import BaseModel


class EfficientNetClassifier(BaseModel):
    """EfficientNet-based blood-cell classifier with a replaced classifier head."""

    def __init__(
        self,
        arch: Literal["efficientnet_b0", "efficientnet_b2"] = "efficientnet_b0",
        num_classes: int = 8,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        weights_map = {
            "efficientnet_b0": models.EfficientNet_B0_Weights.DEFAULT,
            "efficientnet_b2": models.EfficientNet_B2_Weights.DEFAULT,
        }
        if arch not in weights_map:
            raise ValueError(f"Unsupported arch: {arch}. Choose from {list(weights_map)}")

        weights = weights_map[arch] if pretrained else None
        backbone: nn.Module = getattr(models, arch)(weights=weights)
        in_features: int = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        self.backbone = backbone
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class EfficientNetV2SClassifier(BaseModel):
    """
    EfficientNetV2-S classifier for blood-cell classification.

    Loads ImageNet-22k pretrained weights and replaces the classifier
    head with a task-specific linear layer.

    Parameters
    ----------
    num_classes:
        Number of output classes.
    pretrained:
        Load ``EfficientNet_V2_S_Weights.DEFAULT`` weights when True.
    dropout:
        Dropout probability applied before the final linear layer.
    """

    def __init__(
        self,
        num_classes: int = 8,
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        weights = models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        backbone: nn.Module = models.efficientnet_v2_s(weights=weights)
        in_features: int = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        self.backbone = backbone
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
