from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from models.base import BaseModel


class ConvNeXtTinyClassifier(BaseModel):
    """
    ConvNeXt-Tiny classifier for blood-cell classification.

    Entire network is fine-tuned (no layer freezing).
    A Dropout layer is injected before the final Linear head.

    Parameters
    ----------
    num_classes:
        Number of output classes.
    pretrained:
        Load ``ConvNeXt_Tiny_Weights.DEFAULT`` (ImageNet-1k) when True.
    dropout:
        Dropout probability applied before the classification linear layer.
    """

    def __init__(
        self,
        num_classes: int = 8,
        pretrained: bool = True,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        backbone: nn.Module = models.convnext_tiny(weights=weights)

        # ConvNeXt classifier: Sequential(LayerNorm2d, Flatten, Linear)
        # Replace Linear while keeping LayerNorm2d + Flatten intact
        in_features: int = backbone.classifier[2].in_features
        backbone.classifier[2] = nn.Sequential(
            nn.Dropout(p=dropout, inplace=False),
            nn.Linear(in_features, num_classes),
        )
        self.backbone = backbone
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
