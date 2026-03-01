from typing import Literal

import torch.nn as nn

from models.classification.resnet import ResNetClassifier
from models.classification.efficientnet import EfficientNetClassifier, EfficientNetV2SClassifier
from models.classification.convnext import ConvNeXtTinyClassifier


def build_classifier(
    arch: Literal[
        "resnet18", "resnet34", "resnet50",
        "efficientnet_b0", "efficientnet_b2",
        "efficientnet_v2_s",
        "convnext_tiny",
    ],
    num_classes: int,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    if arch.startswith("resnet"):
        return ResNetClassifier(arch=arch, num_classes=num_classes, pretrained=pretrained)
    if arch == "efficientnet_v2_s":
        return EfficientNetV2SClassifier(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
    if arch.startswith("efficientnet"):
        return EfficientNetClassifier(arch=arch, num_classes=num_classes, pretrained=pretrained)
    if arch == "convnext_tiny":
        return ConvNeXtTinyClassifier(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
    raise ValueError(f"Unknown classifier architecture: {arch}")


__all__ = [
    "ResNetClassifier",
    "EfficientNetClassifier",
    "EfficientNetV2SClassifier",
    "ConvNeXtTinyClassifier",
    "build_classifier",
]
