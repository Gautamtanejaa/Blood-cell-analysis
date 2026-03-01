from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from models.base import BaseModel


class FasterRCNNDetector(BaseModel):
    """Faster R-CNN with ResNet-50 FPN backbone for blood-cell detection."""

    def __init__(self, num_classes: int = 9, pretrained: bool = True) -> None:
        super().__init__()
        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
        self.model = fasterrcnn_resnet50_fpn(weights=weights)
        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    def forward(
        self,
        images: List[torch.Tensor],
        targets: List[Dict[str, torch.Tensor]] | None = None,
    ):
        return self.model(images, targets)
