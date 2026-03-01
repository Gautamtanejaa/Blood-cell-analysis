from models.detection.faster_rcnn import FasterRCNNDetector
from models.detection.yolo import YOLODetector
from typing import Literal
import torch.nn as nn


def build_detector(
    arch: Literal["faster_rcnn", "yolo"],
    num_classes: int,
    pretrained: bool = True,
) -> nn.Module:
    if arch == "faster_rcnn":
        return FasterRCNNDetector(num_classes=num_classes, pretrained=pretrained)
    if arch == "yolo":
        return YOLODetector(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unknown detector architecture: {arch}")


__all__ = ["FasterRCNNDetector", "YOLODetector", "build_detector"]
