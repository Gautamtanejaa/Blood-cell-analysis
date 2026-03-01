from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from models.base import BaseModel


class YOLODetector(BaseModel):
    """
    Thin wrapper around Ultralytics YOLOv8 for blood-cell detection.
    Requires: pip install ultralytics
    """

    def __init__(self, num_classes: int = 8, pretrained: bool = True) -> None:
        super().__init__()
        try:
            from ultralytics import YOLO as _YOLO
        except ImportError as exc:
            raise ImportError("Install ultralytics: pip install ultralytics") from exc

        weights = "yolov8n.pt" if pretrained else "yolov8n.yaml"
        self._yolo = _YOLO(weights)
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> List[Dict[str, torch.Tensor]]:
        return self._yolo(x)

    def train_model(self, data_yaml: str, epochs: int = 50, imgsz: int = 640) -> None:
        self._yolo.train(data=data_yaml, epochs=epochs, imgsz=imgsz)
