from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn


@dataclass
class MultiTaskOutput:
    cls_logits: torch.Tensor
    det_logits: torch.Tensor | None = None


class MultiTaskHead(nn.Module):
    """Shared feature → classification + optional detection head."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        num_det_classes: int | None = None,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.cls_head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        self.det_head: nn.Module | None = None
        if num_det_classes is not None:
            self.det_head = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_det_classes),
            )

    def forward(self, features: torch.Tensor) -> MultiTaskOutput:
        cls_logits = self.cls_head(features)
        det_logits = self.det_head(features) if self.det_head is not None else None
        return MultiTaskOutput(cls_logits=cls_logits, det_logits=det_logits)
