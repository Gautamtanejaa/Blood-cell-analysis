from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn


class BaseModel(ABC, nn.Module):
    """Base class for all blood-cell models."""

    @abstractmethod
    def forward(self, x: torch.Tensor) -> Any: ...

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, path: Path, device: torch.device) -> None:
        state = torch.load(Path(path), map_location=device)
        self.load_state_dict(state)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
