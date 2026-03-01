from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from torch.utils.data import Dataset


class BaseDataset(ABC, Dataset):
    """Abstract base for all blood-cell datasets."""

    def __init__(self, root: Path, transform: Optional[Any] = None) -> None:
        self.root = Path(root)
        self.transform = transform

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]: ...

    @property
    @abstractmethod
    def class_to_idx(self) -> Dict[str, int]: ...

    @property
    @abstractmethod
    def targets(self) -> list[int]: ...
