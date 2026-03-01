from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, WeightedRandomSampler

from datasets.base_dataset import BaseDataset
from datasets.transforms import (
    AugmentationConfig,
    build_train_transforms,
    build_val_transforms,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _discover_samples(root: Path) -> Tuple[List[Path], List[str], Dict[str, int]]:
    """
    Walk ``root`` expecting layout::

        root/
          class_a/img1.jpg
          class_b/img2.png
          ...

    Returns (image_paths, string_labels, class_to_idx).
    """
    supported = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    if not classes:
        raise ValueError(f"No class sub-directories found under {root}")
    class_to_idx: Dict[str, int] = {cls: i for i, cls in enumerate(classes)}

    paths: List[Path] = []
    labels: List[str] = []
    for cls in classes:
        for img_path in sorted((root / cls).iterdir()):
            if img_path.suffix.lower() in supported:
                paths.append(img_path)
                labels.append(cls)
    return paths, labels, class_to_idx


def _split_indices(
    labels: List[str],
    val_fraction: float,
    seed: int,
) -> Tuple[List[int], List[int]]:
    """Stratified train/val split."""
    rng = np.random.default_rng(seed)
    label_arr = np.array(labels)
    train_idx: List[int] = []
    val_idx: List[int] = []
    for cls in np.unique(label_arr):
        cls_indices = np.where(label_arr == cls)[0]
        rng.shuffle(cls_indices)
        n_val = max(1, int(len(cls_indices) * val_fraction))
        val_idx.extend(cls_indices[:n_val].tolist())
        train_idx.extend(cls_indices[n_val:].tolist())
    return train_idx, val_idx


class BloodCellDataset(BaseDataset):
    """
    Blood-cell classification dataset with weighted sampling support.

    Parameters
    ----------
    root:
        Path to dataset root (contains one sub-directory per class).
    indices:
        Subset indices into the full sample list (used for train/val splits).
    transform:
        Callable applied to each PIL image.
    """

    def __init__(
        self,
        root: Path,
        indices: List[int],
        transform: Optional[Callable] = None,
    ) -> None:
        super().__init__(root, transform)
        all_paths, all_labels, self._class_to_idx = _discover_samples(Path(root))
        self._paths: List[Path] = [all_paths[i] for i in indices]
        self._labels: List[str] = [all_labels[i] for i in indices]
        self._targets: List[int] = [self._class_to_idx[l] for l in self._labels]

    # ------------------------------------------------------------------
    # BaseDataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        img = Image.open(self._paths[index]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self._targets[index]

    @property
    def class_to_idx(self) -> Dict[str, int]:
        return self._class_to_idx

    @property
    def targets(self) -> List[int]:
        return self._targets

    # ------------------------------------------------------------------
    # Weighted sampler (inverse-frequency)
    # ------------------------------------------------------------------

    def get_weighted_sampler(self) -> WeightedRandomSampler:
        counts = Counter(self._targets)
        total = len(self._targets)
        weights = [total / counts[t] for t in self._targets]
        return WeightedRandomSampler(
            weights=weights,
            num_samples=total,
            replacement=True,
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_dataloaders(
    root: str | Path,
    val_fraction: float = 0.2,
    seed: int = 42,
    batch_size: int = 32,
    num_workers: int = 4,
    aug_config: Optional[AugmentationConfig] = None,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Build train and validation ``DataLoader`` objects.

    Parameters
    ----------
    root:
        Dataset root directory.
    val_fraction:
        Fraction of each class used for validation.
    seed:
        Global RNG seed for full reproducibility.
    batch_size:
        Samples per batch.
    num_workers:
        Dataloader worker processes.
    aug_config:
        Augmentation / normalisation settings.
    pin_memory:
        Pin memory for faster GPU transfer.

    Returns
    -------
    (train_loader, val_loader)
    """
    set_seed(seed)

    if aug_config is None:
        aug_config = AugmentationConfig()

    root = Path(root)
    all_paths, all_labels, _ = _discover_samples(root)
    train_idx, val_idx = _split_indices(all_labels, val_fraction, seed)

    train_dataset = BloodCellDataset(
        root=root,
        indices=train_idx,
        transform=build_train_transforms(aug_config),
    )
    val_dataset = BloodCellDataset(
        root=root,
        indices=val_idx,
        transform=build_val_transforms(aug_config),
    )

    train_sampler = train_dataset.get_weighted_sampler()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )

    return train_loader, val_loader
