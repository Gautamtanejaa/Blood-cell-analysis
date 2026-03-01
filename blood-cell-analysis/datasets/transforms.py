from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import torchvision.transforms as T
import torchvision.transforms.functional as TF


@dataclass
class AugmentationConfig:
    image_size: Tuple[int, int] = (224, 224)
    rotation_degrees: float = 20.0
    brightness: float = 0.2
    contrast: float = 0.2
    saturation: float = 0.2
    hue: float = 0.05
    horizontal_flip_prob: float = 0.5
    vertical_flip_prob: float = 0.5
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def build_train_transforms(cfg: AugmentationConfig) -> T.Compose:
    return T.Compose(
        [
            T.Resize(cfg.image_size),
            T.RandomHorizontalFlip(p=cfg.horizontal_flip_prob),
            T.RandomVerticalFlip(p=cfg.vertical_flip_prob),
            T.RandomRotation(degrees=cfg.rotation_degrees),
            T.ColorJitter(
                brightness=cfg.brightness,
                contrast=cfg.contrast,
                saturation=cfg.saturation,
                hue=cfg.hue,
            ),
            T.ToTensor(),
            T.Normalize(mean=list(cfg.mean), std=list(cfg.std)),
        ]
    )


def build_val_transforms(cfg: AugmentationConfig) -> T.Compose:
    return T.Compose(
        [
            T.Resize(cfg.image_size),
            T.ToTensor(),
            T.Normalize(mean=list(cfg.mean), std=list(cfg.std)),
        ]
    )


def build_inference_transforms(cfg: AugmentationConfig) -> T.Compose:
    return build_val_transforms(cfg)
