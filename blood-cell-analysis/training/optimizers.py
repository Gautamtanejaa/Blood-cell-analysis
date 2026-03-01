from __future__ import annotations

from typing import Iterator, List

import torch
import torch.nn as nn
from torch.optim import AdamW, SGD, Optimizer


def build_optimizer(
    name: str,
    params: Iterator[nn.Parameter],
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    momentum: float = 0.9,
) -> Optimizer:
    if name == "adamw":
        return AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=True)
    raise ValueError(f"Unknown optimizer: {name}. Choose from adamw | sgd")


def get_layer_wise_params(
    model: nn.Module,
    backbone_lr_multiplier: float = 0.1,
    base_lr: float = 1e-3,
) -> List[dict]:
    """Assign lower LR to backbone layers, higher LR to head layers."""
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "backbone" in name or "features" in name:
            backbone_params.append(param)
        else:
            head_params.append(param)
    return [
        {"params": backbone_params, "lr": base_lr * backbone_lr_multiplier},
        {"params": head_params, "lr": base_lr},
    ]
