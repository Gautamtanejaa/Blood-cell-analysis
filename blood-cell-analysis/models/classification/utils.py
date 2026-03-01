from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


def freeze_backbone(model: nn.Module, unfreeze_last_n: int = 0) -> None:
    """Freeze all parameters except the last ``unfreeze_last_n`` children."""
    children = list(model.children())
    for child in children[: len(children) - unfreeze_last_n]:
        for param in child.parameters():
            param.requires_grad = False


def get_layer_output_sizes(model: nn.Module, input_size: tuple) -> Dict[str, torch.Size]:
    sizes: Dict[str, torch.Size] = {}
    hooks = []

    def _hook(name):
        def fn(_, __, output):
            sizes[name] = output.shape
        return fn

    for name, module in model.named_modules():
        hooks.append(module.register_forward_hook(_hook(name)))

    dummy = torch.zeros(1, *input_size)
    with torch.no_grad():
        model(dummy)
    for h in hooks:
        h.remove()
    return sizes
