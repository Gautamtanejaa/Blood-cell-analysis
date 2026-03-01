from __future__ import annotations

from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, _LRScheduler


def build_cosine_scheduler(
    optimizer: Optimizer,
    T_max: int,
    eta_min: float = 1e-6,
    warmup_epochs: int = 5,
) -> _LRScheduler:
    """
    CosineAnnealingLR optionally preceded by a linear warmup phase.

    Parameters
    ----------
    optimizer:
        Wrapped optimizer.
    T_max:
        Total cosine annealing epochs (excluding warmup).
    eta_min:
        Minimum learning rate at the end of cosine decay.
    warmup_epochs:
        Number of linear warm-up epochs. Set to 0 to skip.
    """
    if warmup_epochs > 0:
        warmup = LinearLR(
            optimizer,
            start_factor=1e-3,
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        cosine = CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)
        return SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_epochs],
        )
    return CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)
