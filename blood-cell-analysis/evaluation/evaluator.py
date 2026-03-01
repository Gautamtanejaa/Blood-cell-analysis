from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import label_binarize

from evaluation.metrics import ClassificationMetrics, compute_metrics


@dataclass
class ModelEvalResult:
    model_name: str
    y_true: List[int]
    y_pred: List[int]
    y_prob: np.ndarray          # shape (N, C) — softmax probabilities
    metrics: ClassificationMetrics
    roc_auc: float

    def to_flat_dict(self) -> Dict[str, float]:
        row = {"model": self.model_name}
        row.update(self.metrics.to_dict())
        row["roc_auc"] = round(self.roc_auc, 6)
        return row


def _run_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
) -> Tuple[List[int], List[int], np.ndarray]:
    """
    Run full-dataset inference.

    Returns
    -------
    y_true : List[int]
    y_pred : List[int]
    y_prob : np.ndarray  shape (N, num_classes)
    """
    model.eval()
    all_targets: List[int] = []
    all_preds: List[int] = []
    all_probs: List[np.ndarray] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with autocast(device_type=device.type, enabled=amp_enabled):
                logits: torch.Tensor = model(images)

            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = logits.argmax(dim=1).cpu().tolist()

            all_targets.extend(labels.cpu().tolist())
            all_preds.extend(preds)
            all_probs.append(probs)

    return all_targets, all_preds, np.concatenate(all_probs, axis=0)


def _compute_roc_auc(
    y_true: List[int],
    y_prob: np.ndarray,
    num_classes: int,
) -> float:
    """
    Macro-averaged one-vs-rest ROC-AUC.
    Falls back to NaN if a class has no positive samples in y_true.
    """
    y_bin = label_binarize(y_true, classes=list(range(num_classes)))
    try:
        return float(
            roc_auc_score(y_bin, y_prob, average="macro", multi_class="ovr")
        )
    except ValueError:
        return float("nan")


def evaluate_model(
    model: nn.Module,
    model_name: str,
    loader: DataLoader,
    num_classes: int,
    device: torch.device,
    amp_enabled: bool = True,
    metrics_average: str = "macro",
) -> ModelEvalResult:
    """
    Evaluate a single model on a DataLoader.

    Parameters
    ----------
    model:
        ``nn.Module`` already on ``device`` (or will be moved internally).
    model_name:
        Human-readable label used in reports.
    loader:
        DataLoader for the evaluation split.
    num_classes:
        Total number of classes.
    device:
        Target device.
    amp_enabled:
        Whether to use mixed precision during inference.
    metrics_average:
        Averaging strategy for Precision / Recall / F1.

    Returns
    -------
    ModelEvalResult
    """
    model = model.to(device)
    y_true, y_pred, y_prob = _run_inference(model, loader, device, amp_enabled)
    metrics = compute_metrics(y_true, y_pred, average=metrics_average)
    roc_auc = _compute_roc_auc(y_true, y_prob, num_classes)
    return ModelEvalResult(
        model_name=model_name,
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        metrics=metrics,
        roc_auc=roc_auc,
    )


def load_model_from_checkpoint(
    model: nn.Module,
    ckpt_path: str | Path,
    device: torch.device,
) -> nn.Module:
    """
    Load ``model_state_dict`` from a checkpoint saved by Trainer.

    Parameters
    ----------
    model:
        Uninitialised (or randomly initialised) ``nn.Module`` instance
        whose architecture matches the checkpoint.
    ckpt_path:
        Path to the ``.pt`` file saved by ``Trainer._maybe_save_best``.
    device:
        Device to map tensors to.

    Returns
    -------
    model with weights loaded, moved to ``device``, set to eval mode.
    """
    ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model
