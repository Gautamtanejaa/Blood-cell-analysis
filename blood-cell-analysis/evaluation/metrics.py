from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)


@dataclass(frozen=True)
class ClassificationMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float

    def to_dict(self, prefix: str = "") -> dict[str, float]:
        return {
            f"{prefix}accuracy": round(self.accuracy, 6),
            f"{prefix}precision": round(self.precision, 6),
            f"{prefix}recall": round(self.recall, 6),
            f"{prefix}f1": round(self.f1, 6),
        }

    def __str__(self) -> str:
        return (
            f"Acc={self.accuracy:.4f}  "
            f"Prec={self.precision:.4f}  "
            f"Rec={self.recall:.4f}  "
            f"F1={self.f1:.4f}"
        )


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    average: str = "macro",
    zero_division: int = 0,
) -> ClassificationMetrics:
    """
    Compute Accuracy, Precision, Recall and F1 from integer label sequences.

    Parameters
    ----------
    y_true:
        Ground-truth integer class labels.
    y_pred:
        Predicted integer class labels.
    average:
        Averaging strategy passed to sklearn — ``'macro'``, ``'weighted'``,
        ``'micro'``, or ``None`` (returns per-class arrays; scalar mean taken).
    zero_division:
        Value to return for ill-defined metrics (0 or 1).

    Returns
    -------
    ClassificationMetrics
    """
    y_true_np = np.asarray(y_true)
    y_pred_np = np.asarray(y_pred)

    acc = float(accuracy_score(y_true_np, y_pred_np))

    prec = precision_score(
        y_true_np, y_pred_np, average=average, zero_division=zero_division
    )
    rec = recall_score(
        y_true_np, y_pred_np, average=average, zero_division=zero_division
    )
    f1 = f1_score(
        y_true_np, y_pred_np, average=average, zero_division=zero_division
    )

    # If average=None, take mean over classes
    def _scalar(v) -> float:
        return float(np.mean(v)) if isinstance(v, np.ndarray) else float(v)

    return ClassificationMetrics(
        accuracy=acc,
        precision=_scalar(prec),
        recall=_scalar(rec),
        f1=_scalar(f1),
    )
