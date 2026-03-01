from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


@dataclass
class PerClassMetrics:
    """Per-class precision, recall, F1."""
    class_idx: int
    class_name: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass
class ConfusionPair:
    """A (true_class, predicted_class) pair with error count."""
    true_class: int
    pred_class: int
    true_name: str
    pred_name: str
    count: int


@dataclass
class ErrorAnalysisResult:
    """Complete error analysis output."""
    per_class_metrics: List[PerClassMetrics]
    confusion_pairs: List[ConfusionPair]
    misclassified_indices: List[int]
    total_errors: int
    accuracy: float


def compute_per_class_f1(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: List[str],
) -> List[PerClassMetrics]:
    """
    Compute per-class Precision, Recall, F1 and support.

    Parameters
    ----------
    y_true:
        Ground-truth integer labels.
    y_pred:
        Predicted integer labels.
    class_names:
        Ordered class name strings.

    Returns
    -------
    List[PerClassMetrics]
        One entry per class, sorted by class index.
    """
    y_true_np = np.asarray(y_true)
    y_pred_np = np.asarray(y_pred)
    num_classes = len(class_names)

    # Per-class F1 (returns array of length num_classes)
    f1_per_class = f1_score(
        y_true_np, y_pred_np, labels=list(range(num_classes)), average=None, zero_division=0
    )

    results: List[PerClassMetrics] = []
    for cls in range(num_classes):
        mask_true = y_true_np == cls
        mask_pred = y_pred_np == cls
        tp = np.sum(mask_true & mask_pred)
        fp = np.sum(~mask_true & mask_pred)
        fn = np.sum(mask_true & ~mask_pred)
        support = int(np.sum(mask_true))

        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)

        results.append(
            PerClassMetrics(
                class_idx=cls,
                class_name=class_names[cls],
                precision=float(prec),
                recall=float(rec),
                f1=float(f1_per_class[cls]),
                support=support,
            )
        )
    return results


def find_most_confused_pairs(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: List[str],
    top_k: int = 10,
) -> List[ConfusionPair]:
    """
    Identify the top-K most confused (true_class, pred_class) pairs.

    Diagonal (correct predictions) are excluded.

    Parameters
    ----------
    y_true:
        Ground-truth integer labels.
    y_pred:
        Predicted integer labels.
    class_names:
        Ordered class name strings.
    top_k:
        Number of pairs to return.

    Returns
    -------
    List[ConfusionPair]
        Sorted descending by error count.
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    pairs: List[ConfusionPair] = []

    for true_cls in range(cm.shape[0]):
        for pred_cls in range(cm.shape[1]):
            if true_cls == pred_cls:
                continue
            count = int(cm[true_cls, pred_cls])
            if count > 0:
                pairs.append(
                    ConfusionPair(
                        true_class=true_cls,
                        pred_class=pred_cls,
                        true_name=class_names[true_cls],
                        pred_name=class_names[pred_cls],
                        count=count,
                    )
                )

    pairs.sort(key=lambda p: p.count, reverse=True)
    return pairs[:top_k]


def find_misclassified_indices(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> List[int]:
    """
    Return indices where ``y_true[i] != y_pred[i]``.

    Parameters
    ----------
    y_true:
        Ground-truth integer labels.
    y_pred:
        Predicted integer labels.

    Returns
    -------
    List[int]
        Indices of misclassified samples.
    """
    y_true_np = np.asarray(y_true)
    y_pred_np = np.asarray(y_pred)
    return np.where(y_true_np != y_pred_np)[0].tolist()


def analyze_errors(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: List[str],
    top_k_pairs: int = 10,
) -> ErrorAnalysisResult:
    """
    Full error analysis: per-class metrics, confusion pairs, misclassified indices.

    Parameters
    ----------
    y_true:
        Ground-truth integer labels.
    y_pred:
        Predicted integer labels.
    class_names:
        Ordered class name strings.
    top_k_pairs:
        Number of most-confused pairs to return.

    Returns
    -------
    ErrorAnalysisResult
    """
    per_class = compute_per_class_f1(y_true, y_pred, class_names)
    pairs = find_most_confused_pairs(y_true, y_pred, class_names, top_k=top_k_pairs)
    misclassified = find_misclassified_indices(y_true, y_pred)
    total_errors = len(misclassified)
    accuracy = 1.0 - (total_errors / max(len(y_true), 1))

    return ErrorAnalysisResult(
        per_class_metrics=per_class,
        confusion_pairs=pairs,
        misclassified_indices=misclassified,
        total_errors=total_errors,
        accuracy=accuracy,
    )
