from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def plot_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: List[str],
    save_path: Optional[str | Path] = None,
    normalize: bool = True,
    figsize: tuple = (10, 8),
    cmap: str = "Blues",
) -> np.ndarray:
    """
    Compute and plot a confusion matrix.

    Parameters
    ----------
    y_true:
        Ground-truth integer labels.
    y_pred:
        Predicted integer labels.
    class_names:
        Ordered list of class name strings.
    save_path:
        If provided, the figure is saved to this path (PNG).
    normalize:
        If True, rows are normalised to sum to 1 (recall per class).
    figsize:
        Matplotlib figure size.
    cmap:
        Matplotlib colormap name.

    Returns
    -------
    cm:
        The raw (un-normalised) confusion matrix as an ndarray.
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    display_cm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1) if normalize else cm

    fig, ax = plt.subplots(figsize=figsize)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=display_cm,
        display_labels=class_names,
    )
    disp.plot(ax=ax, colorbar=True, cmap=cmap, values_format=".2f" if normalize else "d")
    ax.set_title("Confusion Matrix" + (" (Normalised)" if normalize else ""))
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"[ConfusionMatrix] Saved → {save_path}")

    plt.close(fig)
    return cm
