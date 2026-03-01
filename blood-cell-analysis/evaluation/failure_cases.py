from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image


_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _denormalize_tensor(tensor: torch.Tensor) -> np.ndarray:
    """
    Reverse ImageNet normalisation and return uint8 HWC numpy array.

    Parameters
    ----------
    tensor:
        Float tensor of shape ``(3, H, W)`` with ImageNet normalisation.
    """
    img = tensor.cpu().float().numpy().transpose(1, 2, 0)
    img = img * _IMAGENET_STD + _IMAGENET_MEAN
    img = np.clip(img, 0.0, 1.0)
    return (img * 255).astype(np.uint8)


def save_misclassified_images(
    images: torch.Tensor,
    y_true: Sequence[int],
    y_pred: Sequence[int],
    misclassified_indices: List[int],
    class_names: List[str],
    save_dir: Union[str, Path],
    prefix: str = "failure",
    max_images: Optional[int] = None,
    figsize: tuple = (8, 6),
    dpi: int = 150,
) -> List[Path]:
    """
    Save individual misclassified images with ground-truth and predicted labels.

    Parameters
    ----------
    images:
        Float tensor ``(N, 3, H, W)`` with ImageNet normalisation.
    y_true:
        Ground-truth integer labels (length N).
    y_pred:
        Predicted integer labels (length N).
    misclassified_indices:
        Indices into ``images`` / ``y_true`` / ``y_pred`` where predictions
        were incorrect.
    class_names:
        Ordered class name strings.
    save_dir:
        Directory where individual PNG files are written.
    prefix:
        Filename prefix — files are named ``{prefix}_{idx:04d}.png``.
    max_images:
        If provided, only save the first ``max_images`` failures.
    figsize:
        Matplotlib figure size.
    dpi:
        Output DPI.

    Returns
    -------
    List[Path]
        Paths of the saved files in order.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    subset = misclassified_indices[:max_images] if max_images else misclassified_indices
    saved_paths: List[Path] = []

    for idx in subset:
        img_np = _denormalize_tensor(images[idx])
        true_cls = y_true[idx]
        pred_cls = y_pred[idx]
        true_name = class_names[true_cls]
        pred_name = class_names[pred_cls]

        fig, ax = plt.subplots(1, 1, figsize=figsize)
        ax.imshow(img_np)
        ax.axis("off")
        ax.set_title(
            f"True: {true_name} | Predicted: {pred_name}",
            fontsize=11,
            color="red",
            weight="bold",
        )

        out_path = save_dir / f"{prefix}_{idx:04d}.png"
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(out_path)

    print(f"[FailureCases] Saved {len(saved_paths)} misclassified image(s) → {save_dir}")
    return saved_paths


def save_failure_grid(
    images: torch.Tensor,
    y_true: Sequence[int],
    y_pred: Sequence[int],
    misclassified_indices: List[int],
    class_names: List[str],
    save_path: Union[str, Path],
    max_images: int = 16,
    grid_cols: int = 4,
    figsize: tuple = (16, 12),
    dpi: int = 150,
) -> Path:
    """
    Save a grid of misclassified images in a single figure.

    Parameters
    ----------
    images:
        Float tensor ``(N, 3, H, W)`` with ImageNet normalisation.
    y_true / y_pred / misclassified_indices / class_names:
        Same as ``save_misclassified_images``.
    save_path:
        Destination file path (PNG).
    max_images:
        Maximum number of failures to show in the grid.
    grid_cols:
        Number of columns in the grid.
    figsize:
        Matplotlib figure size.
    dpi:
        Output DPI.

    Returns
    -------
    Path
        Path to the saved grid figure.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    subset = misclassified_indices[:max_images]
    n = len(subset)
    if n == 0:
        print("[FailureCases] No misclassified images to display.")
        return save_path

    grid_rows = (n + grid_cols - 1) // grid_cols
    fig, axes = plt.subplots(grid_rows, grid_cols, figsize=figsize)
    axes = np.atleast_2d(axes).flatten()

    for i, idx in enumerate(subset):
        img_np = _denormalize_tensor(images[idx])
        true_cls = y_true[idx]
        pred_cls = y_pred[idx]
        true_name = class_names[true_cls]
        pred_name = class_names[pred_cls]

        axes[i].imshow(img_np)
        axes[i].axis("off")
        axes[i].set_title(
            f"T: {true_name}\nP: {pred_name}",
            fontsize=9,
            color="red",
        )

    for j in range(n, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[FailureCases] Saved grid ({n} images) → {save_path}")
    return save_path


def save_failure_metadata(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    misclassified_indices: List[int],
    class_names: List[str],
    save_path: Union[str, Path],
) -> None:
    """
    Save a JSON file listing all misclassified samples with their true/pred labels.

    Parameters
    ----------
    y_true / y_pred / misclassified_indices / class_names:
        Same as ``save_misclassified_images``.
    save_path:
        Destination JSON file path.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    for idx in misclassified_indices:
        true_cls = y_true[idx]
        pred_cls = y_pred[idx]
        records.append(
            {
                "index": int(idx),
                "true_class": int(true_cls),
                "true_name": class_names[true_cls],
                "pred_class": int(pred_cls),
                "pred_name": class_names[pred_cls],
            }
        )

    with save_path.open("w") as f:
        json.dump(records, f, indent=2)

    print(f"[FailureCases] Saved metadata ({len(records)} samples) → {save_path}")
