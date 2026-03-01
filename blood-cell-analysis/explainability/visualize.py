from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import matplotlib
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image


matplotlib.use("Agg")   # non-interactive backend — safe for servers


# ---------------------------------------------------------------------------
# Tensor / PIL helpers
# ---------------------------------------------------------------------------

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _denormalize(tensor: torch.Tensor) -> np.ndarray:
    """
    Reverse ImageNet normalisation and return an uint8 HWC numpy array.

    Parameters
    ----------
    tensor:
        Float tensor of shape ``(3, H, W)`` with ImageNet normalisation.
    """
    img = tensor.cpu().float().numpy().transpose(1, 2, 0)   # HWC
    img = img * _IMAGENET_STD + _IMAGENET_MEAN
    img = np.clip(img, 0.0, 1.0)
    return (img * 255).astype(np.uint8)


def _heatmap_to_rgba(heatmap: np.ndarray, colormap: str = "jet") -> np.ndarray:
    """
    Map a normalised float32 ``(H, W)`` heatmap to an RGBA uint8 array.
    """
    cmap = cm.get_cmap(colormap)
    rgba = cmap(heatmap)                            # (H, W, 4) float in [0,1]
    return (rgba * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Single-image overlay
# ---------------------------------------------------------------------------

def overlay_heatmap(
    image: Union[torch.Tensor, np.ndarray],
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: str = "jet",
) -> np.ndarray:
    """
    Blend a Grad-CAM heatmap over an image.

    Parameters
    ----------
    image:
        Either a ``(3, H, W)`` float tensor (ImageNet-normalised) **or**
        an ``(H, W, 3)`` uint8 numpy array.
    heatmap:
        ``(H, W)`` float32 array with values in [0, 1].
    alpha:
        Heatmap opacity (0 = invisible, 1 = opaque).
    colormap:
        Matplotlib colormap name applied to the heatmap.

    Returns
    -------
    np.ndarray
        ``(H, W, 3)`` uint8 blended image.
    """
    if isinstance(image, torch.Tensor):
        img_np = _denormalize(image)
    else:
        img_np = np.asarray(image, dtype=np.uint8)

    rgba = _heatmap_to_rgba(heatmap, colormap)
    overlay = (
        (1 - alpha) * img_np.astype(np.float32)
        + alpha * rgba[..., :3].astype(np.float32)
    )
    return np.clip(overlay, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Save single overlay
# ---------------------------------------------------------------------------

def save_gradcam_overlay(
    image: Union[torch.Tensor, np.ndarray],
    heatmap: np.ndarray,
    save_path: Union[str, Path],
    class_name: Optional[str] = None,
    alpha: float = 0.45,
    colormap: str = "jet",
    dpi: int = 300,
    figsize: Tuple[float, float] = (6, 6),
) -> None:
    """
    Save a single Grad-CAM overlay as a high-resolution PNG.

    Parameters
    ----------
    image:
        Input image — ``(3, H, W)`` tensor or ``(H, W, 3)`` uint8 array.
    heatmap:
        ``(H, W)`` float32 values in [0, 1].
    save_path:
        Destination file path (PNG recommended).
    class_name:
        Optional title string shown above the image.
    alpha:
        Heatmap opacity.
    colormap:
        Matplotlib colormap.
    dpi:
        Output DPI (300 → print quality).
    figsize:
        Figure size in inches.
    """
    blended = overlay_heatmap(image, heatmap, alpha=alpha, colormap=colormap)

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.imshow(blended)
    ax.axis("off")
    if class_name:
        ax.set_title(class_name, fontsize=12, pad=6)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Batch save
# ---------------------------------------------------------------------------

def save_gradcam_batch(
    images: torch.Tensor,
    heatmaps: np.ndarray,
    save_dir: Union[str, Path],
    predicted_classes: Optional[List[int]] = None,
    class_names: Optional[List[str]] = None,
    prefix: str = "gradcam",
    alpha: float = 0.45,
    colormap: str = "jet",
    dpi: int = 300,
    figsize: Tuple[float, float] = (6, 6),
) -> List[Path]:
    """
    Save Grad-CAM overlays for an entire batch.

    Parameters
    ----------
    images:
        Float tensor ``(N, 3, H, W)`` with ImageNet normalisation.
    heatmaps:
        ``(N, H, W)`` float32 array from ``GradCAM.__call__``.
    save_dir:
        Directory where individual PNG files are written.
    predicted_classes:
        List of predicted class indices (length N).
    class_names:
        Ordered class name strings; used to annotate titles.
    prefix:
        Filename prefix — files are named ``{prefix}_{i:04d}.png``.
    alpha / colormap / dpi / figsize:
        Forwarded to ``save_gradcam_overlay``.

    Returns
    -------
    List[Path]
        Paths of the saved files in order.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    N = images.shape[0]
    saved_paths: List[Path] = []

    for i in range(N):
        title: Optional[str] = None
        if predicted_classes is not None:
            cls_idx = predicted_classes[i]
            title = (
                class_names[cls_idx]
                if class_names is not None and cls_idx < len(class_names)
                else f"class_{cls_idx}"
            )

        out_path = save_dir / f"{prefix}_{i:04d}.png"
        save_gradcam_overlay(
            image=images[i],
            heatmap=heatmaps[i],
            save_path=out_path,
            class_name=title,
            alpha=alpha,
            colormap=colormap,
            dpi=dpi,
            figsize=figsize,
        )
        saved_paths.append(out_path)

    print(f"[GradCAM] Saved {N} overlay(s) → {save_dir}")
    return saved_paths


# ---------------------------------------------------------------------------
# Side-by-side panel (original | heatmap | overlay)
# ---------------------------------------------------------------------------

def save_gradcam_panel(
    images: torch.Tensor,
    heatmaps: np.ndarray,
    save_dir: Union[str, Path],
    predicted_classes: Optional[List[int]] = None,
    class_names: Optional[List[str]] = None,
    prefix: str = "panel",
    alpha: float = 0.45,
    colormap: str = "jet",
    dpi: int = 300,
) -> List[Path]:
    """
    Save a three-panel figure (original | heatmap | overlay) per image.

    Parameters are identical to ``save_gradcam_batch``.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    cmap_obj = cm.get_cmap(colormap)
    N = images.shape[0]
    saved_paths: List[Path] = []

    for i in range(N):
        img_np   = _denormalize(images[i])
        heat_np  = heatmaps[i]
        blended  = overlay_heatmap(images[i], heat_np, alpha=alpha, colormap=colormap)
        heat_rgb = (cmap_obj(heat_np)[..., :3] * 255).astype(np.uint8)

        title: str = ""
        if predicted_classes is not None:
            cls_idx = predicted_classes[i]
            title = (
                class_names[cls_idx]
                if class_names is not None and cls_idx < len(class_names)
                else f"class_{cls_idx}"
            )

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, panel, label in zip(
            axes,
            [img_np, heat_rgb, blended],
            ["Original", "Grad-CAM", f"Overlay ({title})"],
        ):
            ax.imshow(panel)
            ax.set_title(label, fontsize=11)
            ax.axis("off")

        plt.tight_layout()
        out_path = save_dir / f"{prefix}_{i:04d}.png"
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(out_path)

    print(f"[GradCAM] Saved {N} panel(s) → {save_dir}")
    return saved_paths
