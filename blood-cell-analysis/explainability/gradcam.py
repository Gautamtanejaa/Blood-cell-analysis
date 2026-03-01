from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Layer auto-detection
# ---------------------------------------------------------------------------

def _last_conv_layer(module: nn.Module) -> nn.Module:
    """
    Recursively walk ``module`` and return the last ``nn.Conv2d`` found.

    Works for both EfficientNet and ConvNeXt because both have a
    ``backbone.features`` sub-tree whose deepest Conv2d is the correct
    Grad-CAM target.
    """
    last: Optional[nn.Module] = None
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            last = m
    if last is None:
        raise ValueError(
            f"No nn.Conv2d found inside {type(module).__name__}. "
            "Pass 'target_layer' explicitly."
        )
    return last


def resolve_target_layer(
    model: nn.Module,
    target_layer: Optional[nn.Module] = None,
) -> nn.Module:
    """
    Return ``target_layer`` if provided, otherwise auto-detect the last
    Conv2d inside ``model.backbone.features`` (EfficientNet / ConvNeXt).

    Falls back to scanning the entire model if ``backbone.features`` does
    not exist.
    """
    if target_layer is not None:
        return target_layer

    feature_trunk = getattr(getattr(model, "backbone", model), "features", None)
    search_root = feature_trunk if feature_trunk is not None else model
    return _last_conv_layer(search_root)


# ---------------------------------------------------------------------------
# Grad-CAM engine
# ---------------------------------------------------------------------------

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM).

    Selvaraju et al., 2017 — https://arxiv.org/abs/1610.02391

    Supports batch inference.  The object registers forward/backward hooks
    on instantiation and removes them on ``__del__`` or via ``remove_hooks()``.

    Parameters
    ----------
    model:
        Trained ``nn.Module`` in eval mode.
    target_layer:
        Layer to hook.  If ``None``, auto-detected as the last Conv2d in
        ``model.backbone.features``.
    device:
        Torch device for inference.

    Examples
    --------
    >>> cam = GradCAM(model, device=device)
    >>> heatmaps, preds = cam(images)          # images: (N,3,H,W) tensor
    >>> cam.remove_hooks()
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[nn.Module] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device or next(model.parameters()).device
        self.model = model.to(self.device).eval()
        self.target_layer = resolve_target_layer(model, target_layer)

        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

        self._fwd_hook = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = self.target_layer.register_full_backward_hook(self._save_gradient)

    # ------------------------------------------------------------------
    # Hook callbacks
    # ------------------------------------------------------------------

    def _save_activation(
        self,
        _module: nn.Module,
        _input: Tuple,
        output: torch.Tensor,
    ) -> None:
        self._activations = output.detach()

    def _save_gradient(
        self,
        _module: nn.Module,
        _grad_input: Tuple,
        grad_output: Tuple,
    ) -> None:
        self._gradients = grad_output[0].detach()

    # ------------------------------------------------------------------
    # Core
    # ------------------------------------------------------------------

    def _compute_cam(
        self,
        activations: torch.Tensor,
        gradients: torch.Tensor,
        target_size: Tuple[int, int],
    ) -> np.ndarray:
        """
        Compute normalised Grad-CAM heatmaps for a batch.

        Parameters
        ----------
        activations:
            Feature maps — shape ``(N, C, h, w)``.
        gradients:
            Gradients of the score w.r.t. activations — shape ``(N, C, h, w)``.
        target_size:
            ``(H, W)`` of the original input image.

        Returns
        -------
        np.ndarray, shape ``(N, H, W)``, dtype float32, values in [0, 1].
        """
        # Global average pool gradients → weights (N, C)
        weights = gradients.mean(dim=(2, 3), keepdim=True)          # (N, C, 1, 1)
        cam = (weights * activations).sum(dim=1, keepdim=True)       # (N, 1, h, w)
        cam = F.relu(cam)

        # Upsample to input resolution
        cam = F.interpolate(
            cam, size=target_size, mode="bilinear", align_corners=False
        )                                                              # (N, 1, H, W)
        cam = cam.squeeze(1).cpu().numpy()                            # (N, H, W)

        # Per-image min-max normalisation
        mins = cam.min(axis=(1, 2), keepdims=True)
        maxs = cam.max(axis=(1, 2), keepdims=True)
        cam = (cam - mins) / np.clip(maxs - mins, a_min=1e-8, a_max=None)
        return cam.astype(np.float32)

    def __call__(
        self,
        images: torch.Tensor,
        class_indices: Optional[List[Optional[int]]] = None,
    ) -> Tuple[np.ndarray, List[int]]:
        """
        Generate Grad-CAM heatmaps for a batch of images.

        Parameters
        ----------
        images:
            Float tensor of shape ``(N, 3, H, W)``.  Must be on ``self.device``
            or will be moved automatically.
        class_indices:
            Target class index per image.  ``None`` entries (or passing ``None``
            for the whole list) default to the argmax (top predicted class).

        Returns
        -------
        heatmaps : np.ndarray
            Shape ``(N, H, W)``, float32, values in [0, 1].
        predicted_classes : List[int]
            Predicted class index for each image.
        """
        images = images.to(self.device)
        N, _, H, W = images.shape

        if class_indices is None:
            class_indices = [None] * N

        # Forward pass (retain graph for backward)
        images.requires_grad_(False)
        logits: torch.Tensor = self.model(images)           # (N, num_classes)
        predicted = logits.argmax(dim=1).cpu().tolist()

        # Resolve per-image target classes
        targets = [
            cls if cls is not None else predicted[i]
            for i, cls in enumerate(class_indices)
        ]

        # Build one-hot score mask and backward
        one_hot = torch.zeros_like(logits)
        for i, t in enumerate(targets):
            one_hot[i, t] = 1.0

        self.model.zero_grad()
        logits.backward(gradient=one_hot, retain_graph=False)

        assert self._activations is not None, "Forward hook did not fire."
        assert self._gradients is not None,   "Backward hook did not fire."

        heatmaps = self._compute_cam(
            self._activations, self._gradients, target_size=(H, W)
        )
        return heatmaps, predicted

    # ------------------------------------------------------------------
    # Context manager / cleanup
    # ------------------------------------------------------------------

    def remove_hooks(self) -> None:
        self._fwd_hook.remove()
        self._bwd_hook.remove()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *_) -> None:
        self.remove_hooks()

    def __del__(self) -> None:
        try:
            self.remove_hooks()
        except Exception:
            pass
