"""
ONNX export utilities for YOLOv8 and classification models.

Requires: pip install ultralytics onnx onnxruntime
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class ONNXExportConfig:
    """
    Parameters controlling ONNX export.

    Parameters
    ----------
    opset:
        ONNX opset version.
    image_size:
        Spatial resolution used for the dummy input (H = W).
    batch_size:
        Batch size encoded in the exported graph.
        Set to 0 for a fully dynamic batch axis.
    dynamic_axes:
        If True, both the batch and spatial axes are dynamic.
    simplify:
        Run onnx-simplifier after export (requires ``onnxsim``).
    half:
        Export in FP16 (GPU only).
    """
    opset: int = 17
    image_size: int = 640
    batch_size: int = 1
    dynamic_axes: bool = True
    simplify: bool = False
    half: bool = False


# ---------------------------------------------------------------------------
# YOLOv8 ONNX export (via Ultralytics API)
# ---------------------------------------------------------------------------

def export_yolo_onnx(
    checkpoint: str | Path,
    save_path: Optional[str | Path] = None,
    cfg: Optional[ONNXExportConfig] = None,
) -> Path:
    """
    Export a YOLOv8 checkpoint to ONNX using the Ultralytics export API.

    Parameters
    ----------
    checkpoint:
        Path to ``best.pt`` produced by ``YOLOTrainer.fit()``.
    save_path:
        Destination ``.onnx`` file.  Defaults to ``{checkpoint_stem}.onnx``
        in the same directory as the checkpoint.
    cfg:
        Export configuration.  Defaults to ``ONNXExportConfig()``.

    Returns
    -------
    Path
        Absolute path to the exported ONNX file.
    """
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("pip install ultralytics") from exc

    if cfg is None:
        cfg = ONNXExportConfig()

    checkpoint = Path(checkpoint).resolve()
    if save_path is None:
        save_path = checkpoint.parent / (checkpoint.stem + ".onnx")
    save_path = Path(save_path).resolve()

    print(f"[ONNXExport] Loading  : {checkpoint}")
    model = YOLO(str(checkpoint))

    exported = model.export(
        format="onnx",
        imgsz=cfg.image_size,
        opset=cfg.opset,
        dynamic=cfg.dynamic_axes,
        simplify=cfg.simplify,
        half=cfg.half,
        batch=cfg.batch_size,
    )

    # Ultralytics writes the ONNX next to the checkpoint by default;
    # move it to save_path if the caller requested a different location.
    default_out = Path(str(exported))
    if default_out.resolve() != save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        default_out.rename(save_path)

    print(f"[ONNXExport] ONNX saved → {save_path}")
    _print_onnx_info(save_path)
    return save_path


# ---------------------------------------------------------------------------
# Classification model ONNX export (pure PyTorch)
# ---------------------------------------------------------------------------

def export_classifier_onnx(
    model: nn.Module,
    save_path: str | Path,
    cfg: Optional[ONNXExportConfig] = None,
    device: Optional[torch.device] = None,
) -> Path:
    """
    Export any ``nn.Module`` classification model to ONNX via ``torch.onnx.export``.

    Parameters
    ----------
    model:
        Trained ``nn.Module``.  Must be in eval mode.
    save_path:
        Destination ``.onnx`` file.
    cfg:
        Export configuration.
    device:
        Device for the dummy input tensor.

    Returns
    -------
    Path
        Absolute path to the exported ONNX file.
    """
    if cfg is None:
        cfg = ONNXExportConfig()

    save_path = Path(save_path).resolve()
    save_path.parent.mkdir(parents=True, exist_ok=True)

    device = device or torch.device("cpu")
    model = model.to(device).eval()

    bs = max(cfg.batch_size, 1)
    dummy = torch.randn(bs, 3, cfg.image_size, cfg.image_size, device=device)

    dynamic: dict = {}
    if cfg.dynamic_axes:
        dynamic = {
            "input":  {0: "batch_size"},
            "output": {0: "batch_size"},
        }

    if cfg.half:
        if device.type != "cuda":
            raise ValueError("FP16 export requires a CUDA device.")
        model = model.half()
        dummy = dummy.half()

    print(f"[ONNXExport] Exporting classifier → {save_path}")
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            str(save_path),
            opset_version=cfg.opset,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes=dynamic or None,
            do_constant_folding=True,
        )

    print(f"[ONNXExport] ONNX saved → {save_path}")
    _print_onnx_info(save_path)

    if cfg.simplify:
        _simplify_onnx(save_path)

    return save_path


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def verify_onnx(onnx_path: str | Path) -> bool:
    """
    Check that the exported ONNX model passes onnx.checker.

    Returns True on success, False if onnx is not installed.
    """
    try:
        import onnx
        model = onnx.load(str(onnx_path))
        onnx.checker.check_model(model)
        print(f"[ONNXExport] Model check PASSED: {onnx_path}")
        return True
    except ImportError:
        print("[ONNXExport] onnx not installed — skipping verification.")
        return False
    except Exception as e:
        print(f"[ONNXExport] Model check FAILED: {e}")
        return False


def _print_onnx_info(onnx_path: Path) -> None:
    """Print input/output shapes if onnx is available."""
    try:
        import onnx
        m = onnx.load(str(onnx_path))
        for inp in m.graph.input:
            shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
            print(f"[ONNXExport]   Input  '{inp.name}': {shape}")
        for out in m.graph.output:
            shape = [d.dim_value for d in out.type.tensor_type.shape.dim]
            print(f"[ONNXExport]   Output '{out.name}': {shape}")
    except ImportError:
        pass


def _simplify_onnx(onnx_path: Path) -> None:
    """Run onnxsim in-place if available."""
    try:
        import onnxsim
        import onnx
        model, ok = onnxsim.simplify(onnx.load(str(onnx_path)))
        if ok:
            onnx.save(model, str(onnx_path))
            print(f"[ONNXExport] Simplified model saved → {onnx_path}")
        else:
            print("[ONNXExport] onnxsim: simplification check failed — original kept.")
    except ImportError:
        print("[ONNXExport] onnxsim not installed — skipping simplification.")
