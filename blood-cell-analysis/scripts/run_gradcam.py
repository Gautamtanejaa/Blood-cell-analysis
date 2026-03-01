"""
Generate Grad-CAM heatmaps for a trained EfficientNet or ConvNeXt model.

Usage
-----
# Batch over entire val split — saves overlay PNGs + side-by-side panels:
python scripts/run_gradcam.py \
    --data_root     data/raw \
    --ckpt          experiments/run_convnext/checkpoints/best_convnext.pt \
    --arch          convnext_tiny \
    --num_classes   8 \
    --out_dir       experiments/gradcam_convnext \
    --batch_size    16 \
    --max_batches   5

# Target a specific class index instead of argmax:
python scripts/run_gradcam.py \
    --data_root data/raw \
    --ckpt      experiments/run_001/checkpoints/best_model.pt \
    --arch      efficientnet_v2_s \
    --num_classes 8 \
    --target_class 2
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import torch

from datasets.blood_cell_dataset import build_dataloaders, set_seed
from datasets.transforms import AugmentationConfig
from evaluation.evaluator import load_model_from_checkpoint
from explainability.gradcam import GradCAM
from explainability.visualize import save_gradcam_batch, save_gradcam_panel
from models.classification import build_classifier


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Grad-CAM on blood-cell images")

    p.add_argument("--data_root",    type=str,  required=True)
    p.add_argument("--ckpt",         type=str,  required=True,
                   help="Path to best_model.pt checkpoint")
    p.add_argument("--arch",         type=str,  required=True,
                   choices=["resnet18", "resnet34", "resnet50",
                             "efficientnet_b0", "efficientnet_b2",
                             "efficientnet_v2_s", "convnext_tiny"])
    p.add_argument("--num_classes",  type=int,  default=8)
    p.add_argument("--dropout",      type=float, default=0.3)
    p.add_argument("--image_size",   type=int,  default=224)
    p.add_argument("--val_fraction", type=float, default=0.2)
    p.add_argument("--batch_size",   type=int,  default=16)
    p.add_argument("--num_workers",  type=int,  default=4)
    p.add_argument("--max_batches",  type=int,  default=None,
                   help="Stop after this many batches (None = full val set)")
    p.add_argument("--target_class", type=int,  default=None,
                   help="Fixed class index for all images; defaults to argmax")
    p.add_argument("--alpha",        type=float, default=0.45,
                   help="Heatmap overlay opacity")
    p.add_argument("--colormap",     type=str,  default="jet")
    p.add_argument("--dpi",          type=int,  default=300)
    p.add_argument("--out_dir",      type=str,  default="experiments/gradcam")
    p.add_argument("--panels",       action="store_true",
                   help="Also save 3-panel figures (original | heatmap | overlay)")
    p.add_argument("--seed",         type=int,  default=42)
    p.add_argument("--device",       type=str,  default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    out_dir = Path(args.out_dir)

    # ── Validation DataLoader ──────────────────────────────────────────
    aug_cfg = AugmentationConfig(image_size=(args.image_size, args.image_size))
    _, val_loader = build_dataloaders(
        root=args.data_root,
        val_fraction=args.val_fraction,
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        aug_config=aug_cfg,
        pin_memory=(device.type == "cuda"),
    )
    class_names: List[str] = list(val_loader.dataset.class_to_idx.keys())
    print(f"[Data] Val={len(val_loader.dataset)} samples  Classes={class_names}")

    # ── Model ──────────────────────────────────────────────────────────
    model = build_classifier(
        arch=args.arch,
        num_classes=args.num_classes,
        pretrained=False,
        dropout=args.dropout,
    )
    model = load_model_from_checkpoint(model, args.ckpt, device)
    print(f"[Model] {args.arch} loaded from {args.ckpt}")

    # ── Grad-CAM ───────────────────────────────────────────────────────
    with GradCAM(model=model, device=device) as cam:
        print(f"[GradCAM] Target layer: {type(cam.target_layer).__name__}")

        global_idx = 0
        for batch_idx, (images, labels) in enumerate(val_loader):
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break

            images = images.to(device)
            N = images.shape[0]

            # Build per-image class targets
            class_indices: Optional[List[Optional[int]]] = (
                [args.target_class] * N if args.target_class is not None else None
            )

            heatmaps, predicted = cam(images, class_indices=class_indices)

            # ── Save overlays ──────────────────────────────────────────
            save_gradcam_batch(
                images=images.cpu(),
                heatmaps=heatmaps,
                save_dir=out_dir / "overlays",
                predicted_classes=predicted,
                class_names=class_names,
                prefix=f"batch{batch_idx:03d}",
                alpha=args.alpha,
                colormap=args.colormap,
                dpi=args.dpi,
            )

            # ── Save 3-panel figures (optional) ───────────────────────
            if args.panels:
                save_gradcam_panel(
                    images=images.cpu(),
                    heatmaps=heatmaps,
                    save_dir=out_dir / "panels",
                    predicted_classes=predicted,
                    class_names=class_names,
                    prefix=f"batch{batch_idx:03d}",
                    alpha=args.alpha,
                    colormap=args.colormap,
                    dpi=args.dpi,
                )

            global_idx += N
            print(
                f"  Batch {batch_idx:03d} | "
                f"{N} images | "
                f"processed so far: {global_idx}"
            )

    print(f"\n[Done] Grad-CAM outputs saved → {out_dir.resolve()}")


if __name__ == "__main__":
    main()
