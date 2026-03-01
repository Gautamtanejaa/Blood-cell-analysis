"""
Compare two trained models on the validation split.

Usage
-----
python scripts/evaluate_models.py \
    --data_root     data/raw \
    --ckpt_a        experiments/run_001/checkpoints/best_model.pt \
    --name_a        "EfficientNetV2-S" \
    --ckpt_b        experiments/run_convnext/checkpoints/best_convnext.pt \
    --name_b        "ConvNeXt-Tiny" \
    --arch_a        efficientnet_v2_s \
    --arch_b        convnext_tiny \
    --num_classes   8 \
    --out_dir       experiments/comparison
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from datasets.blood_cell_dataset import build_dataloaders, set_seed
from datasets.transforms import AugmentationConfig
from evaluation.confusion import plot_confusion_matrix
from evaluation.evaluator import evaluate_model, load_model_from_checkpoint
from evaluation.reports import (
    print_comparison_table,
    save_latex_table,
    save_metrics_csv,
)
from models.classification import build_classifier


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate and compare two trained models")

    # Data
    p.add_argument("--data_root",    type=str, required=True, help="Dataset root directory")
    p.add_argument("--val_fraction", type=float, default=0.2)
    p.add_argument("--batch_size",   type=int,   default=32)
    p.add_argument("--num_workers",  type=int,   default=4)
    p.add_argument("--image_size",   type=int,   default=224)
    p.add_argument("--seed",         type=int,   default=42)

    # Model A
    p.add_argument("--ckpt_a",       type=str, required=True, help="Checkpoint path for model A")
    p.add_argument("--name_a",       type=str, default="Model-A",  help="Display name for model A")
    p.add_argument("--arch_a",       type=str, required=True,
                   choices=["resnet18","resnet34","resnet50",
                             "efficientnet_b0","efficientnet_b2",
                             "efficientnet_v2_s","convnext_tiny"],
                   help="Architecture key for model A")
    p.add_argument("--dropout_a",    type=float, default=0.3)

    # Model B
    p.add_argument("--ckpt_b",       type=str, required=True, help="Checkpoint path for model B")
    p.add_argument("--name_b",       type=str, default="Model-B",  help="Display name for model B")
    p.add_argument("--arch_b",       type=str, required=True,
                   choices=["resnet18","resnet34","resnet50",
                             "efficientnet_b0","efficientnet_b2",
                             "efficientnet_v2_s","convnext_tiny"],
                   help="Architecture key for model B")
    p.add_argument("--dropout_b",    type=float, default=0.3)

    # Shared
    p.add_argument("--num_classes",  type=int,   default=8)
    p.add_argument("--metrics_avg",  type=str,   default="macro",
                   choices=["macro", "weighted", "micro"])
    p.add_argument("--device",       type=str,   default="cuda")
    p.add_argument("--no_amp",       action="store_true")
    p.add_argument("--out_dir",      type=str,   default="experiments/comparison")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    amp_enabled = (not args.no_amp) and (device.type == "cuda")
    print(f"[Device] {device}  AMP={amp_enabled}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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
    class_names: list[str] = list(val_loader.dataset.class_to_idx.keys())
    print(f"[Data] Val samples={len(val_loader.dataset)}  Classes={class_names}")

    # ── Load models ───────────────────────────────────────────────────
    model_a = build_classifier(
        arch=args.arch_a,
        num_classes=args.num_classes,
        pretrained=False,
        dropout=args.dropout_a,
    )
    model_a = load_model_from_checkpoint(model_a, args.ckpt_a, device)
    print(f"[Model A] {args.name_a} loaded from {args.ckpt_a}")

    model_b = build_classifier(
        arch=args.arch_b,
        num_classes=args.num_classes,
        pretrained=False,
        dropout=args.dropout_b,
    )
    model_b = load_model_from_checkpoint(model_b, args.ckpt_b, device)
    print(f"[Model B] {args.name_b} loaded from {args.ckpt_b}")

    # ── Evaluate ──────────────────────────────────────────────────────
    print("\n[Evaluating] Model A ...")
    result_a = evaluate_model(
        model=model_a,
        model_name=args.name_a,
        loader=val_loader,
        num_classes=args.num_classes,
        device=device,
        amp_enabled=amp_enabled,
        metrics_average=args.metrics_avg,
    )

    print("[Evaluating] Model B ...")
    result_b = evaluate_model(
        model=model_b,
        model_name=args.name_b,
        loader=val_loader,
        num_classes=args.num_classes,
        device=device,
        amp_enabled=amp_enabled,
        metrics_average=args.metrics_avg,
    )

    results = [result_a, result_b]

    # ── Console summary ───────────────────────────────────────────────
    print()
    print_comparison_table(results)

    # ── Confusion matrices ────────────────────────────────────────────
    for result in results:
        safe_name = result.model_name.replace(" ", "_").replace("/", "-")
        plot_confusion_matrix(
            y_true=result.y_true,
            y_pred=result.y_pred,
            class_names=class_names,
            save_path=out_dir / f"confusion_{safe_name}.png",
            normalize=True,
        )

    # ── CSV ───────────────────────────────────────────────────────────
    save_metrics_csv(results, out_dir / "metrics_comparison.csv")

    # ── LaTeX table ───────────────────────────────────────────────────
    save_latex_table(
        results=results,
        save_path=out_dir / "metrics_comparison.tex",
        caption="Blood-Cell Classification: Model Comparison on Validation Set",
        label="tab:blood_cell_comparison",
    )

    print(f"\n[Done] All outputs saved to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
