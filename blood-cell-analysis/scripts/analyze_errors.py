"""
Comprehensive error analysis for a trained blood-cell classifier.

Generates:
- Per-class F1 scores
- Most confused class pairs
- Misclassified image grid
- Individual failure case PNGs
- JSON metadata of all failures
- LaTeX summary table

Usage
-----
python scripts/analyze_errors.py \
    --data_root   data/raw \
    --ckpt        experiments/run_convnext/checkpoints/best_convnext.pt \
    --arch        convnext_tiny \
    --num_classes 8 \
    --out_dir     experiments/error_analysis
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List

import torch

from datasets.blood_cell_dataset import build_dataloaders, set_seed
from datasets.transforms import AugmentationConfig
from evaluation.confusion import plot_confusion_matrix
from evaluation.error_analysis import analyze_errors, ErrorAnalysisResult
from evaluation.evaluator import evaluate_model, load_model_from_checkpoint
from evaluation.failure_cases import (
    save_failure_grid,
    save_failure_metadata,
    save_misclassified_images,
)
from models.classification import build_classifier


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def save_per_class_csv(result: ErrorAnalysisResult, save_path: Path) -> None:
    """Save per-class metrics to CSV."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Class", "Precision", "Recall", "F1", "Support"])
        for m in result.per_class_metrics:
            writer.writerow([
                m.class_name,
                f"{m.precision:.4f}",
                f"{m.recall:.4f}",
                f"{m.f1:.4f}",
                m.support,
            ])
    print(f"[Report] Per-class metrics CSV → {save_path}")


def save_confusion_pairs_csv(result: ErrorAnalysisResult, save_path: Path) -> None:
    """Save most-confused pairs to CSV."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["True Class", "Predicted Class", "Error Count"])
        for pair in result.confusion_pairs:
            writer.writerow([pair.true_name, pair.pred_name, pair.count])
    print(f"[Report] Confusion pairs CSV → {save_path}")


def save_latex_summary(result: ErrorAnalysisResult, save_path: Path) -> None:
    """
    Generate a LaTeX summary table with per-class metrics.

    Requires ``\\usepackage{booktabs}`` in the preamble.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Per-Class Performance Metrics}",
        r"  \label{tab:per_class_metrics}",
        r"  \begin{tabular}{lcccc}",
        r"    \toprule",
        r"    \textbf{Class} & \textbf{Precision} & \textbf{Recall} & \textbf{F1} & \textbf{Support} \\",
        r"    \midrule",
    ]

    for m in result.per_class_metrics:
        lines.append(
            f"    {m.class_name} & "
            f"{m.precision:.4f} & "
            f"{m.recall:.4f} & "
            f"{m.f1:.4f} & "
            f"{m.support} \\\\"
        )

    lines += [
        r"    \midrule",
        f"    \\textbf{{Overall Accuracy}} & \\multicolumn{{4}}{{c}}{{{result.accuracy:.4f}}} \\\\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]

    save_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Report] LaTeX summary → {save_path}")


def print_error_summary(result: ErrorAnalysisResult) -> None:
    """Print a console summary of the error analysis."""
    print("\n" + "=" * 70)
    print("ERROR ANALYSIS SUMMARY")
    print("=" * 70)
    print(f"Total samples      : {sum(m.support for m in result.per_class_metrics)}")
    print(f"Total errors       : {result.total_errors}")
    print(f"Overall accuracy   : {result.accuracy:.4f}")
    print()

    print("PER-CLASS F1 SCORES:")
    print("-" * 70)
    for m in result.per_class_metrics:
        print(
            f"  {m.class_name:<20} | "
            f"Prec: {m.precision:.4f}  "
            f"Rec: {m.recall:.4f}  "
            f"F1: {m.f1:.4f}  "
            f"Support: {m.support}"
        )
    print()

    print(f"TOP {len(result.confusion_pairs)} MOST CONFUSED PAIRS:")
    print("-" * 70)
    for pair in result.confusion_pairs:
        print(
            f"  {pair.true_name:<20} → {pair.pred_name:<20} | "
            f"{pair.count} errors"
        )
    print("=" * 70 + "\n")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Error analysis for blood-cell classifier")

    p.add_argument("--data_root",    type=str, required=True)
    p.add_argument("--ckpt",         type=str, required=True)
    p.add_argument("--arch",         type=str, required=True,
                   choices=["resnet18", "resnet34", "resnet50",
                             "efficientnet_b0", "efficientnet_b2",
                             "efficientnet_v2_s", "convnext_tiny"])
    p.add_argument("--num_classes",  type=int,   default=8)
    p.add_argument("--dropout",      type=float, default=0.3)
    p.add_argument("--image_size",   type=int,   default=224)
    p.add_argument("--val_fraction", type=float, default=0.2)
    p.add_argument("--batch_size",   type=int,   default=32)
    p.add_argument("--num_workers",  type=int,   default=4)
    p.add_argument("--top_k_pairs",  type=int,   default=10,
                   help="Number of most-confused pairs to report")
    p.add_argument("--max_failures", type=int,   default=50,
                   help="Max individual failure images to save")
    p.add_argument("--grid_size",    type=int,   default=16,
                   help="Number of failures in the grid figure")
    p.add_argument("--out_dir",      type=str,   default="experiments/error_analysis")
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--device",       type=str,   default="cuda")
    p.add_argument("--no_amp",       action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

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
    class_names: List[str] = list(val_loader.dataset.class_to_idx.keys())
    print(f"[Data] Val samples={len(val_loader.dataset)}  Classes={class_names}")

    # ── Model ──────────────────────────────────────────────────────────
    model = build_classifier(
        arch=args.arch,
        num_classes=args.num_classes,
        pretrained=False,
        dropout=args.dropout,
    )
    model = load_model_from_checkpoint(model, args.ckpt, device)
    print(f"[Model] {args.arch} loaded from {args.ckpt}")

    # ── Evaluate ───────────────────────────────────────────────────────
    print("\n[Evaluating] Running inference on validation set...")
    eval_result = evaluate_model(
        model=model,
        model_name=args.arch,
        loader=val_loader,
        num_classes=args.num_classes,
        device=device,
        amp_enabled=amp_enabled,
        metrics_average="macro",
    )

    # ── Error Analysis ─────────────────────────────────────────────────
    print("[Analyzing] Computing error statistics...")
    error_result = analyze_errors(
        y_true=eval_result.y_true,
        y_pred=eval_result.y_pred,
        class_names=class_names,
        top_k_pairs=args.top_k_pairs,
    )

    print_error_summary(error_result)

    # ── Confusion Matrix ───────────────────────────────────────────────
    plot_confusion_matrix(
        y_true=eval_result.y_true,
        y_pred=eval_result.y_pred,
        class_names=class_names,
        save_path=out_dir / "confusion_matrix.png",
        normalize=True,
    )

    # ── CSV Reports ────────────────────────────────────────────────────
    save_per_class_csv(error_result, out_dir / "per_class_metrics.csv")
    save_confusion_pairs_csv(error_result, out_dir / "confusion_pairs.csv")

    # ── LaTeX Table ────────────────────────────────────────────────────
    save_latex_summary(error_result, out_dir / "per_class_table.tex")

    # ── Failure Cases ──────────────────────────────────────────────────
    if error_result.total_errors > 0:
        # Collect all images from val_loader
        all_images = []
        for images, _ in val_loader:
            all_images.append(images)
        all_images_tensor = torch.cat(all_images, dim=0)

        # Save metadata JSON
        save_failure_metadata(
            y_true=eval_result.y_true,
            y_pred=eval_result.y_pred,
            misclassified_indices=error_result.misclassified_indices,
            class_names=class_names,
            save_path=out_dir / "failures_metadata.json",
        )

        # Save grid
        save_failure_grid(
            images=all_images_tensor,
            y_true=eval_result.y_true,
            y_pred=eval_result.y_pred,
            misclassified_indices=error_result.misclassified_indices,
            class_names=class_names,
            save_path=out_dir / "failures_grid.png",
            max_images=args.grid_size,
        )

        # Save individual images
        save_misclassified_images(
            images=all_images_tensor,
            y_true=eval_result.y_true,
            y_pred=eval_result.y_pred,
            misclassified_indices=error_result.misclassified_indices,
            class_names=class_names,
            save_dir=out_dir / "failures",
            max_images=args.max_failures,
        )
    else:
        print("[FailureCases] No errors — perfect predictions!")

    print(f"\n[Done] Error analysis complete → {out_dir.resolve()}")


if __name__ == "__main__":
    main()
