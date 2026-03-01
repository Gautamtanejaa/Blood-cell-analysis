"""
Ablation study: train and evaluate a model under 5 conditions.

Conditions
----------
1. baseline      – full pipeline
2. no_aug        – no data augmentation
3. no_pretrain   – random initialisation
4. no_weighting  – unweighted CrossEntropy
5. low_res       – half-resolution input

Usage
-----
python scripts/run_ablation.py \
    --data_root   data/raw \
    --arch        convnext_tiny \
    --num_classes 8 \
    --out_dir     experiments/ablation \
    --epochs      50 \
    --seed        42
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List

from evaluation.evaluator import ModelEvalResult
from evaluation.reports import print_comparison_table, save_metrics_csv
from training.ablation_config import AblationCondition, get_ablation_conditions
from training.ablation_runner import run_ablation_condition


# ---------------------------------------------------------------------------
# LaTeX table (ablation-specific: includes Description column)
# ---------------------------------------------------------------------------

def _fmt(value: float, decimals: int = 4) -> str:
    if value != value:
        return "N/A"
    return f"{value:.{decimals}f}"


def save_ablation_latex_table(
    conditions: List[AblationCondition],
    results: List[ModelEvalResult],
    save_path: str | Path,
    caption: str = "Ablation Study: Blood-Cell Classification",
    label: str = "tab:ablation",
    decimals: int = 4,
) -> None:
    """
    Export a ``booktabs`` LaTeX table with one row per ablation condition.

    Columns: Condition | Description | Accuracy | Macro Prec | Macro Rec | Macro F1 | ROC-AUC

    Requires ``\\usepackage{booktabs}`` in the LaTeX preamble.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    cond_map = {c.name: c for c in conditions}
    header = [
        "Condition",
        "Description",
        "Accuracy",
        "Macro Prec.",
        "Macro Rec.",
        "Macro F1",
        "ROC-AUC",
    ]
    col_spec = "ll" + "c" * (len(header) - 2)

    lines: List[str] = [
        r"\begin{table}[htbp]",
        r"  \centering",
        rf"  \caption{{{caption}}}",
        rf"  \label{{{label}}}",
        rf"  \begin{{tabular}}{{{col_spec}}}",
        r"    \toprule",
        "    " + " & ".join(f"\\textbf{{{h}}}" for h in header) + r" \\",
        r"    \midrule",
    ]

    for r in results:
        cond = cond_map.get(r.model_name)
        desc = cond.description if cond else r.model_name
        m = r.metrics
        row = [
            r.model_name.replace("_", r"\_"),
            desc,
            _fmt(m.accuracy, decimals),
            _fmt(m.precision, decimals),
            _fmt(m.recall, decimals),
            _fmt(m.f1, decimals),
            _fmt(r.roc_auc, decimals),
        ]
        lines.append("    " + " & ".join(row) + r" \\")

    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]

    save_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Ablation] LaTeX table saved → {save_path}")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run blood-cell ablation study")

    p.add_argument("--data_root",    type=str,   required=True)
    p.add_argument("--arch",         type=str,   default="convnext_tiny",
                   choices=["resnet18", "resnet34", "resnet50",
                             "efficientnet_b0", "efficientnet_b2",
                             "efficientnet_v2_s", "convnext_tiny"])
    p.add_argument("--num_classes",  type=int,   default=8)
    p.add_argument("--out_dir",      type=str,   default="experiments/ablation")
    p.add_argument("--image_size",   type=int,   default=224,
                   help="Baseline image size (H=W). Low-res condition uses H//2.")
    p.add_argument("--epochs",       type=int,   default=50)
    p.add_argument("--batch_size",   type=int,   default=32)
    p.add_argument("--lr",           type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--warmup_epochs",type=int,   default=3)
    p.add_argument("--patience",     type=int,   default=8)
    p.add_argument("--dropout",      type=float, default=0.3)
    p.add_argument("--val_fraction", type=float, default=0.2)
    p.add_argument("--num_workers",  type=int,   default=4)
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--device",       type=str,   default="cuda")
    p.add_argument("--metrics_avg",  type=str,   default="macro",
                   choices=["macro", "weighted", "micro"])
    p.add_argument("--no_amp",       action="store_true")
    p.add_argument("--conditions",   nargs="+",
                   default=["baseline", "no_aug", "no_pretrain", "no_weighting", "low_res"],
                   help="Subset of condition names to run (default: all five)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_size = (args.image_size, args.image_size)
    all_conditions = get_ablation_conditions(baseline_size=baseline_size)
    run_conditions = [c for c in all_conditions if c.name in args.conditions]

    if not run_conditions:
        raise ValueError(
            f"No conditions matched. Available: {[c.name for c in all_conditions]}"
        )

    print(f"[Ablation] Running {len(run_conditions)} condition(s): "
          f"{[c.name for c in run_conditions]}")
    print(f"[Ablation] Architecture : {args.arch}")
    print(f"[Ablation] Output dir   : {out_dir.resolve()}")

    results: List[ModelEvalResult] = []

    for condition in run_conditions:
        result = run_ablation_condition(
            condition=condition,
            data_root=args.data_root,
            arch=args.arch,
            num_classes=args.num_classes,
            base_exp_dir=str(out_dir),
            val_fraction=args.val_fraction,
            seed=args.seed,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            lr=args.lr,
            weight_decay=args.weight_decay,
            max_epochs=args.epochs,
            warmup_epochs=args.warmup_epochs,
            early_stopping_patience=args.patience,
            dropout=args.dropout,
            device_str=args.device,
            mixed_precision=not args.no_amp,
            metrics_average=args.metrics_avg,
        )
        results.append(result)

    # ── Console summary ───────────────────────────────────────────────
    print("\n\n[Ablation] Final comparison:")
    print_comparison_table(results)

    # ── CSV ───────────────────────────────────────────────────────────
    save_metrics_csv(results, out_dir / "ablation_metrics.csv")

    # ── LaTeX table ───────────────────────────────────────────────────
    save_ablation_latex_table(
        conditions=run_conditions,
        results=results,
        save_path=out_dir / "ablation_table.tex",
        caption=(
            f"Ablation Study — {args.arch} on Blood-Cell Classification "
            f"(seed={args.seed}, epochs={args.epochs})"
        ),
        label="tab:ablation_study",
    )

    print(f"\n[Ablation] Done. Outputs → {out_dir.resolve()}")


if __name__ == "__main__":
    main()
