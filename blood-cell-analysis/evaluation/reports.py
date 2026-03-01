from __future__ import annotations

import csv
from pathlib import Path
from typing import List

from evaluation.evaluator import ModelEvalResult


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def save_metrics_csv(
    results: List[ModelEvalResult],
    save_path: str | Path,
) -> None:
    """
    Write one row per model to a CSV file.

    Columns: model, accuracy, precision, recall, f1, roc_auc
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    rows = [r.to_flat_dict() for r in results]
    fieldnames = list(rows[0].keys())

    with save_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[Report] Metrics CSV saved → {save_path}")


# ---------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------

def _fmt(value: float, decimals: int = 4) -> str:
    if value != value:          # NaN guard
        return "N/A"
    return f"{value:.{decimals}f}"


def save_latex_table(
    results: List[ModelEvalResult],
    save_path: str | Path,
    caption: str = "Blood-Cell Classification Model Comparison",
    label: str = "tab:model_comparison",
    decimals: int = 4,
) -> None:
    """
    Export a publication-ready LaTeX ``booktabs`` table comparing all models.

    Requires ``\\usepackage{booktabs}`` in the LaTeX preamble.

    Parameters
    ----------
    results:
        List of ``ModelEvalResult`` instances to compare.
    save_path:
        Destination ``.tex`` file path.
    caption:
        Table caption string.
    label:
        LaTeX ``\\label`` reference key.
    decimals:
        Decimal places for numeric values.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    header_cols = ["Model", "Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "ROC-AUC"]
    col_spec = "l" + "c" * (len(header_cols) - 1)

    lines: List[str] = [
        r"\begin{table}[htbp]",
        r"  \centering",
        rf"  \caption{{{caption}}}",
        rf"  \label{{{label}}}",
        rf"  \begin{{tabular}}{{{col_spec}}}",
        r"    \toprule",
        "    " + " & ".join(f"\\textbf{{{h}}}" for h in header_cols) + r" \\",
        r"    \midrule",
    ]

    for r in results:
        m = r.metrics
        row_cells = [
            r.model_name,
            _fmt(m.accuracy, decimals),
            _fmt(m.precision, decimals),
            _fmt(m.recall, decimals),
            _fmt(m.f1, decimals),
            _fmt(r.roc_auc, decimals),
        ]
        lines.append("    " + " & ".join(row_cells) + r" \\")

    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]

    save_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Report] LaTeX table saved → {save_path}")


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------

def print_comparison_table(results: List[ModelEvalResult]) -> None:
    """Print a formatted comparison table to stdout."""
    header = f"{'Model':<30} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'ROC-AUC':>10}"
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)
    for r in results:
        m = r.metrics
        print(
            f"{r.model_name:<30} "
            f"{m.accuracy:>10.4f} "
            f"{m.precision:>10.4f} "
            f"{m.recall:>10.4f} "
            f"{m.f1:>10.4f} "
            f"{r.roc_auc:>10.4f}"
        )
    print(sep)
