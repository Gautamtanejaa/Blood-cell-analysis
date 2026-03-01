"""
Model profiling: parameters, FLOPs, inference time, FPS, GPU vs CPU.

Requires:
    pip install fvcore

Usage
-----
# Profile all built-in architectures:
python scripts/profile_models.py \
    --num_classes 8 \
    --image_size  224 \
    --batch_size  32 \
    --warmup      20 \
    --runs        100 \
    --out_dir     experiments/profiling

# Profile specific architectures only:
python scripts/profile_models.py \
    --archs efficientnet_v2_s convnext_tiny \
    --num_classes 8 \
    --out_dir experiments/profiling
"""
from __future__ import annotations

import argparse
import csv
import gc
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

try:
    from fvcore.nn import FlopCountAnalysis, parameter_count
    _FVCORE_AVAILABLE = True
except ImportError:
    _FVCORE_AVAILABLE = False

from models.classification import build_classifier


# ---------------------------------------------------------------------------
# Profile result
# ---------------------------------------------------------------------------

@dataclass
class ProfileResult:
    arch: str
    num_params_M: float          # total trainable parameters (millions)
    flops_G: float               # GFLOPs for one sample
    cpu_latency_ms: float        # mean inference latency on CPU (ms)
    cpu_fps: float               # CPU throughput (images/s)
    gpu_latency_ms: float        # mean inference latency on GPU (ms); NaN if no GPU
    gpu_fps: float               # GPU throughput (images/s); NaN if no GPU
    image_size: int
    batch_size: int

    def to_dict(self) -> Dict[str, str | float]:
        return {
            "arch":              self.arch,
            "params_M":          f"{self.num_params_M:.2f}",
            "flops_G":           f"{self.flops_G:.3f}",
            "cpu_latency_ms":    f"{self.cpu_latency_ms:.2f}",
            "cpu_fps":           f"{self.cpu_fps:.1f}",
            "gpu_latency_ms":    f"{self.gpu_latency_ms:.2f}" if self.gpu_latency_ms == self.gpu_latency_ms else "N/A",
            "gpu_fps":           f"{self.gpu_fps:.1f}"        if self.gpu_fps == self.gpu_fps           else "N/A",
            "image_size":        self.image_size,
            "batch_size":        self.batch_size,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _count_parameters(model: nn.Module) -> float:
    """Return trainable parameter count in millions."""
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return n / 1e6


def _count_flops(model: nn.Module, image_size: int) -> float:
    """
    Return GFLOPs for a single forward pass using fvcore.
    Falls back to -1.0 if fvcore is not installed.
    """
    if not _FVCORE_AVAILABLE:
        return -1.0
    dummy = torch.zeros(1, 3, image_size, image_size)
    model.eval()
    with torch.no_grad():
        flops = FlopCountAnalysis(model, dummy)
        flops.unsupported_ops_warnings(False)
        flops.uncalled_modules_warnings(False)
        return flops.total() / 1e9


def _benchmark_latency(
    model: nn.Module,
    device: torch.device,
    batch_size: int,
    image_size: int,
    warmup: int,
    runs: int,
) -> Tuple[float, float]:
    """
    Measure mean per-batch latency (ms) and throughput (FPS).

    GPU timing uses CUDA events for sub-millisecond accuracy.
    CPU timing uses time.perf_counter.

    Returns
    -------
    (latency_ms_per_batch, fps)
    """
    model = model.to(device).eval()
    dummy = torch.randn(batch_size, 3, image_size, image_size, device=device)

    is_cuda = device.type == "cuda"

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
    if is_cuda:
        torch.cuda.synchronize(device)

    # Timed runs
    if is_cuda:
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt   = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(device)
        start_evt.record()
        with torch.no_grad():
            for _ in range(runs):
                _ = model(dummy)
        end_evt.record()
        torch.cuda.synchronize(device)
        total_ms = start_evt.elapsed_time(end_evt)
    else:
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(runs):
                _ = model(dummy)
        total_ms = (time.perf_counter() - t0) * 1000.0

    latency_ms = total_ms / runs          # per batch
    fps = (batch_size * runs) / (total_ms / 1000.0)
    return latency_ms, fps


# ---------------------------------------------------------------------------
# Profile one architecture
# ---------------------------------------------------------------------------

def profile_arch(
    arch: str,
    num_classes: int,
    image_size: int,
    batch_size: int,
    warmup: int,
    runs: int,
) -> ProfileResult:
    """Build, profile on CPU and GPU, return ``ProfileResult``."""
    print(f"\n[Profile] {arch}")

    model = build_classifier(arch=arch, num_classes=num_classes, pretrained=False)
    model.eval()

    # Parameters
    params_M = _count_parameters(model)
    print(f"  Params     : {params_M:.2f} M")

    # FLOPs
    flops_G = _count_flops(model, image_size)
    if flops_G >= 0:
        print(f"  FLOPs      : {flops_G:.3f} GFLOPs")
    else:
        print("  FLOPs      : fvcore not installed — skipped")

    # CPU benchmark
    cpu_device = torch.device("cpu")
    print(f"  Benchmarking CPU ({runs} runs, batch={batch_size}) ...")
    cpu_latency, cpu_fps = _benchmark_latency(
        model, cpu_device, batch_size, image_size, warmup, runs
    )
    print(f"  CPU latency: {cpu_latency:.2f} ms/batch  |  {cpu_fps:.1f} FPS")

    # GPU benchmark
    gpu_latency = float("nan")
    gpu_fps     = float("nan")
    if torch.cuda.is_available():
        gpu_device = torch.device("cuda")
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  Benchmarking GPU ({runs} runs, batch={batch_size}) ...")
        gpu_latency, gpu_fps = _benchmark_latency(
            model, gpu_device, batch_size, image_size, warmup, runs
        )
        print(f"  GPU latency: {gpu_latency:.2f} ms/batch  |  {gpu_fps:.1f} FPS")
        torch.cuda.empty_cache()
    else:
        print("  GPU        : not available")

    # Move model off GPU before next iteration
    model.cpu()
    del model
    gc.collect()

    return ProfileResult(
        arch=arch,
        num_params_M=params_M,
        flops_G=flops_G,
        cpu_latency_ms=cpu_latency,
        cpu_fps=cpu_fps,
        gpu_latency_ms=gpu_latency,
        gpu_fps=gpu_fps,
        image_size=image_size,
        batch_size=batch_size,
    )


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def save_csv(results: List[ProfileResult], save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [r.to_dict() for r in results]
    with save_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[Export] CSV → {save_path}")


def save_latex(
    results: List[ProfileResult],
    save_path: Path,
    caption: str = "Model Profiling: Parameters, FLOPs and Inference Latency",
    label: str = "tab:profiling",
) -> None:
    """
    Export a ``booktabs`` LaTeX table.
    Requires ``\\usepackage{booktabs}`` in the preamble.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)

    headers = [
        "Architecture",
        "Params (M)",
        "GFLOPs",
        "CPU lat. (ms)",
        "CPU FPS",
        "GPU lat. (ms)",
        "GPU FPS",
    ]
    col_spec = "l" + "c" * (len(headers) - 1)

    lines: List[str] = [
        r"\begin{table}[htbp]",
        r"  \centering",
        rf"  \caption{{{caption}}}",
        rf"  \label{{{label}}}",
        rf"  \begin{{tabular}}{{{col_spec}}}",
        r"    \toprule",
        "    " + " & ".join(f"\\textbf{{{h}}}" for h in headers) + r" \\",
        r"    \midrule",
    ]

    def _nan(v: float, fmt: str) -> str:
        return "N/A" if v != v else format(v, fmt)

    for r in results:
        flops_str = _nan(r.flops_G, ".3f") if r.flops_G >= 0 else "N/A"
        row = [
            r.arch.replace("_", r"\_"),
            f"{r.num_params_M:.2f}",
            flops_str,
            f"{r.cpu_latency_ms:.2f}",
            f"{r.cpu_fps:.1f}",
            _nan(r.gpu_latency_ms, ".2f"),
            _nan(r.gpu_fps, ".1f"),
        ]
        lines.append("    " + " & ".join(row) + r" \\")

    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]

    save_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Export] LaTeX → {save_path}")


def print_summary(results: List[ProfileResult]) -> None:
    header = (
        f"{'Architecture':<22} {'Params(M)':>10} {'GFLOPs':>9} "
        f"{'CPU ms':>9} {'CPU FPS':>9} {'GPU ms':>9} {'GPU FPS':>9}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)

    def _nan(v: float, fmt: str) -> str:
        return "  N/A  " if v != v else format(v, fmt)

    for r in results:
        flops_s = f"{r.flops_G:9.3f}" if r.flops_G >= 0 else "      N/A"
        print(
            f"{r.arch:<22} "
            f"{r.num_params_M:>10.2f} "
            f"{flops_s} "
            f"{r.cpu_latency_ms:>9.2f} "
            f"{r.cpu_fps:>9.1f} "
            f"{_nan(r.gpu_latency_ms, '>9.2f')} "
            f"{_nan(r.gpu_fps, '>9.1f')}"
        )
    print(sep + "\n")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

_ALL_ARCHS = [
    "resnet18",
    "resnet34",
    "resnet50",
    "efficientnet_b0",
    "efficientnet_b2",
    "efficientnet_v2_s",
    "convnext_tiny",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Profile blood-cell classification models")
    p.add_argument("--archs",       nargs="+",  default=_ALL_ARCHS,
                   help="Architectures to profile (default: all)")
    p.add_argument("--num_classes", type=int,   default=8)
    p.add_argument("--image_size",  type=int,   default=224)
    p.add_argument("--batch_size",  type=int,   default=32)
    p.add_argument("--warmup",      type=int,   default=20,
                   help="Warmup iterations before timing")
    p.add_argument("--runs",        type=int,   default=100,
                   help="Timed iterations")
    p.add_argument("--out_dir",     type=str,   default="experiments/profiling")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not _FVCORE_AVAILABLE:
        print("[Warning] fvcore not installed — FLOPs will be reported as -1.")
        print("          Install with: pip install fvcore\n")

    print(f"[Config] archs={args.archs}")
    print(f"[Config] image_size={args.image_size}  batch_size={args.batch_size}")
    print(f"[Config] warmup={args.warmup}  runs={args.runs}")
    print(f"[Config] GPU available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[Config] GPU: {torch.cuda.get_device_name(0)}")

    results: List[ProfileResult] = []
    for arch in args.archs:
        result = profile_arch(
            arch=arch,
            num_classes=args.num_classes,
            image_size=args.image_size,
            batch_size=args.batch_size,
            warmup=args.warmup,
            runs=args.runs,
        )
        results.append(result)

    print_summary(results)
    save_csv(results, out_dir / "profiling_results.csv")
    save_latex(results, out_dir / "profiling_table.tex")
    print(f"[Done] Profiling outputs → {out_dir.resolve()}")


if __name__ == "__main__":
    main()
