"""
YOLOv8 training pipeline with early stopping, best checkpoint saving,
and per-epoch mAP logging.

Requires: pip install ultralytics
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class YOLOTrainerConfig:
    """
    Configuration for the YOLOv8 training pipeline.

    Parameters
    ----------
    model_variant:
        YOLOv8 variant — ``'yolov8n'``, ``'yolov8s'``, ``'yolov8m'``,
        ``'yolov8l'``, ``'yolov8x'``.
    pretrained:
        Load official pretrained weights (``{model_variant}.pt``) when True.
        Uses the architecture YAML (``{model_variant}.yaml``) otherwise.
    data_yaml:
        Absolute path to the dataset YAML file produced by ``build_yolo_yaml``.
    experiment_dir:
        Root directory for this run.  Checkpoints, logs and exports are
        written under this path.
    image_size:
        Training / validation image size (square).
    batch_size:
        Number of images per batch (-1 = auto-batch).
    max_epochs:
        Maximum training epochs.
    lr0:
        Initial learning rate.
    lrf:
        Final learning rate as a fraction of ``lr0``.
    weight_decay:
        Optimizer weight-decay.
    warmup_epochs:
        Number of linear warm-up epochs.
    patience:
        Early-stopping patience in epochs (0 = disabled).
    device:
        Device string passed to Ultralytics — ``'cpu'``, ``'0'``, ``'0,1'``, etc.
    workers:
        DataLoader worker threads.
    amp:
        Enable Automatic Mixed Precision.
    seed:
        Random seed for reproducibility.
    """
    model_variant: str = "yolov8n"
    pretrained: bool = True
    data_yaml: str = "data/raw/dataset.yaml"
    experiment_dir: str = "experiments/yolo_run"
    image_size: int = 640
    batch_size: int = 16
    max_epochs: int = 100
    lr0: float = 1e-2
    lrf: float = 1e-2
    weight_decay: float = 5e-4
    warmup_epochs: int = 3
    patience: int = 20
    device: str = "0"
    workers: int = 8
    amp: bool = True
    seed: int = 42


class YOLOTrainer:
    """
    High-level YOLOv8 trainer backed by the Ultralytics library.

    Features
    --------
    - Pretrained or scratch initialisation
    - Ultralytics native early stopping (``patience``)
    - Best checkpoint saved as ``best.pt`` inside ``experiment_dir/weights/``
    - Per-epoch mAP@0.5 and mAP@0.5:0.95 logged to CSV
    - Full training configuration snapshot saved as JSON
    """

    def __init__(self, cfg: YOLOTrainerConfig) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Ultralytics is required: pip install ultralytics"
            ) from exc

        self.cfg = cfg
        self.exp_dir = Path(cfg.experiment_dir)
        self.exp_dir.mkdir(parents=True, exist_ok=True)

        weights = f"{cfg.model_variant}.pt" if cfg.pretrained else f"{cfg.model_variant}.yaml"
        self.model = YOLO(weights)

        # Save config snapshot
        snapshot_path = self.exp_dir / "config_snapshot.json"
        with snapshot_path.open("w") as f:
            json.dump(vars(cfg), f, indent=2)
        print(f"[YOLOTrainer] Config snapshot → {snapshot_path}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self) -> Path:
        """
        Run the full training loop.

        Returns
        -------
        Path
            Path to the best checkpoint (``best.pt``).
        """
        print(f"[YOLOTrainer] Starting training — variant={self.cfg.model_variant}  "
              f"epochs={self.cfg.max_epochs}  patience={self.cfg.patience}")

        results = self.model.train(
            data=self.cfg.data_yaml,
            epochs=self.cfg.max_epochs,
            imgsz=self.cfg.image_size,
            batch=self.cfg.batch_size,
            lr0=self.cfg.lr0,
            lrf=self.cfg.lrf,
            weight_decay=self.cfg.weight_decay,
            warmup_epochs=self.cfg.warmup_epochs,
            patience=self.cfg.patience,
            device=self.cfg.device,
            workers=self.cfg.workers,
            amp=self.cfg.amp,
            seed=self.cfg.seed,
            project=str(self.exp_dir),
            name="train",
            exist_ok=True,
            save=True,
            save_period=1,
            val=True,
            plots=True,
        )

        best_ckpt = self._resolve_best_checkpoint()
        self._export_map_csv(results)
        return best_ckpt

    def validate(self, checkpoint: Optional[str | Path] = None) -> Dict:
        """
        Run validation on the best (or a specified) checkpoint.

        Parameters
        ----------
        checkpoint:
            Path to a ``.pt`` file.  Defaults to ``best.pt`` in the run dir.

        Returns
        -------
        dict
            Ultralytics validation metrics dict.
        """
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError("pip install ultralytics") from exc

        if checkpoint is None:
            checkpoint = self._resolve_best_checkpoint()

        val_model = YOLO(str(checkpoint))
        metrics = val_model.val(
            data=self.cfg.data_yaml,
            imgsz=self.cfg.image_size,
            device=self.cfg.device,
        )
        print(f"[YOLOTrainer] Validation mAP50   : {metrics.box.map50:.4f}")
        print(f"[YOLOTrainer] Validation mAP50-95: {metrics.box.map:.4f}")
        return metrics

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _resolve_best_checkpoint(self) -> Path:
        """Return path to ``best.pt`` produced by Ultralytics."""
        candidate = self.exp_dir / "train" / "weights" / "best.pt"
        if not candidate.exists():
            # Ultralytics may append a run index on re-runs
            for p in sorted(self.exp_dir.rglob("best.pt")):
                candidate = p
                break
        if not candidate.exists():
            raise FileNotFoundError(
                f"best.pt not found under {self.exp_dir}. "
                "Training may not have completed successfully."
            )
        print(f"[YOLOTrainer] Best checkpoint → {candidate}")
        return candidate

    def _export_map_csv(self, results) -> None:
        """
        Write per-epoch mAP metrics to CSV using the results CSV that
        Ultralytics writes (``results.csv`` inside the run directory).
        """
        run_csv = self.exp_dir / "train" / "results.csv"
        out_csv = self.exp_dir / "map_log.csv"

        if not run_csv.exists():
            print(f"[YOLOTrainer] results.csv not found — skipping mAP CSV export.")
            return

        # Copy and re-format the relevant columns
        rows: List[Dict] = []
        with run_csv.open(newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Ultralytics column names vary by version — handle both styles
                cleaned = {k.strip(): v.strip() for k, v in row.items()}
                epoch = cleaned.get("epoch", cleaned.get("                  epoch", "?"))
                map50 = cleaned.get(
                    "metrics/mAP50(B)",
                    cleaned.get("metrics/mAP_0.5", cleaned.get("val/map50", ""))
                )
                map5095 = cleaned.get(
                    "metrics/mAP50-95(B)",
                    cleaned.get("metrics/mAP_0.5:0.95", cleaned.get("val/map", ""))
                )
                rows.append({"epoch": epoch, "mAP50": map50, "mAP50_95": map5095})

        with out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["epoch", "mAP50", "mAP50_95"])
            writer.writeheader()
            writer.writerows(rows)

        print(f"[YOLOTrainer] mAP log CSV → {out_csv}")
