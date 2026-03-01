from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from evaluation.metrics import ClassificationMetrics, compute_metrics
from training.callbacks import CSVLogger, EarlyStopping


@dataclass
class ConvNeXtTrainerConfig:
    experiment_dir: str = "experiments/run_001"
    max_epochs: int = 100
    device: str = "cuda"
    mixed_precision: bool = True
    grad_clip_norm: float = 1.0
    early_stopping_patience: int = 10
    early_stopping_mode: str = "min"
    monitor_metric: str = "val_loss"
    metrics_average: str = "macro"
    log_every_n_epochs: int = 1


@dataclass
class ConvNeXtEpochResult:
    loss: float
    metrics: ClassificationMetrics
    all_preds: List[int] = field(default_factory=list)
    all_targets: List[int] = field(default_factory=list)


class ConvNeXtTrainer:
    """
    Training loop for ConvNeXt-Tiny with full per-epoch metric logging.

    Logged metrics (train + val)
    ----------------------------
    loss, accuracy, precision (macro), recall (macro), F1 (macro)

    Features
    --------
    - Mixed precision via ``torch.amp``
    - Gradient clipping
    - Early stopping (configurable metric + mode)
    - Best-model checkpoint with full metric snapshot
    - CSV logging of all metrics per epoch
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        criterion: nn.Module,
        scheduler: LRScheduler,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: ConvNeXtTrainerConfig,
    ) -> None:
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.criterion = criterion.to(self.device)
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg

        self._exp_dir = Path(cfg.experiment_dir)
        self._ckpt_dir = self._exp_dir / "checkpoints"
        self._ckpt_dir.mkdir(parents=True, exist_ok=True)

        amp_enabled = cfg.mixed_precision and self.device.type == "cuda"
        self._scaler = GradScaler(device=self.device.type, enabled=amp_enabled)
        self._amp_enabled = amp_enabled

        self._early_stop = EarlyStopping(
            patience=cfg.early_stopping_patience,
            mode=cfg.early_stopping_mode,
        )
        self._csv_logger = CSVLogger(self._exp_dir / "logs" / "convnext_metrics.csv")
        self._best_metric: float = (
            float("inf") if cfg.early_stopping_mode == "min" else float("-inf")
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self) -> None:
        for epoch in range(1, self.cfg.max_epochs + 1):
            train_result = self._run_epoch(self.train_loader, training=True)
            val_result = self._run_epoch(self.val_loader, training=False)

            lr = self.optimizer.param_groups[0]["lr"]
            self.scheduler.step()

            row: Dict[str, float] = {
                "epoch": epoch,
                "lr": lr,
                "train_loss": round(train_result.loss, 6),
                **train_result.metrics.to_dict(prefix="train_"),
                "val_loss": round(val_result.loss, 6),
                **val_result.metrics.to_dict(prefix="val_"),
            }

            if epoch % self.cfg.log_every_n_epochs == 0:
                self._csv_logger.log(row)
                self._print_epoch(epoch, row)

            monitor_val = row[self.cfg.monitor_metric]
            self._maybe_save_best(monitor_val, epoch, val_result, row)

            if self._early_stop.step(monitor_val):
                print(
                    f"[EarlyStopping] Triggered at epoch {epoch}. "
                    f"Best {self.cfg.monitor_metric}={self._early_stop.best:.6f}"
                )
                break

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _run_epoch(
        self, loader: DataLoader, training: bool
    ) -> ConvNeXtEpochResult:
        self.model.train(training)
        total_loss = 0.0
        total_samples = 0
        all_preds: List[int] = []
        all_targets: List[int] = []

        ctx = torch.enable_grad if training else torch.no_grad
        with ctx():
            for images, labels in loader:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                with autocast(device_type=self.device.type, enabled=self._amp_enabled):
                    logits = self.model(images)
                    loss = self.criterion(logits, labels)

                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                    self._scaler.scale(loss).backward()
                    self._scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.cfg.grad_clip_norm
                    )
                    self._scaler.step(self.optimizer)
                    self._scaler.update()

                n = labels.size(0)
                total_loss += loss.item() * n
                total_samples += n
                preds = logits.argmax(dim=1)
                all_preds.extend(preds.cpu().tolist())
                all_targets.extend(labels.cpu().tolist())

        metrics = compute_metrics(
            all_targets, all_preds, average=self.cfg.metrics_average
        )
        return ConvNeXtEpochResult(
            loss=total_loss / total_samples,
            metrics=metrics,
            all_preds=all_preds,
            all_targets=all_targets,
        )

    def _maybe_save_best(
        self,
        monitor_val: float,
        epoch: int,
        result: ConvNeXtEpochResult,
        row: Dict[str, float],
    ) -> None:
        mode = self.cfg.early_stopping_mode
        improved = (
            monitor_val < self._best_metric
            if mode == "min"
            else monitor_val > self._best_metric
        )
        if improved:
            self._best_metric = monitor_val
            ckpt_path = self._ckpt_dir / "best_convnext.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "scheduler_state_dict": self.scheduler.state_dict(),
                    "monitor_metric": self.cfg.monitor_metric,
                    "best_value": self._best_metric,
                    "val_preds": result.all_preds,
                    "val_targets": result.all_targets,
                    "epoch_row": row,
                },
                ckpt_path,
            )
            print(
                f"  [Checkpoint] Saved → {ckpt_path}  "
                f"({self.cfg.monitor_metric}={monitor_val:.6f})"
            )

    @staticmethod
    def _print_epoch(epoch: int, row: Dict[str, float]) -> None:
        print(
            f"Epoch {epoch:04d} | LR={row['lr']:.2e} | "
            f"Train  loss={row['train_loss']:.4f}  "
            f"acc={row['train_accuracy']:.4f}  "
            f"prec={row['train_precision']:.4f}  "
            f"rec={row['train_recall']:.4f}  "
            f"f1={row['train_f1']:.4f} | "
            f"Val    loss={row['val_loss']:.4f}  "
            f"acc={row['val_accuracy']:.4f}  "
            f"prec={row['val_precision']:.4f}  "
            f"rec={row['val_recall']:.4f}  "
            f"f1={row['val_f1']:.4f}"
        )
