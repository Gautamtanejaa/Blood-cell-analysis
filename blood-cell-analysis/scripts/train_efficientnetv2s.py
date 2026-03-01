"""
Entry-point for training EfficientNetV2-S on blood-cell data.

Usage
-----
python scripts/train_efficientnetv2s.py \
    --data_root  data/raw \
    --exp_dir    experiments/run_001 \
    --num_classes 8 \
    --epochs     100 \
    --batch_size 32 \
    --lr         1e-3 \
    --seed       42
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from datasets.blood_cell_dataset import build_dataloaders, set_seed
from datasets.transforms import AugmentationConfig
from evaluation.confusion import plot_confusion_matrix
from models.classification.efficientnet import EfficientNetV2SClassifier
from training.callbacks import CSVLogger
from training.losses import build_loss
from training.optimizers import build_optimizer
from training.schedulers import build_cosine_scheduler
from training.trainer import Trainer, TrainerConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train EfficientNetV2-S on blood-cell images")
    p.add_argument("--data_root",   type=str, required=True, help="Dataset root (one subdir per class)")
    p.add_argument("--exp_dir",     type=str, default="experiments/run_001")
    p.add_argument("--num_classes", type=int, default=8)
    p.add_argument("--epochs",      type=int, default=100)
    p.add_argument("--batch_size",  type=int, default=32)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--weight_decay",type=float, default=1e-4)
    p.add_argument("--warmup_epochs",type=int,  default=5)
    p.add_argument("--val_fraction",type=float, default=0.2)
    p.add_argument("--dropout",     type=float, default=0.3)
    p.add_argument("--patience",    type=int,   default=10)
    p.add_argument("--num_workers", type=int,   default=4)
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--device",      type=str,   default="cuda")
    p.add_argument("--no_amp",      action="store_true", help="Disable mixed precision")
    return p.parse_args()


def compute_class_weights(targets: list[int], num_classes: int, device: torch.device) -> torch.Tensor:
    counts = Counter(targets)
    total = len(targets)
    weights = [total / (num_classes * counts.get(i, 1)) for i in range(num_classes)]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    # ── Data ──────────────────────────────────────────────────────────
    aug_cfg = AugmentationConfig(image_size=(384, 384))       # V2-S native resolution
    train_loader, val_loader = build_dataloaders(
        root=args.data_root,
        val_fraction=args.val_fraction,
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        aug_config=aug_cfg,
        pin_memory=(device.type == "cuda"),
    )
    class_names: list[str] = list(train_loader.dataset.class_to_idx.keys())
    print(f"[Data] Classes: {class_names}")

    # ── Class weights for imbalance ───────────────────────────────────
    class_weights = compute_class_weights(
        train_loader.dataset.targets, args.num_classes, device
    )

    # ── Model ─────────────────────────────────────────────────────────
    model = EfficientNetV2SClassifier(
        num_classes=args.num_classes,
        pretrained=True,
        dropout=args.dropout,
    )
    print(f"[Model] Parameters: {model.count_parameters():,}")

    # ── Loss ──────────────────────────────────────────────────────────
    criterion = build_loss("cross_entropy", class_weights=class_weights)

    # ── Optimizer ─────────────────────────────────────────────────────
    optimizer = build_optimizer(
        name="adamw",
        params=model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # ── Scheduler ─────────────────────────────────────────────────────
    scheduler = build_cosine_scheduler(
        optimizer=optimizer,
        T_max=args.epochs - args.warmup_epochs,
        warmup_epochs=args.warmup_epochs,
    )

    # ── Trainer config ────────────────────────────────────────────────
    trainer_cfg = TrainerConfig(
        experiment_dir=args.exp_dir,
        max_epochs=args.epochs,
        device=str(device),
        mixed_precision=not args.no_amp,
        early_stopping_patience=args.patience,
        early_stopping_mode="min",
        monitor_metric="val_loss",
    )

    # ── Save run config snapshot ──────────────────────────────────────
    exp_dir = Path(args.exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    with open(exp_dir / "config_snapshot.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    # ── Train ─────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        scheduler=scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=trainer_cfg,
    )
    trainer.fit()

    # ── Confusion matrix on best checkpoint ──────────────────────────
    ckpt_path = exp_dir / "checkpoints" / "best_model.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        plot_confusion_matrix(
            y_true=ckpt["val_targets"],
            y_pred=ckpt["val_preds"],
            class_names=class_names,
            save_path=exp_dir / "logs" / "confusion_matrix.png",
            normalize=True,
        )
        print(f"[Done] Best epoch={ckpt['epoch']}  {trainer_cfg.monitor_metric}={ckpt['best_value']:.6f}")


if __name__ == "__main__":
    main()
