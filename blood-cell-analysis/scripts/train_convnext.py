"""
Entry-point for training ConvNeXt-Tiny on blood-cell data.

Usage
-----
python scripts/train_convnext.py \
    --data_root  data/raw \
    --exp_dir    experiments/run_convnext \
    --num_classes 8 \
    --epochs     100 \
    --batch_size 32 \
    --lr         3e-4 \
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
from models.classification.convnext import ConvNeXtTinyClassifier
from training.convnext_trainer import ConvNeXtTrainer, ConvNeXtTrainerConfig
from training.losses import build_loss
from training.optimizers import build_optimizer
from training.schedulers import build_cosine_scheduler


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train ConvNeXt-Tiny on blood-cell images")
    p.add_argument("--data_root",    type=str,   required=True)
    p.add_argument("--exp_dir",      type=str,   default="experiments/run_convnext")
    p.add_argument("--num_classes",  type=int,   default=8)
    p.add_argument("--epochs",       type=int,   default=100)
    p.add_argument("--batch_size",   type=int,   default=32)
    p.add_argument("--lr",           type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--warmup_epochs",type=int,   default=5)
    p.add_argument("--val_fraction", type=float, default=0.2)
    p.add_argument("--dropout",      type=float, default=0.4)
    p.add_argument("--patience",     type=int,   default=10)
    p.add_argument("--num_workers",  type=int,   default=4)
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--device",       type=str,   default="cuda")
    p.add_argument("--metrics_avg",  type=str,   default="macro",
                   choices=["macro", "weighted", "micro"])
    p.add_argument("--monitor",      type=str,   default="val_loss",
                   help="Metric to monitor for early stopping and best-model saving")
    p.add_argument("--no_amp",       action="store_true", help="Disable mixed precision")
    return p.parse_args()


def compute_class_weights(
    targets: list[int], num_classes: int, device: torch.device
) -> torch.Tensor:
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
    aug_cfg = AugmentationConfig(image_size=(224, 224))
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
    print(f"[Data] Classes ({len(class_names)}): {class_names}")
    print(f"[Data] Train={len(train_loader.dataset)}  Val={len(val_loader.dataset)}")

    # ── Weighted CrossEntropy ─────────────────────────────────────────
    class_weights = compute_class_weights(
        train_loader.dataset.targets, args.num_classes, device
    )
    criterion = build_loss("cross_entropy", class_weights=class_weights)

    # ── Model ─────────────────────────────────────────────────────────
    model = ConvNeXtTinyClassifier(
        num_classes=args.num_classes,
        pretrained=True,
        dropout=args.dropout,
    )
    print(f"[Model] ConvNeXt-Tiny  trainable params: {model.count_parameters():,}")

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

    # ── Trainer ───────────────────────────────────────────────────────
    early_mode = "min" if "loss" in args.monitor else "max"
    trainer_cfg = ConvNeXtTrainerConfig(
        experiment_dir=args.exp_dir,
        max_epochs=args.epochs,
        device=str(device),
        mixed_precision=not args.no_amp,
        early_stopping_patience=args.patience,
        early_stopping_mode=early_mode,
        monitor_metric=args.monitor,
        metrics_average=args.metrics_avg,
    )

    # ── Save config snapshot ──────────────────────────────────────────
    exp_dir = Path(args.exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    with open(exp_dir / "config_snapshot.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    # ── Train ─────────────────────────────────────────────────────────
    trainer = ConvNeXtTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        scheduler=scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=trainer_cfg,
    )
    trainer.fit()

    # ── Confusion matrix from best checkpoint ────────────────────────
    ckpt_path = exp_dir / "checkpoints" / "best_convnext.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        plot_confusion_matrix(
            y_true=ckpt["val_targets"],
            y_pred=ckpt["val_preds"],
            class_names=class_names,
            save_path=exp_dir / "logs" / "confusion_matrix.png",
            normalize=True,
        )
        row = ckpt.get("epoch_row", {})
        print(
            f"\n[Done] Best epoch={ckpt['epoch']}  "
            f"{trainer_cfg.monitor_metric}={ckpt['best_value']:.6f}  "
            f"val_f1={row.get('val_f1', 'N/A')}"
        )


if __name__ == "__main__":
    main()
