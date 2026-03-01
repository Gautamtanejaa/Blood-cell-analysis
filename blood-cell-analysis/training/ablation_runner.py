from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from datasets.blood_cell_dataset import BloodCellDataset, _discover_samples, _split_indices, set_seed
from datasets.transforms import AugmentationConfig, build_train_transforms, build_val_transforms
from evaluation.evaluator import ModelEvalResult, evaluate_model
from models.classification import build_classifier
from torch.utils.data import DataLoader
from training.ablation_config import AblationCondition
from training.callbacks import CSVLogger, EarlyStopping
from training.losses import build_loss
from training.optimizers import build_optimizer
from training.schedulers import build_cosine_scheduler
from training.trainer import Trainer, TrainerConfig


def _compute_class_weights(
    targets: List[int], num_classes: int, device: torch.device
) -> torch.Tensor:
    counts = Counter(targets)
    total = len(targets)
    weights = [total / (num_classes * counts.get(i, 1)) for i in range(num_classes)]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def run_ablation_condition(
    condition: AblationCondition,
    data_root: str,
    arch: str,
    num_classes: int,
    base_exp_dir: str,
    val_fraction: float = 0.2,
    seed: int = 42,
    batch_size: int = 32,
    num_workers: int = 4,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    max_epochs: int = 50,
    warmup_epochs: int = 3,
    early_stopping_patience: int = 8,
    dropout: float = 0.3,
    device_str: str = "cuda",
    mixed_precision: bool = True,
    metrics_average: str = "macro",
) -> ModelEvalResult:
    """
    Train and evaluate a model under a single ablation condition.

    Parameters
    ----------
    condition:
        ``AblationCondition`` instance defining which components are toggled.
    data_root:
        Root directory of the dataset (one sub-dir per class).
    arch:
        Classifier architecture key accepted by ``build_classifier``.
    num_classes:
        Number of output classes.
    base_exp_dir:
        Parent directory; a sub-directory named ``condition.name`` is created.
    All remaining parameters mirror those in ``scripts/train_convnext.py``.

    Returns
    -------
    ``ModelEvalResult`` on the validation split.
    """
    set_seed(seed)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    exp_dir = Path(base_exp_dir) / condition.name
    exp_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"[Ablation] Condition : {condition.name}")
    print(f"           Desc      : {condition.description}")
    print(f"           Dir       : {exp_dir}")
    print(f"{'='*70}")

    # ── Transforms ────────────────────────────────────────────────────
    aug_cfg = AugmentationConfig(image_size=condition.image_size)
    train_tf = (
        build_train_transforms(aug_cfg)
        if condition.use_augmentation
        else build_val_transforms(aug_cfg)          # no augmentation → val pipeline
    )
    val_tf = build_val_transforms(aug_cfg)

    # ── Datasets ──────────────────────────────────────────────────────
    root = Path(data_root)
    all_paths, all_labels, _ = _discover_samples(root)
    train_idx, val_idx = _split_indices(all_labels, val_fraction, seed)

    train_dataset = BloodCellDataset(root=root, indices=train_idx, transform=train_tf)
    val_dataset   = BloodCellDataset(root=root, indices=val_idx,   transform=val_tf)

    train_sampler = train_dataset.get_weighted_sampler()
    pin = device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=num_workers > 0,
    )

    # ── Model ─────────────────────────────────────────────────────────
    model = build_classifier(
        arch=arch,
        num_classes=num_classes,
        pretrained=condition.use_pretrained,
        dropout=dropout,
    )

    # ── Loss ──────────────────────────────────────────────────────────
    if condition.use_class_weights:
        class_weights = _compute_class_weights(train_dataset.targets, num_classes, device)
    else:
        class_weights = None
    criterion = build_loss("cross_entropy", class_weights=class_weights)

    # ── Optimizer + Scheduler ─────────────────────────────────────────
    optimizer = build_optimizer("adamw", model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = build_cosine_scheduler(
        optimizer=optimizer,
        T_max=max(1, max_epochs - warmup_epochs),
        warmup_epochs=warmup_epochs,
    )

    # ── Trainer ───────────────────────────────────────────────────────
    trainer_cfg = TrainerConfig(
        experiment_dir=str(exp_dir),
        max_epochs=max_epochs,
        device=device_str,
        mixed_precision=mixed_precision,
        early_stopping_patience=early_stopping_patience,
        early_stopping_mode="min",
        monitor_metric="val_loss",
    )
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

    # ── Load best checkpoint for evaluation ───────────────────────────
    ckpt_path = exp_dir / "checkpoints" / "best_model.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"  [Ablation] Loaded best checkpoint (epoch={ckpt['epoch']})")

    # ── Evaluate ──────────────────────────────────────────────────────
    result = evaluate_model(
        model=model,
        model_name=condition.name,
        loader=val_loader,
        num_classes=num_classes,
        device=device,
        amp_enabled=mixed_precision and device.type == "cuda",
        metrics_average=metrics_average,
    )

    # ── Persist per-condition metrics JSON ────────────────────────────
    metrics_path = exp_dir / "eval_metrics.json"
    with metrics_path.open("w") as f:
        json.dump(
            {
                "condition": condition.name,
                "description": condition.description,
                **result.to_flat_dict(),
            },
            f,
            indent=2,
        )
    print(f"  [Ablation] Metrics → {metrics_path}")
    print(f"  {result.metrics}")

    return result
