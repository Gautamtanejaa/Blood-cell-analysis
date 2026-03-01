"""
YOLOv8 training entry-point for blood-cell detection.

Workflow
--------
1. Validate dataset folder structure.
2. Generate dataset YAML (or use existing one).
3. Train YOLOv8 with early stopping + best checkpoint.
4. Validate best checkpoint → report mAP.
5. Export best checkpoint to ONNX.

Usage
-----
python scripts/train_yolo.py \
    --data_root   data/raw \
    --num_classes 8 \
    --variant     yolov8s \
    --epochs      100 \
    --imgsz       640 \
    --batch       16 \
    --patience    20 \
    --out_dir     experiments/yolo_run \
    --device      0

# Use an existing dataset YAML instead of auto-generating one:
python scripts/train_yolo.py \
    --data_yaml   data/raw/dataset.yaml \
    --num_classes 8 \
    --variant     yolov8n
"""
from __future__ import annotations

import argparse
from pathlib import Path

from datasets.yolo_dataset import build_yolo_yaml, validate_yolo_structure
from inference.onnx_export import ONNXExportConfig, export_yolo_onnx, verify_onnx
from training.yolo_trainer import YOLOTrainer, YOLOTrainerConfig


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train YOLOv8 on blood-cell detection data")

    # Data
    data_grp = p.add_mutually_exclusive_group(required=True)
    data_grp.add_argument(
        "--data_root", type=str,
        help="Dataset root following the YOLO folder layout "
             "(images/train, images/val, labels/train, labels/val)"
    )
    data_grp.add_argument(
        "--data_yaml", type=str,
        help="Path to a pre-existing dataset YAML (skips auto-generation)"
    )

    p.add_argument("--num_classes",   type=int,   default=8)
    p.add_argument("--train_subdir",  type=str,   default="images/train")
    p.add_argument("--val_subdir",    type=str,   default="images/val")

    # Model
    p.add_argument("--variant",       type=str,   default="yolov8n",
                   choices=["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"])
    p.add_argument("--no_pretrain",   action="store_true",
                   help="Train from scratch (random initialisation)")

    # Training
    p.add_argument("--epochs",        type=int,   default=100)
    p.add_argument("--imgsz",         type=int,   default=640)
    p.add_argument("--batch",         type=int,   default=16)
    p.add_argument("--lr0",           type=float, default=1e-2)
    p.add_argument("--lrf",           type=float, default=1e-2)
    p.add_argument("--weight_decay",  type=float, default=5e-4)
    p.add_argument("--warmup_epochs", type=int,   default=3)
    p.add_argument("--patience",      type=int,   default=20,
                   help="Early stopping patience (0 = disabled)")
    p.add_argument("--workers",       type=int,   default=8)
    p.add_argument("--device",        type=str,   default="0",
                   help="Device string: '0', '0,1', 'cpu'")
    p.add_argument("--no_amp",        action="store_true",
                   help="Disable mixed precision training")
    p.add_argument("--seed",          type=int,   default=42)
    p.add_argument("--out_dir",       type=str,   default="experiments/yolo_run")

    # ONNX export
    p.add_argument("--onnx_opset",    type=int,   default=17)
    p.add_argument("--onnx_dynamic",  action="store_true", default=True,
                   help="Dynamic batch/spatial axes in exported ONNX")
    p.add_argument("--onnx_simplify", action="store_true",
                   help="Run onnxsim after export (requires onnxsim)")
    p.add_argument("--no_onnx",       action="store_true",
                   help="Skip ONNX export")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)

    # ── Step 1: Dataset YAML ───────────────────────────────────────────
    if args.data_yaml:
        data_yaml = Path(args.data_yaml).resolve()
        print(f"[Setup] Using existing dataset YAML: {data_yaml}")
    else:
        validate_yolo_structure(args.data_root)
        data_yaml = build_yolo_yaml(
            root=args.data_root,
            num_classes=args.num_classes,
            train_subdir=args.train_subdir,
            val_subdir=args.val_subdir,
        )

    # ── Step 2: Trainer config ─────────────────────────────────────────
    cfg = YOLOTrainerConfig(
        model_variant=args.variant,
        pretrained=not args.no_pretrain,
        data_yaml=str(data_yaml),
        experiment_dir=str(out_dir),
        image_size=args.imgsz,
        batch_size=args.batch,
        max_epochs=args.epochs,
        lr0=args.lr0,
        lrf=args.lrf,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        patience=args.patience,
        device=args.device,
        workers=args.workers,
        amp=not args.no_amp,
        seed=args.seed,
    )

    print(f"\n[Config] variant={cfg.model_variant}  pretrained={cfg.pretrained}")
    print(f"[Config] epochs={cfg.max_epochs}  patience={cfg.patience}  "
          f"imgsz={cfg.image_size}  batch={cfg.batch_size}")
    print(f"[Config] device={cfg.device}  AMP={cfg.amp}  seed={cfg.seed}")

    # ── Step 3: Train ──────────────────────────────────────────────────
    trainer = YOLOTrainer(cfg)
    best_ckpt = trainer.fit()

    # ── Step 4: Validate best checkpoint ──────────────────────────────
    print("\n[Validation] Running validation on best checkpoint ...")
    trainer.validate(checkpoint=best_ckpt)

    # ── Step 5: ONNX export ────────────────────────────────────────────
    if not args.no_onnx:
        onnx_path = out_dir / "weights" / f"{args.variant}.onnx"
        export_cfg = ONNXExportConfig(
            opset=args.onnx_opset,
            image_size=args.imgsz,
            dynamic_axes=args.onnx_dynamic,
            simplify=args.onnx_simplify,
        )
        exported_path = export_yolo_onnx(
            checkpoint=best_ckpt,
            save_path=onnx_path,
            cfg=export_cfg,
        )
        verify_onnx(exported_path)

    print(f"\n[Done] All outputs saved → {out_dir.resolve()}")
    print(f"       Best checkpoint : {best_ckpt}")
    if not args.no_onnx:
        print(f"       ONNX model      : {onnx_path}")


if __name__ == "__main__":
    main()
