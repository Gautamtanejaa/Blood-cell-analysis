"""
Build and validate a YOLOv8-compatible dataset YAML from a folder layout.

Expected layout (YOLO format)
------------------------------
    root/
        images/
            train/  *.jpg | *.png | ...
            val/    *.jpg | *.png | ...
        labels/
            train/  *.txt   (one file per image, YOLO format)
            val/    *.txt

Each label file: one line per box → ``<class_id> <cx> <cy> <w> <h>``
                 all values normalised to [0, 1].

The class list is read from an optional ``classes.txt`` in ``root/``.
If absent, class names are inferred as ``class_0 … class_{N-1}``.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import yaml


_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def _count_images(split_dir: Path) -> int:
    return sum(1 for p in split_dir.iterdir() if p.suffix.lower() in _IMAGE_EXTS)


def read_class_names(root: Path, num_classes: int) -> List[str]:
    """
    Read class names from ``root/classes.txt`` (one name per line).
    Falls back to ``["class_0", ..., "class_{N-1}"]`` if the file is absent.
    """
    classes_txt = root / "classes.txt"
    if classes_txt.exists():
        names = [l.strip() for l in classes_txt.read_text().splitlines() if l.strip()]
        if names:
            return names
    return [f"class_{i}" for i in range(num_classes)]


def build_yolo_yaml(
    root: str | Path,
    num_classes: int,
    save_path: Optional[str | Path] = None,
    train_subdir: str = "images/train",
    val_subdir: str = "images/val",
) -> Path:
    """
    Generate a YOLOv8-compatible ``dataset.yaml`` file.

    Parameters
    ----------
    root:
        Absolute path to the dataset root directory.
    num_classes:
        Number of object classes.
    save_path:
        Destination for the YAML file.  Defaults to ``root/dataset.yaml``.
    train_subdir:
        Path of the training images directory relative to ``root``.
    val_subdir:
        Path of the validation images directory relative to ``root``.

    Returns
    -------
    Path
        Absolute path to the written YAML file.
    """
    root = Path(root).resolve()
    save_path = Path(save_path).resolve() if save_path else root / "dataset.yaml"

    train_dir = root / train_subdir
    val_dir = root / val_subdir

    if not train_dir.exists():
        raise FileNotFoundError(f"Training images not found: {train_dir}")
    if not val_dir.exists():
        raise FileNotFoundError(f"Validation images not found: {val_dir}")

    class_names = read_class_names(root, num_classes)
    if len(class_names) != num_classes:
        raise ValueError(
            f"classes.txt has {len(class_names)} entries but num_classes={num_classes}"
        )

    n_train = _count_images(train_dir)
    n_val = _count_images(val_dir)
    print(f"[YOLODataset] train={n_train} images  val={n_val} images")
    print(f"[YOLODataset] Classes: {class_names}")

    data: dict = {
        "path": str(root),
        "train": train_subdir,
        "val": val_subdir,
        "nc": num_classes,
        "names": class_names,
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    print(f"[YOLODataset] YAML saved → {save_path}")
    return save_path


def validate_yolo_structure(root: str | Path) -> None:
    """
    Validate that ``root`` conforms to the expected YOLO folder layout.
    Raises ``FileNotFoundError`` with a descriptive message on the first failure.
    """
    root = Path(root).resolve()
    required = [
        root / "images" / "train",
        root / "images" / "val",
        root / "labels" / "train",
        root / "labels" / "val",
    ]
    for d in required:
        if not d.is_dir():
            raise FileNotFoundError(
                f"Expected directory not found: {d}\n"
                "Ensure the dataset follows the layout:\n"
                "  root/images/train/   root/images/val/\n"
                "  root/labels/train/   root/labels/val/"
            )
    print(f"[YOLODataset] Structure OK: {root}")
