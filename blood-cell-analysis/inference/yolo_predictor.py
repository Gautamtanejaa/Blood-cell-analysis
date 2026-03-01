"""
Thread-safe singleton YOLO inference module for blood-cell detection.

Requires: pip install ultralytics pillow
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from PIL import Image


@dataclass
class DetectionResult:
    """
    Single detection result.

    Attributes
    ----------
    bbox:
        Bounding box ``[x_min, y_min, x_max, y_max]`` in absolute pixel coords.
    class_id:
        Integer class index.
    class_name:
        Human-readable class name.
    confidence:
        Detection confidence score in [0, 1].
    """
    bbox: List[float]
    class_id: int
    class_name: str
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bbox": self.bbox,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
        }


@dataclass
class PredictionOutput:
    """
    Full prediction output for a single image.

    Attributes
    ----------
    detections:
        List of ``DetectionResult`` instances.
    image_width:
        Original image width in pixels.
    image_height:
        Original image height in pixels.
    """
    detections: List[DetectionResult] = field(default_factory=list)
    image_width: int = 0
    image_height: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "detections": [d.to_dict() for d in self.detections],
            "image_width": self.image_width,
            "image_height": self.image_height,
            "num_detections": len(self.detections),
        }


# ---------------------------------------------------------------------------
# Singleton YOLO predictor
# ---------------------------------------------------------------------------

class YOLOPredictor:
    """
    Thread-safe singleton wrapper around a YOLOv8 model.

    The model is loaded once on first access and cached for subsequent calls.
    All methods are protected by a lock to ensure thread safety.

    Examples
    --------
    >>> predictor = YOLOPredictor.get_instance("experiments/yolo_run/train/weights/best.pt")
    >>> result = predictor.predict("path/to/image.jpg", conf_threshold=0.5)
    >>> print(result.to_dict())
    """

    _instance: Optional["YOLOPredictor"] = None
    _lock = threading.Lock()

    def __init__(self, checkpoint_path: str | Path) -> None:
        """
        Private constructor — use ``get_instance()`` instead.

        Parameters
        ----------
        checkpoint_path:
            Path to a trained YOLOv8 checkpoint (``.pt`` file).
        """
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError("pip install ultralytics") from exc

        self.checkpoint_path = Path(checkpoint_path).resolve()
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        print(f"[YOLOPredictor] Loading model from {self.checkpoint_path} ...")
        self._model = YOLO(str(self.checkpoint_path))
        self._class_names: List[str] = self._model.names  # dict {0: 'class_0', ...}
        print(f"[YOLOPredictor] Model loaded. Classes: {list(self._class_names.values())}")

    @classmethod
    def get_instance(cls, checkpoint_path: str | Path) -> "YOLOPredictor":
        """
        Get or create the singleton ``YOLOPredictor`` instance.

        If an instance already exists and ``checkpoint_path`` differs from
        the cached checkpoint, the old instance is discarded and a new one
        is created.

        Parameters
        ----------
        checkpoint_path:
            Path to a trained YOLOv8 checkpoint.

        Returns
        -------
        YOLOPredictor
            Singleton instance.
        """
        checkpoint_path = Path(checkpoint_path).resolve()
        with cls._lock:
            if cls._instance is None or cls._instance.checkpoint_path != checkpoint_path:
                cls._instance = cls(checkpoint_path)
        return cls._instance

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_detections: int = 300,
    ) -> PredictionOutput:
        """
        Run inference on a single image.

        Parameters
        ----------
        image:
            Input image — file path (str/Path), PIL Image, or numpy array (HWC).
        conf_threshold:
            Minimum confidence score to keep a detection.
        iou_threshold:
            NMS IoU threshold.
        max_detections:
            Maximum number of detections to return per image.

        Returns
        -------
        PredictionOutput
            Structured detection results.
        """
        with self._lock:
            # Validate and load image
            pil_img = self._validate_image(image)
            w, h = pil_img.size

            # Run inference
            results = self._model.predict(
                source=pil_img,
                conf=conf_threshold,
                iou=iou_threshold,
                max_det=max_detections,
                verbose=False,
            )

            # Parse results (YOLOv8 returns a list; single image → results[0])
            detections: List[DetectionResult] = []
            if results and len(results) > 0:
                r = results[0]
                boxes = r.boxes  # ultralytics.engine.results.Boxes object
                for i in range(len(boxes)):
                    xyxy = boxes.xyxy[i].cpu().numpy()  # [x1, y1, x2, y2]
                    conf = float(boxes.conf[i].cpu().numpy())
                    cls_id = int(boxes.cls[i].cpu().numpy())
                    cls_name = self._class_names.get(cls_id, f"class_{cls_id}")

                    detections.append(
                        DetectionResult(
                            bbox=xyxy.tolist(),
                            class_id=cls_id,
                            class_name=cls_name,
                            confidence=conf,
                        )
                    )

            return PredictionOutput(
                detections=detections,
                image_width=w,
                image_height=h,
            )

    def predict_batch(
        self,
        images: List[Union[str, Path, Image.Image, np.ndarray]],
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_detections: int = 300,
    ) -> List[PredictionOutput]:
        """
        Run inference on a batch of images.

        Parameters
        ----------
        images:
            List of input images (same formats as ``predict``).
        conf_threshold / iou_threshold / max_detections:
            Same as ``predict``.

        Returns
        -------
        List[PredictionOutput]
            One ``PredictionOutput`` per input image.
        """
        with self._lock:
            # Validate all images
            pil_images = [self._validate_image(img) for img in images]
            sizes = [(img.size[0], img.size[1]) for img in pil_images]

            # Batch inference
            results = self._model.predict(
                source=pil_images,
                conf=conf_threshold,
                iou=iou_threshold,
                max_det=max_detections,
                verbose=False,
            )

            outputs: List[PredictionOutput] = []
            for idx, r in enumerate(results):
                w, h = sizes[idx]
                detections: List[DetectionResult] = []
                boxes = r.boxes
                for i in range(len(boxes)):
                    xyxy = boxes.xyxy[i].cpu().numpy()
                    conf = float(boxes.conf[i].cpu().numpy())
                    cls_id = int(boxes.cls[i].cpu().numpy())
                    cls_name = self._class_names.get(cls_id, f"class_{cls_id}")
                    detections.append(
                        DetectionResult(
                            bbox=xyxy.tolist(),
                            class_id=cls_id,
                            class_name=cls_name,
                            confidence=conf,
                        )
                    )
                outputs.append(
                    PredictionOutput(
                        detections=detections,
                        image_width=w,
                        image_height=h,
                    )
                )
            return outputs

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_image(image: Union[str, Path, Image.Image, np.ndarray]) -> Image.Image:
        """
        Convert various image formats to a PIL Image.

        Raises
        ------
        ValueError:
            If the input is not a valid image.
        FileNotFoundError:
            If a file path is provided but the file does not exist.
        """
        if isinstance(image, (str, Path)):
            path = Path(image)
            if not path.exists():
                raise FileNotFoundError(f"Image file not found: {path}")
            return Image.open(path).convert("RGB")

        if isinstance(image, Image.Image):
            return image.convert("RGB")

        if isinstance(image, np.ndarray):
            # Assume HWC uint8
            if image.ndim == 2:
                # Grayscale → RGB
                return Image.fromarray(image, mode="L").convert("RGB")
            if image.ndim == 3 and image.shape[2] in (3, 4):
                return Image.fromarray(image).convert("RGB")
            raise ValueError(f"Unsupported numpy array shape: {image.shape}")

        raise ValueError(
            f"Unsupported image type: {type(image)}. "
            "Expected str, Path, PIL.Image, or np.ndarray."
        )


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def predict_image(
    checkpoint_path: str | Path,
    image: Union[str, Path, Image.Image, np.ndarray],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    max_detections: int = 300,
) -> Dict[str, Any]:
    """
    One-shot prediction function using the singleton predictor.

    Parameters
    ----------
    checkpoint_path:
        Path to a trained YOLOv8 checkpoint.
    image:
        Input image (file path, PIL Image, or numpy array).
    conf_threshold / iou_threshold / max_detections:
        Detection thresholds.

    Returns
    -------
    dict
        JSON-serializable dict with keys:
        ``detections``, ``image_width``, ``image_height``, ``num_detections``.
    """
    predictor = YOLOPredictor.get_instance(checkpoint_path)
    result = predictor.predict(
        image=image,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        max_detections=max_detections,
    )
    return result.to_dict()
