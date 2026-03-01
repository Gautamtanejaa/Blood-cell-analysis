"""
Async wrapper around the YOLO predictor for FastAPI integration.
"""
from __future__ import annotations

import asyncio
import base64
import io
import time
from pathlib import Path
from typing import Dict, Any

from PIL import Image

from backend.core.config import settings
from backend.core.logging import get_logger
from inference.yolo_predictor import YOLOPredictor


logger = get_logger(__name__)


class PredictorService:
    """
    Async service wrapper around YOLOPredictor.

    The underlying YOLO model is loaded lazily on first prediction.
    All blocking operations are run in a thread pool executor.
    """

    def __init__(self) -> None:
        self._predictor: YOLOPredictor | None = None
        self._model_loaded = False

    def _ensure_loaded(self) -> None:
        """Load the YOLO model if not already loaded."""
        if self._predictor is None:
            checkpoint = Path(settings.YOLO_CHECKPOINT)
            if not checkpoint.exists():
                raise FileNotFoundError(
                    f"YOLO checkpoint not found: {checkpoint}. "
                    f"Train a model first or update YOLO_CHECKPOINT in settings."
                )
            logger.info(f"Loading YOLO model from {checkpoint} ...")
            self._predictor = YOLOPredictor.get_instance(str(checkpoint))
            self._model_loaded = True
            logger.info("YOLO model loaded successfully.")

    async def predict_from_file(
        self,
        file_path: str | Path,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
        max_detections: int | None = None,
    ) -> Dict[str, Any]:
        """
        Run async prediction on an image file.

        Parameters
        ----------
        file_path:
            Path to the image file.
        conf_threshold / iou_threshold / max_detections:
            Detection parameters; defaults from settings if None.

        Returns
        -------
        dict
            JSON-serializable prediction result with ``processing_time_ms``.
        """
        conf = conf_threshold if conf_threshold is not None else settings.CONF_THRESHOLD
        iou = iou_threshold if iou_threshold is not None else settings.IOU_THRESHOLD
        max_det = max_detections if max_detections is not None else settings.MAX_DETECTIONS

        self._ensure_loaded()

        # Run blocking prediction in executor
        loop = asyncio.get_event_loop()
        t0 = time.perf_counter()
        result = await loop.run_in_executor(
            None,
            self._predictor.predict,
            str(file_path),
            conf,
            iou,
            max_det,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        output = result.to_dict()
        output["processing_time_ms"] = round(elapsed_ms, 2)
        return output

    async def predict_from_base64(
        self,
        image_base64: str,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
        max_detections: int | None = None,
    ) -> Dict[str, Any]:
        """
        Run async prediction on a base64-encoded image.

        Parameters
        ----------
        image_base64:
            Base64-encoded image string (with or without data URI prefix).
        conf_threshold / iou_threshold / max_detections:
            Detection parameters.

        Returns
        -------
        dict
            JSON-serializable prediction result with ``processing_time_ms``.
        """
        conf = conf_threshold if conf_threshold is not None else settings.CONF_THRESHOLD
        iou = iou_threshold if iou_threshold is not None else settings.IOU_THRESHOLD
        max_det = max_detections if max_detections is not None else settings.MAX_DETECTIONS

        self._ensure_loaded()

        # Decode base64 → PIL Image
        loop = asyncio.get_event_loop()
        image = await loop.run_in_executor(None, self._decode_base64, image_base64)

        # Run prediction
        t0 = time.perf_counter()
        result = await loop.run_in_executor(
            None,
            self._predictor.predict,
            image,
            conf,
            iou,
            max_det,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        output = result.to_dict()
        output["processing_time_ms"] = round(elapsed_ms, 2)
        return output

    @property
    def is_loaded(self) -> bool:
        """Check if the model is currently loaded."""
        return self._model_loaded

    @staticmethod
    def _decode_base64(image_base64: str) -> Image.Image:
        """
        Decode a base64 string to a PIL Image.

        Handles data URI prefix (e.g., ``data:image/png;base64,<data>``).
        """
        # Strip data URI prefix if present
        if "," in image_base64:
            image_base64 = image_base64.split(",", 1)[1]

        img_bytes = base64.b64decode(image_base64)
        return Image.open(io.BytesIO(img_bytes)).convert("RGB")


# Global singleton instance
predictor_service = PredictorService()
