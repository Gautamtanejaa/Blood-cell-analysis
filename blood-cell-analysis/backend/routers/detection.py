"""
Detection endpoints: image upload and analysis.
"""
from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from backend.core.config import settings
from backend.core.logging import get_logger
from backend.models.schemas import AnalyzeRequest, DetectionResponse, ErrorResponse
from backend.services.predictor import predictor_service


router = APIRouter(prefix="/detect", tags=["Detection"])
logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Upload endpoint
# ---------------------------------------------------------------------------

@router.post("/upload", response_model=DetectionResponse, responses={400: {"model": ErrorResponse}, 413: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
async def upload_and_detect(
    file: UploadFile = File(..., description="Image file to analyze"),
    conf_threshold: float = settings.CONF_THRESHOLD,
    iou_threshold: float = settings.IOU_THRESHOLD,
    max_detections: int = settings.MAX_DETECTIONS,
) -> DetectionResponse:
    """
    Upload an image file and run object detection.

    **Parameters:**
    - `file`: Image file (JPEG, PNG, BMP, WebP)
    - `conf_threshold`: Minimum confidence score (0.0 - 1.0)
    - `iou_threshold`: NMS IoU threshold (0.0 - 1.0)
    - `max_detections`: Maximum detections per image

    **Returns:**
    - List of detections with bounding boxes, class names, and confidence scores
    """
    # Validate file extension
    if file.filename is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required",
        )

    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file type: {file_ext}. Allowed: {settings.ALLOWED_EXTENSIONS}",
        )

    # Validate file size
    file.file.seek(0, 2)
    file_size = file.file.tell()
    file.file.seek(0)
    max_size_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if file_size > max_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large: {file_size / 1024 / 1024:.2f} MB. Max: {settings.MAX_UPLOAD_SIZE_MB} MB",
        )

    # Save uploaded file
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_id = uuid.uuid4().hex
    save_path = upload_dir / f"{file_id}{file_ext}"

    try:
        with save_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        logger.info(f"Uploaded file saved: {save_path}")
    except Exception as e:
        logger.error(f"Failed to save uploaded file: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save uploaded file",
        )
    finally:
        file.file.close()

    # Run detection
    try:
        result = await predictor_service.predict_from_file(
            file_path=save_path,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
        )
        logger.info(f"Detection complete: {result['num_detections']} objects found")
        return DetectionResponse(**result)
    except FileNotFoundError as e:
        logger.error(f"Model checkpoint not found: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model checkpoint not found. Please train a model first.",
        )
    except Exception as e:
        logger.error(f"Detection failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Detection failed: {str(e)}",
        )
    finally:
        # Clean up uploaded file
        if save_path.exists():
            save_path.unlink()
            logger.debug(f"Cleaned up temporary file: {save_path}")


# ---------------------------------------------------------------------------
# Analyze endpoint (base64)
# ---------------------------------------------------------------------------

@router.post("/analyze", response_model=DetectionResponse, responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
async def analyze_base64(request: AnalyzeRequest) -> DetectionResponse:
    """
    Analyze a base64-encoded image.

    **Request body:**
    ```json
    {
      "image_base64": "iVBORw0KGgoAAAANSUhEUgAA...",
      "conf_threshold": 0.25,
      "iou_threshold": 0.45,
      "max_detections": 300
    }
    ```

    **Returns:**
    - List of detections with bounding boxes, class names, and confidence scores
    """
    try:
        result = await predictor_service.predict_from_base64(
            image_base64=request.image_base64,
            conf_threshold=request.conf_threshold,
            iou_threshold=request.iou_threshold,
            max_detections=request.max_detections,
        )
        logger.info(f"Analysis complete: {result['num_detections']} objects found")
        return DetectionResponse(**result)
    except ValueError as e:
        logger.error(f"Invalid base64 image: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid base64 image: {str(e)}",
        )
    except FileNotFoundError as e:
        logger.error(f"Model checkpoint not found: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model checkpoint not found. Please train a model first.",
        )
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Analysis failed: {str(e)}",
        )
