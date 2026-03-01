"""
Pydantic models for request/response validation.
"""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Detection schemas
# ---------------------------------------------------------------------------

class BoundingBox(BaseModel):
    """Bounding box coordinates in absolute pixels."""
    x_min: float = Field(..., ge=0, description="Left edge")
    y_min: float = Field(..., ge=0, description="Top edge")
    x_max: float = Field(..., ge=0, description="Right edge")
    y_max: float = Field(..., ge=0, description="Bottom edge")

    @field_validator("x_max")
    @classmethod
    def validate_x_max(cls, v: float, info) -> float:
        if "x_min" in info.data and v <= info.data["x_min"]:
            raise ValueError("x_max must be greater than x_min")
        return v

    @field_validator("y_max")
    @classmethod
    def validate_y_max(cls, v: float, info) -> float:
        if "y_min" in info.data and v <= info.data["y_min"]:
            raise ValueError("y_max must be greater than y_min")
        return v


class Detection(BaseModel):
    """Single object detection."""
    bbox: List[float] = Field(..., min_length=4, max_length=4, description="[x_min, y_min, x_max, y_max]")
    class_id: int = Field(..., ge=0)
    class_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class DetectionResponse(BaseModel):
    """Response from the detection endpoint."""
    detections: List[Detection]
    image_width: int = Field(..., gt=0)
    image_height: int = Field(..., gt=0)
    num_detections: int = Field(..., ge=0)
    processing_time_ms: Optional[float] = None


class AnalyzeRequest(BaseModel):
    """Request body for the analyze endpoint (base64 image)."""
    image_base64: str = Field(..., description="Base64-encoded image string")
    conf_threshold: float = Field(0.25, ge=0.0, le=1.0)
    iou_threshold: float = Field(0.45, ge=0.0, le=1.0)
    max_detections: int = Field(300, ge=1, le=1000)


# ---------------------------------------------------------------------------
# Health schemas
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(..., description="Service status: 'healthy' or 'unhealthy'")
    app_name: str
    version: str
    model_loaded: bool
    uptime_seconds: Optional[float] = None


# ---------------------------------------------------------------------------
# Error schemas
# ---------------------------------------------------------------------------

class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str
    detail: Optional[str] = None
    status_code: int


# ---------------------------------------------------------------------------
# Chat schemas
# ---------------------------------------------------------------------------

class ChatMessagePayload(BaseModel):
    """Client chat message payload item."""
    role: str = Field(..., description="'user' or 'model'")
    content: str


class ChatAskRequest(BaseModel):
    """Request body for hematology chat ask endpoint."""
    question: str = Field(..., min_length=1)
    history: List[ChatMessagePayload] = Field(default_factory=list)


class ChatReference(BaseModel):
    """Reference entry in chat response."""
    source: str
    detail: Optional[str] = None


class ChatAskResponse(BaseModel):
    """Structured response for hematology chat answers."""
    answer: str
    references_section: List[ChatReference]
    confidence_note: str
    disclaimer: str
    out_of_domain: bool = False
