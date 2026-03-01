"""
SQLAlchemy ORM models for blood cell analysis database.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import List

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship

from database.base import Base


# ---------------------------------------------------------------------------
# ImageUpload
# ---------------------------------------------------------------------------

class ImageUpload(Base):
    """
    Stores uploaded image metadata and file location.

    Relationships
    -------------
    - One-to-many with ``ClassificationResult``
    - One-to-many with ``DetectionResult``
    - One-to-many with ``GeneratedReport``
    """

    __tablename__ = "image_uploads"

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        index=True,
        comment="Unique image upload ID",
    )
    filename = Column(String(255), nullable=False, comment="Original filename")
    file_path = Column(String(512), nullable=False, comment="Storage path on disk")
    file_size_bytes = Column(Integer, nullable=False, comment="File size in bytes")
    mime_type = Column(String(100), nullable=True, comment="MIME type (e.g., image/jpeg)")
    width = Column(Integer, nullable=True, comment="Image width in pixels")
    height = Column(Integer, nullable=True, comment="Image height in pixels")
    uploaded_at = Column(
        DateTime,
        default=datetime.utcnow,
        nullable=False,
        index=True,
        comment="Upload timestamp (UTC)",
    )
    updated_at = Column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
        comment="Last update timestamp (UTC)",
    )

    # Relationships
    classification_results = relationship(
        "ClassificationResult",
        back_populates="image",
        cascade="all, delete-orphan",
    )
    detection_results = relationship(
        "DetectionResult",
        back_populates="image",
        cascade="all, delete-orphan",
    )
    reports = relationship(
        "GeneratedReport",
        back_populates="image",
        cascade="all, delete-orphan",
    )

    # Indexes
    __table_args__ = (
        Index("idx_image_uploaded_at", "uploaded_at"),
        Index("idx_image_filename", "filename"),
    )

    def __repr__(self) -> str:
        return f"<ImageUpload(id={self.id}, filename={self.filename})>"


# ---------------------------------------------------------------------------
# ClassificationResult
# ---------------------------------------------------------------------------

class ClassificationResult(Base):
    """
    Stores classification predictions for an uploaded image.

    Relationships
    -------------
    - Many-to-one with ``ImageUpload``
    """

    __tablename__ = "classification_results"

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        index=True,
        comment="Unique classification result ID",
    )
    image_id = Column(
        UUID(as_uuid=True),
        ForeignKey("image_uploads.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="Foreign key to image_uploads",
    )
    model_name = Column(String(100), nullable=False, comment="Model architecture name")
    model_version = Column(String(50), nullable=True, comment="Model version or checkpoint ID")
    predicted_class_id = Column(Integer, nullable=False, comment="Predicted class index")
    predicted_class_name = Column(String(100), nullable=False, comment="Predicted class name")
    confidence = Column(Float, nullable=False, comment="Prediction confidence [0, 1]")
    top_k_predictions = Column(
        JSON,
        nullable=True,
        comment="Top-K predictions as JSON: [{class_id, class_name, confidence}, ...]",
    )
    processing_time_ms = Column(Float, nullable=True, comment="Inference time in milliseconds")
    created_at = Column(
        DateTime,
        default=datetime.utcnow,
        nullable=False,
        index=True,
        comment="Prediction timestamp (UTC)",
    )

    # Relationships
    image = relationship("ImageUpload", back_populates="classification_results")

    # Indexes
    __table_args__ = (
        Index("idx_classification_image_id", "image_id"),
        Index("idx_classification_created_at", "created_at"),
        Index("idx_classification_model_name", "model_name"),
        Index("idx_classification_predicted_class", "predicted_class_id"),
    )

    def __repr__(self) -> str:
        return (
            f"<ClassificationResult(id={self.id}, "
            f"predicted_class={self.predicted_class_name}, "
            f"confidence={self.confidence:.4f})>"
        )


# ---------------------------------------------------------------------------
# DetectionResult
# ---------------------------------------------------------------------------

class DetectionResult(Base):
    """
    Stores object detection predictions for an uploaded image.

    Relationships
    -------------
    - Many-to-one with ``ImageUpload``
    """

    __tablename__ = "detection_results"

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        index=True,
        comment="Unique detection result ID",
    )
    image_id = Column(
        UUID(as_uuid=True),
        ForeignKey("image_uploads.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="Foreign key to image_uploads",
    )
    model_name = Column(String(100), nullable=False, comment="Model architecture name (e.g., YOLOv8n)")
    model_version = Column(String(50), nullable=True, comment="Model version or checkpoint ID")
    num_detections = Column(Integer, nullable=False, default=0, comment="Total number of detections")
    detections = Column(
        JSON,
        nullable=False,
        comment="List of detections as JSON: [{bbox, class_id, class_name, confidence}, ...]",
    )
    conf_threshold = Column(Float, nullable=True, comment="Confidence threshold used")
    iou_threshold = Column(Float, nullable=True, comment="IoU threshold used for NMS")
    processing_time_ms = Column(Float, nullable=True, comment="Inference time in milliseconds")
    created_at = Column(
        DateTime,
        default=datetime.utcnow,
        nullable=False,
        index=True,
        comment="Detection timestamp (UTC)",
    )

    # Relationships
    image = relationship("ImageUpload", back_populates="detection_results")

    # Indexes
    __table_args__ = (
        Index("idx_detection_image_id", "image_id"),
        Index("idx_detection_created_at", "created_at"),
        Index("idx_detection_model_name", "model_name"),
        Index("idx_detection_num_detections", "num_detections"),
    )

    def __repr__(self) -> str:
        return (
            f"<DetectionResult(id={self.id}, "
            f"num_detections={self.num_detections}, "
            f"model={self.model_name})>"
        )


# ---------------------------------------------------------------------------
# GeneratedReport
# ---------------------------------------------------------------------------

class GeneratedReport(Base):
    """
    Stores generated analysis reports (PDF, HTML, JSON, etc.).

    Relationships
    -------------
    - Many-to-one with ``ImageUpload``
    """

    __tablename__ = "generated_reports"

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        index=True,
        comment="Unique report ID",
    )
    image_id = Column(
        UUID(as_uuid=True),
        ForeignKey("image_uploads.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="Foreign key to image_uploads",
    )
    report_type = Column(
        String(50),
        nullable=False,
        comment="Report format: 'pdf', 'html', 'json', 'csv', etc.",
    )
    report_title = Column(String(255), nullable=True, comment="Human-readable report title")
    report_path = Column(String(512), nullable=True, comment="File path if saved to disk")
    report_content = Column(Text, nullable=True, comment="Report content (for text-based formats)")
    metadata = Column(
        JSON,
        nullable=True,
        comment="Additional metadata as JSON (e.g., generation parameters)",
    )
    file_size_bytes = Column(Integer, nullable=True, comment="Report file size in bytes")
    generated_at = Column(
        DateTime,
        default=datetime.utcnow,
        nullable=False,
        index=True,
        comment="Report generation timestamp (UTC)",
    )
    updated_at = Column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
        comment="Last update timestamp (UTC)",
    )

    # Relationships
    image = relationship("ImageUpload", back_populates="reports")

    # Indexes
    __table_args__ = (
        Index("idx_report_image_id", "image_id"),
        Index("idx_report_generated_at", "generated_at"),
        Index("idx_report_type", "report_type"),
    )

    def __repr__(self) -> str:
        return (
            f"<GeneratedReport(id={self.id}, "
            f"type={self.report_type}, "
            f"title={self.report_title})>"
        )
