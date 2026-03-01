"""
Health check router.
"""
from __future__ import annotations

import time

from fastapi import APIRouter

from backend.core.config import settings
from backend.models.schemas import HealthResponse
from backend.services.predictor import predictor_service


router = APIRouter(prefix="/health", tags=["Health"])

_start_time = time.time()


@router.get("/", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """
    Health check endpoint.

    Returns service status, version, model load state, and uptime.
    """
    uptime = time.time() - _start_time
    return HealthResponse(
        status="healthy",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        model_loaded=predictor_service.is_loaded,
        uptime_seconds=round(uptime, 2),
    )
