"""Analytics and model metadata endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, status

from backend.app.database import fetch_overview_summary
from src.prediction.predict import load_model_artifacts

router = APIRouter(prefix="/api/analytics", tags=["Analytics"])


@router.get("/models")
def get_model_metadata() -> dict[str, Any]:
    """Return trained model configuration and validation metrics."""
    try:
        artifacts = load_model_artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model artifacts unavailable: {exc}",
        ) from exc

    return artifacts.config


@router.get("/summary")
def get_overview_summary() -> dict[str, Any]:
    """Return aggregate overview metrics computed strictly from stored SQLite records."""
    return fetch_overview_summary()
