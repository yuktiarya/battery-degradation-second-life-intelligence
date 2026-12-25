"""Battery analysis and history endpoints."""

from __future__ import annotations

import io
from typing import Any

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from backend.app.database import (
    fetch_analysis_history,
    fetch_battery_history,
    insert_analysis_record,
)
from backend.app.schemas import (
    AnalysisHistoryItem,
    BatteryAnalyzeRequest,
    BatteryAnalyzeResponse,
)
from src.prediction.predict import analyze_battery_dataframe

router = APIRouter(prefix="/api/battery", tags=["Battery Analysis"])


def _save_analysis_record(result: dict[str, Any]) -> dict[str, Any]:
    """Persist analysis summary into SQLite and attach record metadata."""
    sl = result["second_life_assessment"]
    saved = insert_analysis_record(
        battery_id=result["battery_id"],
        estimated_soh=result["estimated_soh_rated_pct"],
        predicted_capacity=result["predicted_next_capacity_ah"],
        estimated_rul=result["estimated_rul_cycles"],
        second_life_category=sl["category"],
        current_capacity=result["current_capacity_ah"],
        latest_cycle=result["latest_cycle"],
    )
    return {
        **result,
        "record_id": saved["record_id"],
        "analysis_date": saved["analysis_date"],
    }


def _run_analysis_with_error_handling(
    df: pd.DataFrame, battery_id: str | None = None
) -> BatteryAnalyzeResponse:
    """Invoke shared src.prediction pipeline and map errors to clean HTTP status codes."""
    try:
        result = analyze_battery_dataframe(df, battery_id=battery_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model artifacts could not be loaded: {exc}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {exc}",
        ) from exc

    full_result = _save_analysis_record(result)
    return BatteryAnalyzeResponse(**full_result)


@router.post("/analyze", response_model=BatteryAnalyzeResponse)
def analyze_battery_json(payload: BatteryAnalyzeRequest) -> BatteryAnalyzeResponse:
    """Analyze battery cycling data provided as structured JSON records."""
    df = pd.DataFrame([c.model_dump() for c in payload.cycles])
    return _run_analysis_with_error_handling(df, battery_id=payload.battery_id)


@router.post("/analyze/upload", response_model=BatteryAnalyzeResponse)
async def analyze_battery_csv(
    file: UploadFile = File(..., description="CSV file with discharge cycle records"),
    battery_id: str | None = Form(default=None),
) -> BatteryAnalyzeResponse:
    """Analyze battery cycling data uploaded as a CSV file."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please upload a valid .csv file.",
        )

    raw_bytes = await file.read()
    if not raw_bytes or not raw_bytes.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded CSV file is empty.",
        )

    try:
        text = raw_bytes.decode("utf-8-sig")
        df = pd.read_csv(io.StringIO(text))
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV file must be UTF-8 encoded text.",
        ) from exc
    except pd.errors.EmptyDataError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded CSV contains no readable rows or columns.",
        ) from exc
    except pd.errors.ParserError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid CSV format: {exc}",
        ) from exc

    clean_bat_id = battery_id.strip() if battery_id and battery_id.strip() else None
    return _run_analysis_with_error_handling(df, battery_id=clean_bat_id)


@router.get("/history", response_model=list[AnalysisHistoryItem])
def get_analysis_history(limit: int = 100) -> list[AnalysisHistoryItem]:
    """Return saved battery analysis records from SQLite (newest first)."""
    records = fetch_analysis_history(limit=limit)
    return [AnalysisHistoryItem(**r) for r in records]


@router.get("/{battery_id}", response_model=list[AnalysisHistoryItem])
def get_battery_details(battery_id: str) -> list[AnalysisHistoryItem]:
    """Return saved analysis history for a specific battery_id from SQLite."""
    records = fetch_battery_history(battery_id=battery_id)
    if not records:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No analysis records found for battery_id '{battery_id}'.",
        )
    return [AnalysisHistoryItem(**r) for r in records]
