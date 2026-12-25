"""Pydantic schemas for request validation and API responses."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class CycleRecordInput(BaseModel):
    """Single discharge cycle measurement input."""

    battery_id: str = Field(..., min_length=1, examples=["B0005"])
    discharge_cycle: int = Field(..., ge=1, examples=[1])
    Capacity: float = Field(..., gt=0.0, le=3.0, examples=[1.8565])
    ambient_temperature: float | None = Field(default=24.0, examples=[24.0])
    duration_sec: float | None = Field(default=None, ge=0.0, examples=[3690.0])
    discharge_mean_voltage: float | None = Field(default=None, examples=[3.53])
    discharge_min_voltage: float | None = Field(default=None, examples=[2.61])
    discharge_max_voltage: float | None = Field(default=None, examples=[4.19])
    discharge_mean_current: float | None = Field(default=None, examples=[-1.82])
    discharge_mean_temp: float | None = Field(default=None, examples=[32.57])
    discharge_max_temp: float | None = Field(default=None, examples=[38.98])
    charge_duration_sec: float | None = Field(default=None, ge=0.0, examples=[7598.0])
    charge_mean_voltage: float | None = Field(default=None, examples=[4.19])
    charge_mean_current: float | None = Field(default=None, examples=[0.64])
    charge_mean_temp: float | None = Field(default=None, examples=[25.32])
    last_Re: float | None = Field(default=None, gt=0.0, examples=[0.056])
    last_Rct: float | None = Field(default=None, gt=0.0, examples=[0.201])

    @field_validator("battery_id")
    @classmethod
    def strip_battery_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("battery_id cannot be blank.")
        return cleaned


class BatteryAnalyzeRequest(BaseModel):
    """JSON payload containing one or more cycle records for a battery."""

    battery_id: str | None = Field(
        default=None,
        description="Optional battery_id to analyze if payload contains multiple batteries.",
    )
    cycles: list[CycleRecordInput] = Field(..., min_length=1)


class TemperatureSummaryResponse(BaseModel):
    mean_c: float | None
    max_c: float | None


class SecondLifeAssessmentResponse(BaseModel):
    estimated_soh_pct: float
    soh_definition: str
    predicted_capacity_ah: float
    predicted_soh_pct: float
    capacity_fade_pct: float
    estimated_rul_cycles: float | None
    degradation_trend: str
    temperature_summary: TemperatureSummaryResponse
    category: str
    explanation: str
    reasons: list[str]
    thresholds_used: dict[str, Any]
    limitations: list[str]
    disclaimer: str


class BatteryAnalyzeResponse(BaseModel):
    record_id: int | None = None
    analysis_date: str | None = None
    battery_id: str
    cycles_analyzed: int
    latest_cycle: int
    current_capacity_ah: float
    predicted_next_capacity_ah: float
    estimated_soh_rated_pct: float
    estimated_soh_relative_initial_pct: float
    capacity_fade_rated_pct: float
    capacity_fade_relative_pct: float
    estimated_rul_cycles: float | None
    rul_note: str
    primary_model: str | None
    rul_model: str | None
    second_life_assessment: SecondLifeAssessmentResponse
    cycle_trajectory: list[dict[str, Any]]


class AnalysisHistoryItem(BaseModel):
    record_id: int
    battery_id: str
    analysis_date: str
    estimated_soh: float
    predicted_capacity: float
    estimated_rul: float | None
    second_life_category: str
    current_capacity: float | None = None
    latest_cycle: int | None = None


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    primary_model: str | None = None
    detail: str | None = None
