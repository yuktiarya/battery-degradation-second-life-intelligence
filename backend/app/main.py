"""FastAPI backend entry point for Battery Degradation & Second-Life Intelligence System."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.database import init_db
from backend.app.routes.analytics import router as analytics_router
from backend.app.routes.battery import router as battery_router
from backend.app.schemas import HealthResponse
from src.prediction.predict import load_model_artifacts


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite database table on application startup."""
    init_db()
    yield


app = FastAPI(
    title="Battery Degradation & Second-Life Intelligence API",
    description=(
        "Educational and research-oriented screening API for lithium-ion battery "
        "State of Health (SOH), next-cycle capacity forecasting, Remaining Useful Life (RUL) "
        "estimation, and preliminary second-life suitability assessment."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(battery_router)
app.include_router(analytics_router)


@app.get("/", tags=["General"])
def root() -> dict[str, str]:
    """Return basic application information."""
    return {
        "application": "Battery Degradation & Second-Life Intelligence System",
        "version": "1.0.0",
        "docs_url": "/docs",
        "health_url": "/health",
        "disclaimer": (
            "Educational screening API only; does not certify battery safety or "
            "replace professional electrical, thermal, or mechanical testing."
        ),
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
def health_check() -> HealthResponse:
    """Verify API status and availability of saved ML model artifacts."""
    try:
        artifacts = load_model_artifacts()
        return HealthResponse(
            status="healthy",
            models_loaded=True,
            primary_model=artifacts.config.get("primary_best_model"),
            detail="ML models loaded and ready.",
        )
    except Exception as exc:
        return HealthResponse(
            status="degraded",
            models_loaded=False,
            primary_model=None,
            detail=f"Model loading error: {exc}",
        )
