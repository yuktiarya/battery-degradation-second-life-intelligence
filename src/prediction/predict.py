"""Unified inference pipeline combining feature engineering, ML predictions, and second-life screening."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features.feature_engineering import (
    EOL_CAPACITY_AH,
    RATED_CAPACITY_AH,
    engineer_features,
)
from src.second_life.second_life_assessment import SecondLifeThresholds, assess_second_life
from src.training.train_model import (
    BEST_CAPACITY_MODEL_PATH,
    BEST_RUL_MODEL_PATH,
    MODEL_CONFIG_PATH,
)

REQUIRED_INPUT_COLUMNS = {"battery_id", "discharge_cycle", "Capacity"}


@dataclass(frozen=True)
class ModelArtifacts:
    """Container for loaded capacity and RUL pipelines plus configuration."""

    capacity_model: Any
    rul_model: Any
    config: dict[str, Any]


@lru_cache(maxsize=1)
def load_model_artifacts(
    config_path: Path | str = MODEL_CONFIG_PATH,
    capacity_model_path: Path | str = BEST_CAPACITY_MODEL_PATH,
    rul_model_path: Path | str = BEST_RUL_MODEL_PATH,
) -> ModelArtifacts:
    """Load trained model pipelines and configuration from disk."""
    cfg_file = Path(config_path)
    cap_file = Path(capacity_model_path)
    rul_file = Path(rul_model_path)

    for path in (cfg_file, cap_file, rul_file):
        if not path.is_file():
            raise FileNotFoundError(f"Required model artifact not found: {path}")

    config = json.loads(cfg_file.read_text(encoding="utf-8"))
    cap_model = joblib.load(cap_file)
    rul_model = joblib.load(rul_file)
    return ModelArtifacts(capacity_model=cap_model, rul_model=rul_model, config=config)


def validate_prediction_input(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean an input cycle-level DataFrame before feature engineering."""
    if df is None or df.empty:
        raise ValueError("Input battery data is empty.")

    missing = REQUIRED_INPUT_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required input columns: {sorted(missing)}")

    work = df.copy()
    work["battery_id"] = work["battery_id"].astype(str).str.strip()
    if (work["battery_id"] == "").any():
        raise ValueError("battery_id cannot contain empty strings.")

    numeric_cols = [
        col
        for col in work.columns
        if col not in {"battery_id", "filename", "start_datetime", "start_time", "type"}
        and not pd.api.types.is_bool_dtype(work[col])
    ]
    for col in numeric_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    if work["discharge_cycle"].isna().any():
        raise ValueError("discharge_cycle must contain valid numeric values.")
    if work["Capacity"].isna().any():
        raise ValueError("Capacity must contain valid numeric values.")
    if (work["Capacity"] <= 0).any() or (work["Capacity"] > 3.0).any():
        raise ValueError("Capacity values must be > 0 Ah and <= 3.0 Ah for these 18650 cells.")
    if (work["discharge_cycle"] < 1).any():
        raise ValueError("discharge_cycle must be >= 1.")

    return work.sort_values(["battery_id", "discharge_cycle"]).reset_index(drop=True)


def analyze_battery_dataframe(
    df: pd.DataFrame,
    battery_id: str | None = None,
    thresholds: SecondLifeThresholds | None = None,
) -> dict[str, Any]:
    """Run feature engineering, capacity & RUL prediction, and second-life screening for one battery."""
    validated = validate_prediction_input(df)

    available_batteries = sorted(validated["battery_id"].unique().tolist())
    selected_battery = battery_id or available_batteries[0]
    if selected_battery not in available_batteries:
        raise ValueError(
            f"Battery '{selected_battery}' not found. Available batteries: {available_batteries}"
        )

    bat_df = validated[validated["battery_id"] == selected_battery].copy()
    artifacts = load_model_artifacts()
    feature_cols: list[str] = artifacts.config["feature_columns"]
    rated_cap = float(artifacts.config.get("rated_capacity_ah", RATED_CAPACITY_AH))
    eol_cap = float(artifacts.config.get("eol_capacity_ah", EOL_CAPACITY_AH))

    featured = engineer_features(
        bat_df,
        rated_capacity=rated_cap,
        eol_capacity=eol_cap,
        include_targets=False,
    )

    X = featured[feature_cols]
    pred_next_cap = np.clip(artifacts.capacity_model.predict(X), 0.0, 2.5)
    featured["predicted_next_capacity_ah"] = pred_next_cap

    latest = featured.iloc[-1]
    current_capacity = float(latest["Capacity"])
    predicted_next_capacity = float(latest["predicted_next_capacity_ah"])
    soh_rated = float(latest["soh_rated_pct"])
    soh_relative = float(latest["soh_relative_initial_pct"])
    fade_rated = float(latest["capacity_fade_rated_pct"])
    fade_relative = float(latest["capacity_fade_relative_pct"])
    fade_rate = float(latest["capacity_fade_rate"])
    recent_change = float(latest["capacity_change"])

    # Only estimate RUL when cell is still above explicit EOL threshold (1.4 Ah)
    if current_capacity > eol_cap:
        raw_rul = float(artifacts.rul_model.predict(X.iloc[[-1]])[0])
        estimated_rul: float | None = max(0.0, raw_rul)
        rul_note = (
            f"Estimated remaining cycles until {eol_cap:.1f} Ah EOL threshold "
            f"(model test MAE ~18.2 cycles on NASA EOL cells)."
        )
    else:
        estimated_rul = 0.0
        rul_note = (
            f"Current capacity ({current_capacity:.3f} Ah) is already at or below "
            f"the {eol_cap:.1f} Ah EOL threshold."
        )

    max_temp = (
        float(featured["discharge_max_temp"].max())
        if featured["discharge_max_temp"].notna().any()
        else None
    )
    mean_temp = (
        float(featured["discharge_mean_temp"].mean())
        if featured["discharge_mean_temp"].notna().any()
        else None
    )

    assessment = assess_second_life(
        estimated_soh_pct=soh_rated,
        predicted_capacity_ah=predicted_next_capacity,
        capacity_fade_pct=fade_rated,
        estimated_rul_cycles=estimated_rul,
        max_temperature_c=max_temp,
        mean_temperature_c=mean_temp,
        capacity_fade_rate_ah_per_cycle=fade_rate,
        recent_capacity_change_ah=recent_change,
        soh_definition=f"rated_capacity_{rated_cap:.1f}Ah",
        thresholds=thresholds,
    )

    # Compact cycle trajectory for dashboard/API plotting
    trajectory_cols = [
        "discharge_cycle",
        "Capacity",
        "predicted_next_capacity_ah",
        "soh_rated_pct",
        "soh_relative_initial_pct",
        "capacity_fade_rated_pct",
    ]
    trajectory = (
        featured[trajectory_cols]
        .round(4)
        .to_dict(orient="records")
    )

    return {
        "battery_id": selected_battery,
        "cycles_analyzed": int(len(featured)),
        "latest_cycle": int(latest["discharge_cycle"]),
        "current_capacity_ah": round(current_capacity, 4),
        "predicted_next_capacity_ah": round(predicted_next_capacity, 4),
        "estimated_soh_rated_pct": round(soh_rated, 2),
        "estimated_soh_relative_initial_pct": round(soh_relative, 2),
        "capacity_fade_rated_pct": round(fade_rated, 2),
        "capacity_fade_relative_pct": round(fade_relative, 2),
        "estimated_rul_cycles": round(estimated_rul, 1) if estimated_rul is not None else None,
        "rul_note": rul_note,
        "primary_model": artifacts.config.get("primary_best_model"),
        "rul_model": artifacts.config.get("secondary_best_model"),
        "second_life_assessment": assessment,
        "cycle_trajectory": trajectory,
    }


if __name__ == "__main__":
    from src.preprocessing.preprocessing import CLEAN_DATASET_PATH

    clean_df = pd.read_csv(CLEAN_DATASET_PATH)
    for test_bat in ["B0029", "B0033", "B0047"]:
        result = analyze_battery_dataframe(clean_df, battery_id=test_bat)
        sl = result["second_life_assessment"]
        print(f"=== Battery {result['battery_id']} (latest cycle {result['latest_cycle']}) ===")
        print(
            f"  Current Cap={result['current_capacity_ah']:.4f} Ah | "
            f"Pred Next={result['predicted_next_capacity_ah']:.4f} Ah | "
            f"SOH(rated)={result['estimated_soh_rated_pct']:.2f}% | "
            f"RUL={result['estimated_rul_cycles']}"
        )
        print(f"  Category: {sl['category']}")
        print(f"  Reason:   {sl['explanation']}\n")
