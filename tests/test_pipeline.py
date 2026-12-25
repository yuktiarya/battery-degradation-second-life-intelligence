"""Unit and integration tests for data loading, cleaning, preprocessing, features, ML inference, and second-life screening."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.data_cleaning import clean_cycle_timeseries, clean_metadata
from src.data.data_loader import (
    DEFAULT_DATASET_DIR,
    get_battery_cycles,
    load_cycle_csv,
    load_metadata,
    parse_matlab_start_time,
)
from src.features.feature_engineering import (
    FEATURE_COLUMNS,
    calculate_capacity_fade,
    calculate_soh_rated,
    calculate_soh_relative_initial,
    engineer_features,
)
from src.prediction.predict import (
    analyze_battery_dataframe,
    load_model_artifacts,
    validate_prediction_input,
)
from src.preprocessing.preprocessing import CLEAN_DATASET_PATH, split_by_battery_id
from src.second_life.second_life_assessment import (
    LABEL_ASSESSMENT,
    LABEL_CANDIDATE,
    LABEL_RECYCLING,
    assess_second_life,
)


# ---------------------------------------------------------------------------
# 1. Dataset Loading Tests
# ---------------------------------------------------------------------------
def test_load_metadata_and_sample_cycle():
    if not DEFAULT_DATASET_DIR.is_dir():
        pytest.skip("NASA raw dataset not present in data/raw")
    meta = load_metadata()
    assert len(meta) == 7565
    assert meta["battery_id"].nunique() == 34

    b5_dis = get_battery_cycles(meta, "B0005", cycle_type="discharge")
    assert len(b5_dis) == 168
    first_csv = load_cycle_csv(str(b5_dis.iloc[0]["filename"]))
    assert {"Voltage_measured", "Current_measured", "Temperature_measured", "Time"}.issubset(
        first_csv.columns
    )


def test_load_metadata_missing_directory_raises():
    with pytest.raises(FileNotFoundError):
        load_metadata(dataset_dir="data/raw/does_not_exist_12345")


def test_parse_matlab_start_time_valid_and_invalid():
    ts = parse_matlab_start_time("[2010. 7. 21. 15. 0. 35.093]")
    assert ts is not None
    assert ts.year == 2010 and ts.month == 7 and ts.day == 21
    assert parse_matlab_start_time("invalid") is None
    assert parse_matlab_start_time(np.nan) is None


# ---------------------------------------------------------------------------
# 2. Data Cleaning & Preprocessing Tests
# ---------------------------------------------------------------------------
def test_clean_metadata_flags_invalid_values():
    sample = pd.DataFrame(
        [
            {"battery_id": "B1", "type": "discharge", "test_id": 1, "uid": 1, "ambient_temperature": 24, "Capacity": "[]", "Re": np.nan, "Rct": np.nan},
            {"battery_id": "B1", "type": "discharge", "test_id": 2, "uid": 2, "ambient_temperature": 24, "Capacity": "0.0", "Re": np.nan, "Rct": np.nan},
            {"battery_id": "B1", "type": "discharge", "test_id": 3, "uid": 3, "ambient_temperature": 24, "Capacity": "1.85", "Re": np.nan, "Rct": np.nan},
            {"battery_id": "B1", "type": "impedance", "test_id": 4, "uid": 4, "ambient_temperature": 24, "Capacity": np.nan, "Re": "-100.0", "Rct": "1e15"},
        ]
    )
    cleaned = clean_metadata(sample)
    assert bool(cleaned.loc[0, "flag_missing_capacity"]) is True
    assert bool(cleaned.loc[1, "flag_nonpositive_capacity"]) is True
    assert bool(cleaned.loc[2, "flag_missing_capacity"]) is False
    assert pd.isna(cleaned.loc[3, "Re"])
    assert pd.isna(cleaned.loc[3, "Rct"])


def test_clean_cycle_timeseries_drops_nans_and_sorts():
    raw = pd.DataFrame(
        {
            "Voltage_measured": [3.8, np.nan, 4.0],
            "Time": [10.0, 5.0, 2.0],
        }
    )
    cleaned = clean_cycle_timeseries(raw)
    assert len(cleaned) == 2
    assert list(cleaned["Time"]) == [2.0, 10.0]


def test_battery_level_split_has_zero_overlap():
    df = pd.read_csv(CLEAN_DATASET_PATH)
    train_df, test_df = split_by_battery_id(df, test_size=0.25, random_state=42)
    assert set(train_df["battery_id"]).isdisjoint(set(test_df["battery_id"]))
    assert len(train_df) + len(test_df) == len(df)


# ---------------------------------------------------------------------------
# 3. SOH, Capacity Fade & Feature Engineering Tests
# ---------------------------------------------------------------------------
def test_soh_and_capacity_fade_formulas():
    assert np.isclose(calculate_soh_rated(1.6, rated_capacity=2.0), 80.0)
    assert np.isclose(calculate_soh_relative_initial(1.5, 1.8), (1.5 / 1.8) * 100.0)
    assert np.isclose(calculate_capacity_fade(1.4, 2.0), 30.0)
    with pytest.raises(ValueError):
        calculate_soh_rated(1.5, rated_capacity=0.0)


def test_engineer_features_past_only_and_targets():
    sample = pd.DataFrame(
        {
            "battery_id": ["B_TEST"] * 4,
            "discharge_cycle": [1, 2, 3, 4],
            "Capacity": [1.80, 1.60, 1.45, 1.35],
            "ambient_temperature": [24.0] * 4,
        }
    )
    feat = engineer_features(sample, include_targets=True)
    for col in FEATURE_COLUMNS:
        assert col in feat.columns
    assert np.isclose(feat.loc[0, "prev_capacity"], 1.80)
    assert np.isclose(feat.loc[1, "prev_capacity"], 1.80)
    assert np.isclose(feat.loc[1, "capacity_change"], -0.20)
    assert np.isclose(feat.loc[0, "target_next_capacity"], 1.60)
    assert pd.isna(feat.loc[3, "target_next_capacity"])
    # EOL (<= 1.4 Ah) is crossed at cycle 4
    assert feat.loc[0, "target_rul_cycles"] == 3.0
    assert feat.loc[3, "target_rul_cycles"] == 0.0


def test_engineer_features_missing_columns_raises():
    with pytest.raises(ValueError):
        engineer_features(pd.DataFrame({"battery_id": ["B1"], "Capacity": [1.8]}))


# ---------------------------------------------------------------------------
# 4. Model Loading & Prediction Tests
# ---------------------------------------------------------------------------
def test_model_loading_and_prediction_valid():
    artifacts = load_model_artifacts()
    assert artifacts.config["primary_best_model"]
    assert artifacts.capacity_model is not None
    assert artifacts.rul_model is not None

    clean_df = pd.read_csv(CLEAN_DATASET_PATH)
    b5 = clean_df[clean_df["battery_id"] == "B0005"].head(10)
    result = analyze_battery_dataframe(b5, battery_id="B0005")
    assert result["battery_id"] == "B0005"
    assert result["cycles_analyzed"] == 10
    assert 0.5 < result["predicted_next_capacity_ah"] <= 2.5
    assert "second_life_assessment" in result


def test_validate_prediction_input_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        validate_prediction_input(pd.DataFrame())
    with pytest.raises(ValueError):
        validate_prediction_input(pd.DataFrame({"battery_id": ["B1"], "discharge_cycle": [1]}))
    with pytest.raises(ValueError):
        validate_prediction_input(
            pd.DataFrame({"battery_id": ["B1"], "discharge_cycle": [1], "Capacity": ["not_a_number"]})
        )
    with pytest.raises(ValueError):
        validate_prediction_input(
            pd.DataFrame({"battery_id": ["B1"], "discharge_cycle": [1], "Capacity": [-0.5]})
        )
    with pytest.raises(ValueError):
        validate_prediction_input(
            pd.DataFrame({"battery_id": ["B1"], "discharge_cycle": [0], "Capacity": [1.8]})
        )


# ---------------------------------------------------------------------------
# 5. Second-Life Assessment Tests
# ---------------------------------------------------------------------------
def test_second_life_assessment_categories_and_disclaimer():
    cand = assess_second_life(
        estimated_soh_pct=90.0,
        predicted_capacity_ah=1.80,
        capacity_fade_pct=10.0,
        estimated_rul_cycles=80.0,
        max_temperature_c=35.0,
        capacity_fade_rate_ah_per_cycle=0.002,
    )
    assert cand["category"] == LABEL_CANDIDATE
    assert "disclaimer" in cand and len(cand["disclaimer"]) > 20

    hot_warn = assess_second_life(
        estimated_soh_pct=88.0,
        predicted_capacity_ah=1.75,
        capacity_fade_pct=12.0,
        estimated_rul_cycles=60.0,
        max_temperature_c=55.0,
        capacity_fade_rate_ah_per_cycle=0.002,
    )
    assert hot_warn["category"] == LABEL_ASSESSMENT

    low = assess_second_life(
        estimated_soh_pct=65.0,
        predicted_capacity_ah=1.28,
        capacity_fade_pct=35.0,
        estimated_rul_cycles=0.0,
        max_temperature_c=32.0,
        capacity_fade_rate_ah_per_cycle=0.005,
    )
    assert low["category"] == LABEL_RECYCLING
