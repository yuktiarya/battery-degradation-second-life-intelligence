"""Data cleaning and quality-flagging utilities for the NASA Li-ion Battery Aging Dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Physical sanity bounds for the 2.0 Ah 18650 cells in this dataset
MIN_PLAUSIBLE_CAPACITY_AH = 0.0
MAX_PLAUSIBLE_CAPACITY_AH = 2.2
MIN_PLAUSIBLE_IMPEDANCE_OHM = 0.0
MAX_PLAUSIBLE_IMPEDANCE_OHM = 5.0
MIN_CYCLE_DURATION_SEC = 60.0
VERY_LOW_CAPACITY_THRESHOLD_AH = 0.5


def clean_cycle_timeseries(cycle_df: pd.DataFrame) -> pd.DataFrame:
    """Clean a single charge or discharge time-series DataFrame.

    Converts all columns to numeric, drops rows with missing values or
    non-monotonic/invalid timestamps, and sorts by Time.
    """
    cleaned = cycle_df.copy()
    for col in cleaned.columns:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned = cleaned.dropna().copy()
    if "Time" in cleaned.columns and not cleaned.empty:
        cleaned = cleaned.sort_values("Time").drop_duplicates(subset=["Time"]).reset_index(drop=True)
    return cleaned


def clean_metadata(metadata_df: pd.DataFrame) -> pd.DataFrame:
    """Standardize types, sort by battery and test_id, and flag invalid metadata records.

    Does not blindly delete rows; adds explicit quality flags instead.
    """
    df = metadata_df.copy()

    for col in ["ambient_temperature", "test_id", "uid", "Capacity", "Re", "Rct"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["battery_id"] = df["battery_id"].astype(str).str.strip()
    df["type"] = df["type"].astype(str).str.strip().str.lower()

    # Sort chronologically within each battery using test_id
    df = df.sort_values(["battery_id", "test_id", "uid"]).reset_index(drop=True)

    # Flag discharge capacity anomalies
    is_discharge = df["type"] == "discharge"
    df["flag_missing_capacity"] = is_discharge & df["Capacity"].isna()
    df["flag_nonpositive_capacity"] = is_discharge & (df["Capacity"] <= MIN_PLAUSIBLE_CAPACITY_AH)
    df["flag_above_plausible_capacity"] = is_discharge & (df["Capacity"] > MAX_PLAUSIBLE_CAPACITY_AH)
    df["flag_very_low_capacity"] = is_discharge & (df["Capacity"] > 0) & (df["Capacity"] < VERY_LOW_CAPACITY_THRESHOLD_AH)

    # Clean extreme EIS curve-fit outliers (negative or 1e15 Ohm artifacts)
    is_impedance = df["type"] == "impedance"
    df["flag_invalid_re"] = is_impedance & (
        df["Re"].isna()
        | (df["Re"] <= MIN_PLAUSIBLE_IMPEDANCE_OHM)
        | (df["Re"] > MAX_PLAUSIBLE_IMPEDANCE_OHM)
    )
    df["flag_invalid_rct"] = is_impedance & (
        df["Rct"].isna()
        | (df["Rct"] <= MIN_PLAUSIBLE_IMPEDANCE_OHM)
        | (df["Rct"] > MAX_PLAUSIBLE_IMPEDANCE_OHM)
    )

    df.loc[df["flag_invalid_re"], "Re"] = np.nan
    df.loc[df["flag_invalid_rct"], "Rct"] = np.nan

    return df


def flag_discharge_cycle_records(cycle_df: pd.DataFrame) -> pd.DataFrame:
    """Add cycle-duration and overall modeling-validity flags to extracted discharge cycles."""
    df = cycle_df.copy()
    df["flag_short_cycle"] = df["duration_sec"].isna() | (df["duration_sec"] < MIN_CYCLE_DURATION_SEC)
    df["is_valid_record"] = (
        df["Capacity"].notna()
        & (~df["flag_nonpositive_capacity"])
        & (~df["flag_above_plausible_capacity"])
        & (~df["flag_short_cycle"])
    )
    return df


if __name__ == "__main__":
    from src.data.data_loader import load_metadata

    raw_meta = load_metadata()
    cleaned_meta = clean_metadata(raw_meta)
    dis = cleaned_meta[cleaned_meta["type"] == "discharge"]
    imp = cleaned_meta[cleaned_meta["type"] == "impedance"]

    print(f"Cleaned metadata shape: {cleaned_meta.shape}")
    print(f"Discharge rows: {len(dis)}")
    print(f"  flag_missing_capacity:        {int(dis['flag_missing_capacity'].sum())}")
    print(f"  flag_nonpositive_capacity:    {int(dis['flag_nonpositive_capacity'].sum())}")
    print(f"  flag_above_plausible_capacity:{int(dis['flag_above_plausible_capacity'].sum())}")
    print(f"  flag_very_low_capacity:       {int(dis['flag_very_low_capacity'].sum())}")
    print(f"Impedance rows: {len(imp)}")
    print(f"  flag_invalid_re:              {int(imp['flag_invalid_re'].sum())}")
    print(f"  flag_invalid_rct:             {int(imp['flag_invalid_rct'].sum())}")
