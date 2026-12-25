"""Reusable cycle-level preprocessing pipeline with battery-level splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.data.data_cleaning import (
    clean_cycle_timeseries,
    clean_metadata,
    flag_discharge_cycle_records,
)
from src.data.data_loader import DEFAULT_DATASET_DIR, PROJECT_ROOT, load_cycle_csv, load_metadata

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FLAGGED_DATASET_PATH = PROCESSED_DIR / "battery_cycles_flagged.csv"
CLEAN_DATASET_PATH = PROCESSED_DIR / "battery_cycles_clean.csv"


def _summarize_discharge_csv(cycle_df: pd.DataFrame) -> dict[str, float]:
    """Compute summary metrics from a cleaned discharge cycle CSV."""
    if cycle_df.empty:
        return {
            "duration_sec": np.nan,
            "discharge_mean_voltage": np.nan,
            "discharge_min_voltage": np.nan,
            "discharge_max_voltage": np.nan,
            "discharge_mean_current": np.nan,
            "discharge_min_current": np.nan,
            "discharge_mean_temp": np.nan,
            "discharge_max_temp": np.nan,
            "discharge_n_samples": 0,
        }

    return {
        "duration_sec": float(cycle_df["Time"].max() - cycle_df["Time"].min()),
        "discharge_mean_voltage": float(cycle_df["Voltage_measured"].mean()),
        "discharge_min_voltage": float(cycle_df["Voltage_measured"].min()),
        "discharge_max_voltage": float(cycle_df["Voltage_measured"].max()),
        "discharge_mean_current": float(cycle_df["Current_measured"].mean()),
        "discharge_min_current": float(cycle_df["Current_measured"].min()),
        "discharge_mean_temp": float(cycle_df["Temperature_measured"].mean()),
        "discharge_max_temp": float(cycle_df["Temperature_measured"].max()),
        "discharge_n_samples": int(len(cycle_df)),
    }


def _summarize_charge_csv(cycle_df: pd.DataFrame) -> dict[str, float]:
    """Compute summary metrics from a cleaned charge cycle CSV."""
    if cycle_df.empty:
        return {
            "charge_duration_sec": np.nan,
            "charge_mean_voltage": np.nan,
            "charge_max_voltage": np.nan,
            "charge_mean_current": np.nan,
            "charge_mean_temp": np.nan,
            "charge_max_temp": np.nan,
        }

    return {
        "charge_duration_sec": float(cycle_df["Time"].max() - cycle_df["Time"].min()),
        "charge_mean_voltage": float(cycle_df["Voltage_measured"].mean()),
        "charge_max_voltage": float(cycle_df["Voltage_measured"].max()),
        "charge_mean_current": float(cycle_df["Current_measured"].mean()),
        "charge_mean_temp": float(cycle_df["Temperature_measured"].mean()),
        "charge_max_temp": float(cycle_df["Temperature_measured"].max()),
    }


def build_cycle_level_dataset(
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract chronological, leakage-free cycle-level records for all batteries.

    For each discharge cycle, attaches only the most recent preceding charge
    cycle summary and most recent valid impedance values (Re, Rct) from the
    same battery (never future cycles).
    """
    raw_meta = load_metadata(dataset_dir=dataset_dir)
    meta = clean_metadata(raw_meta)

    records: list[dict[str, Any]] = []

    for battery_id, bat_df in meta.groupby("battery_id", sort=True):
        bat_df = bat_df.sort_values(["test_id", "uid"])
        discharge_counter = 0
        latest_charge: dict[str, float] = {
            "charge_duration_sec": np.nan,
            "charge_mean_voltage": np.nan,
            "charge_max_voltage": np.nan,
            "charge_mean_current": np.nan,
            "charge_mean_temp": np.nan,
            "charge_max_temp": np.nan,
        }
        latest_re = np.nan
        latest_rct = np.nan

        for row in bat_df.itertuples(index=False):
            if row.type == "charge":
                charge_raw = load_cycle_csv(row.filename, dataset_dir=dataset_dir)
                charge_clean = clean_cycle_timeseries(charge_raw)
                latest_charge = _summarize_charge_csv(charge_clean)

            elif row.type == "impedance":
                if pd.notna(row.Re):
                    latest_re = float(row.Re)
                if pd.notna(row.Rct):
                    latest_rct = float(row.Rct)

            elif row.type == "discharge":
                discharge_counter += 1
                dis_raw = load_cycle_csv(row.filename, dataset_dir=dataset_dir)
                dis_clean = clean_cycle_timeseries(dis_raw)
                dis_stats = _summarize_discharge_csv(dis_clean)

                record: dict[str, Any] = {
                    "battery_id": battery_id,
                    "test_id": int(row.test_id),
                    "uid": int(row.uid),
                    "discharge_cycle": discharge_counter,
                    "filename": row.filename,
                    "start_datetime": row.start_datetime,
                    "ambient_temperature": float(row.ambient_temperature),
                    "Capacity": float(row.Capacity) if pd.notna(row.Capacity) else np.nan,
                    "last_Re": latest_re,
                    "last_Rct": latest_rct,
                    "flag_missing_capacity": bool(row.flag_missing_capacity),
                    "flag_nonpositive_capacity": bool(row.flag_nonpositive_capacity),
                    "flag_above_plausible_capacity": bool(row.flag_above_plausible_capacity),
                    "flag_very_low_capacity": bool(row.flag_very_low_capacity),
                }
                record.update(dis_stats)
                record.update(latest_charge)
                records.append(record)

    flagged_df = pd.DataFrame(records)
    flagged_df = flag_discharge_cycle_records(flagged_df)
    flagged_df = flagged_df.sort_values(["battery_id", "discharge_cycle"]).reset_index(drop=True)

    clean_df = flagged_df[flagged_df["is_valid_record"]].copy()
    clean_df = clean_df.sort_values(["battery_id", "discharge_cycle"]).reset_index(drop=True)
    return flagged_df, clean_df


def split_by_battery_id(
    df: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a cycle-level DataFrame so all cycles of a battery stay in train or test."""
    if "battery_id" not in df.columns:
        raise ValueError("DataFrame must contain 'battery_id' for group-level splitting.")

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, groups=df["battery_id"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    return train_df, test_df


def run_preprocessing(
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
    output_dir: Path = PROCESSED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full preprocessing pipeline and save flagged + clean CSVs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    flagged_df, clean_df = build_cycle_level_dataset(dataset_dir=dataset_dir)

    flagged_df.to_csv(output_dir / FLAGGED_DATASET_PATH.name, index=False)
    clean_df.to_csv(output_dir / CLEAN_DATASET_PATH.name, index=False)
    return flagged_df, clean_df


if __name__ == "__main__":
    flagged, clean = run_preprocessing()
    train_df, test_df = split_by_battery_id(clean)
    overlap = set(train_df["battery_id"]).intersection(set(test_df["battery_id"]))

    print(f"Saved flagged dataset: {FLAGGED_DATASET_PATH} -> shape {flagged.shape}")
    print(f"Saved clean dataset:   {CLEAN_DATASET_PATH} -> shape {clean.shape}")
    print(f"Flagged-out rows:      {len(flagged) - len(clean)}")
    print(f"Clean batteries count: {clean['battery_id'].nunique()}")
    print(f"Battery-level split check: train={len(train_df)} rows ({train_df['battery_id'].nunique()} cells), "
          f"test={len(test_df)} rows ({test_df['battery_id'].nunique()} cells), battery overlap={len(overlap)}")
