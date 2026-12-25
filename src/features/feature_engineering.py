"""Feature engineering for lithium-ion battery degradation and health estimation.

All engineered features at cycle t rely strictly on measurements from cycles <= t
(zero future information leakage).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.preprocessing import CLEAN_DATASET_PATH, PROCESSED_DIR

FEATURES_DATASET_PATH = PROCESSED_DIR / "battery_features.csv"

RATED_CAPACITY_AH = 2.0
EOL_CAPACITY_AH = 1.4  # 30% capacity fade from 2.0 Ah nominal rating

# Core model input features (strictly <= cycle t; never includes target columns)
FEATURE_COLUMNS = [
    "discharge_cycle",
    "ambient_temperature",
    "Capacity",
    "prev_capacity",
    "capacity_change",
    "capacity_fade_rate",
    "rolling_capacity_mean_5",
    "rolling_capacity_std_5",
    "soh_rated_pct",
    "soh_relative_initial_pct",
    "capacity_fade_rated_pct",
    "capacity_fade_relative_pct",
    "duration_sec",
    "discharge_mean_voltage",
    "discharge_min_voltage",
    "discharge_max_voltage",
    "discharge_mean_current",
    "discharge_mean_temp",
    "discharge_max_temp",
    "charge_duration_sec",
    "charge_mean_voltage",
    "charge_mean_current",
    "charge_mean_temp",
    "last_Re",
    "last_Rct",
]


def calculate_soh_rated(
    capacity: pd.Series | float,
    rated_capacity: float = RATED_CAPACITY_AH,
) -> pd.Series | float:
    """Calculate State of Health (%) using nominal rated capacity: (Capacity / Rated) * 100."""
    if rated_capacity <= 0:
        raise ValueError("rated_capacity must be positive.")
    return (capacity / rated_capacity) * 100.0


def calculate_soh_relative_initial(
    capacity: pd.Series | float,
    initial_measured_capacity: pd.Series | float,
) -> pd.Series | float:
    """Calculate health (%) relative to a battery's initial measured capacity (distinct from rated SOH)."""
    return (capacity / initial_measured_capacity) * 100.0


def calculate_capacity_fade(
    capacity: pd.Series | float,
    reference_capacity: pd.Series | float,
) -> pd.Series | float:
    """Calculate Capacity Fade (%): ((Reference - Current) / Reference) * 100."""
    return ((reference_capacity - capacity) / reference_capacity) * 100.0


def _find_valid_eol_cycle(
    battery_df: pd.DataFrame,
    eol_capacity: float = EOL_CAPACITY_AH,
) -> int | None:
    """Identify the cycle where a battery crosses and stays near/below EOL (1.4 Ah).

    Returns None if the battery never started above EOL or did not genuinely
    reach/remain at EOL (e.g., transient single-cycle dip with full recovery).
    """
    ordered = battery_df.sort_values("discharge_cycle").reset_index(drop=True)
    above = ordered[ordered["Capacity"] > eol_capacity]
    if above.empty:
        return None

    first_above_idx = int(above.index[0])
    after_above = ordered.iloc[first_above_idx + 1 :]
    below = after_above[after_above["Capacity"] <= eol_capacity]
    if below.empty:
        return None

    # Ensure the battery did not merely suffer a single early glitch and end well above EOL
    final_cap = float(ordered.iloc[-1]["Capacity"])
    if final_cap > eol_capacity + 0.05:
        return None

    return int(below.iloc[0]["discharge_cycle"])


def engineer_features(
    df: pd.DataFrame,
    rated_capacity: float = RATED_CAPACITY_AH,
    eol_capacity: float = EOL_CAPACITY_AH,
    include_targets: bool = True,
) -> pd.DataFrame:
    """Create battery health and past-only degradation features from cycle-level data.

    Parameters
    ----------
    df:
        Cycle-level DataFrame containing at least `battery_id`, `discharge_cycle`,
        and `Capacity`.
    rated_capacity:
        Nominal rated capacity (Ah) used for `soh_rated_pct` and `capacity_fade_rated_pct`.
    eol_capacity:
        Explicit End-of-Life threshold (Ah) used when computing `target_rul_cycles`.
    include_targets:
        Whether to append `target_next_capacity` and `target_rul_cycles`.
    """
    required = {"battery_id", "discharge_cycle", "Capacity"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {sorted(missing)}")

    # Ensure optional sensor/context columns exist so single-battery inference is uniform
    optional_defaults = [
        "ambient_temperature",
        "duration_sec",
        "discharge_mean_voltage",
        "discharge_min_voltage",
        "discharge_max_voltage",
        "discharge_mean_current",
        "discharge_mean_temp",
        "discharge_max_temp",
        "charge_duration_sec",
        "charge_mean_voltage",
        "charge_mean_current",
        "charge_mean_temp",
        "last_Re",
        "last_Rct",
    ]
    work = df.copy()
    for col in optional_defaults:
        if col not in work.columns:
            work[col] = np.nan

    work = work.sort_values(["battery_id", "discharge_cycle"]).reset_index(drop=True)

    battery_frames = []
    for _, group in work.groupby("battery_id", sort=False):
        g = group.sort_values("discharge_cycle").copy()

        # First measured valid capacity of this battery (used ONLY for relative-to-initial metrics)
        initial_measured = float(g.iloc[0]["Capacity"])
        g["initial_measured_capacity"] = initial_measured

        # Past-only lag and rolling capacity statistics
        g["prev_capacity"] = g["Capacity"].shift(1).fillna(g["Capacity"])
        g["capacity_change"] = g["Capacity"] - g["prev_capacity"]

        elapsed_cycles = (g["discharge_cycle"] - g.iloc[0]["discharge_cycle"]).clip(lower=1)
        g["capacity_fade_rate"] = np.where(
            g["discharge_cycle"] == g.iloc[0]["discharge_cycle"],
            0.0,
            (initial_measured - g["Capacity"]) / elapsed_cycles,
        )

        g["rolling_capacity_mean_5"] = g["Capacity"].rolling(window=5, min_periods=1).mean()
        g["rolling_capacity_std_5"] = g["Capacity"].rolling(window=5, min_periods=1).std().fillna(0.0)

        # Keep rated SOH and relative-to-initial capacity metrics strictly separate
        g["soh_rated_pct"] = calculate_soh_rated(g["Capacity"], rated_capacity=rated_capacity)
        g["soh_relative_initial_pct"] = calculate_soh_relative_initial(
            g["Capacity"], initial_measured
        )
        g["capacity_fade_rated_pct"] = calculate_capacity_fade(g["Capacity"], rated_capacity)
        g["capacity_fade_relative_pct"] = calculate_capacity_fade(g["Capacity"], initial_measured)

        if include_targets:
            g["target_next_capacity"] = g["Capacity"].shift(-1)
            eol_cycle = _find_valid_eol_cycle(g, eol_capacity=eol_capacity)
            if eol_cycle is not None:
                g["eol_cycle"] = eol_cycle
                g["target_rul_cycles"] = np.where(
                    g["discharge_cycle"] <= eol_cycle,
                    eol_cycle - g["discharge_cycle"],
                    np.nan,
                )
            else:
                g["eol_cycle"] = np.nan
                g["target_rul_cycles"] = np.nan

        battery_frames.append(g)

    if not battery_frames:
        return work

    return pd.concat(battery_frames, ignore_index=True)


def run_feature_engineering(
    input_path: Path | str = CLEAN_DATASET_PATH,
    output_path: Path | str = FEATURES_DATASET_PATH,
) -> pd.DataFrame:
    """Load clean cycle dataset, engineer features, and save to data/processed/."""
    clean_df = pd.read_csv(input_path)
    featured_df = engineer_features(clean_df, include_targets=True)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    featured_df.to_csv(out, index=False)
    return featured_df


if __name__ == "__main__":
    features_df = run_feature_engineering()
    print(f"Saved engineered features dataset: {FEATURES_DATASET_PATH} -> shape {features_df.shape}")
    print(f"Batteries with valid RUL target: {features_df.dropna(subset=['target_rul_cycles'])['battery_id'].nunique()}")
    print(f"Rows with valid target_next_capacity: {int(features_df['target_next_capacity'].notna().sum())}")
    print(f"Rows with valid target_rul_cycles:    {int(features_df['target_rul_cycles'].notna().sum())}")

    # Validate SOH and Capacity Fade formulas on B0005 sample cycles
    b5 = features_df[features_df["battery_id"] == "B0005"]
    for idx in [0, -1]:
        row = b5.iloc[idx]
        expected_soh_rated = (row["Capacity"] / RATED_CAPACITY_AH) * 100.0
        expected_fade_rel = ((row["initial_measured_capacity"] - row["Capacity"]) / row["initial_measured_capacity"]) * 100.0
        assert np.isclose(row["soh_rated_pct"], expected_soh_rated)
        assert np.isclose(row["capacity_fade_relative_pct"], expected_fade_rel)
        print(
            f"Sample validation B0005 cycle {int(row['discharge_cycle'])}: "
            f"Cap={row['Capacity']:.4f} Ah | SOH(rated)={row['soh_rated_pct']:.2f}% | "
            f"SOH(rel_init)={row['soh_relative_initial_pct']:.2f}% | "
            f"Fade(rel_init)={row['capacity_fade_relative_pct']:.2f}% | "
            f"RUL={row['target_rul_cycles']}"
        )
