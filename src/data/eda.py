"""Exploratory Data Analysis (EDA) module for the NASA Li-ion Battery Aging Dataset."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for reliable script execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data.data_loader import (
    DEFAULT_DATASET_DIR,
    PROJECT_ROOT,
    get_battery_cycles,
    load_cycle_csv,
    load_metadata,
)

PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"
EDA_REPORT_PATH = PROJECT_ROOT / "outputs" / "reports" / "eda_report.md"
RATED_CAPACITY_AH = 2.0


def extract_discharge_summary(
    metadata_df: pd.DataFrame,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> pd.DataFrame:
    """Compute cycle-level summary statistics across all discharge cycles."""
    discharge_meta = (
        metadata_df[metadata_df["type"] == "discharge"]
        .sort_values(["battery_id", "test_id"])
        .copy()
    )
    discharge_meta["discharge_cycle"] = (
        discharge_meta.groupby("battery_id").cumcount() + 1
    )

    records = []
    for row in discharge_meta.itertuples(index=False):
        cycle_df = load_cycle_csv(row.filename, dataset_dir=dataset_dir)
        duration_sec = (
            float(cycle_df["Time"].max() - cycle_df["Time"].min())
            if len(cycle_df) > 0
            else np.nan
        )
        records.append(
            {
                "battery_id": row.battery_id,
                "test_id": int(row.test_id),
                "uid": int(row.uid),
                "discharge_cycle": int(row.discharge_cycle),
                "filename": row.filename,
                "ambient_temperature": float(row.ambient_temperature),
                "Capacity": float(row.Capacity) if pd.notna(row.Capacity) else np.nan,
                "duration_sec": duration_sec,
                "mean_voltage": float(cycle_df["Voltage_measured"].mean()),
                "min_voltage": float(cycle_df["Voltage_measured"].min()),
                "max_voltage": float(cycle_df["Voltage_measured"].max()),
                "mean_current": float(cycle_df["Current_measured"].mean()),
                "min_current": float(cycle_df["Current_measured"].min()),
                "mean_temperature": float(cycle_df["Temperature_measured"].mean()),
                "max_temperature": float(cycle_df["Temperature_measured"].max()),
                "n_samples": int(len(cycle_df)),
            }
        )

    return pd.DataFrame(records)


def plot_capacity_vs_cycle_room_temp(
    discharge_df: pd.DataFrame, plots_dir: Path
) -> Path:
    """Plot capacity vs discharge cycle for classic 24 C cells (B0005, B0006, B0007, B0018)."""
    target_batteries = ["B0005", "B0006", "B0007", "B0018"]
    subset = discharge_df[discharge_df["battery_id"].isin(target_batteries)]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for bat_id in target_batteries:
        bat_df = subset[subset["battery_id"] == bat_id].dropna(subset=["Capacity"])
        ax.plot(
            bat_df["discharge_cycle"],
            bat_df["Capacity"],
            marker="o",
            markersize=2.5,
            linewidth=1.6,
            label=f"{bat_id} (24 °C, 2A CC)",
        )

    ax.axhline(
        1.4,
        color="crimson",
        linestyle="--",
        linewidth=1.3,
        label="EOL Threshold (1.4 Ah, 30% fade from 2.0 Ah)",
    )
    ax.set_title("Discharge Capacity vs. Cycle Number (Room Temperature Batch)")
    ax.set_xlabel("Discharge Cycle Number")
    ax.set_ylabel("Discharge Capacity (Ah)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()

    out_path = plots_dir / "01_capacity_vs_cycle_room_temp.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_degradation_curves_by_temp(
    discharge_df: pd.DataFrame, plots_dir: Path
) -> Path:
    """Plot capacity degradation curves (% of initial valid capacity) across temperatures."""
    representatives = [
        ("B0005", "B0005 (24 °C, 2A)"),
        ("B0029", "B0029 (43 °C, 4A)"),
        ("B0033", "B0033 (24 °C, 4A)"),
        ("B0047", "B0047 (4 °C, 1A)"),
    ]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for bat_id, label in representatives:
        bat_df = (
            discharge_df[discharge_df["battery_id"] == bat_id]
            .dropna(subset=["Capacity"])
            .sort_values("discharge_cycle")
        )
        valid_positive = bat_df[bat_df["Capacity"] > 0]
        if valid_positive.empty:
            continue
        initial_cap = valid_positive.iloc[0]["Capacity"]
        rel_pct = (bat_df["Capacity"] / initial_cap) * 100.0
        ax.plot(
            bat_df["discharge_cycle"],
            rel_pct,
            linewidth=1.5,
            label=f"{label} | init={initial_cap:.2f} Ah",
        )

    ax.axhline(70.0, color="crimson", linestyle="--", linewidth=1.2, label="70% Relative Level")
    ax.set_title("Capacity Degradation Curves Relative to Initial Measured Capacity")
    ax.set_xlabel("Discharge Cycle Number")
    ax.set_ylabel("Capacity (% of Initial Measured Capacity)")
    ax.set_ylim(-5, 115)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()

    out_path = plots_dir / "02_capacity_degradation_curves_by_temp.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _pick_sample_cycles(meta_df: pd.DataFrame, battery_id: str) -> list[tuple[str, str]]:
    """Select first, middle, and last discharge cycles for a given battery."""
    dis = get_battery_cycles(meta_df, battery_id, cycle_type="discharge")
    dis = dis[dis["Capacity"].notna() & (dis["Capacity"] > 0)].reset_index(drop=True)
    indices = [0, len(dis) // 2, len(dis) - 1]
    labels = ["Early", "Mid-Life", "Late"]
    selected = []
    for idx, tag in zip(indices, labels):
        row = dis.iloc[idx]
        selected.append((str(row["filename"]), f"{tag} (Cycle {idx + 1}, Cap={row['Capacity']:.2f} Ah)"))
    return selected


def plot_voltage_and_temperature_vs_time(
    meta_df: pd.DataFrame,
    dataset_dir: Path | str,
    plots_dir: Path,
) -> tuple[Path, Path]:
    """Plot Voltage vs Time and Temperature vs Time across early/mid/late cycles of B0005."""
    selected = _pick_sample_cycles(meta_df, "B0005")

    # Voltage vs Time
    fig_v, ax_v = plt.subplots(figsize=(10, 5.2))
    for filename, label in selected:
        cdf = load_cycle_csv(filename, dataset_dir=dataset_dir)
        ax_v.plot(cdf["Time"], cdf["Voltage_measured"], linewidth=1.7, label=label)
    ax_v.set_title("Battery B0005 Discharge Terminal Voltage vs. Time")
    ax_v.set_xlabel("Time (seconds)")
    ax_v.set_ylabel("Terminal Voltage (V)")
    ax_v.grid(True, linestyle=":", alpha=0.6)
    ax_v.legend(loc="best", fontsize=9)
    fig_v.tight_layout()
    v_path = plots_dir / "03_voltage_vs_time.png"
    fig_v.savefig(v_path, dpi=150)
    plt.close(fig_v)

    # Temperature vs Time
    fig_t, ax_t = plt.subplots(figsize=(10, 5.2))
    for filename, label in selected:
        cdf = load_cycle_csv(filename, dataset_dir=dataset_dir)
        ax_t.plot(cdf["Time"], cdf["Temperature_measured"], linewidth=1.7, label=label)
    ax_t.set_title("Battery B0005 Cell Temperature vs. Time During Discharge")
    ax_t.set_xlabel("Time (seconds)")
    ax_t.set_ylabel("Measured Cell Temperature (°C)")
    ax_t.grid(True, linestyle=":", alpha=0.6)
    ax_t.legend(loc="best", fontsize=9)
    fig_t.tight_layout()
    t_path = plots_dir / "05_temperature_vs_time.png"
    fig_t.savefig(t_path, dpi=150)
    plt.close(fig_t)

    return v_path, t_path


def plot_current_vs_time(
    meta_df: pd.DataFrame,
    dataset_dir: Path | str,
    plots_dir: Path,
) -> Path:
    """Plot Current vs Time for a sample charge and discharge cycle of B0005."""
    b5_charge = get_battery_cycles(meta_df, "B0005", cycle_type="charge").iloc[0]
    b5_discharge = get_battery_cycles(meta_df, "B0005", cycle_type="discharge").iloc[0]

    charge_df = load_cycle_csv(str(b5_charge["filename"]), dataset_dir=dataset_dir)
    discharge_df = load_cycle_csv(str(b5_discharge["filename"]), dataset_dir=dataset_dir)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(
        charge_df["Time"],
        charge_df["Current_measured"],
        color="tab:blue",
        linewidth=1.5,
        label="Measured Current (CC-CV Charge)",
    )
    axes[0].set_title("B0005 Sample Charge Cycle: Current vs. Time")
    axes[0].set_xlabel("Time (seconds)")
    axes[0].set_ylabel("Current (A)")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(loc="best", fontsize=9)

    axes[1].plot(
        discharge_df["Time"],
        discharge_df["Current_measured"],
        color="tab:orange",
        linewidth=1.5,
        label="Measured Current (2A CC Discharge)",
    )
    axes[1].set_title("B0005 Sample Discharge Cycle: Current vs. Time")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Current (A)")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(loc="best", fontsize=9)

    fig.tight_layout()
    out_path = plots_dir / "04_current_vs_time.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_battery_wise_comparison(
    discharge_df: pd.DataFrame, plots_dir: Path
) -> Path:
    """Compare valid discharge capacity distribution across all 34 batteries."""
    valid = discharge_df[discharge_df["Capacity"].notna() & (discharge_df["Capacity"] > 0)].copy()
    bat_summary = (
        valid.groupby("battery_id")
        .agg(
            first_cap=("Capacity", "first"),
            last_cap=("Capacity", "last"),
            median_cap=("Capacity", "median"),
            ambient_temp=("ambient_temperature", "first"),
        )
        .reset_index()
        .sort_values("battery_id")
    )

    x = np.arange(len(bat_summary))
    width = 0.38

    fig, ax = plt.subplots(figsize=(15, 5.8))
    ax.bar(
        x - width / 2,
        bat_summary["first_cap"],
        width=width,
        label="First Valid Discharge Capacity (Ah)",
        color="#2a9d8f",
    )
    ax.bar(
        x + width / 2,
        bat_summary["last_cap"],
        width=width,
        label="Last Valid Discharge Capacity (Ah)",
        color="#e76f51",
    )
    ax.axhline(2.0, color="navy", linestyle=":", linewidth=1.2, label="Rated Capacity (2.0 Ah)")
    ax.axhline(1.4, color="crimson", linestyle="--", linewidth=1.2, label="1.4 Ah (30% Fade EOL)")

    ax.set_xticks(x)
    ax.set_xticklabels(bat_summary["battery_id"], rotation=45, ha="right", fontsize=8.5)
    ax.set_title("Battery-Wise Initial vs. Final Valid Discharge Capacity (All 34 Cells)")
    ax.set_xlabel("Battery ID")
    ax.set_ylabel("Discharge Capacity (Ah)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()

    out_path = plots_dir / "06_battery_wise_capacity_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_correlation_heatmap(discharge_df: pd.DataFrame, plots_dir: Path) -> tuple[Path, pd.DataFrame]:
    """Plot Pearson correlation heatmap of numeric discharge cycle metrics."""
    valid = discharge_df.dropna(subset=["Capacity"]).copy()
    cols = [
        "discharge_cycle",
        "ambient_temperature",
        "Capacity",
        "duration_sec",
        "mean_voltage",
        "min_voltage",
        "max_voltage",
        "mean_current",
        "mean_temperature",
        "max_temperature",
    ]
    corr = valid[cols].corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Pearson Correlation Coefficient"},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap of Discharge Cycle Measurements & Capacity")
    fig.tight_layout()

    out_path = plots_dir / "07_correlation_heatmap.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path, corr


def plot_health_distributions(
    meta_df: pd.DataFrame, discharge_df: pd.DataFrame, plots_dir: Path
) -> Path:
    """Plot distributions of discharge capacity, relative SOH (vs 2.0 Ah), Re, and Rct."""
    valid_cap = discharge_df["Capacity"].dropna()
    valid_soh = (valid_cap / RATED_CAPACITY_AH) * 100.0
    imp = meta_df[meta_df["type"] == "impedance"]
    valid_re = imp["Re"].dropna()
    valid_rct = imp["Rct"].dropna()

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

    axes[0, 0].hist(valid_cap, bins=35, color="#264653", edgecolor="white", alpha=0.88)
    axes[0, 0].axvline(1.4, color="crimson", linestyle="--", label="1.4 Ah EOL")
    axes[0, 0].set_title("Distribution of Discharge Capacity")
    axes[0, 0].set_xlabel("Discharge Capacity (Ah)")
    axes[0, 0].set_ylabel("Cycle Count")
    axes[0, 0].legend(fontsize=8.5)
    axes[0, 0].grid(True, linestyle=":", alpha=0.5)

    axes[0, 1].hist(valid_soh, bins=35, color="#2a9d8f", edgecolor="white", alpha=0.88)
    axes[0, 1].axvline(70.0, color="crimson", linestyle="--", label="70% SOH (1.4 Ah / 2.0 Ah)")
    axes[0, 1].set_title("Distribution of SOH (Relative to 2.0 Ah Rated Capacity)")
    axes[0, 1].set_xlabel("State of Health (%)")
    axes[0, 1].set_ylabel("Cycle Count")
    axes[0, 1].legend(fontsize=8.5)
    axes[0, 1].grid(True, linestyle=":", alpha=0.5)

    # Filter extreme impedance outliers only for readable axis zoom while reporting full range in EDA report
    re_q99 = valid_re.quantile(0.99)
    axes[1, 0].hist(valid_re[valid_re <= re_q99], bins=35, color="#e9c46a", edgecolor="white", alpha=0.9)
    axes[1, 0].set_title("Distribution of Electrolyte Resistance Re (<= 99th pct)")
    axes[1, 0].set_xlabel("Electrolyte Resistance Re (Ohms)")
    axes[1, 0].set_ylabel("Impedance Measurement Count")
    axes[1, 0].grid(True, linestyle=":", alpha=0.5)

    rct_q99 = valid_rct.quantile(0.99)
    axes[1, 1].hist(valid_rct[valid_rct <= rct_q99], bins=35, color="#e76f51", edgecolor="white", alpha=0.9)
    axes[1, 1].set_title("Distribution of Charge-Transfer Resistance Rct (<= 99th pct)")
    axes[1, 1].set_xlabel("Charge-Transfer Resistance Rct (Ohms)")
    axes[1, 1].set_ylabel("Impedance Measurement Count")
    axes[1, 1].grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    out_path = plots_dir / "08_health_measurements_distribution.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def write_eda_report(
    meta_df: pd.DataFrame,
    discharge_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    plot_paths: list[Path],
    report_path: Path,
) -> Path:
    """Write a factual EDA report summarizing observed patterns and anomalies."""
    report_path.parent.mkdir(parents=True, exist_ok=True)

    valid_cap = discharge_df.dropna(subset=["Capacity"])
    zero_cap = discharge_df[discharge_df["Capacity"] == 0.0]
    above_rated = discharge_df[discharge_df["Capacity"] > RATED_CAPACITY_AH]
    low_cap = discharge_df[(discharge_df["Capacity"] > 0.0) & (discharge_df["Capacity"] < 0.5)]
    short_cycles = discharge_df[discharge_df["duration_sec"] < 60.0]

    imp_df = meta_df[meta_df["type"] == "impedance"]
    cap_corr = corr_df["Capacity"].drop("Capacity").sort_values(key=abs, ascending=False)

    lines = [
        "# Exploratory Data Analysis (EDA) Report",
        "",
        "## 1. Dataset Overview",
        f"- **Total metadata records:** {len(meta_df)} across {meta_df['battery_id'].nunique()} batteries.",
        f"- **Discharge cycles analyzed:** {len(discharge_df)} total ({len(valid_cap)} with valid numeric `Capacity`, {discharge_df['Capacity'].isna().sum()} missing/non-numeric).",
        f"- **Duplicate `uid` records:** {int(meta_df['uid'].duplicated().sum())}; duplicate `(battery_id, test_id)` pairs: {int(meta_df.duplicated(subset=['battery_id', 'test_id']).sum())}.",
        "",
        "## 2. Discharge Capacity & Health Summary",
        f"- **Valid capacity range:** {valid_cap['Capacity'].min():.4f} Ah to {valid_cap['Capacity'].max():.4f} Ah (mean = {valid_cap['Capacity'].mean():.4f} Ah, median = {valid_cap['Capacity'].median():.4f} Ah).",
        f"- **Voltage range across discharge cycles:** {discharge_df['min_voltage'].min():.3f} V to {discharge_df['max_voltage'].max():.3f} V.",
        f"- **Cell temperature range across discharge cycles:** {discharge_df['mean_temperature'].min():.2f} °C (cycle mean min) to {discharge_df['max_temperature'].max():.2f} °C (peak).",
        f"- **Impedance `Re` range (valid {imp_df['Re'].notna().sum()} rows):** {imp_df['Re'].min():.4f} to {imp_df['Re'].max():.4f} Ohms (median = {imp_df['Re'].median():.4f} Ohms).",
        f"- **Impedance `Rct` range (valid {imp_df['Rct'].notna().sum()} rows):** {imp_df['Rct'].min():.4f} to {imp_df['Rct'].max():.4f} Ohms (median = {imp_df['Rct'].median():.4f} Ohms).",
        "",
        "## 3. Abnormal & Edge-Case Measurements Observed",
        f"- **Missing/non-numeric `Capacity` (`'[]'` in raw CSV):** {int(discharge_df['Capacity'].isna().sum())} discharge rows (in `B0050` and `B0052`).",
        f"- **Zero-capacity (`0.0` Ah) cycles:** {len(zero_cap)} discharge cycles across batteries {sorted(zero_cap['battery_id'].unique().tolist())}.",
        f"- **Very low non-zero capacity (< 0.5 Ah):** {len(low_cap)} discharge cycles across batteries {sorted(low_cap['battery_id'].unique().tolist())}.",
        f"- **Capacity above 2.0 Ah rated value:** {len(above_rated)} discharge cycles across batteries {sorted(above_rated['battery_id'].unique().tolist())} (max {above_rated['Capacity'].max():.4f} Ah).",
        f"- **Ultra-short discharge cycles (< 60 seconds):** {len(short_cycles)} discharge cycles.",
        "- **Note from NASA READMEs:** Cold 4 °C test batches (`B0041–B0056`) explicitly note unanalyzed low-capacity/low-voltage runs, and `B0049–B0052` ended due to a control software crash.",
        "",
        "## 4. Strongest Linear Correlations with Discharge Capacity",
        "*(Pearson correlation on valid discharge rows; correlation does not imply causation.)*",
    ]

    for feat, val in cap_corr.items():
        lines.append(f"- `{feat}`: **{val:.3f}**")

    lines.extend(["", "## 5. Generated Plots (`outputs/plots/`)"])
    for p in plot_paths:
        lines.append(f"- `{p.name}`")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def run_eda(
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
    plots_dir: Path = PLOTS_DIR,
    report_path: Path = EDA_REPORT_PATH,
) -> tuple[pd.DataFrame, list[Path], Path]:
    """Execute the full EDA workflow and save plots and report."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    meta_df = load_metadata(dataset_dir=dataset_dir)
    discharge_df = extract_discharge_summary(meta_df, dataset_dir=dataset_dir)

    p1 = plot_capacity_vs_cycle_room_temp(discharge_df, plots_dir)
    p2 = plot_degradation_curves_by_temp(discharge_df, plots_dir)
    p3, p5 = plot_voltage_and_temperature_vs_time(meta_df, dataset_dir, plots_dir)
    p4 = plot_current_vs_time(meta_df, dataset_dir, plots_dir)
    p6 = plot_battery_wise_comparison(discharge_df, plots_dir)
    p7, corr_df = plot_correlation_heatmap(discharge_df, plots_dir)
    p8 = plot_health_distributions(meta_df, discharge_df, plots_dir)

    plot_paths = [p1, p2, p3, p4, p5, p6, p7, p8]
    saved_report = write_eda_report(meta_df, discharge_df, corr_df, plot_paths, report_path)
    return discharge_df, plot_paths, saved_report


if __name__ == "__main__":
    summary_df, generated_plots, generated_report = run_eda()
    print(f"Extracted discharge summary shape: {summary_df.shape}")
    print("Generated plots:")
    for p in generated_plots:
        print(f"  - {p}")
    print(f"EDA report saved to: {generated_report}")
