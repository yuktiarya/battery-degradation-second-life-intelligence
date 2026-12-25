"""Data loader and inspection utilities for the NASA Li-ion Battery Aging Dataset."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "archive" / "cleaned_dataset"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "outputs" / "reports" / "dataset_inspection_report.md"

REQUIRED_METADATA_COLUMNS = {
    "type",
    "start_time",
    "ambient_temperature",
    "battery_id",
    "test_id",
    "uid",
    "filename",
    "Capacity",
    "Re",
    "Rct",
}


def resolve_dataset_dir(dataset_dir: Path | str | None = None) -> Path:
    """Resolve the dataset root directory and verify metadata.csv exists."""
    path = Path(dataset_dir) if dataset_dir is not None else DEFAULT_DATASET_DIR
    if not path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {path}")
    metadata_path = path / "metadata.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"metadata.csv not found inside: {path}")
    return path


def parse_matlab_start_time(value: Any) -> pd.Timestamp | None:
    """Parse a stringified MATLAB date vector like '[2010. 7. 21. 15. 0. 35.093]'."""
    if pd.isna(value):
        return None
    numbers = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(value))
    if len(numbers) < 6:
        return None
    try:
        year = int(float(numbers[0]))
        month = int(float(numbers[1]))
        day = int(float(numbers[2]))
        hour = int(float(numbers[3]))
        minute = int(float(numbers[4]))
        second_float = float(numbers[5])
        second = int(second_float)
        microsecond = int(round((second_float - second) * 1_000_000))
        if microsecond >= 1_000_000:
            second += 1
            microsecond -= 1_000_000
        return pd.Timestamp(
            year=year,
            month=month,
            day=day,
            hour=hour,
            minute=minute,
            second=second,
            microsecond=microsecond,
        )
    except (ValueError, OverflowError):
        return None


def load_metadata(
    dataset_dir: Path | str | None = None,
    coerce_numeric: bool = True,
    parse_dates: bool = True,
) -> pd.DataFrame:
    """Load metadata.csv from the dataset directory with optional numeric/date parsing."""
    root = resolve_dataset_dir(dataset_dir)
    df = pd.read_csv(root / "metadata.csv")

    missing_cols = REQUIRED_METADATA_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"metadata.csv is missing required columns: {sorted(missing_cols)}")

    if coerce_numeric:
        # Preserve original string values only when helpful; convert Capacity, Re, Rct to float
        for col in ["Capacity", "Re", "Rct"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if parse_dates:
        df["start_datetime"] = df["start_time"].apply(parse_matlab_start_time)

    return df


def load_cycle_csv(filename: str, dataset_dir: Path | str | None = None) -> pd.DataFrame:
    """Load a single per-cycle CSV file from <dataset_dir>/data/<filename>."""
    root = resolve_dataset_dir(dataset_dir)
    cycle_path = root / "data" / str(filename)
    if not cycle_path.is_file():
        raise FileNotFoundError(f"Cycle CSV file not found: {cycle_path}")
    return pd.read_csv(cycle_path)


def get_battery_cycles(
    metadata_df: pd.DataFrame,
    battery_id: str,
    cycle_type: str | None = None,
) -> pd.DataFrame:
    """Return metadata rows for one battery, optionally filtered by operation type."""
    subset = metadata_df[metadata_df["battery_id"] == battery_id].copy()
    if cycle_type is not None:
        subset = subset[subset["type"] == cycle_type].copy()
    return subset.sort_values("test_id").reset_index(drop=True)


def inspect_dataset(
    dataset_dir: Path | str | None = None,
    scan_cycle_csvs: bool = True,
) -> dict[str, Any]:
    """Inspect metadata and per-cycle CSV files and return a summary dictionary."""
    root = resolve_dataset_dir(dataset_dir)
    raw_meta = load_metadata(root, coerce_numeric=False, parse_dates=True)
    num_meta = load_metadata(root, coerce_numeric=True, parse_dates=True)

    battery_ids = sorted(raw_meta["battery_id"].unique().tolist())
    op_counts = raw_meta["type"].value_counts().to_dict()
    ambient_temps = sorted(raw_meta["ambient_temperature"].unique().tolist())

    discharge_raw = raw_meta[raw_meta["type"] == "discharge"]
    discharge_num = num_meta[num_meta["type"] == "discharge"]
    non_numeric_cap = int(
        (discharge_raw["Capacity"].notna() & discharge_num["Capacity"].isna()).sum()
    )

    impedance_raw = raw_meta[raw_meta["type"] == "impedance"]
    impedance_num = num_meta[num_meta["type"] == "impedance"]
    non_numeric_re = int(
        (impedance_raw["Re"].notna() & impedance_num["Re"].isna()).sum()
    )
    non_numeric_rct = int(
        (impedance_raw["Rct"].notna() & impedance_num["Rct"].isna()).sum()
    )

    missing_files = [
        fn for fn in raw_meta["filename"] if not (root / "data" / str(fn)).is_file()
    ]

    per_battery = (
        discharge_num.groupby("battery_id")
        .agg(
            discharge_cycles=("uid", "count"),
            valid_capacity_count=("Capacity", "count"),
            min_capacity=("Capacity", "min"),
            max_capacity=("Capacity", "max"),
            ambient_temps=("ambient_temperature", lambda s: sorted(s.unique().tolist())),
        )
        .reset_index()
    )

    cycle_scan: dict[str, Any] = {}
    if scan_cycle_csvs:
        data_dir = root / "data"
        empty_count = 0
        for op_type in ["charge", "discharge", "impedance"]:
            sub = raw_meta[raw_meta["type"] == op_type]
            schemas = set()
            nan_files = 0
            nan_cols: set[str] = set()
            for fn in sub["filename"]:
                cdf = pd.read_csv(data_dir / str(fn))
                schemas.add(tuple(cdf.columns))
                if len(cdf) == 0:
                    empty_count += 1
                if cdf.isna().any().any():
                    nan_files += 1
                    nan_cols.update(cdf.columns[cdf.isna().any()].tolist())
            cycle_scan[op_type] = {
                "total_files": int(len(sub)),
                "schemas": [list(s) for s in sorted(schemas)],
                "files_with_nans": int(nan_files),
                "nan_columns": sorted(nan_cols),
            }
        cycle_scan["empty_csv_count"] = int(empty_count)

    return {
        "dataset_dir": str(root),
        "total_metadata_rows": int(len(raw_meta)),
        "metadata_columns": list(raw_meta.columns),
        "operation_counts": {k: int(v) for k, v in op_counts.items()},
        "battery_count": len(battery_ids),
        "battery_ids": battery_ids,
        "ambient_temperatures_c": [int(t) for t in ambient_temps],
        "duplicate_uid_count": int(raw_meta["uid"].duplicated().sum()),
        "duplicate_battery_test_id_count": int(
            raw_meta.duplicated(subset=["battery_id", "test_id"]).sum()
        ),
        "missing_cycle_csv_count": len(missing_files),
        "discharge_total_rows": int(len(discharge_num)),
        "discharge_valid_capacity_count": int(discharge_num["Capacity"].notna().sum()),
        "discharge_non_numeric_capacity_count": non_numeric_cap,
        "discharge_zero_capacity_count": int((discharge_num["Capacity"] == 0).sum()),
        "discharge_min_capacity": float(discharge_num["Capacity"].min()),
        "discharge_max_capacity": float(discharge_num["Capacity"].max()),
        "impedance_total_rows": int(len(impedance_num)),
        "impedance_valid_re_count": int(impedance_num["Re"].notna().sum()),
        "impedance_non_numeric_re_count": non_numeric_re,
        "impedance_valid_rct_count": int(impedance_num["Rct"].notna().sum()),
        "impedance_non_numeric_rct_count": non_numeric_rct,
        "unparsed_start_datetime_count": int(num_meta["start_datetime"].isna().sum()),
        "per_battery_summary": per_battery.to_dict(orient="records"),
        "cycle_csv_scan": cycle_scan,
    }


def generate_inspection_report(
    output_path: Path | str | None = None,
    dataset_dir: Path | str | None = None,
) -> Path:
    """Generate a Markdown dataset inspection report from actual inspection results."""
    summary = inspect_dataset(dataset_dir=dataset_dir, scan_cycle_csvs=True)
    report_path = Path(output_path) if output_path is not None else DEFAULT_REPORT_PATH
    report_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Dataset Inspection Report — NASA Li-ion Battery Aging Dataset",
        "",
        f"**Dataset location:** `{summary['dataset_dir']}`",
        "",
        "## 1. High-Level Structure",
        f"- **Metadata rows:** {summary['total_metadata_rows']}",
        f"- **Metadata columns:** {', '.join(summary['metadata_columns'])}",
        f"- **Distinct battery IDs ({summary['battery_count']}):** {', '.join(summary['battery_ids'])}",
        f"- **Operation counts:** {summary['operation_counts']}",
        f"- **Ambient temperatures (°C):** {summary['ambient_temperatures_c']}",
        f"- **Duplicate `uid` rows:** {summary['duplicate_uid_count']}",
        f"- **Duplicate `(battery_id, test_id)` pairs:** {summary['duplicate_battery_test_id_count']}",
        f"- **Missing per-cycle CSV files:** {summary['missing_cycle_csv_count']}",
        f"- **Unparsed `start_time` values:** {summary['unparsed_start_datetime_count']}",
        "",
        "## 2. Capacity & Impedance Metadata Quality",
        f"- **Discharge rows:** {summary['discharge_total_rows']}",
        f"  - Valid numeric `Capacity`: {summary['discharge_valid_capacity_count']}",
        f"  - Non-numeric `Capacity` (e.g., `'[]'`): {summary['discharge_non_numeric_capacity_count']}",
        f"  - Zero-capacity (`0.0` Ah) records: {summary['discharge_zero_capacity_count']}",
        f"  - Capacity range: {summary['discharge_min_capacity']:.4f} Ah to {summary['discharge_max_capacity']:.4f} Ah",
        f"- **Impedance rows:** {summary['impedance_total_rows']}",
        f"  - Valid numeric `Re`: {summary['impedance_valid_re_count']} (non-numeric: {summary['impedance_non_numeric_re_count']})",
        f"  - Valid numeric `Rct`: {summary['impedance_valid_rct_count']} (non-numeric: {summary['impedance_non_numeric_rct_count']})",
        "",
        "## 3. Per-Cycle CSV Schemas & Missing Values",
        f"- **Empty CSV files:** {summary['cycle_csv_scan'].get('empty_csv_count', 0)}",
    ]

    for op_type in ["charge", "discharge", "impedance"]:
        info = summary["cycle_csv_scan"][op_type]
        lines.append(f"- **`{op_type}` ({info['total_files']} files):**")
        lines.append(f"  - Columns: `{info['schemas'][0]}`")
        lines.append(f"  - Files containing NaNs: {info['files_with_nans']} (columns: {info['nan_columns']})")

    lines.extend(
        [
            "",
            "## 4. End-of-Life (EOL) Definitions in Dataset READMEs",
            "- Nominal rated capacity for these 18650 Li-ion cells is **2.0 Ah**.",
            "- **30% fade (1.4 Ah EOL):** `B0005–B0007, B0018`, `B0041–B0048`, `B0053–B0056`.",
            "- **20% fade (1.6 Ah EOL):** `B0033–B0034, B0036`, `B0038–B0040`.",
            "- **Other stopping rules:** `B0025–B0032` (no fixed EOL threshold stated in README), `B0049–B0052` (stopped when experiment control software crashed).",
            "- Several 4 °C batches (`B0041–B0056`) explicitly note anomalous very-low capacity/voltage discharge runs in their README files.",
            "",
            "## 5. Per-Battery Discharge Summary",
            "| Battery ID | Discharge Cycles | Valid Capacity | Min Capacity (Ah) | Max Capacity (Ah) | Ambient Temp (°C) |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )

    for row in summary["per_battery_summary"]:
        min_cap = f"{row['min_capacity']:.4f}" if pd.notna(row["min_capacity"]) else "N/A"
        max_cap = f"{row['max_capacity']:.4f}" if pd.notna(row["max_capacity"]) else "N/A"
        lines.append(
            f"| {row['battery_id']} | {row['discharge_cycles']} | {row['valid_capacity_count']} "
            f"| {min_cap} | {max_cap} | {row['ambient_temps']} |"
        )

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


if __name__ == "__main__":
    generated_path = generate_inspection_report()
    print(f"Dataset inspection report saved to: {generated_path}")
    meta = load_metadata()
    print(f"Loaded metadata shape: {meta.shape}")
    print(f"Sample battery B0005 discharge cycles: {len(get_battery_cycles(meta, 'B0005', 'discharge'))}")
