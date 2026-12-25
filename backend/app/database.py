"""Reusable SQLite database module for storing battery analysis history."""

from __future__ import annotations

import os
import sqlite3
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = Path(
    os.environ.get("BATTERY_DB_PATH", str(PROJECT_ROOT / "data" / "battery_analysis.db"))
)


@contextmanager
def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with Row access and automatic commit/rollback."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create the analysis_history table if it does not already exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_history (
                record_id INTEGER PRIMARY KEY AUTOINCREMENT,
                battery_id TEXT NOT NULL,
                analysis_date TEXT NOT NULL,
                estimated_soh REAL NOT NULL,
                predicted_capacity REAL NOT NULL,
                estimated_rul REAL,
                second_life_category TEXT NOT NULL,
                current_capacity REAL,
                latest_cycle INTEGER
            )
            """
        )


def insert_analysis_record(
    battery_id: str,
    estimated_soh: float,
    predicted_capacity: float,
    estimated_rul: float | None,
    second_life_category: str,
    current_capacity: float | None = None,
    latest_cycle: int | None = None,
    analysis_date: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Insert one validated analysis result into SQLite using parameterized SQL."""
    init_db(db_path)
    timestamp = analysis_date or datetime.now(timezone.utc).isoformat(timespec="seconds")

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO analysis_history (
                battery_id,
                analysis_date,
                estimated_soh,
                predicted_capacity,
                estimated_rul,
                second_life_category,
                current_capacity,
                latest_cycle
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(battery_id),
                timestamp,
                float(estimated_soh),
                float(predicted_capacity),
                float(estimated_rul) if estimated_rul is not None else None,
                str(second_life_category),
                float(current_capacity) if current_capacity is not None else None,
                int(latest_cycle) if latest_cycle is not None else None,
            ),
        )
        record_id = int(cursor.lastrowid)

    return {
        "record_id": record_id,
        "battery_id": str(battery_id),
        "analysis_date": timestamp,
        "estimated_soh": float(estimated_soh),
        "predicted_capacity": float(predicted_capacity),
        "estimated_rul": float(estimated_rul) if estimated_rul is not None else None,
        "second_life_category": str(second_life_category),
        "current_capacity": float(current_capacity) if current_capacity is not None else None,
        "latest_cycle": int(latest_cycle) if latest_cycle is not None else None,
    }


def fetch_analysis_history(
    limit: int = 100,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Return stored analysis records ordered from newest to oldest."""
    init_db(db_path)
    safe_limit = max(1, min(int(limit), 1000))
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT record_id, battery_id, analysis_date, estimated_soh,
                   predicted_capacity, estimated_rul, second_life_category,
                   current_capacity, latest_cycle
            FROM analysis_history
            ORDER BY record_id DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def fetch_battery_history(
    battery_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Return all stored analysis records for a specific battery_id."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT record_id, battery_id, analysis_date, estimated_soh,
                   predicted_capacity, estimated_rul, second_life_category,
                   current_capacity, latest_cycle
            FROM analysis_history
            WHERE battery_id = ?
            ORDER BY record_id DESC
            """,
            (str(battery_id),),
        ).fetchall()
    return [dict(row) for row in rows]


def fetch_overview_summary(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Compute overview metrics strictly from actual stored records."""
    records = fetch_analysis_history(limit=1000, db_path=db_path)
    if not records:
        return {
            "total_analyses": 0,
            "unique_batteries_analyzed": 0,
            "average_estimated_soh_pct": None,
            "average_predicted_capacity_ah": None,
            "category_counts": {},
        }

    soh_vals = [float(r["estimated_soh"]) for r in records]
    cap_vals = [float(r["predicted_capacity"]) for r in records]
    categories = Counter(r["second_life_category"] for r in records)
    unique_bats = len({r["battery_id"] for r in records})

    return {
        "total_analyses": len(records),
        "unique_batteries_analyzed": unique_bats,
        "average_estimated_soh_pct": round(sum(soh_vals) / len(soh_vals), 2),
        "average_predicted_capacity_ah": round(sum(cap_vals) / len(cap_vals), 4),
        "category_counts": dict(categories),
    }


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        test_db = Path(tmp_dir) / "test_battery.db"
        inserted = insert_analysis_record(
            battery_id="B0005",
            estimated_soh=92.82,
            predicted_capacity=1.8377,
            estimated_rul=124.0,
            second_life_category="Potential candidate for further second-life evaluation",
            current_capacity=1.8565,
            latest_cycle=1,
            db_path=test_db,
        )
        all_rows = fetch_analysis_history(db_path=test_db)
        bat_rows = fetch_battery_history("B0005", db_path=test_db)
        summary = fetch_overview_summary(db_path=test_db)
        assert len(all_rows) == 1
        assert len(bat_rows) == 1
        assert inserted["record_id"] == 1
        assert summary["total_analyses"] == 1
        print("SQLite self-test passed:", inserted)
        print("Overview summary:", summary)
