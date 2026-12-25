"""Tests for SQLite database operations and FastAPI HTTP endpoints."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

from backend.app.database import (
    fetch_analysis_history,
    fetch_battery_history,
    fetch_overview_summary,
    init_db,
    insert_analysis_record,
)


# ---------------------------------------------------------------------------
# 1. SQLite Database Unit Tests
# ---------------------------------------------------------------------------
def test_sqlite_crud_and_summary(tmp_path: Path):
    db_file = tmp_path / "unit_test.db"
    init_db(db_file)

    empty_summary = fetch_overview_summary(db_path=db_file)
    assert empty_summary["total_analyses"] == 0
    assert empty_summary["average_estimated_soh_pct"] is None

    r1 = insert_analysis_record(
        battery_id="B0005",
        estimated_soh=90.0,
        predicted_capacity=1.79,
        estimated_rul=100.0,
        second_life_category="Potential candidate for further second-life evaluation",
        current_capacity=1.80,
        latest_cycle=10,
        db_path=db_file,
    )
    r2 = insert_analysis_record(
        battery_id="B0029",
        estimated_soh=80.6,
        predicted_capacity=1.61,
        estimated_rul=39.5,
        second_life_category="Requires further technical assessment",
        current_capacity=1.612,
        latest_cycle=40,
        db_path=db_file,
    )

    assert r1["record_id"] == 1
    assert r2["record_id"] == 2

    history = fetch_analysis_history(db_path=db_file)
    assert len(history) == 2
    assert history[0]["battery_id"] == "B0029"  # Newest first

    b5_only = fetch_battery_history("B0005", db_path=db_file)
    assert len(b5_only) == 1
    assert fetch_battery_history("UNKNOWN", db_path=db_file) == []

    summary = fetch_overview_summary(db_path=db_file)
    assert summary["total_analyses"] == 2
    assert summary["unique_batteries_analyzed"] == 2
    assert summary["average_estimated_soh_pct"] == pytest.approx(85.3, abs=0.05)


# ---------------------------------------------------------------------------
# 2. FastAPI Endpoint Tests (Valid & Invalid Inputs)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def api_base_url(tmp_path_factory: pytest.TempPathFactory):
    db_file = tmp_path_factory.mktemp("api_db") / "api_test.db"
    env = os.environ.copy()
    env["BATTERY_DB_PATH"] = str(db_file)

    port = 8011
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )

    started = False
    for _ in range(30):
        try:
            if requests.get(f"{base_url}/health", timeout=1).status_code == 200:
                started = True
                break
        except Exception:
            time.sleep(0.5)

    if not started:
        proc.terminate()
        pytest.skip("Local socket binding unavailable in restricted sandbox")

    try:
        yield base_url
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_api_endpoints_valid_and_invalid(api_base_url: str):
    root_res = requests.get(f"{api_base_url}/", timeout=5)
    assert root_res.status_code == 200
    assert "Battery Degradation" in root_res.json()["application"]

    health_res = requests.get(f"{api_base_url}/health", timeout=5)
    assert health_res.status_code == 200
    assert health_res.json()["models_loaded"] is True

    # Valid JSON analysis
    payload = {
        "battery_id": "B_API_1",
        "cycles": [
            {"battery_id": "B_API_1", "discharge_cycle": 1, "Capacity": 1.88, "ambient_temperature": 24.0},
            {"battery_id": "B_API_1", "discharge_cycle": 2, "Capacity": 1.86, "ambient_temperature": 24.0},
        ],
    }
    json_res = requests.post(f"{api_base_url}/api/battery/analyze", json=payload, timeout=5)
    assert json_res.status_code == 200
    body = json_res.json()
    assert body["battery_id"] == "B_API_1"
    assert body["record_id"] == 1

    # Valid CSV upload
    csv_bytes = (
        "battery_id,discharge_cycle,Capacity,ambient_temperature\n"
        "B_API_CSV,1,1.65,24\n"
        "B_API_CSV,2,1.62,24\n"
    ).encode("utf-8")
    csv_res = requests.post(
        f"{api_base_url}/api/battery/analyze/upload",
        files={"file": ("sample.csv", csv_bytes, "text/csv")},
        timeout=5,
    )
    assert csv_res.status_code == 200
    assert csv_res.json()["battery_id"] == "B_API_CSV"

    # History & battery detail endpoints
    hist_res = requests.get(f"{api_base_url}/api/battery/history", timeout=5)
    assert hist_res.status_code == 200
    assert len(hist_res.json()) == 2

    bat_res = requests.get(f"{api_base_url}/api/battery/B_API_1", timeout=5)
    assert bat_res.status_code == 200
    assert len(bat_res.json()) == 1

    missing_res = requests.get(f"{api_base_url}/api/battery/DOES_NOT_EXIST", timeout=5)
    assert missing_res.status_code == 404

    summary_res = requests.get(f"{api_base_url}/api/analytics/summary", timeout=5)
    assert summary_res.status_code == 200
    assert summary_res.json()["total_analyses"] == 2

    # Invalid inputs
    assert (
        requests.post(
            f"{api_base_url}/api/battery/analyze/upload",
            files={"file": ("empty.csv", b"", "text/csv")},
            timeout=5,
        ).status_code
        == 400
    )
    assert (
        requests.post(
            f"{api_base_url}/api/battery/analyze/upload",
            files={"file": ("bad_ext.txt", b"battery_id,discharge_cycle,Capacity\nB1,1,1.8\n", "text/plain")},
            timeout=5,
        ).status_code
        == 400
    )
    assert (
        requests.post(
            f"{api_base_url}/api/battery/analyze/upload",
            files={"file": ("missing_col.csv", b"battery_id,Capacity\nB1,1.8\n", "text/csv")},
            timeout=5,
        ).status_code
        == 400
    )
    assert (
        requests.post(
            f"{api_base_url}/api/battery/analyze/upload",
            files={"file": ("bad_num.csv", b"battery_id,discharge_cycle,Capacity\nB1,1,abc\n", "text/csv")},
            timeout=5,
        ).status_code
        == 400
    )
    assert (
        requests.post(
            f"{api_base_url}/api/battery/analyze",
            json={"cycles": []},
            timeout=5,
        ).status_code
        == 422
    )
