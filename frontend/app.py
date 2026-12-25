"""Streamlit Dashboard for Battery Degradation & Second-Life Intelligence System."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is on sys.path when launched via `streamlit run frontend/app.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.database import (
    fetch_analysis_history,
    fetch_overview_summary,
    init_db,
    insert_analysis_record,
)
from src.features.feature_engineering import EOL_CAPACITY_AH
from src.prediction.predict import analyze_battery_dataframe, validate_prediction_input
from src.preprocessing.preprocessing import CLEAN_DATASET_PATH
from src.second_life.second_life_assessment import (
    LABEL_ASSESSMENT,
    LABEL_CANDIDATE,
    SAFETY_DISCLAIMER,
)

st.set_page_config(
    page_title="Battery Degradation & Second-Life Intelligence",
    layout="wide",
)

init_db()

st.title("Battery Degradation & Second-Life Intelligence")
st.caption(
    "Educational and research-oriented screening tool for lithium-ion battery health, "
    "next-cycle capacity prediction, RUL estimation, and preliminary second-life evaluation."
)

# ---------------------------------------------------------------------------
# A. Overview (computed strictly from actual stored SQLite records)
# ---------------------------------------------------------------------------
st.header("A. Overview")
overview = fetch_overview_summary()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Batteries Analyzed (Unique)", overview["unique_batteries_analyzed"])
col2.metric("Total Saved Analyses", overview["total_analyses"])
col3.metric(
    "Average Estimated SOH",
    f"{overview['average_estimated_soh_pct']:.2f}%"
    if overview["average_estimated_soh_pct"] is not None
    else "N/A",
)
col4.metric(
    "Average Predicted Capacity",
    f"{overview['average_predicted_capacity_ah']:.4f} Ah"
    if overview["average_predicted_capacity_ah"] is not None
    else "N/A",
)

if overview["category_counts"]:
    cat_df = pd.DataFrame(
        [
            {"Screening Category": k, "Count": v}
            for k, v in overview["category_counts"].items()
        ]
    )
    st.dataframe(cat_df, width="stretch", hide_index=True)
else:
    st.info("No analysis records stored in SQLite yet. Run an analysis below to populate overview metrics.")

st.divider()

# ---------------------------------------------------------------------------
# B. Battery Upload and Analysis
# ---------------------------------------------------------------------------
st.header("B. Battery Upload and Analysis")

input_mode = st.radio(
    "Select data source",
    options=["Upload CSV File", "Use Processed NASA Dataset"],
    horizontal=True,
)

loaded_df: pd.DataFrame | None = None

if input_mode == "Upload CSV File":
    uploaded = st.file_uploader(
        "Upload a cycle-level CSV (must include `battery_id`, `discharge_cycle`, `Capacity`)",
        type=["csv"],
    )
    if uploaded is not None:
        try:
            raw_df = pd.read_csv(uploaded)
            loaded_df = validate_prediction_input(raw_df)
        except Exception as exc:
            st.error(f"Validation error in uploaded CSV: {exc}")
else:
    if CLEAN_DATASET_PATH.is_file():
        try:
            loaded_df = validate_prediction_input(pd.read_csv(CLEAN_DATASET_PATH))
            st.caption(f"Loaded `{CLEAN_DATASET_PATH.name}` ({len(loaded_df)} valid cycles across {loaded_df['battery_id'].nunique()} cells).")
        except Exception as exc:
            st.error(f"Could not load processed NASA dataset: {exc}")
    else:
        st.warning(f"Processed dataset not found at `{CLEAN_DATASET_PATH}`. Please upload a CSV instead.")

if loaded_df is not None:
    battery_options = sorted(loaded_df["battery_id"].unique().tolist())
    selected_battery = st.selectbox("Select Battery ID", options=battery_options)

    if st.button("Analyze Battery", type="primary"):
        try:
            result = analyze_battery_dataframe(loaded_df, battery_id=selected_battery)
            sl = result["second_life_assessment"]
            insert_analysis_record(
                battery_id=result["battery_id"],
                estimated_soh=result["estimated_soh_rated_pct"],
                predicted_capacity=result["predicted_next_capacity_ah"],
                estimated_rul=result["estimated_rul_cycles"],
                second_life_category=sl["category"],
                current_capacity=result["current_capacity_ah"],
                latest_cycle=result["latest_cycle"],
            )
            st.session_state["latest_result"] = result
            st.session_state["loaded_df"] = loaded_df
            st.success(f"Analysis completed and saved to SQLite for battery `{selected_battery}`.")
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")

result = st.session_state.get("latest_result")
context_df = st.session_state.get("loaded_df", loaded_df)

if result is not None:
    st.divider()

    # -----------------------------------------------------------------------
    # C. Battery Health Dashboard
    # -----------------------------------------------------------------------
    st.header("C. Battery Health Dashboard")
    sl = result["second_life_assessment"]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("SOH (vs 2.0 Ah Rated)", f"{result['estimated_soh_rated_pct']:.2f}%")
    m2.metric("Current Capacity", f"{result['current_capacity_ah']:.4f} Ah")
    m3.metric("Predicted Next Capacity", f"{result['predicted_next_capacity_ah']:.4f} Ah")
    m4.metric(
        "Estimated RUL",
        f"{result['estimated_rul_cycles']:.1f} cycles"
        if result["estimated_rul_cycles"] is not None
        else "N/A",
    )
    m5.metric("Latest Cycle", f"#{result['latest_cycle']}")

    st.caption(
        f"Relative-to-initial measured capacity: {result['estimated_soh_relative_initial_pct']:.2f}% "
        f"(Fade vs initial: {result['capacity_fade_relative_pct']:.2f}%). {result['rul_note']}"
    )
    st.info(f"**Preliminary Second-Life Screening Category:** {sl['category']}")

    st.divider()

    # -----------------------------------------------------------------------
    # D. Degradation Visualization
    # -----------------------------------------------------------------------
    st.header("D. Degradation Visualization")
    traj_df = pd.DataFrame(result["cycle_trajectory"])

    viz_col1, viz_col2 = st.columns(2)

    with viz_col1:
        fig_cap = go.Figure()
        fig_cap.add_trace(
            go.Scatter(
                x=traj_df["discharge_cycle"],
                y=traj_df["Capacity"],
                mode="lines+markers",
                name="Actual Capacity (Ah)",
                marker=dict(size=4),
            )
        )
        fig_cap.add_trace(
            go.Scatter(
                x=traj_df["discharge_cycle"] + 1,
                y=traj_df["predicted_next_capacity_ah"],
                mode="lines",
                name="Predicted Next-Cycle Capacity (Ah)",
                line=dict(dash="dash"),
            )
        )
        fig_cap.add_hline(
            y=EOL_CAPACITY_AH,
            line_dash="dot",
            line_color="crimson",
            annotation_text="1.4 Ah EOL (70% Rated)",
        )
        fig_cap.update_layout(
            title=f"Battery {result['battery_id']}: Actual vs. Predicted Capacity",
            xaxis_title="Discharge Cycle Number",
            yaxis_title="Capacity (Ah)",
            height=400,
        )
        st.plotly_chart(fig_cap, width="stretch")

    with viz_col2:
        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Scatter(
                x=traj_df["discharge_cycle"],
                y=traj_df["soh_rated_pct"],
                mode="lines",
                name="Rated SOH (%)",
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=traj_df["discharge_cycle"],
                y=traj_df["capacity_fade_rated_pct"],
                mode="lines",
                name="Capacity Fade (% vs Rated)",
            )
        )
        fig_trend.update_layout(
            title=f"Battery {result['battery_id']}: Degradation Trend (SOH & Fade)",
            xaxis_title="Discharge Cycle Number",
            yaxis_title="Percentage (%)",
            height=400,
        )
        st.plotly_chart(fig_trend, width="stretch")

    # Battery-wise comparison across uploaded/loaded dataset or stored history
    if context_df is not None and context_df["battery_id"].nunique() > 1:
        bat_comp = (
            context_df.sort_values(["battery_id", "discharge_cycle"])
            .groupby("battery_id", as_index=False)
            .agg(
                initial_capacity_ah=("Capacity", "first"),
                latest_capacity_ah=("Capacity", "last"),
                total_cycles=("discharge_cycle", "count"),
            )
        )
        fig_comp = px.bar(
            bat_comp,
            x="battery_id",
            y=["initial_capacity_ah", "latest_capacity_ah"],
            barmode="group",
            title="Battery-Wise Capacity Comparison (Initial vs. Latest Valid Cycle)",
            labels={"value": "Capacity (Ah)", "battery_id": "Battery ID", "variable": "Metric"},
            height=380,
        )
        st.plotly_chart(fig_comp, width="stretch")

    st.divider()

    # -----------------------------------------------------------------------
    # E. Second-Life Assessment
    # -----------------------------------------------------------------------
    st.header("E. Second-Life Assessment")
    category = sl["category"]
    if category == LABEL_CANDIDATE:
        st.success(f"**Category:** {category}")
    elif category == LABEL_ASSESSMENT:
        st.warning(f"**Category:** {category}")
    else:
        st.error(f"**Category:** {category}")

    st.markdown(f"**Degradation Trend:** {sl['degradation_trend']}")
    st.markdown("**Reasons Behind Assessment:**")
    for reason in sl["reasons"]:
        st.markdown(f"- {reason}")

    st.markdown("**Important Limitations:**")
    for lim in sl["limitations"]:
        st.markdown(f"- {lim}")

    st.warning(f"**Safety Disclaimer:** {sl['disclaimer']}")

else:
    st.info(SAFETY_DISCLAIMER)

st.divider()

# ---------------------------------------------------------------------------
# F. Prediction History (SQLite)
# ---------------------------------------------------------------------------
st.header("F. Prediction History")
history_rows = fetch_analysis_history(limit=100)
if history_rows:
    history_df = pd.DataFrame(history_rows)
    st.dataframe(history_df, width="stretch", hide_index=True)
else:
    st.info("No prediction history saved in SQLite yet.")
