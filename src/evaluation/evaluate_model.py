"""Model evaluation, visualization, and explainability module."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.features.feature_engineering import FEATURES_DATASET_PATH
from src.preprocessing.preprocessing import PROJECT_ROOT
from src.training.train_model import (
    BEST_CAPACITY_MODEL_PATH,
    BEST_RUL_MODEL_PATH,
    MODEL_CONFIG_PATH,
    compute_regression_metrics,
)

PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
EVAL_METRICS_PATH = REPORTS_DIR / "evaluation_metrics.json"
EVAL_REPORT_PATH = REPORTS_DIR / "model_evaluation_report.md"


def extract_feature_influence(
    pipeline: Any,
    feature_names: list[str],
) -> pd.DataFrame:
    """Extract feature coefficients or importances from a fitted sklearn Pipeline.

    For LinearRegression with StandardScaler, standardized coefficients measure
    sensitivity per 1-SD feature change. For tree ensembles, returns impurity-based
    feature_importances_. Neither implies causation.
    """
    regressor = pipeline.named_steps["regressor"]
    if hasattr(regressor, "coef_"):
        raw_vals = np.asarray(regressor.coef_, dtype=float).ravel()
        return pd.DataFrame(
            {
                "feature": feature_names,
                "importance": np.abs(raw_vals),
                "signed_value": raw_vals,
                "method": "standardized_linear_coefficient",
            }
        ).sort_values("importance", ascending=False).reset_index(drop=True)

    if hasattr(regressor, "feature_importances_"):
        raw_vals = np.asarray(regressor.feature_importances_, dtype=float).ravel()
        return pd.DataFrame(
            {
                "feature": feature_names,
                "importance": raw_vals,
                "signed_value": raw_vals,
                "method": "tree_feature_importance",
            }
        ).sort_values("importance", ascending=False).reset_index(drop=True)

    return pd.DataFrame(columns=["feature", "importance", "signed_value", "method"])


def plot_actual_vs_predicted(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: dict[str, float],
    model_name: str,
    plots_dir: Path,
) -> Path:
    """Plot Actual vs Predicted next-cycle capacity on held-out test batteries."""
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.scatter(
        y_true,
        y_pred,
        alpha=0.65,
        s=22,
        color="#2a9d8f",
        edgecolors="white",
        linewidth=0.3,
        label=f"Test Cycles (n={len(y_true)}, {test_df['battery_id'].nunique()} cells)",
    )
    low = min(float(np.min(y_true)), float(np.min(y_pred))) - 0.05
    high = max(float(np.max(y_true)), float(np.max(y_pred))) + 0.05
    ax.plot([low, high], [low, high], "r--", linewidth=1.4, label="Ideal Prediction (y = x)")

    ax.set_title(
        f"Actual vs. Predicted Next-Cycle Capacity ({model_name})\n"
        f"Test MAE = {metrics['mae']:.4f} Ah | RMSE = {metrics['rmse']:.4f} Ah | R² = {metrics['r2']:.4f}"
    )
    ax.set_xlabel("Actual Next-Cycle Discharge Capacity (Ah)")
    ax.set_ylabel("Predicted Next-Cycle Discharge Capacity (Ah)")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()

    out_path = plots_dir / "eval_01_actual_vs_predicted_capacity.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    plots_dir: Path,
) -> Path:
    """Plot residuals (Actual - Predicted) vs Predicted and residual distribution."""
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].scatter(y_pred, residuals, alpha=0.6, s=20, color="#264653")
    axes[0].axhline(0.0, color="crimson", linestyle="--", linewidth=1.3, label="Zero Residual")
    axes[0].set_title(f"Residuals vs. Predicted Capacity ({model_name})")
    axes[0].set_xlabel("Predicted Capacity (Ah)")
    axes[0].set_ylabel("Residual: Actual - Predicted (Ah)")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(loc="best", fontsize=9)

    axes[1].hist(residuals, bins=35, color="#e76f51", edgecolor="white", alpha=0.88)
    axes[1].axvline(0.0, color="black", linestyle="--", linewidth=1.2, label="Zero Error")
    axes[1].set_title("Distribution of Prediction Residuals")
    axes[1].set_xlabel("Residual (Ah)")
    axes[1].set_ylabel("Cycle Count")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(loc="best", fontsize=9)

    fig.tight_layout()
    out_path = plots_dir / "eval_02_residual_plot.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_model_comparison(config: dict[str, Any], plots_dir: Path) -> Path:
    """Plot CV RMSE, Test MAE, and Test RMSE across the 3 candidate capacity models."""
    cap_models = config["capacity_results"]["models"]
    names = list(cap_models.keys())
    cv_rmse = [cap_models[n]["cv_group_kfold"]["rmse"] for n in names]
    test_mae = [cap_models[n]["test"]["mae"] for n in names]
    test_rmse = [cap_models[n]["test"]["rmse"] for n in names]

    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.bar(x - width, cv_rmse, width=width, label="GroupKFold CV RMSE (Ah)", color="#264653")
    ax.bar(x, test_mae, width=width, label="Held-Out Test MAE (Ah)", color="#2a9d8f")
    ax.bar(x + width, test_rmse, width=width, label="Held-Out Test RMSE (Ah)", color="#e76f51")

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_title("Model Comparison for Next-Cycle Capacity Prediction")
    ax.set_xlabel("Regression Model")
    ax.set_ylabel("Error (Ah) — Lower is Better")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()

    out_path = plots_dir / "eval_03_model_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_battery_wise_comparison(
    per_battery_df: pd.DataFrame,
    model_name: str,
    plots_dir: Path,
) -> Path:
    """Plot MAE and RMSE per held-out test battery."""
    ordered = per_battery_df.sort_values("battery_id").reset_index(drop=True)
    x = np.arange(len(ordered))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.bar(x - width / 2, ordered["mae"], width=width, label="Test MAE (Ah)", color="#2a9d8f")
    ax.bar(x + width / 2, ordered["rmse"], width=width, label="Test RMSE (Ah)", color="#e76f51")

    ax.set_xticks(x)
    ax.set_xticklabels(ordered["battery_id"])
    ax.set_title(f"Battery-Wise Test Error Breakdown ({model_name}, Held-Out Batteries)")
    ax.set_xlabel("Held-Out Test Battery ID")
    ax.set_ylabel("Prediction Error (Ah)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()

    out_path = plots_dir / "eval_04_battery_wise_prediction_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_degradation_prediction_curves(
    test_df: pd.DataFrame,
    model_name: str,
    plots_dir: Path,
) -> Path:
    """Plot Actual vs Predicted capacity degradation trajectories for up to 4 test batteries."""
    counts = test_df.groupby("battery_id").size().sort_values(ascending=False)
    sample_batteries = counts.index[:4].tolist()

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8))
    axes_flat = axes.ravel()

    for idx, bat_id in enumerate(sample_batteries):
        ax = axes_flat[idx]
        sub = test_df[test_df["battery_id"] == bat_id].sort_values("discharge_cycle")
        bat_mae = float(np.mean(np.abs(sub["target_next_capacity"] - sub["predicted_next_capacity"])))
        temp = int(sub["ambient_temperature"].iloc[0])

        ax.plot(
            sub["discharge_cycle"],
            sub["target_next_capacity"],
            label="Actual Next Capacity",
            color="#264653",
            linewidth=1.8,
        )
        ax.plot(
            sub["discharge_cycle"],
            sub["predicted_next_capacity"],
            label="Predicted Next Capacity",
            color="#e76f51",
            linestyle="--",
            linewidth=1.6,
        )
        ax.axhline(1.4, color="crimson", linestyle=":", linewidth=1.1, label="1.4 Ah EOL")
        ax.set_title(f"Test Battery {bat_id} ({temp} °C) | MAE = {bat_mae:.4f} Ah")
        ax.set_xlabel("Discharge Cycle Number")
        ax.set_ylabel("Capacity (Ah)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best", fontsize=8)

    for j in range(len(sample_batteries), 4):
        axes_flat[j].axis("off")

    fig.suptitle(f"Held-Out Capacity Degradation Prediction Curves ({model_name})", fontsize=13)
    fig.tight_layout()
    out_path = plots_dir / "eval_05_degradation_prediction_curve.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_feature_influence(
    cap_influence: pd.DataFrame,
    rul_influence: pd.DataFrame,
    cap_model_name: str,
    rul_model_name: str,
    plots_dir: Path,
) -> Path:
    """Plot top influential features for Capacity and RUL models."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

    top_cap = cap_influence.head(10).iloc[::-1]
    colors_cap = ["#2a9d8f" if v >= 0 else "#e76f51" for v in top_cap["signed_value"]]
    axes[0].barh(top_cap["feature"], top_cap["importance"], color=colors_cap)
    axes[0].set_title(f"Top 10 Features — Capacity ({cap_model_name})\n|Standardized Coefficient| (Association, not Causation)")
    axes[0].set_xlabel("Absolute Standardized Coefficient")
    axes[0].grid(True, axis="x", linestyle=":", alpha=0.6)

    top_rul = rul_influence.head(10).iloc[::-1]
    axes[1].barh(top_rul["feature"], top_rul["importance"], color="#264653")
    axes[1].set_title(f"Top 10 Features — RUL ({rul_model_name})\nTree Feature Importance (Association, not Causation)")
    axes[1].set_xlabel("Relative Impurity-Based Importance")
    axes[1].grid(True, axis="x", linestyle=":", alpha=0.6)

    fig.tight_layout()
    out_path = plots_dir / "eval_06_feature_influence.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_evaluation(
    features_path: Path | str = FEATURES_DATASET_PATH,
    config_path: Path | str = MODEL_CONFIG_PATH,
    cap_model_path: Path | str = BEST_CAPACITY_MODEL_PATH,
    rul_model_path: Path | str = BEST_RUL_MODEL_PATH,
    plots_dir: Path = PLOTS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Run full held-out evaluation, generate plots, and save metrics/report."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    feature_cols: list[str] = config["feature_columns"]
    cap_pipeline = joblib.load(cap_model_path)
    rul_pipeline = joblib.load(rul_model_path)

    df = pd.read_csv(features_path)

    # Evaluate primary capacity model strictly on held-out test batteries
    cap_test_ids = config["capacity_results"]["test_battery_ids"]
    cap_test_df = df[
        df["battery_id"].isin(cap_test_ids) & df["target_next_capacity"].notna()
    ].copy()
    cap_y_true = cap_test_df["target_next_capacity"].to_numpy()
    cap_y_pred = cap_pipeline.predict(cap_test_df[feature_cols])
    cap_test_df["predicted_next_capacity"] = cap_y_pred
    overall_cap_metrics = compute_regression_metrics(cap_y_true, cap_y_pred)

    per_bat_rows = []
    for bat_id, group in cap_test_df.groupby("battery_id"):
        m = compute_regression_metrics(
            group["target_next_capacity"].to_numpy(),
            group["predicted_next_capacity"].to_numpy(),
        )
        m["battery_id"] = bat_id
        m["n_cycles"] = int(len(group))
        m["ambient_temperature"] = float(group["ambient_temperature"].iloc[0])
        per_bat_rows.append(m)
    per_battery_df = pd.DataFrame(per_bat_rows)

    # Feature influence
    cap_influence = extract_feature_influence(cap_pipeline, feature_cols)
    rul_influence = extract_feature_influence(rul_pipeline, feature_cols)

    # Generate all plots
    cap_model_name = config["primary_best_model"]
    rul_model_name = config["secondary_best_model"]
    plot_paths = [
        plot_actual_vs_predicted(cap_test_df, cap_y_true, cap_y_pred, overall_cap_metrics, cap_model_name, plots_dir),
        plot_residuals(cap_y_true, cap_y_pred, cap_model_name, plots_dir),
        plot_model_comparison(config, plots_dir),
        plot_battery_wise_comparison(per_battery_df, cap_model_name, plots_dir),
        plot_degradation_prediction_curves(cap_test_df, cap_model_name, plots_dir),
        plot_feature_influence(cap_influence, rul_influence, cap_model_name, rul_model_name, plots_dir),
    ]

    # Save structured metrics JSON
    eval_summary = {
        "primary_model": cap_model_name,
        "overall_test_metrics": overall_cap_metrics,
        "per_test_battery_metrics": per_battery_df.to_dict(orient="records"),
        "top_capacity_features": cap_influence.head(10).to_dict(orient="records"),
        "top_rul_features": rul_influence.head(10).to_dict(orient="records"),
        "plots": [str(p) for p in plot_paths],
    }
    (reports_dir / EVAL_METRICS_PATH.name).write_text(
        json.dumps(eval_summary, indent=2), encoding="utf-8"
    )

    # Write Markdown evaluation & limitations report
    lines = [
        "# Model Evaluation & Explainability Report",
        "",
        "## 1. Primary Model Evaluation (Next-Cycle Capacity)",
        f"- **Selected model (by 5-fold GroupKFold CV RMSE):** `{cap_model_name}`",
        f"- **Held-out test batteries ({len(cap_test_ids)} cells, {len(cap_test_df)} cycles):** {', '.join(cap_test_ids)}",
        f"- **Test MAE:** {overall_cap_metrics['mae']:.4f} Ah",
        f"- **Test MSE:** {overall_cap_metrics['mse']:.4f} Ah²",
        f"- **Test RMSE:** {overall_cap_metrics['rmse']:.4f} Ah",
        f"- **Test R²:** {overall_cap_metrics['r2']:.4f}",
        "",
        "## 2. Battery-Wise Held-Out Test Performance",
        "| Battery ID | Cycles | Ambient Temp (°C) | MAE (Ah) | RMSE (Ah) | R² |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in per_battery_df.sort_values("battery_id").itertuples(index=False):
        lines.append(
            f"| {row.battery_id} | {row.n_cycles} | {row.ambient_temperature:.0f} "
            f"| {row.mae:.4f} | {row.rmse:.4f} | {row.r2:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Most Influential Features (Predictive Association Only)",
            "> **Note:** Feature coefficients and impurity-based feature importances reflect predictive association in this dataset and **do not** prove physical causation.",
            "",
            f"### Top Features — Capacity Model (`{cap_model_name}`)",
        ]
    )
    for row in cap_influence.head(8).itertuples(index=False):
        lines.append(
            f"- `{row.feature}`: |coef| = {row.importance:.4f} (signed = {row.signed_value:+.4f})"
        )

    lines.extend(["", f"### Top Features — RUL Model (`{rul_model_name}`)"])
    for row in rul_influence.head(8).itertuples(index=False):
        lines.append(f"- `{row.feature}`: importance = {row.importance:.4f}")

    lines.extend(
        [
            "",
            "## 4. Dataset & Evaluation Limitations",
            "- **Small cell sample size & heterogeneous test regimes:** Although there are 2,746 valid cycles, they come from only **34 cells** tested across distinct temperatures (`4 °C`, `24 °C`, `43–44 °C`), discharge loads (`1A`, `2A`, `4A`, square-wave), and cutoff voltages (`2.0V–2.7V`).",
            "- **Cold-temperature anomalies (4 °C):** Batches `B0041–B0056` exhibit abrupt capacity drops and unanalyzed low-capacity runs (noted in NASA's own README files), which strongly drive tail residuals and inflate RMSE relative to MAE.",
            "- **RUL generalization constraints:** Only **16 cells** reached a verified `1.4 Ah` EOL crossing (12 train, 4 test), yielding a modest test `R² = 0.5256` (`MAE = 18.20` cycles) for RUL. Single-cycle snapshots lack knowledge of future load/temperature schedules.",
            "- **One-step vs. multi-horizon forecasting:** The primary model predicts **next-cycle capacity** ($t+1$) given cycle-$t$ measurements; iterative multi-step rollout without updated sensor inputs would accumulate error over long horizons.",
            "- **Educational screening scope:** This evaluation validates statistical regression performance on NASA lab data; it does **not** certify safety, detect internal short circuits, or replace physical testing.",
            "",
            "## 5. Generated Plots (`outputs/plots/`)",
        ]
    )
    for p in plot_paths:
        lines.append(f"- `{p.name}`")

    (reports_dir / EVAL_REPORT_PATH.name).write_text("\n".join(lines), encoding="utf-8")
    return eval_summary


if __name__ == "__main__":
    summary = run_evaluation()
    m = summary["overall_test_metrics"]
    print(f"Evaluated primary model: {summary['primary_model']}")
    print(f"Held-out Test MAE={m['mae']:.4f} Ah | RMSE={m['rmse']:.4f} Ah | R2={m['r2']:.4f}")
    print("\nPer-battery held-out test metrics:")
    for row in summary["per_test_battery_metrics"]:
        print(
            f"  {row['battery_id']} (n={row['n_cycles']}, {row['ambient_temperature']:.0f}C): "
            f"MAE={row['mae']:.4f}, RMSE={row['rmse']:.4f}, R2={row['r2']:.4f}"
        )
    print(f"\nSaved metrics to {EVAL_METRICS_PATH} and report to {EVAL_REPORT_PATH}")
