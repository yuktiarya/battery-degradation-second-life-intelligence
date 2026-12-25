"""Train and validate battery capacity and RUL regression models without leakage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.feature_engineering import (
    EOL_CAPACITY_AH,
    FEATURE_COLUMNS,
    FEATURES_DATASET_PATH,
    RATED_CAPACITY_AH,
)
from src.preprocessing.preprocessing import PROJECT_ROOT, split_by_battery_id

MODELS_DIR = PROJECT_ROOT / "models"
BEST_CAPACITY_MODEL_PATH = MODELS_DIR / "best_battery_model.joblib"
BEST_RUL_MODEL_PATH = MODELS_DIR / "best_rul_model.joblib"
MODEL_CONFIG_PATH = MODELS_DIR / "model_config.json"


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R2 for regression predictions."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2}


def build_candidate_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Create baseline and tree-ensemble pipelines with training-only imputation/scaling."""
    return {
        "LinearRegression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("regressor", LinearRegression()),
            ]
        ),
        "RandomForestRegressor": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=10,
                        min_samples_leaf=3,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "GradientBoostingRegressor": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "regressor",
                    GradientBoostingRegressor(
                        n_estimators=200,
                        learning_rate=0.05,
                        max_depth=4,
                        min_samples_leaf=3,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def train_and_select_model(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str] = FEATURE_COLUMNS,
    test_size: float = 0.25,
    random_state: int = 42,
) -> tuple[str, Pipeline, dict[str, Any]]:
    """Train candidate models using battery-level GroupShuffleSplit and GroupKFold CV.

    Model selection uses GroupKFold CV RMSE strictly on the training batteries,
    then evaluates the chosen and baseline models on held-out test batteries.
    """
    supervised = df.dropna(subset=[target_col]).copy()
    train_df, test_df = split_by_battery_id(
        supervised, test_size=test_size, random_state=random_state
    )

    X_train = train_df[feature_cols]
    y_train = train_df[target_col].to_numpy()
    groups_train = train_df["battery_id"].to_numpy()

    X_test = test_df[feature_cols]
    y_test = test_df[target_col].to_numpy()

    n_train_batteries = int(train_df["battery_id"].nunique())
    n_splits = min(5, n_train_batteries)
    cv = GroupKFold(n_splits=n_splits)

    candidates = build_candidate_models(random_state=random_state)
    results: dict[str, Any] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    for model_name, pipeline in candidates.items():
        # Cross-validate across unseen batteries inside training set
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            groups=groups_train,
            cv=cv,
            scoring={
                "mae": "neg_mean_absolute_error",
                "mse": "neg_mean_squared_error",
                "r2": "r2",
            },
            n_jobs=1,
        )
        cv_mae = float(-np.mean(cv_scores["test_mae"]))
        cv_mse = float(-np.mean(cv_scores["test_mse"]))
        cv_rmse = float(np.sqrt(cv_mse))
        cv_r2 = float(np.mean(cv_scores["test_r2"]))

        # Fit on full training split (still strictly disjoint from test batteries)
        pipeline.fit(X_train, y_train)
        fitted_pipelines[model_name] = pipeline

        train_metrics = compute_regression_metrics(y_train, pipeline.predict(X_train))
        test_metrics = compute_regression_metrics(y_test, pipeline.predict(X_test))

        results[model_name] = {
            "cv_group_kfold": {
                "n_splits": n_splits,
                "mae": cv_mae,
                "mse": cv_mse,
                "rmse": cv_rmse,
                "r2": cv_r2,
            },
            "train": train_metrics,
            "test": test_metrics,
        }

    # Select best model by lowest GroupKFold CV RMSE on training batteries
    best_model_name = min(
        results.keys(), key=lambda name: results[name]["cv_group_kfold"]["rmse"]
    )
    best_pipeline = fitted_pipelines[best_model_name]

    summary = {
        "target_column": target_col,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_battery_ids": sorted(train_df["battery_id"].unique().tolist()),
        "test_battery_ids": sorted(test_df["battery_id"].unique().tolist()),
        "best_model_name": best_model_name,
        "models": results,
    }
    return best_model_name, best_pipeline, summary


def run_training(
    features_path: Path | str = FEATURES_DATASET_PATH,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Train primary (next-cycle capacity) and secondary (RUL) models and save artifacts."""
    models_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(features_path)

    best_cap_name, best_cap_pipe, cap_summary = train_and_select_model(
        df, target_col="target_next_capacity", feature_cols=FEATURE_COLUMNS
    )
    joblib.dump(best_cap_pipe, models_dir / BEST_CAPACITY_MODEL_PATH.name)

    best_rul_name, best_rul_pipe, rul_summary = train_and_select_model(
        df, target_col="target_rul_cycles", feature_cols=FEATURE_COLUMNS
    )
    joblib.dump(best_rul_pipe, models_dir / BEST_RUL_MODEL_PATH.name)

    config = {
        "feature_columns": FEATURE_COLUMNS,
        "rated_capacity_ah": RATED_CAPACITY_AH,
        "eol_capacity_ah": EOL_CAPACITY_AH,
        "primary_target": "target_next_capacity",
        "primary_best_model": best_cap_name,
        "primary_model_path": str(models_dir / BEST_CAPACITY_MODEL_PATH.name),
        "secondary_target": "target_rul_cycles",
        "secondary_best_model": best_rul_name,
        "secondary_model_path": str(models_dir / BEST_RUL_MODEL_PATH.name),
        "capacity_results": cap_summary,
        "rul_results": rul_summary,
    }

    config_path = models_dir / MODEL_CONFIG_PATH.name
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config


if __name__ == "__main__":
    cfg = run_training()

    for label, section in [
        ("PRIMARY TARGET: Next-Cycle Capacity (Ah)", cfg["capacity_results"]),
        ("SECONDARY TARGET: Remaining Useful Life (cycles)", cfg["rul_results"]),
    ]:
        print(f"\n=== {label} ===")
        print(
            f"Train: {section['train_rows']} rows ({len(section['train_battery_ids'])} cells) | "
            f"Test: {section['test_rows']} rows ({len(section['test_battery_ids'])} cells)"
        )
        print(f"Selected best model (by GroupKFold CV RMSE): {section['best_model_name']}")
        for m_name, metrics in section["models"].items():
            cv = metrics["cv_group_kfold"]
            tr = metrics["train"]
            te = metrics["test"]
            print(
                f"  {m_name:<25} | CV RMSE={cv['rmse']:.4f} R2={cv['r2']:.4f} | "
                f"Train RMSE={tr['rmse']:.4f} R2={tr['r2']:.4f} | "
                f"Test MAE={te['mae']:.4f} MSE={te['mse']:.4f} RMSE={te['rmse']:.4f} R2={te['r2']:.4f}"
            )
    print(f"\nSaved model artifacts to: {MODELS_DIR}")
