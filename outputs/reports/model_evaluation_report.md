# Model Evaluation & Explainability Report

## 1. Primary Model Evaluation (Next-Cycle Capacity)
- **Selected model (by 5-fold GroupKFold CV RMSE):** `LinearRegression`
- **Held-out test batteries (9 cells, 710 cycles):** B0029, B0033, B0038, B0042, B0044, B0047, B0049, B0050, B0055
- **Test MAE:** 0.0620 Ah
- **Test MSE:** 0.0336 Ah²
- **Test RMSE:** 0.1833 Ah
- **Test R²:** 0.8752

## 2. Battery-Wise Held-Out Test Performance
| Battery ID | Cycles | Ambient Temp (°C) | MAE (Ah) | RMSE (Ah) | R² |
|---|---:|---:|---:|---:|---:|
| B0029 | 39 | 43 | 0.0123 | 0.0156 | 0.9405 |
| B0033 | 196 | 24 | 0.0444 | 0.1145 | 0.8162 |
| B0038 | 46 | 24 | 0.0436 | 0.1154 | 0.8582 |
| B0042 | 110 | 22 | 0.0753 | 0.1930 | 0.9315 |
| B0044 | 110 | 22 | 0.0578 | 0.1809 | 0.9328 |
| B0047 | 68 | 4 | 0.0373 | 0.0472 | 0.8190 |
| B0049 | 22 | 4 | 0.0580 | 0.0800 | 0.8607 |
| B0050 | 18 | 4 | 0.6634 | 0.8351 | -0.9243 |
| B0055 | 101 | 4 | 0.0240 | 0.0328 | 0.7426 |

## 3. Most Influential Features (Predictive Association Only)
> **Note:** Feature coefficients and impurity-based feature importances reflect predictive association in this dataset and **do not** prove physical causation.

### Top Features — Capacity Model (`LinearRegression`)
- `discharge_mean_temp`: |coef| = 0.1115 (signed = -0.1115)
- `capacity_fade_rated_pct`: |coef| = 0.0942 (signed = -0.0942)
- `Capacity`: |coef| = 0.0942 (signed = +0.0942)
- `soh_rated_pct`: |coef| = 0.0942 (signed = +0.0942)
- `prev_capacity`: |coef| = 0.0911 (signed = +0.0911)
- `ambient_temperature`: |coef| = 0.0845 (signed = +0.0845)
- `discharge_max_temp`: |coef| = 0.0641 (signed = +0.0641)
- `charge_mean_temp`: |coef| = 0.0579 (signed = -0.0579)

### Top Features — RUL Model (`GradientBoostingRegressor`)
- `charge_mean_current`: importance = 0.1401
- `capacity_fade_rate`: importance = 0.1075
- `last_Rct`: importance = 0.1045
- `discharge_cycle`: importance = 0.1043
- `discharge_max_voltage`: importance = 0.0905
- `rolling_capacity_mean_5`: importance = 0.0856
- `duration_sec`: importance = 0.0844
- `capacity_fade_relative_pct`: importance = 0.0538

## 4. Dataset & Evaluation Limitations
- **Small cell sample size & heterogeneous test regimes:** Although there are 2,746 valid cycles, they come from only **34 cells** tested across distinct temperatures (`4 °C`, `24 °C`, `43–44 °C`), discharge loads (`1A`, `2A`, `4A`, square-wave), and cutoff voltages (`2.0V–2.7V`).
- **Cold-temperature anomalies (4 °C):** Batches `B0041–B0056` exhibit abrupt capacity drops and unanalyzed low-capacity runs (noted in NASA's own README files), which strongly drive tail residuals and inflate RMSE relative to MAE.
- **RUL generalization constraints:** Only **16 cells** reached a verified `1.4 Ah` EOL crossing (12 train, 4 test), yielding a modest test `R² = 0.5256` (`MAE = 18.20` cycles) for RUL. Single-cycle snapshots lack knowledge of future load/temperature schedules.
- **One-step vs. multi-horizon forecasting:** The primary model predicts **next-cycle capacity** ($t+1$) given cycle-$t$ measurements; iterative multi-step rollout without updated sensor inputs would accumulate error over long horizons.
- **Educational screening scope:** This evaluation validates statistical regression performance on NASA lab data; it does **not** certify safety, detect internal short circuits, or replace physical testing.

## 5. Generated Plots (`outputs/plots/`)
- `eval_01_actual_vs_predicted_capacity.png`
- `eval_02_residual_plot.png`
- `eval_03_model_comparison.png`
- `eval_04_battery_wise_prediction_comparison.png`
- `eval_05_degradation_prediction_curve.png`
- `eval_06_feature_influence.png`