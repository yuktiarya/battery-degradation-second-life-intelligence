# Battery Degradation & Second-Life Intelligence System

An end-to-end Machine Learning and analytics application for lithium-ion battery degradation analysis, State of Health (SOH) estimation, next-cycle capacity forecasting, Remaining Useful Life (RUL) estimation, and preliminary second-life suitability screening.

> **Disclaimer:** This is an educational and research-oriented screening application. It does **not** certify battery safety, diagnose internal battery faults, or guarantee that a battery is suitable for second-life reuse. Real-world battery repurposing requires electrical, thermal, mechanical, and safety testing by qualified professionals.

---

## 1. Real-World Problem Statement

As electric vehicles (EVs) and consumer electronics scale, millions of lithium-ion battery packs reach their first-life automotive retirement threshold (often around 70–80% remaining capacity) while still retaining substantial energy storage potential for less demanding stationary applications (solar storage, backup power, microgrids).

Evaluating retired cells requires answering three practical questions:
1. **How degraded is the cell today?** (State of Health and capacity fade relative to rated/initial capacity)
2. **How fast is it degrading?** (Next-cycle capacity forecast and Remaining Useful Life until End-of-Life)
3. **Should it be screened for second-life evaluation, further inspection, or recycling?**

---

## 2. Project Objectives & Features

- **Real NASA Dataset Ingestion & Inspection:** Loads 7,565 charge/discharge/impedance records across 34 lithium-ion 18650 cells (`B0005`–`B0056`), parses MATLAB date vectors, and flags corrupted or anomalous readings.
- **Automated EDA & Leakage-Free Preprocessing:** Generates 8 EDA visualizations (`outputs/plots/`), extracts aligned cycle-level summaries without peeking at future cycles, and splits train/test sets strictly by `battery_id`.
- **Causal Feature Engineering:** Computes rated SOH (`2.0 Ah` nominal), relative-to-initial measured capacity, capacity fade, past-only rolling averages, fade rates, and verified RUL targets.
- **Machine Learning Comparison:** Evaluates Linear Regression (baseline), Random Forest Regressor, and Gradient Boosting Regressor using 5-fold `GroupKFold` cross-validation and held-out test batteries.
- **Model Evaluation & Explainability:** Produces actual-vs-predicted, residual, battery-wise error, degradation trajectory, and feature-influence plots alongside documented limitations.
- **Transparent Second-Life Screening:** Combines SOH, predicted capacity, degradation trend, RUL, and peak temperature using configurable thresholds.
- **Production-Style Interfaces:**
  - **FastAPI Backend** (`backend/app/main.py`) with Pydantic validation and Swagger UI (`/docs`).
  - **SQLite Persistence** (`backend/app/database.py`) storing analysis history in `data/battery_analysis.db`.
  - **Streamlit Dashboard** (`frontend/app.py`) with interactive Plotly charts, CSV upload, and live history.

---

## 3. Technology Stack

- **Data & Scientific Computing:** Python 3.12, NumPy, Pandas, SciPy
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Machine Learning:** scikit-learn, Joblib
- **Backend & Validation:** FastAPI, Uvicorn, Pydantic
- **Database:** SQLite (`sqlite3`)
- **Frontend:** Streamlit
- **Testing:** pytest, Requests

---

## 4. Dataset Sources & Citations

- **Primary Dataset:** NASA Ames Prognostics Center of Excellence (PCoE) — *Li-ion Battery Aging Datasets*  
  - Official Catalog Entry: https://catalog.data.gov/dataset/li-ion-battery-aging-datasets  
  - Cleaned CSV Archive Used Locally (`data/raw/archive/cleaned_dataset/`): 34 batteries (`B0005`–`B0056`), 7,565 total cycles (`2,815` charge, `2,794` discharge, `1,956` impedance) across ambient temperatures `4 °C`, `22 °C`, `24 °C`, `43 °C`, and `44 °C`, with nominal 2.0 Ah rated capacity.
- **Additional Reference Dataset:** NASA Randomized and Recommissioned Battery Dataset — https://catalog.data.gov/dataset/randomized-and-recommissioned-battery-dataset

---

## 5. Folder Structure

```text
Battery Degradation & Second-Life Intelligence System/
├── backend/
│   └── app/
│       ├── main.py
│       ├── schemas.py
│       ├── database.py
│       └── routes/
│           ├── battery.py
│           └── analytics.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
├── frontend/
│   └── app.py
├── models/
│   ├── best_battery_model.joblib
│   ├── best_rul_model.joblib
│   └── model_config.json
├── outputs/
│   ├── plots/
│   ├── reports/
│   └── predictions/
├── src/
│   ├── data/
│   │   ├── data_loader.py
│   │   ├── data_cleaning.py
│   │   └── eda.py
│   ├── preprocessing/
│   │   └── preprocessing.py
│   ├── features/
│   │   └── feature_engineering.py
│   ├── training/
│   │   └── train_model.py
│   ├── evaluation/
│   │   └── evaluate_model.py
│   ├── prediction/
│   │   └── predict.py
│   └── second_life/
│       └── second_life_assessment.py
├── tests/
│   ├── test_pipeline.py
│   └── test_api_and_db.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 6. Architecture & End-to-End Workflow

```text
Raw NASA CSVs + metadata.csv
        │
        ▼
[src/data/data_loader.py] ──► Dataset Inspection Report
        │
        ▼
[src/data/data_cleaning.py & src/preprocessing/preprocessing.py]
  • Numeric coercion & quality flags (no blind deletion of degradation)
  • Strictly past-only charge & impedance alignment per battery
  • Battery-level GroupShuffleSplit (0 cell overlap)
        │
        ▼
[src/features/feature_engineering.py]
  • Rated SOH (2.0 Ah), Relative-to-Initial Capacity, Capacity Fade (%)
  • Past-only lag, rolling mean/std, fade rate, verified 1.4 Ah EOL RUL
        │
        ▼
[src/training/train_model.py & src/evaluation/evaluate_model.py]
  • GroupKFold CV + Held-out battery evaluation -> models/*.joblib
        │
        ▼
[src/prediction/predict.py + src/second_life/second_life_assessment.py]
        │
        ├──────────────────────────────┐
        ▼                              ▼
[FastAPI Backend]              [Streamlit Dashboard]
 (backend/app/main.py)          (frontend/app.py)
        └──────────────┬───────────────┘
                       ▼
              [SQLite Database]
          (data/battery_analysis.db)
```

---

## 7. Data Preprocessing & Feature Engineering

### Preprocessing (`src/data/data_cleaning.py`, `src/preprocessing/preprocessing.py`)
- Coerces `'[]'` strings in `Capacity`, `Re`, and `Rct` to `NaN` and flags missing/non-positive/implausible values:
  - `25` missing `Capacity` rows (`B0050`, `B0052`), `19` zero-capacity rows, `4` rows `> 2.2 Ah`, and `2` ultra-short (`< 60 s`) cycles are flagged (`48` rows excluded from `battery_cycles_clean.csv`, leaving **2,746 valid cycles** across **34 batteries**).
  - `23` extreme EIS curve-fit artifacts (`Re`/`Rct <= 0` or `> 5.0 Ohms`) are nulled.
- Missing preceding `charge_*` (`23` rows) and `last_Re`/`last_Rct` (`76` rows) are imputed via `SimpleImputer(strategy="median")` strictly inside training `Pipeline` folds.

### Feature Engineering (`src/features/feature_engineering.py`)
- **Rated SOH (%)** = `(Capacity / 2.0) * 100`
- **Relative-to-Initial Capacity (%)** = `(Capacity / initial_measured_capacity) * 100` *(kept strictly separate from rated SOH)*
- **Capacity Fade (%)** = `((Reference - Current) / Reference) * 100`
- **25 Past-Only Input Features (`FEATURE_COLUMNS`):** cycle number, ambient temperature, current/previous capacity, single-step change, fade rate, 5-cycle rolling mean & std, SOH/fade metrics, discharge duration/voltage/current/temperature stats, prior charge duration/voltage/current/temp, and prior valid `Re`/`Rct`.
- **Targets:**
  - `target_next_capacity`: 2,712 supervised rows across 34 batteries.
  - `target_rul_cycles`: 761 pre-EOL rows across 16 batteries with verified crossings of the `1.4 Ah` (30% fade) EOL threshold.

---

## 8. Machine Learning Methodology & Evaluation Metrics

All models are wrapped in `scikit-learn` `Pipeline` objects (`SimpleImputer` + optional `StandardScaler` + regressor), split by `battery_id` (`GroupShuffleSplit`, 0 overlap), and selected via 5-fold `GroupKFold` CV RMSE on training batteries only.

### Primary Target: Next-Cycle Capacity (`target_next_capacity`)
*(Train: 2,002 rows / 25 cells | Held-Out Test: 710 rows / 9 cells)*

| Model | CV RMSE (Ah) | CV $R^2$ | Train RMSE (Ah) | Train $R^2$ | Test MAE (Ah) | Test MSE ($\text{Ah}^2$) | Test RMSE (Ah) | Test $R^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LinearRegression** *(selected)* | **0.0831** | **0.9406** | 0.0761 | 0.9676 | **0.0620** | 0.0336 | 0.1833 | 0.8752 |
| **RandomForestRegressor** | 0.1548 | 0.8779 | 0.0560 | 0.9825 | 0.0632 | **0.0290** | **0.1703** | **0.8922** |
| **GradientBoostingRegressor** | 0.1796 | 0.7868 | 0.0290 | 0.9953 | 0.0904 | 0.0310 | 0.1760 | 0.8849 |

- 8 of 9 held-out test batteries achieved `MAE = 0.0123–0.0753 Ah` ($R^2 = 0.74–0.94$). Overall RMSE (`0.1833 Ah`) is driven largely by one anomalous cold-chamber cell (`B0050`, `MAE = 0.6634 Ah`, `RMSE = 0.8351 Ah`).

### Secondary Target: Remaining Useful Life (`target_rul_cycles`)
*(Train: 476 rows / 12 cells | Held-Out Test: 285 rows / 4 cells)*

| Model | CV RMSE (cycles) | CV $R^2$ | Train RMSE | Train $R^2$ | Test MAE | Test MSE | Test RMSE | Test $R^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LinearRegression** | 151.1496 | -29.8178 | 9.3223 | 0.8772 | 25.4895 | 795.0027 | 28.1958 | 0.3417 |
| **RandomForestRegressor** | 30.7612 | -1.7589 | 3.4842 | 0.9828 | 18.5945 | 585.5130 | 24.1974 | 0.5152 |
| **GradientBoostingRegressor** *(selected)* | **29.7141** | **-1.3779** | 0.8885 | 0.9989 | **18.1968** | **572.8493** | **23.9343** | **0.5256** |

### Visual Outputs (`outputs/plots/`)
- `01_capacity_vs_cycle_room_temp.png` through `08_health_measurements_distribution.png` (EDA)
- `eval_01_actual_vs_predicted_capacity.png` through `eval_06_feature_influence.png` (Evaluation & Explainability)

---

## 9. FastAPI Endpoints (`backend/app/main.py`)

Interactive Swagger documentation is available at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Application metadata and safety disclaimer |
| `GET` | `/health` | Service health and ML model loading check |
| `POST` | `/api/battery/analyze` | Analyze structured JSON discharge cycle records & persist summary to SQLite |
| `POST` | `/api/battery/analyze/upload` | Analyze uploaded CSV file (`battery_id`, `discharge_cycle`, `Capacity`, ...) |
| `GET` | `/api/battery/history` | List stored analysis records from SQLite (newest first) |
| `GET` | `/api/battery/{battery_id}` | List stored analysis records for a specific battery (`404` if absent) |
| `GET` | `/api/analytics/models` | Return saved model config and CV/test evaluation metrics |
| `GET` | `/api/analytics/summary` | Return aggregate overview stats computed strictly from stored SQLite records |

---

## 10. Installation & Running the Project

### 1. Create & Activate Virtual Environment (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Verify Setup & Run Pipeline Modules (Optional if already generated)
```powershell
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m src.data.data_loader
.\.venv\Scripts\python.exe -m src.data.eda
.\.venv\Scripts\python.exe -m src.preprocessing.preprocessing
.\.venv\Scripts\python.exe -m src.features.feature_engineering
.\.venv\Scripts\python.exe -m src.training.train_model
.\.venv\Scripts\python.exe -m src.evaluation.evaluate_model
```

### 3. Run FastAPI Backend
```powershell
.\.venv\Scripts\uvicorn.exe backend.app.main:app --reload
```
Open Swagger UI: `http://127.0.0.1:8000/docs`

### 4. Run Streamlit Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run frontend/app.py
```

### 5. Run Test Suite
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 11. Limitations & Future Improvements

- **Small & Heterogeneous Cell Cohort:** Only 34 cells tested across varied temperatures (`4–44 °C`), discharge currents (`1A–4A`), and cutoff voltages (`2.0V–2.7V`); 4 °C batches contain unanalyzed low-capacity drops.
- **RUL Generalization:** Only 16 cells crossed the `1.4 Ah` EOL threshold, yielding modest cross-cell RUL accuracy (`Test MAE = 18.20` cycles, $R^2 = 0.5256$).
- **One-Step Horizon:** The primary model forecasts cycle $t+1$ given cycle-$t$ measurements rather than long-horizon multi-step rollouts without intermediate sensor feedback.
- **Future Work:** Incorporate randomized/recommissioned cycling datasets, sequence models (e.g., 1D-CNN/LSTM on raw voltage-time curves), and incremental capacity (IC/dQ-dV) peak tracking.

---

## 12. Interview-Ready Project Summary & Q&A

### 60-Second Interview Pitch
> "I built an end-to-end Battery Degradation & Second-Life Intelligence System using NASA's Li-ion 18650 aging dataset across 34 cells and 7,565 cycle logs. I designed a leakage-free preprocessing and causal feature engineering pipeline that tracks SOH, capacity fade, past rolling averages, and prior EIS impedance, and validates models strictly at the `battery_id` group level using `GroupShuffleSplit` and `GroupKFold`. Interestingly, a simple regularized-by-pipeline `LinearRegression` achieved the best cross-cell CV RMSE (`0.0831 Ah`, held-out test `MAE = 0.0620 Ah`, $R^2 = 0.8752$) for next-cycle capacity while Gradient Boosting overfit training cells, whereas RUL estimation highlighted the real challenge of generalizing across heterogeneous temperatures with only 16 EOL cells (`Test MAE = 18.20` cycles). I wrapped the shared inference and cautious second-life screening logic in a FastAPI REST service, SQLite history store, and interactive Streamlit/Plotly dashboard with automated `pytest` tests."

### Key Technical Interview Questions & Answers

1. **Why didn't you use random `train_test_split` on the cycle dataset?**  
   Cycles from the same battery cell are strongly autocorrelated. Random splitting leaks near-identical cycles from the same cell into both train and test, inflating $R^2$ without measuring generalization to unseen batteries. Using `GroupShuffleSplit` and `GroupKFold` grouped by `battery_id` ensures zero battery overlap.

2. **Why did `LinearRegression` outperform `GradientBoostingRegressor` in 5-fold GroupKFold CV for capacity prediction?**  
   Next-cycle capacity ($C_{t+1}$) is closely driven by current capacity ($C_t$) and recent fade rate. With only 25 training cells, `GradientBoostingRegressor` memorized training-cell nuances (`Train R² = 0.9953` vs. `CV R² = 0.7868`), whereas `LinearRegression` generalized more reliably across unseen cells (`CV R² = 0.9406`, `CV RMSE = 0.0831 Ah`).

3. **How did you prevent data leakage during preprocessing and feature engineering?**  
   First, each discharge cycle only receives the most recent *preceding* charge and impedance readings—never future ones. Second, lag/rolling features use backward-only `.shift(1)` and `.rolling(5)` windows. Third, `SimpleImputer` and `StandardScaler` live inside `sklearn.pipeline.Pipeline`, fitting only on training folds.

4. **Why do you separate Rated SOH from Relative-to-Initial Measured Capacity?**  
   A cell rated at `2.0 Ah` might measure `1.856 Ah` at cycle 1 (`92.8%` rated SOH vs. `100%` relative to cycle 1). Mixing those two baselines inconsistently shifts degradation percentages and EOL thresholds across cells.

5. **Why can't SOH alone decide whether a battery is safe for second-life reuse?**  
   A cell can retain `> 80%` capacity while suffering elevated operating temperatures (e.g., `B0029` reached `60.3 °C`), high internal resistance, or rapid capacity fade. Second-life screening must combine multiple health/thermal indicators and explicitly state that electrical, thermal, and mechanical safety testing is required before real reuse.
