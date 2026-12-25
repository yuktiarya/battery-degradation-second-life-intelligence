# Complete Project Study Guide: Battery Degradation & Second-Life Intelligence System

Welcome! Keep this file as your **one-stop revision handbook** before exams, project demos, or AI/ML Engineer interviews. Everything here is explained in **plain, simple language**—from why this problem matters in the real world to how every single file in your project works.

> **Important Safety Note:** This is an **educational and research screening tool**. It estimates battery health from cycling numbers, but it **cannot** check internal physical damage, swelling, or electrical safety. Real battery reuse always requires physical, electrical, thermal, and safety testing by qualified engineers.

---

## 1. The Big Picture (Problem Statement in Simple Words)

### What is the real-world problem?
Electric vehicles (EVs) and laptops use lithium-ion batteries. Over hundreds of charge-and-discharge cycles, a battery slowly loses how much charge it can hold—this is called **battery degradation** (or **capacity fade**).

- An EV battery is usually retired when its capacity drops to around **70%–80%** of its original rated capacity, because a car needs long driving range.
- However, a battery at 75%–80% health is **not dead**! It may still be useful for gentler "second-life" jobs like storing solar power at home or acting as backup power.

### What does our system do?
Given a battery's past charge/discharge cycle measurements, our application answers 4 questions:
1. **How healthy is this battery right now?** (State of Health / SOH and Capacity Fade %)
2. **How much capacity will it have on the next discharge cycle?** (ML prediction)
3. **Roughly how many cycles remain before it hits End-of-Life (1.4 Ah)?** (Remaining Useful Life / RUL, when applicable)
4. **What preliminary screening bucket does it fall into?** (Candidate for further evaluation, needs more technical checks, or consider qualified recycling)

And it exposes all of this through:
- A **FastAPI backend** (for software/API integration)
- A **SQLite database** (to remember past analyses)
- A **Streamlit + Plotly web dashboard** (for human users)

---

## 2. How All the Pieces Connect (End-to-End Architecture)

Think of the project like a restaurant:
1. **`data/raw/` (Raw Ingredients):** The NASA battery test files.
2. **`src/` (The Kitchen — Core Brain):** Cleans data, builds features, trains ML models, evaluates them, and runs second-life screening.
3. **`models/` (Saved Recipes):** The trained `.joblib` ML models and `model_config.json`.
4. **`backend/` (The Waiter — FastAPI):** Accepts JSON or CSV uploads, calls `src/` to get answers, and saves results to SQLite.
5. **`data/battery_analysis.db` (The Ledger — SQLite):** Stores every analysis result permanently on disk.
6. **`frontend/app.py` (The Dining Room — Streamlit UI):** Shows overview metrics, lets you upload CSVs or pick NASA cells, draws interactive Plotly graphs, and displays history.
7. **`tests/` (Quality Control — pytest):** Automatically checks that every part works and rejects bad inputs.

**Golden Rule in our design:** Both FastAPI and Streamlit import `analyze_battery_dataframe()` from `src/prediction/predict.py`. We **never** copy-paste ML code into the API or UI.

---

## 3. Step-by-Step Guide Through Every Phase

### Step 1: Project Setup (`main.py`, `requirements.txt`, `.gitignore`)
- **What we did:** Created clean folders (`data/`, `src/`, `models/`, `outputs/`, `backend/`, `frontend/`, `tests/`), created a Python virtual environment (`.venv`), and listed only the libraries we actually need in `requirements.txt`.
- **Why `.venv`?** So packages for this project don't clash with other Python projects on your computer.
- **Why `.gitignore`?** So huge datasets, `.venv/`, `.joblib` binary models, and local `.db` database files are not uploaded to GitHub—only clean source code is tracked.
- **`main.py`:** A simple startup check script. Run `.\.venv\Scripts\python.exe main.py` to confirm all folders exist and all 14 Python libraries import without errors.

---

### Step 2: Understanding the Real NASA Dataset (`src/data/data_loader.py`)
- **Where the data comes from:** NASA Ames Prognostics Center of Excellence (PCoE) *Li-ion Battery Aging Datasets* (`data/raw/archive/cleaned_dataset/`).
- **What is inside:**
  - **34 real 18650 lithium-ion battery cells** (`B0005` through `B0056`), each with a nominal rated capacity of **2.0 Ah**.
  - **7,565 total recorded operations** in `metadata.csv`:
    - `2,815` **charge** cycles (charging at 1.5A until 4.2V, then constant voltage until 20mA)
    - `2,794` **discharge** cycles (draining the battery at 1A, 2A, or 4A down to cutoff voltage 2.0V–2.7V)
    - `1,956` **impedance (EIS)** tests (measuring internal resistance `Re` and `Rct`)
  - Tested at 5 ambient chamber temperatures: **4 °C, 22 °C, 24 °C, 43 °C, 44 °C**.
  - Each row in `metadata.csv` points to its own detailed time-series CSV file (`00001.csv` to `07565.csv`) containing voltage, current, temperature, and time measurements.
- **What `data_loader.py` does:**
  - Reads `metadata.csv` safely.
  - Converts NASA's MATLAB date format (`[2010. 7. 21. 15. 0. 35.093]`) into normal Python timestamps.
  - Forces `Capacity`, `Re`, and `Rct` to numbers (`pd.to_numeric(..., errors="coerce")`), because 25 discharge rows contained `'[]'` text instead of a number!
  - Writes a factual inspection report at `outputs/reports/dataset_inspection_report.md`.

---

### Step 3: Exploratory Data Analysis / EDA (`src/data/eda.py`)
Before writing cleaning or ML code, we looked at the actual numbers and plotted 8 graphs in `outputs/plots/` (`01_...png` to `08_...png`).

**What we discovered in the real data:**
1. **Capacity drops over cycles—but not smoothly:** In `B0005`–`B0018`, capacity generally declines with each cycle, **but** occasionally jumps up slightly after rest/impedance tests. This real battery effect is called **capacity regeneration**.
2. **Aging changes voltage and temperature curves:** In later cycles of `B0005`, the voltage drops faster during discharge and the battery gets hotter sooner.
3. **Hidden data traps we caught early:**
   - **25** discharge rows had missing/`'[]'` capacity (`B0050`, `B0052`).
   - **19** discharge rows had `0.0 Ah` capacity (mostly cold 4 °C tests).
   - **4** rows had implausible spikes (`> 2.2 Ah`, up to `2.64 Ah`).
   - **2** discharge cycles lasted less than 60 seconds.
   - **Impedance (`Re`, `Rct`) outliers:** Some EIS curve fits produced absurd values like `-9.69e14` or `+2.06e15` Ohms!
4. **Important lesson from the correlation heatmap:** Globally, `ambient_temperature` had a `+0.649` correlation with `Capacity`, while `discharge_cycle` had `-0.038`. Why? Because different batteries ran for different numbers of cycles (`4` to `197`) and 4 °C batteries suffered severe cold capacity drops. Within a single cell, capacity drops strongly with cycle number!

---

### Step 4: Data Cleaning & Preprocessing (`src/data/data_cleaning.py`, `src/preprocessing/preprocessing.py`)
- **Rule #1: Flag bad measurements; don't blindly delete genuine degradation.**
  - In `data_cleaning.py`, we sort chronologically by `(battery_id, test_id, uid)` and add clear boolean flags (`flag_missing_capacity`, `flag_nonpositive_capacity`, `flag_above_plausible_capacity`, `flag_very_low_capacity`).
  - For impedance, extreme values (`<= 0` or `> 5.0` Ohms) are turned into `NaN` so they don't blow up Linear Regression.
  - Only **48** clearly broken/non-numeric/ultra-short rows are excluded from `battery_cycles_clean.csv`, leaving **2,746 valid discharge cycles** across all **34 batteries**. (All 2,794 rows are preserved in `battery_cycles_flagged.csv`.)
- **Rule #2: Zero future leakage when combining charge, impedance, and discharge.**
  - In `preprocessing.py`, as we walk through a battery's timeline from start to finish, each discharge cycle is only paired with the **most recent past** charge cycle and **most recent valid** `Re`/`Rct` before it—never from the future!
- **Rule #3: Split by `battery_id`, NEVER randomly by row (`split_by_battery_id`).**
  - Why? If cycle 50 of `B0005` is in the training set and cycle 51 of `B0005` is in the test set, the model can "cheat" by memorizing `B0005`. Using `GroupShuffleSplit`, all cycles of a battery go entirely into **train (25 cells)** or **test (9 cells)**—**0 battery overlap**.

---

### Step 5: Feature Engineering (`src/features/feature_engineering.py`)
Here we turn cleaned cycle tables into meaningful ML features saved in `data/processed/battery_features.csv` (**2,746 rows × 44 columns**).

#### Two Health Definitions (Kept Strictly Separate!)
1. **Rated State of Health (`soh_rated_pct`):**
   $$\text{SOH}_{\text{rated}} (\%) = \frac{\text{Current Capacity}}{2.0\text{ Ah}} \times 100$$
   *(Uses the manufacturer's 2.0 Ah nominal rating.)*
2. **Relative-to-Initial Capacity (`soh_relative_initial_pct`):**
   $$\text{Relative Health} (\%) = \frac{\text{Current Capacity}}{\text{First Valid Measured Capacity}} \times 100$$
   *(For example, `B0005` starts at `1.8565 Ah` on cycle 1, which is `92.82%` rated SOH but `100.00%` relative to its own cycle 1.)*

#### Capacity Fade (%)
$$\text{Capacity Fade} (\%) = \frac{\text{Reference Capacity} - \text{Current Capacity}}{\text{Reference Capacity}} \times 100$$

#### The 25 Input Features (`FEATURE_COLUMNS`)
Every feature at cycle $t$ uses **only data from cycles $\le t$**:
- **Cycle & environment:** `discharge_cycle`, `ambient_temperature`
- **Past capacity signals:** `Capacity`, `prev_capacity` (`shift(1)`), `capacity_change`, `capacity_fade_rate`, `rolling_capacity_mean_5`, `rolling_capacity_std_5`
- **Health percentages:** `soh_rated_pct`, `soh_relative_initial_pct`, `capacity_fade_rated_pct`, `capacity_fade_relative_pct`
- **Discharge sensor stats:** `duration_sec`, mean/min/max voltage, mean current, mean/max temperature
- **Previous charge & impedance stats:** `charge_duration_sec`, charge mean voltage/current/temp, `last_Re`, `last_Rct`

#### Two Prediction Targets (Never given as inputs!)
1. **`target_next_capacity`** (Primary): Next discharge cycle's capacity (`Capacity.shift(-1)`), available for **2,712 rows** across 34 cells.
2. **`target_rul_cycles`** (Secondary): How many discharge cycles remain until the cell crosses and stays near/below **1.4 Ah** (30% fade EOL). Only **16 batteries** legitimately started above `1.4 Ah` and crossed below `1.4 Ah` (**761 rows**). Batteries that stopped early (like `B0025–B0032`) get `NaN` rather than fake RUL numbers.

---

### Step 6: Machine Learning Training (`src/training/train_model.py`)
We built `scikit-learn` `Pipeline` objects so missing-value imputation (`SimpleImputer(strategy="median")`) and scaling (`StandardScaler` for Linear Regression) fit **only inside training data**.

We compared three regression models using **5-fold `GroupKFold` cross-validation** on the training batteries (and then checked the held-out test batteries):

#### Results on Primary Target: Next-Cycle Capacity (`target_next_capacity`)
*(Train: 2,002 rows / 25 cells | Held-Out Test: 710 rows / 9 cells)*
- **LinearRegression** *(Selected by lowest CV RMSE)*:
  - CV RMSE = **0.0831 Ah**, CV $R^2$ = **0.9406**
  - Held-Out Test MAE = **0.0620 Ah**, Test RMSE = **0.1833 Ah**, Test $R^2$ = **0.8752**
- **RandomForestRegressor:** CV RMSE = `0.1548 Ah`, Test MAE = `0.0632 Ah`, Test RMSE = `0.1703 Ah`, Test $R^2$ = `0.8922`
- **GradientBoostingRegressor:** CV RMSE = `0.1796 Ah`, Train $R^2$ = `0.9953` (memorized training cells!), Test MAE = `0.0904 Ah`, Test RMSE = `0.1760 Ah`, Test $R^2$ = `0.8849`

**Why did simple Linear Regression win CV?** Next-cycle capacity smoothly follows current capacity and recent trend. Tree models slightly overfit the 25 training cells, whereas Linear Regression transferred better to unseen batteries.

#### Results on Secondary Target: Remaining Useful Life (`target_rul_cycles`)
*(Train: 476 rows / 12 cells | Held-Out Test: 285 rows / 4 cells)*
- **GradientBoostingRegressor** *(Selected by lowest CV RMSE)*:
  - CV RMSE = **29.7141 cycles**, Test MAE = **18.1968 cycles**, Test RMSE = **23.9343 cycles**, Test $R^2$ = **0.5256**
- *(Linear Regression failed badly in CV at `151.15` RMSE; Random Forest had Test MAE `18.59` cycles, $R^2 = 0.5152$.)*

**Honest takeaway:** Predicting exact RUL from a single cycle snapshot across only 16 cells tested at different temperatures (`4 °C` vs `24 °C` vs `44 °C`) and loads (`1A` vs `4A`) is genuinely hard, which is why RUL error is ~18 cycles and must be shown with a clear caution note!

Saved artifacts in `models/`:
- `models/best_battery_model.joblib` (Linear Regression for capacity)
- `models/best_rul_model.joblib` (Gradient Boosting for RUL)
- `models/model_config.json` (feature list, thresholds, and all metrics)

---

### Step 7: Model Evaluation & Explainability (`src/evaluation/evaluate_model.py`)
We generated 6 evaluation plots (`eval_01_...png` to `eval_06_...png`) and `outputs/reports/model_evaluation_report.md`.

**Biggest diagnostic discovery:**
Why was overall Test RMSE (`0.1833 Ah`) ~3× higher than Test MAE (`0.0620 Ah`)?
Checking battery by battery revealed:
- **8 out of 9 test batteries** had tiny errors (`MAE = 0.0123` to `0.0753 Ah`, $R^2 = 0.74$ to `0.94`).
- **One single cell (`B0050`, 4 °C batch)** whose experiment ended in a control software crash had huge erratic jumps (`MAE = 0.6634 Ah`, `RMSE = 0.8351 Ah`).
This shows why per-battery error analysis is so valuable in real ML work!

**Top influential features (association, NOT causation):**
- Capacity model (`|standardized coef|`): `discharge_mean_temp`, `capacity_fade_rated_pct`, `Capacity`, `soh_rated_pct`, `prev_capacity`, `ambient_temperature`.
- RUL model (`tree importance`): `charge_mean_current`, `capacity_fade_rate`, `last_Rct`, `discharge_cycle`.

---

### Step 8: Second-Life Screening & Unified Prediction (`src/second_life/second_life_assessment.py`, `src/prediction/predict.py`)
`src/prediction/predict.py` connects feature engineering + both saved ML models + second-life rules into one function: **`analyze_battery_dataframe()`**.

#### How `assess_second_life()` decides the category
Uses configurable thresholds (`SecondLifeThresholds` dataclass — documented heuristics, **not** universal standards):
- `candidate_min_soh_pct = 80.0%`
- `assessment_min_soh_pct = 70.0%` (aligns with `1.4 Ah / 2.0 Ah`)
- `max_normal_temp_c = 45.0 °C`
- `rapid_fade_rate_ah_per_cycle = 0.01 Ah/cycle`
- `min_rul_cycles_for_candidate = 30.0 cycles`

Three cautious output labels:
1. **`Potential candidate for further second-life evaluation`** — Current & predicted SOH $\ge 80\%$ **and** zero thermal, rapid-fade, or low-RUL warning flags.
2. **`Requires further technical assessment`** — SOH is in the intermediate `70%–80%` band, **or** SOH $\ge 80\%$ but a warning flag triggered (for example, `B0029` had `80.60%` SOH but reached `60.3 °C`, so it is flagged for technical review!).
3. **`Low estimated remaining capacity; consider qualified recycling evaluation`** — Effective SOH $< 70\%$.

---

### Step 9 & Step 10: FastAPI Backend + SQLite Database (`backend/app/`)
- **`schemas.py`:** Pydantic models (`CycleRecordInput`, `BatteryAnalyzeRequest`, `BatteryAnalyzeResponse`, `AnalysisHistoryItem`, `HealthResponse`) automatically validate JSON inputs.
- **`main.py`:** Creates the FastAPI app, runs `init_db()` on startup (`lifespan`), and exposes:
  - `GET /` — app info & disclaimer
  - `GET /health` — confirms ML `.joblib` models loaded cleanly
- **`routes/battery.py`:**
  - `POST /api/battery/analyze` — accepts JSON cycle list
  - `POST /api/battery/analyze/upload` — accepts `.csv` upload (returns `400` if empty, non-UTF-8, missing required columns, or non-numeric values)
  - `GET /api/battery/history` — reads past analyses from SQLite
  - `GET /api/battery/{battery_id}` — filters SQLite history for one cell (`404` if missing)
- **`routes/analytics.py`:**
  - `GET /api/analytics/models` — returns `model_config.json`
  - `GET /api/analytics/summary` — computes overview averages & category counts from actual SQLite records
- **`database.py`:** Uses Python's built-in `sqlite3` with parameterized SQL (`VALUES (?, ?, ...)` to prevent SQL injection) and safe commit/rollback context management, storing records in `data/battery_analysis.db`.

---

### Step 11: Streamlit Web UI (`frontend/app.py`)
Title: **Battery Degradation & Second-Life Intelligence**

Contains 6 clean sections:
- **A. Overview:** Total unique batteries analyzed, total saved runs, average SOH, average predicted capacity, and category breakdown—all pulled live from SQLite.
- **B. Battery Upload and Analysis:** Radio toggle between **Upload CSV File** and **Use Processed NASA Dataset**, battery dropdown, and **Analyze Battery** button.
- **C. Battery Health Dashboard:** 5 KPI cards (Rated SOH %, Current Capacity, Predicted Next Capacity, Estimated RUL, Latest Cycle) + relative-to-initial capacity note + category banner.
- **D. Degradation Visualization (Plotly):**
  1. Actual vs. Predicted Next-Cycle Capacity curve with the `1.4 Ah` EOL dashed line.
  2. Rated SOH (%) and Capacity Fade (%) trend chart.
  3. Grouped bar chart comparing initial vs. latest capacity across batteries.
- **E. Second-Life Assessment:** Color-coded category card, degradation trend, bullet-point reasons, limitations, and safety disclaimer.
- **F. Prediction History:** Live table of all saved analyses from SQLite.

---

### Step 12: Automated Testing (`tests/test_pipeline.py`, `tests/test_api_and_db.py`)
14 automated `pytest` tests cover valid and invalid inputs across data loading, cleaning, battery-level splitting, SOH/fade formulas, feature engineering, model inference, second-life screening, SQLite CRUD, and live FastAPI HTTP endpoints (`14 passed`).

---

## 4. Cheat Sheet: Commands You Will Actually Use

```powershell
# 1. Verify environment & packages
.\.venv\Scripts\python.exe main.py

# 2. Run the full automated test suite (14 tests)
.\.venv\Scripts\python.exe -m pytest -v

# 3. Start the FastAPI backend (Swagger UI at http://127.0.0.1:8000/docs)
.\.venv\Scripts\uvicorn.exe backend.app.main:app --reload

# 4. Start the Streamlit dashboard (runs in browser)
.\.venv\Scripts\streamlit.exe run frontend/app.py
```

*(If you ever need to re-run the offline data & ML pipeline from scratch: run `data_loader` → `eda` → `preprocessing` → `feature_engineering` → `train_model` → `evaluate_model` with `python -m ...`.)*

---

## 5. Quick Interview Revision (Top 6 Questions)

1. **Explain your project in 30 seconds.**  
   "It's an end-to-end ML system built on NASA's 34-cell Li-ion aging dataset that cleans cycling time-series without data leakage, engineers causal SOH and degradation features, predicts next-cycle capacity (`MAE = 0.0620 Ah`, $R^2 = 0.8752$) and RUL (`MAE = 18.20` cycles), performs transparent multi-factor second-life screening, and serves results via FastAPI, SQLite, and a Streamlit/Plotly dashboard."
2. **Why group by `battery_id` instead of random splitting?**  
   Adjacent cycles of one battery look nearly identical. Random splitting leaks test-battery patterns into training and fakes high accuracy. Grouping by `battery_id` tests true generalization to unseen batteries.
3. **Why did Linear Regression beat Gradient Boosting in cross-validation for next-cycle capacity?**  
   Next-cycle capacity closely tracks current capacity and short-term rolling trends. With 25 training batteries, Gradient Boosting overfit training cells (`Train R² = 0.995` vs. `CV R² = 0.787`), while Linear Regression generalized smoothly (`CV R² = 0.941`).
4. **How did you prevent data leakage in preprocessing & features?**  
   Only past charge/impedance tests are matched to each discharge cycle, rolling/lag features look backward only, and `SimpleImputer`/`StandardScaler` fit strictly inside training folds via `sklearn.pipeline.Pipeline`.
5. **Why can't SOH alone decide second-life reuse?**  
   A cell with $>80\%$ SOH can still have high operating temperatures (like `B0029` hitting `60.3 °C`), high resistance, or fast fade—and cycling data alone cannot detect physical or safety defects.
6. **How did you make sure the API and UI stay consistent?**  
   Both FastAPI (`backend/app/routes/battery.py`) and Streamlit (`frontend/app.py`) call the exact same `analyze_battery_dataframe()` function in `src/prediction/predict.py` and the same `backend/app/database.py` SQLite helpers.
