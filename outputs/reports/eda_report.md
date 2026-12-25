# Exploratory Data Analysis (EDA) Report

## 1. Dataset Overview
- **Total metadata records:** 7565 across 34 batteries.
- **Discharge cycles analyzed:** 2794 total (2769 with valid numeric `Capacity`, 25 missing/non-numeric).
- **Duplicate `uid` records:** 0; duplicate `(battery_id, test_id)` pairs: 0.

## 2. Discharge Capacity & Health Summary
- **Valid capacity range:** 0.0000 Ah to 2.6401 Ah (mean = 1.3265 Ah, median = 1.4281 Ah).
- **Voltage range across discharge cycles:** 0.193 V to 4.542 V.
- **Cell temperature range across discharge cycles:** 4.86 °C (cycle mean min) to 69.87 °C (peak).
- **Impedance `Re` range (valid 1947 rows):** -968924452345684.0000 to 448.2291 Ohms (median = 0.0726 Ohms).
- **Impedance `Rct` range (valid 1947 rows):** -209.1081 to 2055843366793053.5000 Ohms (median = 0.1014 Ohms).

## 3. Abnormal & Edge-Case Measurements Observed
- **Missing/non-numeric `Capacity` (`'[]'` in raw CSV):** 25 discharge rows (in `B0050` and `B0052`).
- **Zero-capacity (`0.0` Ah) cycles:** 19 discharge cycles across batteries ['B0042', 'B0043', 'B0044', 'B0045', 'B0046', 'B0047', 'B0048', 'B0049', 'B0050', 'B0051', 'B0053', 'B0054'].
- **Very low non-zero capacity (< 0.5 Ah):** 208 discharge cycles across batteries ['B0033', 'B0039', 'B0040', 'B0041', 'B0042', 'B0043', 'B0044', 'B0050'].
- **Capacity above 2.0 Ah rated value:** 11 discharge cycles across batteries ['B0006', 'B0036', 'B0049', 'B0050', 'B0051'] (max 2.6401 Ah).
- **Ultra-short discharge cycles (< 60 seconds):** 2 discharge cycles.
- **Note from NASA READMEs:** Cold 4 °C test batches (`B0041–B0056`) explicitly note unanalyzed low-capacity/low-voltage runs, and `B0049–B0052` ended due to a control software crash.

## 4. Strongest Linear Correlations with Discharge Capacity
*(Pearson correlation on valid discharge rows; correlation does not imply causation.)*
- `ambient_temperature`: **0.649**
- `mean_temperature`: **0.610**
- `max_temperature`: **0.542**
- `duration_sec`: **0.456**
- `mean_current`: **-0.302**
- `max_voltage`: **0.196**
- `min_voltage`: **0.068**
- `discharge_cycle`: **-0.038**
- `mean_voltage`: **-0.011**

## 5. Generated Plots (`outputs/plots/`)
- `01_capacity_vs_cycle_room_temp.png`
- `02_capacity_degradation_curves_by_temp.png`
- `03_voltage_vs_time.png`
- `04_current_vs_time.png`
- `05_temperature_vs_time.png`
- `06_battery_wise_capacity_comparison.png`
- `07_correlation_heatmap.png`
- `08_health_measurements_distribution.png`