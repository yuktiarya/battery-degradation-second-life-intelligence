# Dataset Inspection Report — NASA Li-ion Battery Aging Dataset

**Dataset location:** `D:\python\Y_PROJECTS\Battery Degradation & Second-Life Intelligence System\data\raw\archive\cleaned_dataset`

## 1. High-Level Structure
- **Metadata rows:** 7565
- **Metadata columns:** type, start_time, ambient_temperature, battery_id, test_id, uid, filename, Capacity, Re, Rct, start_datetime
- **Distinct battery IDs (34):** B0005, B0006, B0007, B0018, B0025, B0026, B0027, B0028, B0029, B0030, B0031, B0032, B0033, B0034, B0036, B0038, B0039, B0040, B0041, B0042, B0043, B0044, B0045, B0046, B0047, B0048, B0049, B0050, B0051, B0052, B0053, B0054, B0055, B0056
- **Operation counts:** {'charge': 2815, 'discharge': 2794, 'impedance': 1956}
- **Ambient temperatures (°C):** [4, 22, 24, 43, 44]
- **Duplicate `uid` rows:** 0
- **Duplicate `(battery_id, test_id)` pairs:** 0
- **Missing per-cycle CSV files:** 0
- **Unparsed `start_time` values:** 0

## 2. Capacity & Impedance Metadata Quality
- **Discharge rows:** 2794
  - Valid numeric `Capacity`: 2769
  - Non-numeric `Capacity` (e.g., `'[]'`): 25
  - Zero-capacity (`0.0` Ah) records: 19
  - Capacity range: 0.0000 Ah to 2.6401 Ah
- **Impedance rows:** 1956
  - Valid numeric `Re`: 1947 (non-numeric: 9)
  - Valid numeric `Rct`: 1947 (non-numeric: 9)

## 3. Per-Cycle CSV Schemas & Missing Values
- **Empty CSV files:** 0
- **`charge` (2815 files):**
  - Columns: `['Voltage_measured', 'Current_measured', 'Temperature_measured', 'Current_charge', 'Voltage_charge', 'Time']`
  - Files containing NaNs: 25 (columns: ['Current_measured', 'Temperature_measured', 'Voltage_measured'])
- **`discharge` (2794 files):**
  - Columns: `['Voltage_measured', 'Current_measured', 'Temperature_measured', 'Current_load', 'Voltage_load', 'Time']`
  - Files containing NaNs: 0 (columns: [])
- **`impedance` (1956 files):**
  - Columns: `['Sense_current', 'Battery_current', 'Current_ratio', 'Battery_impedance', 'Rectified_Impedance']`
  - Files containing NaNs: 1956 (columns: ['Rectified_Impedance'])

## 4. End-of-Life (EOL) Definitions in Dataset READMEs
- Nominal rated capacity for these 18650 Li-ion cells is **2.0 Ah**.
- **30% fade (1.4 Ah EOL):** `B0005–B0007, B0018`, `B0041–B0048`, `B0053–B0056`.
- **20% fade (1.6 Ah EOL):** `B0033–B0034, B0036`, `B0038–B0040`.
- **Other stopping rules:** `B0025–B0032` (no fixed EOL threshold stated in README), `B0049–B0052` (stopped when experiment control software crashed).
- Several 4 °C batches (`B0041–B0056`) explicitly note anomalous very-low capacity/voltage discharge runs in their README files.

## 5. Per-Battery Discharge Summary
| Battery ID | Discharge Cycles | Valid Capacity | Min Capacity (Ah) | Max Capacity (Ah) | Ambient Temp (°C) |
|---|---:|---:|---:|---:|---|
| B0005 | 168 | 168 | 1.2875 | 1.8565 | [24] |
| B0006 | 168 | 168 | 1.1538 | 2.0353 | [24] |
| B0007 | 168 | 168 | 1.4005 | 1.8911 | [24] |
| B0018 | 132 | 132 | 1.3411 | 1.8550 | [24] |
| B0025 | 28 | 28 | 1.7678 | 1.8490 | [24] |
| B0026 | 28 | 28 | 1.3863 | 1.8165 | [24] |
| B0027 | 28 | 28 | 1.7701 | 1.8233 | [24] |
| B0028 | 28 | 28 | 1.7172 | 1.8048 | [24] |
| B0029 | 40 | 40 | 1.6121 | 1.8447 | [43] |
| B0030 | 40 | 40 | 1.5628 | 1.7816 | [43] |
| B0031 | 40 | 40 | 1.6667 | 1.8329 | [43] |
| B0032 | 40 | 40 | 1.6358 | 1.8940 | [43] |
| B0033 | 197 | 197 | 0.0684 | 1.8851 | [24] |
| B0034 | 197 | 197 | 0.7459 | 1.8203 | [24] |
| B0036 | 197 | 197 | 1.0020 | 2.4441 | [24] |
| B0038 | 47 | 47 | 0.8981 | 1.7864 | [24, 44] |
| B0039 | 47 | 47 | 0.1190 | 1.7716 | [24, 44] |
| B0040 | 47 | 47 | 0.4258 | 1.7341 | [24, 44] |
| B0041 | 67 | 67 | 0.0441 | 1.2156 | [4] |
| B0042 | 112 | 112 | 0.0000 | 1.7315 | [4, 22] |
| B0043 | 112 | 112 | 0.0000 | 1.7138 | [4, 22] |
| B0044 | 112 | 112 | 0.0000 | 1.6865 | [4, 22] |
| B0045 | 72 | 72 | 0.0000 | 1.0820 | [4] |
| B0046 | 72 | 72 | 0.0000 | 1.7282 | [4] |
| B0047 | 72 | 72 | 0.0000 | 1.6743 | [4] |
| B0048 | 72 | 72 | 0.0000 | 1.6580 | [4] |
| B0049 | 25 | 25 | 0.0000 | 2.3786 | [4] |
| B0050 | 25 | 21 | 0.0000 | 2.6401 | [4] |
| B0051 | 25 | 25 | 0.0000 | 2.3309 | [4] |
| B0052 | 25 | 4 | 0.8607 | 1.4183 | [4] |
| B0053 | 56 | 56 | 0.0000 | 1.1541 | [4] |
| B0054 | 103 | 103 | 0.0000 | 1.1665 | [4] |
| B0055 | 102 | 102 | 0.7990 | 1.3199 | [4] |
| B0056 | 102 | 102 | 0.7853 | 1.3444 | [4] |