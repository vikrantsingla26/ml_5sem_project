# Electric Vehicle (EV) Battery Predictive Maintenance & RUL Prediction
## 12-Slide Presentation Outline (Updated to Match Final Verified Notebooks)

> **PowerPoint File:** [`EV_Predictive_Maintenance_Presentation.pptx`](./EV_Predictive_Maintenance_Presentation.pptx)

---

### Slide 1: Title & Project Overview
- **Title:** EV Battery Predictive Maintenance & Remaining Useful Life (RUL) Prediction
- **Subtitle:** Clean, Zero-Leakage End-to-End Pipeline Using Real HNEI Lithium-Ion Battery Data
- **Key Highlights:**
  - Real dataset: **15,064 cycles across 14 Lithium-Ion 18650 batteries** (`Battery_RUL.csv`, range `0–1,113` cycles).
  - Zero Data Leakage: Split strictly by unseen Battery IDs, `Cycle_Index` excluded.
  - **RMSE Meaning Clarified:** RMSE is in **cycles (NOT `%`)** — Champion **Bi-LSTM** gets `23.58` cycles = only **`2.13%` error (`97.87%` Accuracy)** and **$R^2 = 0.9946$**.
  - **15 Classic Models Tuned:** 5 Traditional ML + 5 PyTorch DL + 5 Hybrid ML+DL models (all **`96.09%–97.87%` Accuracy**).

### Slide 2: Real Dataset Architecture & Zero-Leakage Split
- **Why We Switched Dataset:** Statistical testing proved `EV_Predictive_Maintenance_Dataset_15min.csv` had random independent columns (`|r| < 0.009`), so we switched to the real open **HNEI Battery Dataset (`Battery_RUL.csv`)**.
- **7 Physical Input Channels:** `Discharge Time (s)`, `Decrement 3.6-3.4V (s)`, `Max. Voltage Dischar. (V)`, `Min. Voltage Charg. (V)`, `Time at 4.15V (s)`, `Time constant current (s)`, `Charging time (s)`.
- **Split by Unseen Battery Cells:** Train (`[1..8, 11, 14]`: `10,757` rows, 71.4%), Val (`[10, 12]`: `2,156` rows, 14.3%), Test (`[9, 13]`: `2,151` rows, 14.3%).

### Slide 3: Preprocessing & Outlier Mitigation (Important Steps)
- **Step 1 — Identify Batteries:** Detected each cell reset whenever `Cycle_Index` drops back down.
- **Step 2 — Cleaning:** Forward/backward fill (`ffill`/`bfill`) and deduplication (`0` missing, `0` duplicates).
- **Step 3 — IQR Outlier Clipping:** Clipped extreme cycling pauses (e.g., `65,022s` anomalies) using $1.5 \times \text{IQR}$ bounds calculated **strictly on Training data** (e.g., `234` Discharge Time & `319` Charging Time outliers clipped in Train).
- **Step 4 — Zero Leakage:** Excluded `Cycle_Index` and `Battery_ID`; fitted `StandardScaler` on Train only (`mean=0, std=1`).

### Slide 4: Domain Feature Engineering & EDA Findings
- **4 Physical Ratios:** `Voltage_Range_V`, `Discharge_Charge_Ratio`, `CC_Fraction`, `High_V_Fraction`.
- **12 Causal Rolling Features:** Backward-looking 5-cycle (`_Mean5`, `_Std5`) & 15-cycle (`_Mean15`) stats per battery -> **23 total engineered features**.
- **EDA Correlation Proof (Train Split):** `Time at 4.15V (s)_Mean15` (**r = +0.9812**), `Time at 4.15V (s)_Mean5` (**+0.9696**), `Discharge Time (s)_Mean15` (**+0.9668**), `Max. Voltage Dischar. (V)_Mean15` (**+0.9420**), `Min. Voltage Charg. (V)` (**-0.7737**).

### Slide 5: 4 Feature Selection Methods -> Consensus Top 15
- **1. PCA:** Retained **5 components** explaining $\ge 95\%$ variance across the 23 features.
- **2. Mutual Information:** Captured non-linear dependencies with RUL.
- **3. RFE (Ridge Wrapper):** Selected top 15 complementary channels.
- **4. Embedded Tree & Lasso L1:** Random Forest MDI + `LassoCV` weights.
- **Result:** Exported **Top 15 Consensus Features** (`processed_ev_data.npz`, `scaler.joblib`, `pca_model.joblib`, `consensus_features.json`).

### Slide 6: 15 Models Across 3 Paradigms
- **Paradigm 1 — 5 Traditional ML:** Ridge, Random Forest, GBDT, XGBoost, LightGBM.
- **Paradigm 2 — 5 PyTorch DL Sequence Models (8-cycle windows):** DNN/MLP, 1D-CNN, LSTM, GRU, Bi-LSTM (each with a 32-dim bottleneck layer + standardized `y_train`).
- **Paradigm 3 — 5 Hybrid ML+DL Models:** Combined 32-dim DL bottlenecks with 15 raw consensus features (`47-dim` fused vector) fed into XGBoost, Random Forest, LightGBM, GBDT, and Ridge Meta-Learner.

### Slide 7: Understanding RMSE (Cycles vs. %) & Uniform Protocol
- **Aligned Evaluation:** All 15 models evaluated on the **exact same 2,137 unseen test windows** (`(2137, 8, 15)` from Cells `9` & `13`; RUL range `0–1,113` cycles).
- **What RMSE Means:** RMSE (`23.58`) is in **cycles**, NOT `%`! Out of `1,113` cycles, `23.58` cycles = **`2.13%` NRMSE error = `97.87%` Accuracy** (`Accuracy % = 100 - NRMSE %`).
- **All 15 Models Exceptionally Strong:** Every model scores **$R^2$ between `0.9817` and `0.9946`** (**`96.09%–97.87%` Accuracy**, NRMSE under `4%`)!

### Slide 8: Paradigm Comparison & Category Winners
- **Deep Learning:** Sequence models led overall! **Bi-LSTM** achieved **`R² = 0.9946`** (`RMSE = 23.58 cycles` / **`97.87%` Accuracy**), followed by **LSTM** (`R² = 0.9931`, `RMSE = 26.52` / **`97.60%` Accuracy**).
- **Hybrid ML+DL Synergy:** **GRU + LightGBM** reached **`R² = 0.9926`** (`RMSE = 27.52` / **`97.51%` Acc**), beating both standalone `GRU` (`35.20 / 0.9879`) and `LightGBM` (`30.04 / 0.9912`). **`CNN-LSTM + Ridge Meta`** reached **`R² = 0.9916`**.
- **Traditional ML:** **LightGBM** led classical tabular models (**`R² = 0.9912`**, `RMSE = 30.04 cycles` / **`97.28%` Acc** in just `0.55s`), ahead of Random Forest (`32.24`), XGBoost (`34.64`), GBDT (`35.31`), and Ridge (`43.25` / **`96.09%` Acc**).

### Slide 9: Systematic Hyperparameter Tuning Strategy
- **Zero-Leakage CV:** Used `TimeSeriesSplit(n_splits=3)` inside `GridSearchCV` (Ridge) & `RandomizedSearchCV` (trees/hybrids).
- **PyTorch Validation Tuning:** Tuned candidate learning rates (`0.001`, `0.002`), hidden sizes (`32–128`), filters (`32, 64`), and dropout (`0.2`) across `20` epochs with `ReduceLROnPlateau` + `EarlyStopping`.
- **Key Tuned Winners:** Bi-LSTM (`h=32, d=0.2, lr=0.002`), LSTM (`h=64, d=0.2, lr=0.001`), GRU+LightGBM (`n_estimators=100, max_depth=4, lr=0.05`), LightGBM (`n_estimators=100, max_depth=4, lr=0.05`).

### Slide 10: Tuned 15-Model Master Leaderboard
- **Rank 1:** **Bi-LSTM** (`DL`) — **RMSE: 23.58** (**2.13% err / 97.87% Acc**), **$R^2$: 0.9946**, 14.43s
- **Rank 2:** **LSTM** (`DL`) — **RMSE: 26.52** (**2.40% err / 97.60% Acc**), **$R^2$: 0.9931**, 8.66s
- **Rank 3:** **GRU + LightGBM** (`Hybrid`) — **RMSE: 27.52** (**2.49% err / 97.51% Acc**), **$R^2$: 0.9926**, 1.13s
- **Rank 4:** **CNN-LSTM + Ridge Meta** (`Hybrid`) — **RMSE: 29.29** (**2.65% err / 97.35% Acc**), **$R^2$: 0.9916**, 4.36s
- **Rank 5:** **LightGBM** (`ML`) — **RMSE: 30.04** (**2.72% err / 97.28% Acc**), **$R^2$: 0.9912**, 0.55s
- **Ranks 6–15:** DNN+GBDT (`30.62 / 97.23%`), 1D-CNN+XGB (`31.41 / 97.16%`), 1D-CNN (`31.47 / 97.15%`), RF (`32.24 / 97.08%`), DNN (`33.93 / 96.93%`), LSTM+RF (`34.03 / 96.92%`), XGBoost (`34.64 / 96.87%`), GRU (`35.20 / 96.81%`), GBDT (`35.31 / 96.80%`), Ridge (`43.25 / 96.09%`).

### Slide 11: Winning Model Deep Dive — Tuned Bi-LSTM
- **Winner:** **Tuned Bidirectional LSTM (`Bi-LSTM`)** (`hidden=32`, 2 layers, `dropout=0.2`, `lr=0.002`, 32-dim bottleneck).
- **Metrics:** **$R^2 = 0.9946$**, **RMSE = 23.58 cycles (`2.13%` NRMSE -> `97.87%` Accuracy)**, **MAE = 18.17 cycles**, **14.43s training on Apple MPS**.
- **Why Bi-LSTM Won:** Standardizing `y_train` stabilized gradient flow, and bidirectional gating over `(8, 15)` causal feature windows extracted smooth degradation curves while generalizing cleanly to unseen Cells `9` & `13`.

### Slide 12: SHAP Explainability & Practical EV Deployment
- **Top SHAP Drivers (`LightGBM` TreeExplainer):**
  1. `Discharge Time (s)_Mean15` (**118.47 cycles**) — Smoothed capacity fade trajectory.
  2. `Time at 4.15V (s)_Mean15` (**61.08 cycles**) — Constant-voltage charging duration shift.
  3. `Discharge Time (s)` (**50.26 cycles**) — Instantaneous constant-current discharge energy.
  4. `Max. Voltage Dischar. (V)_Mean15` (**42.15 cycles**) — Voltage sag from internal resistance growth.
- **Deployment:**
  - *Cloud Fleet Telematics:* **Bi-LSTM** (`R² = 0.9946`, **`97.87%` Acc**) or **GRU + LightGBM** (`R² = 0.9926`, **`97.51%` Acc**) using 8-cycle buffered windows.
  - *In-Vehicle BMS Edge:* **LightGBM** (`0.55s` train, `R² = 0.9912`, **`97.28%` Acc**) for ultra-fast microcontroller inference + direct SHAP health explanations.
