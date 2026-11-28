# Electric Vehicle (EV) Battery Predictive Maintenance & RUL Prediction
## Technical Project Report

---

## 1. Executive Summary

This project builds a complete, leak-free Machine Learning, Deep Learning, and Hybrid AI pipeline to predict the **Remaining Useful Life (RUL)** of Lithium-Ion Electric Vehicle (EV) batteries.

* **Dataset:** Real **HNEI 18650 NMC-LCO Battery Degradation Dataset** ([`Battery_RUL.csv`](./Battery_RUL.csv)) containing **15,064 charge/discharge cycles** across **14 physical battery cells** cycled to failure (~1,107 cycles per cell; unseen test range `0–1,113` cycles). *(Note: Replaced the earlier synthetic CSV `EV_Predictive_Maintenance_Dataset_15min.csv` after statistical auditing proved its columns were independent random draws with correlation $|r| < 0.009$, making leak-free $R^2 > 0$ mathematically impossible.)*
* **Architecture:** Two clean, modular Jupyter Notebooks:
  1. [`01_preprocessing_and_feature_selection.ipynb`](./01_preprocessing_and_feature_selection.ipynb)
  2. [`02_modeling_and_evaluation.ipynb`](./02_modeling_and_evaluation.ipynb)
* **Best Result & RMSE Clarification:** Tuned **Bi-LSTM** achieved **$R^2 = 0.9946$**, **$\text{RMSE} = 23.58\text{ cycles}$**, and **$\text{MAE} = 18.17\text{ cycles}$** on completely unseen test batteries (Cells `9` & `13`). Because **RMSE is in cycles (not `%`)** out of `1,113` total cycles, `23.58` cycles equals **`2.13%` normalized error (`97.87%` Accuracy)**. All **15 tuned classic models** achieve **$R^2$ between `0.9817` and `0.9946`** (**`96.09%–97.87%` Accuracy**).

---

## 2. Literature Grounding

1. **Elsevier *Energy Conversion and Management: X*** (PII: `S2590174526003636`): Supports continuous telemetry cleaning, rolling trend features, uniform RUL regression metrics ($\text{MAE}, \text{MSE}, \text{RMSE}, R^2, \text{MAPE}$), and bottleneck fusion between deep sequence encoders and tree regressors.
2. **Oxford Academic *Clean Energy*** (Vol. 7, Issue 6): Supports benchmarking ensemble trees (Random Forest, XGBoost, LightGBM) against deep sequence networks (1D-CNN, LSTM, GRU, Bi-LSTM), PCA dimensionality reduction, and strict zero-leakage battery splitting.
3. **MDPI *Energies*** (Vol. 18, Issue 5, Article 1041): Supports multi-algorithmic feature selection (Mutual Information, RFE, Random Forest, L1 Lasso) and **SHAP** explainability for transparent EV Battery Management Systems (BMS).

---

## 3. Notebook 1: Preprocessing, Feature Engineering & Selection

### 3.1. Data Ingestion & Cleaning
* Loaded `Battery_RUL.csv` (`15,064 rows × 9 columns`). Detected 14 individual battery cells (`Battery_ID` 1 to 14) wherever `Cycle_Index` resets back to 1.
* Applied `ffill`/`bfill` and duplicate removal safety checks: confirmed **0 missing values** and **0 duplicate rows**.

### 3.2. Zero-Leakage Battery Group Split & Outlier Clipping
* **Split strictly by Battery ID:**
  - **Train (71.4%):** Cells `[1..8, 11, 14]` (`10,757` cycles)
  - **Validation (14.3%):** Cells `[10, 12]` (`2,156` cycles)
  - **Test (14.3%):** Cells `[9, 13]` (`2,151` cycles — never seen during training, feature selection, or tuning)
* **IQR Outlier Clipping:** Extreme cycling pauses (such as `65,022s` anomalies vs. normal ~`7,400s` discharge cycles) were clipped to $[Q_1 - 1.5\cdot\text{IQR}, Q_3 + 1.5\cdot\text{IQR}]$ using bounds calculated **only on the Training set** (`Discharge Time`: 234, `Decrement 3.6-3.4V`: 199, `Max. Voltage Dischar.`: 184, `Min. Voltage Charg.`: 140, `Time at 4.15V`: 122, `Time constant current`: 140, `Charging time`: 319 rows clipped in Train).

### 3.3. Domain Feature Engineering (23 Total Features)
* **Physical Ratios & Voltage Spread (4):** `Voltage_Range_V`, `Discharge_Charge_Ratio`, `CC_Fraction`, `High_V_Fraction`.
* **Causal Multi-Cycle Rolling Stats (12):** Strictly backward-looking 5-cycle (`_Mean5`, `_Std5`) and 15-cycle (`_Mean15`) rolling statistics within each `Battery_ID` for `Discharge Time (s)`, `Decrement 3.6-3.4V (s)`, `Max. Voltage Dischar. (V)`, and `Time at 4.15V (s)`.
  - Strongest linear RUL correlations on Training data: `Time at 4.15V (s)_Mean15` (`r = +0.9812`), `Time at 4.15V (s)_Mean5` (`r = +0.9696`), `Discharge Time (s)_Mean15` (`r = +0.9668`), `Discharge Time (s)_Mean5` (`r = +0.9583`), `Min. Voltage Charg. (V)` (`r = -0.7737`).
* **Leakage Exclusion & Scaling:** `Cycle_Index` and `Battery_ID` were excluded so models predict solely from physical electrochemical behavior; `StandardScaler` was fitted strictly on Training data (`mean ≈ 0.0000`, `std = 1.0000`).

### 3.4. Four Feature Selection Methods & Top-15 Consensus
1. **PCA:** Compressed all 23 features into **5 principal components** ($\ge 95\%$ variance).
2. **Mutual Information (`mutual_info_regression`):** Non-linear relevance ranking.
3. **RFE (Ridge Wrapper):** Selected top 15 complementary predictors iteratively.
4. **Embedded Random Forest & Lasso L1 (`LassoCV`):** Combined tree split gain (MDI) and L1 sparse coefficients.
* **Top 15 Consensus Features Exported to `./processed_data/`:**  
  `Time at 4.15V (s)_Mean15`, `Discharge Time (s)_Mean15`, `Max. Voltage Dischar. (V)_Mean15`, `Discharge Time (s)`, `Charging time (s)`, `Discharge Time (s)_Mean5`, `Max. Voltage Dischar. (V)_Mean5`, `Decrement 3.6-3.4V (s)_Mean15`, `Time at 4.15V (s)_Mean5`, `Max. Voltage Dischar. (V)_Std5`, `Voltage_Range_V`, `Decrement 3.6-3.4V (s)_Mean5`, `Time constant current (s)`, `Min. Voltage Charg. (V)`, `Discharge Time (s)_Std5`.

---

## 4. Notebook 2: 15 Tuned Models, Master Leaderboard & SHAP

### 4.1. Temporal Windowing & Hyperparameter Tuning
* Built **8-cycle temporal sliding windows** strictly per battery (`Train: (10687, 8, 15)`, `Val: (2142, 8, 15)`, `Test: (2137, 8, 15)`) and aligned 2D tabular rows (`X_tr_2d`, `X_v_2d`, `X_te_2d`) to the exact same indices.
* **Traditional ML Tuning:** `GridSearchCV` (Ridge) & `RandomizedSearchCV` (Random Forest, GBDT, XGBoost, LightGBM) with `TimeSeriesSplit(n_splits=3)` scoring `neg_root_mean_squared_error`.
* **Deep Learning Tuning (PyTorch on Apple MPS):** Standardized target `y_train` (`mean`, `std`) inside the training loop for smooth gradient descent; tuned hidden units, filter sizes, dropout (`0.2`), and learning rates (`0.001`, `0.002`) with `ReduceLROnPlateau` (`factor=0.5, patience=2`) and `EarlyStopping` (`patience=4`, up to `20` epochs).
* **Hybrid ML + DL Tuning:** Extracted 32-dim penultimate bottleneck embeddings from each tuned DL network, concatenated them with the 15 raw consensus features (**47-dim fused representation**), and tuned downstream ML regressors using `TimeSeriesSplit(n_splits=3)`.

### 4.2. Master Leaderboard (All 15 Tuned Models on Unseen Test Cells 9 & 13)

| Rank | Model Name | Paradigm | RMSE | NRMSE (%) | Accuracy (%) | MAE | MSE | $R^2$ | MAPE (%) | Time | Best Hyperparameters |
|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **1** | **Bi-LSTM** | **Deep Learning** | **23.58** | **2.13%** | **97.87%** | **18.17** | **555.8** | **0.9946** | 14.56% | 14.43s | `h=32, d=0.2, lr=0.002` |
| **2** | **LSTM** | **Deep Learning** | **26.52** | **2.40%** | **97.60%** | **21.12** | **703.2** | **0.9931** | **12.80%** | 8.66s | `h=64, d=0.2, lr=0.001` |
| **3** | **GRU + LightGBM** | **Hybrid ML+DL** | **27.52** | **2.49%** | **97.51%** | **22.17** | **757.4** | **0.9926** | 18.48% | 1.13s | `n_estimators=100, max_depth=4, lr=0.05` |
| **4** | **CNN-LSTM + Ridge Meta** | **Hybrid ML+DL** | **29.29** | **2.65%** | **97.35%** | **22.98** | **858.0** | **0.9916** | 20.64% | 4.36s | `alpha=10.0` |
| **5** | **LightGBM** | **Traditional ML** | **30.04** | **2.72%** | **97.28%** | **24.55** | **902.4** | **0.9912** | 20.17% | 0.55s | `n_estimators=100, max_depth=4, lr=0.05` |
| 6 | DNN Bottleneck + GBDT | Hybrid ML+DL | 30.62 | 2.77% | 97.23% | 24.71 | 937.7 | 0.9908 | 20.47% | 16.72s | `n_estimators=60, max_depth=3, lr=0.1, subsample=0.8` |
| 7 | 1D-CNN + XGBoost | Hybrid ML+DL | 31.41 | 2.84% | 97.16% | 25.57 | 986.6 | 0.9904 | 20.55% | 1.55s | `n_estimators=100, max_depth=3, lr=0.05` |
| 8 | 1D-CNN | Deep Learning | 31.47 | 2.85% | 97.15% | 24.68 | 990.6 | 0.9903 | 17.52% | 5.75s | `f=32, d=0.2, lr=0.002` |
| 9 | Random Forest | Traditional ML | 32.24 | 2.92% | 97.08% | 25.00 | 1039.3 | 0.9899 | 16.94% | 3.73s | `n_estimators=60, max_depth=12, min_samples_leaf=2` |
| 10 | DNN / MLP | Deep Learning | 33.93 | 3.07% | 96.93% | 28.43 | 1151.4 | 0.9888 | 15.75% | 6.80s | `h=64, d=0.2, lr=0.002` |
| 11 | LSTM + Random Forest | Hybrid ML+DL | 34.03 | 3.08% | 96.92% | 26.26 | 1158.0 | 0.9887 | 17.18% | 6.36s | `n_estimators=60, max_depth=12` |
| 12 | XGBoost | Traditional ML | 34.64 | 3.13% | 96.87% | 28.60 | 1199.9 | 0.9883 | 21.62% | 0.56s | `n_estimators=100, max_depth=3, lr=0.05` |
| 13 | GRU | Deep Learning | 35.20 | 3.19% | 96.81% | 29.33 | 1238.8 | 0.9879 | 14.86% | 15.80s | `h=48, d=0.2, lr=0.002` |
| 14 | GBDT | Traditional ML | 35.31 | 3.20% | 96.80% | 28.69 | 1246.9 | 0.9878 | 20.79% | 8.51s | `n_estimators=60, max_depth=3, lr=0.1, subsample=0.8` |
| 15 | Ridge Regression | Traditional ML | 43.25 | 3.91% | 96.09% | 33.40 | 1870.6 | 0.9817 | 21.14% | 0.04s | `alpha=100.0` |

### 4.3. SHAP Physical Feature Drivers
Running `shap.TreeExplainer` on the highest-scoring tuned tree model (**`LightGBM`**, first `500` test cycles) quantified exact feature impact in RUL cycles:
1. `Discharge Time (s)_Mean15` (**118.47 cycles**) — Primary smoothed energy capacity fade signal.
2. `Time at 4.15V (s)_Mean15` (**61.08 cycles**) — Constant-voltage charging shift caused by lithium-ion aging.
3. `Discharge Time (s)` (**50.26 cycles**) — Instantaneous discharge capacity per cycle.
4. `Max. Voltage Dischar. (V)_Mean15` (**42.15 cycles**) — Smoothed peak discharge voltage decline as internal resistance grows.
5. `Max. Voltage Dischar. (V)_Mean5` (**7.93 cycles**) — Short-term terminal voltage trend.

---

## 5. Deployment Recommendations

* **High-Accuracy Fleet / Cloud Prognostics:** Deploy **Bi-LSTM** (`R² = 0.9946`, `RMSE = 23.58 cycles` / **`97.87%` Accuracy**) or **GRU + LightGBM** (`R² = 0.9926`, `RMSE = 27.52 cycles` / **`97.51%` Accuracy**) where 8-cycle history windows are buffered in cloud telematics.
* **Lightweight In-Vehicle Edge BMS:** Deploy **LightGBM** (`R² = 0.9912`, `RMSE = 30.04 cycles` / **`97.28%` Accuracy**, `0.55s` training, microsecond single-cycle inference + direct SHAP attribution).
