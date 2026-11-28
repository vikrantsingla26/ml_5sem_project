# EV Battery Predictive Maintenance & Remaining Useful Life (RUL) Prediction

> **Live Interactive App:** https://vikrantsingla26-ml-5sem-project-streamlit-app-r9teau.streamlit.app/

A clean, beginner-friendly, end-to-end Machine Learning, Deep Learning, and Hybrid AI pipeline that predicts how many charge/discharge cycles remain (**Remaining Useful Life — RUL**) before an Electric Vehicle (EV) lithium-ion battery reaches end-of-life.

> **How to Read RMSE vs. Accuracy (%):**  
> **RMSE is measured in battery cycles** (same unit as `RUL`, which spans `0` to `1,113` cycles), **NOT percent (`%`)**! An RMSE of `23.58` cycles does **not** mean `23.58%` error — it equals **`23.58 / 1,113 = 2.13%` normalized error (`97.87%` Accuracy)**!

---

## 1. Project Files

| File | Description |
| :--- | :--- |
| [`Battery_RUL.csv`](./Battery_RUL.csv) | Real **HNEI 18650 Lithium-Ion Battery Dataset** (`15,064` cycles across `14` real NMC-LCO battery cells cycled to failure). |
| [`01_preprocessing_and_feature_selection.ipynb`](./01_preprocessing_and_feature_selection.ipynb) | **Notebook 1:** Data cleaning, zero-leakage battery split, IQR outlier clipping, EDA plots, 23 domain features, 4 feature selection methods, and artifact export. |
| [`02_modeling_and_evaluation.ipynb`](./02_modeling_and_evaluation.ipynb) | **Notebook 2:** Trains & hyperparameter-tunes **15 classic models** (5 ML + 5 PyTorch DL + 5 Hybrid), builds the master leaderboard with `Accuracy (%)`, diagnostic plots, and **SHAP** explainability. |
| [`processed_data/`](./processed_data/) | Saved NumPy arrays (`processed_ev_data.npz`), `scaler.joblib`, `pca_model.joblib`, and `consensus_features.json`. |
| [`PROJECT_REPORT.md`](./PROJECT_REPORT.md) | Full technical engineering report with methodology, verified results, and findings. |
| [`EV_Predictive_Maintenance_Presentation.pptx`](./EV_Predictive_Maintenance_Presentation.pptx) | 10-slide 1960s Swiss Poster ('Basel' theme) presentation deck ready for viva / submission. |
| [`PRESENTATION_SLIDES.md`](./PRESENTATION_SLIDES.md) | Markdown outline matching all 10 Basel PowerPoint slides. |
| [`app.py`](./app.py) | FastAPI backend loading saved PyTorch **Bi-LSTM**, **LightGBM**, scalers, test battery traces, and SHAP drivers for real-time inference. |
| [`frontend/index.html`](./frontend/index.html) | Interactive single-page **EV Battery RUL Web Dashboard** (Live RUL Simulator, Live Battery Replay, Leaderboard, All 15 Consensus Features). |
| [`streamlit_app.py`](./streamlit_app.py) | Cloud-ready **Streamlit** Web App (`streamlit run streamlit_app.py`) using portable NumPy **Bi-LSTM** inference, Plotly gauges, and interactive explorer. |
| [`requirements.txt`](./requirements.txt) | Lightweight dependencies for one-click **Streamlit Community Cloud** deployment. |

> **Dataset Note (Why `Battery_RUL.csv` is used):** Statistical auditing proved that the earlier `EV_Predictive_Maintenance_Dataset_15min.csv` was randomly generated column-by-column with near-zero correlation (`|r| < 0.009`), making leak-free $R^2 > 0$ mathematically impossible. Switching to the real **Hawaii Natural Energy Institute (HNEI)** 14-cell battery dataset (`Battery_RUL.csv`) yields genuine, leak-free $R^2$ scores up to **0.9946** and low RMSE down to **23.58 cycles (`2.13%` error / `97.87%` Accuracy)**.

---

## 2. How Zero Data Leakage Is Enforced

1. **Split by Unseen Battery Cells:**
   - **Train (71.4%):** Batteries `[1..8, 11, 14]` (`10,757` cycles)
   - **Validation (14.3%):** Batteries `[10, 12]` (`2,156` cycles)
   - **Test (14.3%):** Batteries `[9, 13]` (`2,151` cycles — completely unseen during training and tuning)
2. **No Cycle Counter Cheating:** `Cycle_Index` and `Battery_ID` are dropped from features so models predict RUL purely from physical voltage, current, and charging/discharging time curves.
3. **Train-Only Fitting:** IQR outlier bounds, `StandardScaler`, `PCA`, and all 4 feature selectors are fitted **strictly on Training data**, then applied to Validation and Test.
4. **Backward-Only Rolling Windows:** 5-cycle and 15-cycle rolling statistics are computed strictly backward in time within each `Battery_ID` so future cycles never leak backward.
5. **TimeSeriesSplit CV:** All traditional ML and hybrid models use `TimeSeriesSplit(n_splits=3)` during `GridSearchCV` / `RandomizedSearchCV`.

---

## 3. Pipeline Summary

### Notebook 1: Preprocessing & Feature Selection (~8.5s runtime)
- **Cleaning:** Identified 14 battery cells whenever `Cycle_Index` resets; verified `0` missing values and `0` duplicates after `ffill`/`bfill` checks.
- **IQR Outlier Clipping:** Clipped extreme cycling pause spikes using $1.5 \times \text{IQR}$ bounds calculated strictly on Training data (`234` Discharge Time and `319` Charging Time outliers clipped in Train).
- **Domain Features (23 total):** `Voltage_Range_V`, `Discharge_Charge_Ratio`, `CC_Fraction`, `High_V_Fraction`, plus causal **5-cycle** (`_Mean5`, `_Std5`) and **15-cycle** (`_Mean15`) rolling trend features per battery (`Time at 4.15V (s)_Mean15` reaches Pearson `r = +0.9812` with RUL).
- **4 Feature Selection Algorithms -> Top 15 Consensus Features:**
  1. **PCA:** Retained **5 components** explaining $\ge 95\%$ variance across the 23 features.
  2. **Mutual Information Regression:** Captured non-linear dependencies with RUL.
  3. **Recursive Feature Elimination (RFE):** Wrapper selection using Ridge.
  4. **Embedded Importance:** Random Forest split importance + Lasso L1 (`LassoCV`).
  - Exported the **Top 15 Consensus Features** to [`processed_data/`](./processed_data/).

### Notebook 2: 15 Tuned Models & Results (~105s runtime)
All 15 classic, easy-to-explain models were evaluated on the exact same aligned **8-cycle sliding windows** (`Train: 10,687`, `Val: 2,142`, `Test: 2,137` windows of shape `(N, 8, 15)`):

| Rank | Model Name | Paradigm | RMSE (Cycles) | NRMSE (%) | Accuracy (%) | MAE (Cycles) | $R^2$ | Time |
|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | **Bi-LSTM** | **Deep Learning** | **23.58** | **2.13%** | **97.87%** | **18.17** | **0.9946** | 14.43s |
| **2** | **LSTM** | **Deep Learning** | **26.52** | **2.40%** | **97.60%** | **21.12** | **0.9931** | 8.66s |
| **3** | **GRU + LightGBM** | **Hybrid ML+DL** | **27.52** | **2.49%** | **97.51%** | **22.17** | **0.9926** | 1.13s |
| **4** | **CNN-LSTM + Ridge Meta** | **Hybrid ML+DL** | **29.29** | **2.65%** | **97.35%** | **22.98** | **0.9916** | 4.36s |
| **5** | **LightGBM** | **Traditional ML** | **30.04** | **2.72%** | **97.28%** | **24.55** | **0.9912** | 0.55s |
| 6 | DNN Bottleneck + GBDT | Hybrid ML+DL | 30.62 | 2.77% | 97.23% | 24.71 | 0.9908 | 16.72s |
| 7 | 1D-CNN + XGBoost | Hybrid ML+DL | 31.41 | 2.84% | 97.16% | 25.57 | 0.9904 | 1.55s |
| 8 | 1D-CNN | Deep Learning | 31.47 | 2.85% | 97.15% | 24.68 | 0.9903 | 5.75s |
| 9 | Random Forest | Traditional ML | 32.24 | 2.92% | 97.08% | 25.00 | 0.9899 | 3.73s |
| 10 | DNN / MLP | Deep Learning | 33.93 | 3.07% | 96.93% | 28.43 | 0.9888 | 6.80s |
| 11 | LSTM + Random Forest | Hybrid ML+DL | 34.03 | 3.08% | 96.92% | 26.26 | 0.9887 | 6.36s |
| 12 | XGBoost | Traditional ML | 34.64 | 3.13% | 96.87% | 28.60 | 0.9883 | 0.56s |
| 13 | GRU | Deep Learning | 35.20 | 3.19% | 96.81% | 29.33 | 0.9879 | 15.80s |
| 14 | GBDT | Traditional ML | 35.31 | 3.20% | 96.80% | 28.69 | 0.9878 | 8.51s |
| 15 | Ridge Regression | Traditional ML | 43.25 | 3.91% | 96.09% | 33.40 | 0.9817 | 0.04s |

---

## 4. Key Insights & SHAP Explainability

- **Best Overall Model:** **`Bi-LSTM`** (`RMSE = 23.58 cycles`, `2.13%` NRMSE -> **`97.87%` Accuracy**, `MAE = 18.17 cycles`, `R² = 0.9946`, tuned params: `h=32, d=0.2, lr=0.002`).
- **Runner-Up Deep Model:** **`LSTM`** (`RMSE = 26.52 cycles`, `2.40%` NRMSE -> **`97.60%` Accuracy**, `R² = 0.9931`, lowest `MAPE = 12.80%`).
- **Best Hybrid ML+DL Model:** **`GRU + LightGBM`** (`RMSE = 27.52 cycles`, `2.49%` NRMSE -> **`97.51%` Accuracy**, `R² = 0.9926`), outperforming both standalone `GRU` (`35.20 cycles` / `0.9879`) and standalone `LightGBM` (`30.04 cycles` / `0.9912`).
- **Best Traditional ML Model:** **`LightGBM`** (`RMSE = 30.04 cycles`, `2.72%` NRMSE -> **`97.28%` Accuracy**, `R² = 0.9912`, `0.55s` runtime).
- **Top SHAP Physical Drivers (via `LightGBM` TreeExplainer):**
  1. `Discharge Time (s)_Mean15` (**118.47 cycles** Mean |SHAP|) — Smoothed multi-cycle energy capacity fade.
  2. `Time at 4.15V (s)_Mean15` (**61.08 cycles**) — Constant-voltage top-off duration shifts smoothly with lithium-ion aging.
  3. `Discharge Time (s)` (**50.26 cycles**) — Instantaneous constant-current discharge capacity.
  4. `Max. Voltage Dischar. (V)_Mean15` (**42.15 cycles**) — Terminal voltage drop driven by rising internal resistance.

---

## 5. How to Run & Deploy

1. **Run Training Notebooks (Optional — Artifacts Already Saved):**
   - [`01_preprocessing_and_feature_selection.ipynb`](./01_preprocessing_and_feature_selection.ipynb) (~8.5s)
   - [`02_modeling_and_evaluation.ipynb`](./02_modeling_and_evaluation.ipynb) (~105–130s)
2. **Launch Streamlit Dashboard (Local):**
   ```bash
   /opt/anaconda3/bin/streamlit run streamlit_app.py
   ```
   Opens **http://127.0.0.1:8501**.
3. **Deploy to Streamlit Community Cloud (Free Public URL):**
   - Push this folder to a GitHub repository (`.gitignore` automatically excludes the unused 89 MB synthetic CSV so the upload is under `5 MB`).
   - Go to **share.streamlit.io** → click **New app** → choose your repo, branch, and main file **`streamlit_app.py`** → click **Deploy**.
4. **Alternative FastAPI + Custom HTML Frontend:**
   ```bash
   /opt/anaconda3/envs/myenv/bin/python app.py
   ```
   Opens **http://127.0.0.1:8000**.

*Global seed `SEED = 42` is fixed across `random`, `numpy`, and `pytorch` for reproducibility.*
