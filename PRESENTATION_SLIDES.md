# Electric Vehicle (EV) Battery Predictive Maintenance & RUL Prediction
## 10-Slide Presentation Outline (1960s Swiss Poster 'Basel' Edition)

> **PowerPoint File:** [`EV_Predictive_Maintenance_Presentation.pptx`](./EV_Predictive_Maintenance_Presentation.pptx)  
> **Live Streamlit App:** https://vikrantsingla26-ml-5sem-project-streamlit-app-r9teau.streamlit.app/

---

### Slide 1: Title & Overview (`ev battery rul prediction`)
- Real HNEI 18650 NMC-LCO Dataset (`15,064` cycles across `14` cells; RUL `0–1,113` cycles).
- Pipeline: `7` physical sensors $\to$ `23` engineered $\to$ Top `15` consensus features.
- Champion Model: Tuned **`Bi-LSTM`** (`97.87%` Accuracy, **$R^2 = 0.9946$**, `RMSE = 23.58 cycles` = `2.13%` NRMSE).

### Slide 2: Literature Review (`literature grounding`)
1. **Elsevier *Energy Conversion and Management: X*** (`PII: S2590174526003636`) — Telemetry cleaning, rolling trend features, uniform metrics (`MAE, MSE, RMSE, R², MAPE`), and deep bottleneck + tree fusion.
2. **Oxford Academic *Clean Energy*** (`Vol. 7, Issue 6`) — Ensemble trees vs. deep sequence nets (`1D-CNN, LSTM, GRU, Bi-LSTM`), PCA variance retention, and strict battery-level splitting.
3. **MDPI *Energies*** (`Vol. 18, Issue 5, Art. 1041`) — Multi-method feature selection (`MI, RFE, RF, L1`) and `SHAP` explainability for EV Battery Management Systems (BMS).

### Slide 3: Zero-Leakage Dataset & Split (`zero-leakage data split`)
- Replaced prior random synthetic CSV (`|r| < 0.009`) with real HNEI `Battery_RUL.csv`.
- Excluded `Cycle_Index` and `Battery_ID`; Train-only scalers/bounds and backward-only rolling windows.
- Battery Group Split: Train `[1..8, 11, 14]` (`10,757`), Val `[10, 12]` (`2,156`), Unseen Test `[9, 13]` (`2,151`).

### Slide 4: Preprocessing & Feature Selection (`preprocessing to 15 features`)
- `ffill`/`bfill` + deduplication (`0` missing, `0` duplicates); Train-only `1.5 × IQR` clipping (`234` Discharge & `319` Charging rows clipped) + `StandardScaler`.
- Engineered `23` features (`4` physical ratios + `12` causal 5/15-cycle rolling stats; `Time at 4.15V_Mean15` `r = +0.9812`).
- 4 Selectors (`PCA` 5 components `>= 95%` var, `MI`, `RFE`, `RF + LassoCV`) kept Top `15` Consensus Features (`8` redundant dropped) into `(N, 8, 15)` windows.

### Slide 5: Section Break (`05`)
- **Solid black (`#111111`) section slide** with giant white `05` and Swiss red bar introducing modeling, tuning, and Top 5 results.

### Slide 6: Hyperparameter Tuning (`hyperparameter tuning (15 models)`)
- **Traditional ML (`GridSearchCV` / `RandomizedSearchCV` + `TimeSeriesSplit(n_splits=3)`):**
  - `Ridge`: `alpha [0.1, 1, 10, 50, 100]` $\to$ Best `100.0`.
  - Trees (`RF, GBDT, XGBoost, LightGBM`): tuned `n_estimators [40–100]`, `max_depth [3–12]`, `learning_rate [0.05, 0.1]`, `min_samples_leaf [2, 5]` $\to$ `LightGBM` (`100`, `depth=4`, `lr=0.05`).
- **PyTorch Deep Learning & Hybrids:**
  - Tuned `hidden [32–128]`, `filters [32, 64]`, `lr [0.001, 0.002]`, `dropout=0.2` with `y_train` normalization, `ReduceLROnPlateau`, & `EarlyStopping`; `47-dim` Hybrid bottleneck models tuned via `TimeSeriesSplit(n_splits=3)`.
- **Metric clarification:** `RMSE` is in **cycles (`0–1,113`)**, not `%` (`23.58` cycles = `2.13%` NRMSE = `97.87%` Accuracy).

### Slide 7: Top 5 Models Swiss Chart (`top five models`)
| Rank | Model Name | Paradigm | RMSE (Cycles) | NRMSE (%) | Accuracy (%) | MAE | $R^2$ | Best Tuned Hyperparameters |
|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **#1** | **Bi-LSTM** *(Red Key Bar)* | Deep Learning | **23.58** | **2.13%** | **97.87%** | **18.17** | **0.9946** | `hidden=32, dropout=0.2, lr=0.002` |
| **#2** | **LSTM** | Deep Learning | 26.52 | 2.40% | 97.60% | 21.12 | 0.9931 | `hidden=64, dropout=0.2, lr=0.001` |
| **#3** | **GRU + LightGBM** | Hybrid ML+DL | 27.52 | 2.49% | 97.51% | 22.17 | 0.9926 | `n_estimators=100, max_depth=4, lr=0.05` |
| **#4** | **CNN-LSTM + Ridge Meta** | Hybrid ML+DL | 29.29 | 2.65% | 97.35% | 22.98 | 0.9916 | `alpha=10.0` |
| **#5** | **LightGBM** | Traditional ML | 30.04 | 2.72% | 97.28% | 24.55 | 0.9912 | `n_estimators=100, max_depth=4, lr=0.05` |

### Slide 8: Champion Deep Dive (`champion: bi-lstm`)
- **`97.87%` Accuracy**, **$R^2 = 0.9946$**, `RMSE = 23.58 cycles`, `MAE = 18.17 cycles` (`hidden=32, dropout=0.2, lr=0.002`, `14.43s`).
- Why it won: `y_train` normalization, bidirectional 8-cycle sequence context, and smoothed 15-cycle causal physical features.

### Slide 9: SHAP Physical Explainability (`shap drivers`)
- Swiss Bar Chart (`LightGBM TreeExplainer`): `Discharge Time_Mean15` (**`118.47` cyc**, red key bar), `Time at 4.15V_Mean15` (`61.08`), `Discharge Time` (`50.26`), `Max. Voltage Dischar._Mean15` (`42.15`), `Max. Voltage_Mean5` (`7.93`).

### Slide 10: Deployment & Summary (`live app & summary`)
- Two-Tier BMS: Edge (`LightGBM`, `0.55s`, `97.28%` Acc) + Cloud (`Bi-LSTM`, `97.87%` Acc, portable NumPy export verified to `0.000122 cyc`).
- Live Streamlit Cloud App & GitHub repo (`vikrantsingla26/ml_5sem_project`).
