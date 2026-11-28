"""EV Battery Predictive Maintenance & RUL Prediction — Streamlit Dashboard."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import HistGradientBoostingRegressor

st.set_page_config(
    page_title="EV Battery Predictive Maintenance & RUL Studio",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "processed_data"
MAX_RUL_REFERENCE = 1113.0

RAW_SENSORS = [
    "Discharge Time (s)",
    "Decrement 3.6-3.4V (s)",
    "Max. Voltage Dischar. (V)",
    "Min. Voltage Charg. (V)",
    "Time at 4.15V (s)",
    "Time constant current (s)",
    "Charging time (s)",
]

PRESETS = {
    "Healthy Cell (~1,056 Cycles)": {
        "discharge_time": 2192.19,
        "decrement_36_34": 813.59,
        "max_voltage_dischar": 4.041,
        "min_voltage_charg": 3.390,
        "time_at_415v": 5013.41,
        "time_constant_current": 5993.41,
        "charging_time": 9179.09,
        "history_offset_pct": 1.0,
        "discharge_jitter": 18.0,
    },
    "Mid-Life Cell (~546 Cycles)": {
        "discharge_time": 1534.00,
        "decrement_36_34": 446.14,
        "max_voltage_dischar": 3.907,
        "min_voltage_charg": 3.549,
        "time_at_415v": 2858.31,
        "time_constant_current": 3716.31,
        "charging_time": 8406.12,
        "history_offset_pct": 1.5,
        "discharge_jitter": 24.0,
    },
    "End-of-Life Warning (~58 Cycles)": {
        "discharge_time": 885.41,
        "decrement_36_34": 228.25,
        "max_voltage_dischar": 3.799,
        "min_voltage_charg": 3.706,
        "time_at_415v": 1172.34,
        "time_constant_current": 1736.34,
        "charging_time": 7304.00,
        "history_offset_pct": 2.5,
        "discharge_jitter": 30.0,
    },
}

st.markdown(
    """
    <style>
      .hero-box {
        background: linear-gradient(135deg, #0b1324 0%, #162238 65%, #0f4c4c 100%);
        color: #ffffff;
        padding: 1.35rem 1.65rem;
        border-radius: 14px;
        border-bottom: 3px solid #14b8a6;
        margin-bottom: 1.1rem;
      }
      .hero-eyebrow {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #5eead4;
      }
      .hero-title {
        font-size: 1.65rem;
        font-weight: 800;
        margin: 0.2rem 0 0.25rem;
      }
      .hero-sub {
        font-size: 0.9rem;
        color: #cbd5e1;
      }
      .callout-box {
        background: linear-gradient(135deg, #f0fdfa 0%, #eff6ff 100%);
        border: 1px solid #bae6fd;
        border-left: 4px solid #0d9488;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        font-size: 0.88rem;
        color: #0f172a;
        margin-bottom: 1rem;
      }
      [data-testid="stMetricValue"] { font-size: 1.4rem !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _run_lstm_dir(
    x_seq: np.ndarray,
    w_ih: np.ndarray,
    w_hh: np.ndarray,
    b_ih: np.ndarray,
    b_hh: np.ndarray,
    reverse: bool = False,
) -> np.ndarray:
    """Execute one LSTM direction using exact PyTorch gate ordering (i, f, g, o)."""
    bsz, t_steps, _ = x_seq.shape
    hidden = w_hh.shape[1]
    h = np.zeros((bsz, hidden), dtype=np.float32)
    c = np.zeros((bsz, hidden), dtype=np.float32)
    bias = (b_ih + b_hh)[None, :]
    out = np.zeros((bsz, t_steps, hidden), dtype=np.float32)
    steps = range(t_steps - 1, -1, -1) if reverse else range(t_steps)
    for t in steps:
        gates = x_seq[:, t, :] @ w_ih.T + h @ w_hh.T + bias
        i_g = _sigmoid(gates[:, :hidden])
        f_g = _sigmoid(gates[:, hidden : 2 * hidden])
        c_g = np.tanh(gates[:, 2 * hidden : 3 * hidden])
        o_g = _sigmoid(gates[:, 3 * hidden : 4 * hidden])
        c = f_g * c + i_g * c_g
        h = o_g * np.tanh(c)
        out[:, t, :] = h
    return out


def predict_bilstm(x_seq: np.ndarray, weights: dict) -> float:
    """Exact portable NumPy forward pass matching PyTorch NetRNN Bi-LSTM champion."""
    x = x_seq.astype(np.float32)
    for layer in (0, 1):
        xf = _run_lstm_dir(
            x,
            weights[f"rnn__weight_ih_l{layer}"],
            weights[f"rnn__weight_hh_l{layer}"],
            weights[f"rnn__bias_ih_l{layer}"],
            weights[f"rnn__bias_hh_l{layer}"],
            reverse=False,
        )
        xb = _run_lstm_dir(
            x,
            weights[f"rnn__weight_ih_l{layer}_reverse"],
            weights[f"rnn__weight_hh_l{layer}_reverse"],
            weights[f"rnn__bias_ih_l{layer}_reverse"],
            weights[f"rnn__bias_hh_l{layer}_reverse"],
            reverse=True,
        )
        x = np.concatenate([xf, xb], axis=-1)
    btnk = np.maximum(0.0, x[:, -1, :] @ weights["btnk__0__weight"].T + weights["btnk__0__bias"])
    raw = float((btnk @ weights["head__weight"].T + weights["head__bias"])[0, 0])
    pred = raw * float(weights["y_std"][0]) + float(weights["y_mean"][0])
    return float(np.clip(pred, 0.0, 1200.0))


@st.cache_resource
def load_bundle() -> dict:
    """Load portable Bi-LSTM weights, scaler metadata, leaderboard, SHAP, and unseen traces."""
    with open(DATA_DIR / "scaler_portable.json", "r", encoding="utf-8") as f:
        scaler_meta = json.load(f)
    with open(DATA_DIR / "leaderboard_results.json", "r", encoding="utf-8") as f:
        leaderboard = pd.DataFrame(json.load(f))
    with open(DATA_DIR / "shap_importance.json", "r", encoding="utf-8") as f:
        shap_df = pd.DataFrame(json.load(f))

    weights_npz = np.load(DATA_DIR / "bilstm_portable.npz")
    weights = {k: weights_npz[k] for k in weights_npz.files}

    test_npz = np.load(DATA_DIR / "test_predictions.npz")
    test_preds = {k: test_npz[k] for k in test_npz.files}

    # Train lightweight scikit-learn HistGBDT fallback on the exact 15 consensus features
    ev_npz = np.load(DATA_DIR / "processed_ev_data.npz")
    hgbr = HistGradientBoostingRegressor(max_iter=150, max_depth=4, learning_rate=0.05, random_state=42)
    hgbr.fit(ev_npz["X_train_consensus"], ev_npz["y_train"])

    # Aligned test telemetry per battery
    raw_df = pd.read_csv(BASE_DIR / "Battery_RUL.csv")
    raw_df["Battery_ID"] = (raw_df["Cycle_Index"].diff() < 0).cumsum() + 1
    raw_df = raw_df.ffill().bfill().drop_duplicates().reset_index(drop=True)
    telemetry = {
        bid: raw_df[raw_df["Battery_ID"] == bid].iloc[7:].reset_index(drop=True)
        for bid in (9, 13)
    }

    return {
        "scaler_meta": scaler_meta,
        "leaderboard": leaderboard,
        "shap_df": shap_df,
        "weights": weights,
        "test_preds": test_preds,
        "hgbr": hgbr,
        "telemetry": telemetry,
    }


def feature_family(name: str) -> str:
    if "_Mean15" in name:
        return "Rolling 15-Cycle Trend"
    if "_Mean5" in name or "_Std5" in name:
        return "Rolling 5-Cycle Stat"
    if name in ("Voltage_Range_V", "Discharge_Charge_Ratio", "CC_Fraction", "High_V_Fraction"):
        return "Engineered Ratio"
    return "Raw Sensor"


def expand_sensors_to_15(
    inputs: dict[str, float],
    meta: dict,
    direct_15: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, float], dict[str, float]]:
    """Expand 7 base sensors -> 23 NB1 engineered features -> Top 15 standardized inputs."""
    raw_map = {
        "Discharge Time (s)": inputs["discharge_time"],
        "Decrement 3.6-3.4V (s)": inputs["decrement_36_34"],
        "Max. Voltage Dischar. (V)": inputs["max_voltage_dischar"],
        "Min. Voltage Charg. (V)": inputs["min_voltage_charg"],
        "Time at 4.15V (s)": inputs["time_at_415v"],
        "Time constant current (s)": inputs["time_constant_current"],
        "Charging time (s)": inputs["charging_time"],
    }
    bounds = meta["iqr_bounds"]
    clipped = {k: float(np.clip(v, bounds[k][0], bounds[k][1])) for k, v in raw_map.items()}

    v_range = clipped["Max. Voltage Dischar. (V)"] - clipped["Min. Voltage Charg. (V)"]
    dc_ratio = clipped["Discharge Time (s)"] / (clipped["Charging time (s)"] + 1e-3)
    cc_frac = clipped["Time constant current (s)"] / (clipped["Charging time (s)"] + 1e-3)
    hv_frac = clipped["Time at 4.15V (s)"] / (clipped["Charging time (s)"] + 1e-3)

    drift15 = 1.0 + (inputs["history_offset_pct"] / 100.0)
    drift5 = 1.0 + (inputs["history_offset_pct"] * 0.35 / 100.0)

    full_row = {
        **clipped,
        "Voltage_Range_V": v_range,
        "Discharge_Charge_Ratio": dc_ratio,
        "CC_Fraction": cc_frac,
        "High_V_Fraction": hv_frac,
    }
    for col in ["Discharge Time (s)", "Decrement 3.6-3.4V (s)", "Max. Voltage Dischar. (V)", "Time at 4.15V (s)"]:
        full_row[f"{col}_Mean5"] = clipped[col] * drift5
        full_row[f"{col}_Mean15"] = clipped[col] * drift15
        if col == "Discharge Time (s)":
            full_row[f"{col}_Std5"] = inputs["discharge_jitter"]
        elif col == "Max. Voltage Dischar. (V)":
            full_row[f"{col}_Std5"] = 0.008
        else:
            full_row[f"{col}_Std5"] = abs(clipped[col]) * 0.015

    if direct_15:
        for k, v in direct_15.items():
            if k in full_row:
                full_row[k] = float(v)

    idx_map = {n: i for i, n in enumerate(meta["scaler_features"])}
    mean_arr = meta["scaler_mean"]
    scale_arr = meta["scaler_scale"]

    scaled_vec = []
    unscaled_15 = {}
    for cname in meta["consensus_features"]:
        idx = idx_map[cname]
        raw_v = float(full_row[cname])
        unscaled_15[cname] = raw_v
        scaled_vec.append((raw_v - mean_arr[idx]) / (scale_arr[idx] + 1e-8))

    ratios = {
        "Voltage_Range_V": round(v_range, 3),
        "Discharge_Charge_Ratio": round(dc_ratio, 3),
        "CC_Fraction": round(cc_frac, 3),
        "High_V_Fraction": round(hv_frac, 3),
    }
    return np.array(scaled_vec, dtype=np.float32), unscaled_15, ratios


bundle = load_bundle()
meta = bundle["scaler_meta"]

# Initialize session defaults cleanly
if "sensor_vals" not in st.session_state:
    st.session_state["sensor_vals"] = dict(PRESETS["Healthy Cell (~1,056 Cycles)"])
    st.session_state["exact_window"] = None

# Hero Header
st.markdown(
    """
    <div class="hero-box">
      <div class="hero-eyebrow">EV Battery Predictive Maintenance &amp; Prognostics Console</div>
      <div class="hero-title">🔋 EV Battery Remaining Useful Life (RUL) Dashboard</div>
      <div class="hero-sub">
        Real HNEI 18650 NMC-LCO Dataset (15,064 cycles across 14 cells) &bull; Zero Data Leakage &bull;
        Champion <strong>Bi-LSTM</strong>: <strong>RMSE = 23.58 cycles (2.13% error / 97.87% Accuracy)</strong>, <strong>R² = 0.9946</strong>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar Controls
with st.sidebar:
    st.header("⚡ Quick Test Presets")
    st.caption("Load verified cycles from unseen Battery 9:")
    for p_label, p_vals in PRESETS.items():
        if st.button(p_label, use_container_width=True):
            st.session_state["sensor_vals"] = dict(p_vals)
            st.session_state["exact_window"] = None
            st.rerun()

    st.divider()
    st.markdown("**Project Highlights**")
    st.markdown("- **7 Raw Sensors** → **23 Engineered** → **Top 15 Consensus**")
    st.markdown("- **PCA:** 5 components (≥ 95% variance)")
    st.markdown("- **Train:** Cells `[1..8, 11, 14]` (`10,757` cycles)")
    st.markdown("- **Val:** Cells `[10, 12]` (`2,156` cycles)")
    st.markdown("- **Test (Unseen):** Cells `[9, 13]` (`2,151` cycles)")
    st.info("RMSE is measured in **cycles** (0–1,113), **not %**! `23.58` cycles = **`2.13%` error**.")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Live RUL Predictor (15 Features)",
    "2. Unseen Battery Tracker",
    "3. 15-Model Leaderboard",
    "4. Why 7 → 15 Features & SHAP",
])

# ==================== TAB 1: LIVE PREDICTOR ====================
with tab1:
    st.markdown(
        """
        <div class="callout-box">
          <strong>Why the UI Prompts for 7 Base Sensors While the Models Train on 15 Features (out of 23):</strong>
          <code>Battery_RUL.csv</code> only records <strong>7 raw measurements</strong> per cycle. Notebook 1 engineers
          <strong>+16 physics &amp; rolling features</strong> from those 7 sensors (= <strong>23 total</strong>), then uses Feature Selection
          to drop <strong>8 redundant features</strong> and train every model on the <strong>Top 15 Consensus Features</strong>.
          In <em>Smart Mode</em>, those 15 features are auto-computed live from your 7 sensors; switch to <em>Full 15-Feature Mode</em> below to control every single trained input directly!
        </div>
        """,
        unsafe_allow_html=True,
    )

    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Raw Dataset Columns", "7 Sensors", "Physical measurements")
    f2.metric("Notebook 1 Engineered", "23 Features", "7 raw + 4 ratios + 12 rolling")
    f3.metric("Trained Model Input", "15 Features", "All shown live below")
    f4.metric("Dropped by Selection", "8 Removed", "Prevent overfitting")

    input_mode = st.radio(
        "Choose Input Mode",
        ["Smart Mode (7 Physical Sensors -> Auto-compute all 15 model features)", "Full 15-Feature Mode (Directly edit all 15 trained model inputs)"],
        horizontal=True,
    )
    unlock_15 = input_mode.startswith("Full 15-Feature")

    col_in, col_out = st.columns([1.08, 1.0], gap="large")
    sv = st.session_state["sensor_vals"]

    with col_in:
        st.subheader("Step A: Base Battery Sensor Inputs (7 Channels)")
        sv["discharge_time"] = st.slider("Discharge Time (s)", 50.0, 3040.0, float(sv["discharge_time"]), 1.0)
        sv["decrement_36_34"] = st.slider("Decrement 3.6–3.4V (s)", 10.0, 1030.0, float(sv["decrement_36_34"]), 0.5)
        sv["max_voltage_dischar"] = st.slider("Max. Voltage Dischar. (V)", 3.65, 4.17, float(sv["max_voltage_dischar"]), 0.002)
        sv["min_voltage_charg"] = st.slider("Min. Voltage Charg. (V)", 3.22, 3.93, float(sv["min_voltage_charg"]), 0.002)
        sv["time_at_415v"] = st.slider("Time at 4.15V (s)", 100.0, 7500.0, float(sv["time_at_415v"]), 5.0)
        sv["time_constant_current"] = st.slider("Time Constant Current (s)", 50.0, 8800.0, float(sv["time_constant_current"]), 5.0)
        sv["charging_time"] = st.slider("Charging Time (s)", 6430.0, 10170.0, float(sv["charging_time"]), 5.0)

        with st.expander("Step B: Rolling History Trends (_Mean15 / _Mean5 / _Std5)", expanded=True):
            sv["history_offset_pct"] = st.slider(
                "15-Cycle Baseline Drift (%) — recent 15-cycle aging offset",
                -10.0, 10.0, float(sv["history_offset_pct"]), 0.5,
            )
            sv["discharge_jitter"] = st.slider(
                "5-Cycle Discharge Instability (_Std5 s)",
                0.0, 120.0, float(sv["discharge_jitter"]), 1.0,
            )

    consensus_scaled, unscaled_15, ratios = expand_sensors_to_15(sv, meta)
    exact_win = st.session_state.get("exact_window")

    # Allow optional direct override of any of the 15 features
    direct_overrides = None
    if unlock_15:
        with col_in:
            st.subheader("Full 15-Feature Direct Inputs (All Trained Features)")
            override_cols = st.columns(3)
            direct_overrides = {}
            for idx, cname in enumerate(meta["consensus_features"]):
                with override_cols[idx % 3]:
                    direct_overrides[cname] = st.number_input(
                        cname,
                        value=float(round(unscaled_15[cname], 3)),
                        key=f"direct_{cname}",
                    )
        consensus_scaled, unscaled_15, ratios = expand_sensors_to_15(sv, meta, direct_overrides)
        exact_win = None

    if exact_win is not None and not unlock_15:
        tp = bundle["test_preds"]
        idx_mask = np.where(tp["test_bat_seq"] == exact_win["battery_id"])[0]
        g_idx = int(idx_mask[exact_win["window_index"]])
        seq_input = tp["X_te_seq"][g_idx : g_idx + 1]
        tab_input = tp["X_te_2d"][g_idx : g_idx + 1]
        actual_rul = float(tp["y_true"][g_idx])
        idx_map = {n: i for i, n in enumerate(meta["scaler_features"])}
        for i, cname in enumerate(meta["consensus_features"]):
            si = idx_map[cname]
            unscaled_15[cname] = float(tab_input[0, i]) * meta["scaler_scale"][si] + meta["scaler_mean"][si]
    else:
        seq_input = np.repeat(consensus_scaled[None, None, :], 8, axis=1)
        tab_input = consensus_scaled[None, :]
        actual_rul = None

    pred_bilstm = predict_bilstm(seq_input, bundle["weights"])
    pred_tree = float(np.clip(bundle["hgbr"].predict(tab_input)[0], 0.0, 1200.0))
    soh_pct = float(np.clip((pred_bilstm / MAX_RUL_REFERENCE) * 100.0, 0.0, 100.0))

    with col_out:
        st.subheader("Step C: Real-Time Prediction & Health Diagnostics")
        if soh_pct >= 60.0:
            st.success(f"🟢 **Healthy — Normal Operation** ({soh_pct:.1f}% life remaining)")
        elif soh_pct >= 25.0:
            st.warning(f"🟡 **Moderate Aging — Monitor Closely** ({soh_pct:.1f}% life remaining)")
        else:
            st.error(f"🔴 **Critical EOL Zone — Maintenance Required** ({soh_pct:.1f}% life remaining)")

        gauge_fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=round(pred_bilstm, 1),
                number={"suffix": " cyc", "font": {"size": 36, "color": "#0f172a"}},
                title={"text": "Champion Bi-LSTM Predicted RUL", "font": {"size": 15, "color": "#475569"}},
                gauge={
                    "axis": {"range": [0, 1150]},
                    "bar": {"color": "#0d9488"},
                    "steps": [
                        {"range": [0, 280], "color": "#fee2e2"},
                        {"range": [280, 670], "color": "#fef3c7"},
                        {"range": [670, 1150], "color": "#ccfbf1"},
                    ],
                },
            )
        )
        gauge_fig.update_layout(height=250, margin=dict(l=20, r=20, t=45, b=10))
        st.plotly_chart(gauge_fig, use_container_width=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Bi-LSTM (cyc)", f"{pred_bilstm:.1f}")
        m2.metric("HistGBDT (cyc)", f"{pred_tree:.1f}")
        if actual_rul is not None:
            m3.metric("True RUL (cyc)", f"{actual_rul:.1f}", delta=f"{pred_bilstm - actual_rul:+.1f}")
        else:
            m3.metric("Volt Range", f"{ratios['Voltage_Range_V']:.3f} V")

        st.markdown("**All 15 Active Consensus Features Fed Into Models**")
        shap_map = dict(zip(bundle["shap_df"]["Feature"], bundle["shap_df"]["Mean |SHAP| (Cycles)"]))
        rows_15 = []
        for i, cname in enumerate(meta["consensus_features"]):
            rows_15.append({
                "#": i + 1,
                "Consensus Feature": cname,
                "Family": feature_family(cname),
                "Physical Value": round(unscaled_15[cname], 3),
                "Scaled z-Score": round(float(tab_input[0, i]), 2),
                "SHAP Impact (cyc)": round(float(shap_map.get(cname, 0.0)), 2),
            })
        st.dataframe(pd.DataFrame(rows_15), use_container_width=True, hide_index=True, height=295)

# ==================== TAB 2: UNSEEN BATTERY TRACKER ====================
with tab2:
    st.subheader("Unseen Test Battery Degradation Tracking (Cells 9 & 13)")
    c_sel, c_info = st.columns([1, 2])
    with c_sel:
        bat_id = st.radio("Select Unseen Test Battery", [9, 13], horizontal=True)

    tp = bundle["test_preds"]
    mask = tp["test_bat_seq"] == bat_id
    y_bat = tp["y_true"][mask]
    bi_bat = tp["pred_bilstm"][mask]
    lgb_bat = tp["pred_lgbm"][mask]
    tel_df = bundle["telemetry"][bat_id]

    rmse_bat = float(np.sqrt(np.mean((y_bat - bi_bat) ** 2)))
    mae_bat = float(np.mean(np.abs(y_bat - bi_bat)))
    with c_info:
        k1, k2, k3 = st.columns(3)
        k1.metric(f"Battery {bat_id} Windows", f"{len(y_bat):,}")
        k2.metric("Bi-LSTM RMSE", f"{rmse_bat:.2f} cycles")
        k3.metric("Bi-LSTM MAE", f"{mae_bat:.2f} cycles")

    fig_trace = go.Figure()
    cycles_x = tel_df["Cycle_Index"].values
    fig_trace.add_trace(go.Scatter(x=cycles_x, y=y_bat, name="Actual RUL", line=dict(color="#0f172a", width=2.8)))
    fig_trace.add_trace(go.Scatter(x=cycles_x, y=bi_bat, name="Bi-LSTM Predicted", line=dict(color="#0d9488", width=2.3, dash="dash")))
    fig_trace.add_trace(go.Scatter(x=cycles_x, y=lgb_bat, name="LightGBM Predicted", line=dict(color="#d97706", width=1.6, dash="dot")))
    fig_trace.update_layout(
        title=f"Remaining Useful Life Curve — Unseen Test Battery {bat_id}",
        xaxis_title="Cycle Index",
        yaxis_title="Remaining Useful Life (Cycles)",
        hovermode="x unified",
        height=400,
    )
    st.plotly_chart(fig_trace, use_container_width=True)

    w_idx = st.slider("Inspect Specific Cycle Window", 0, len(y_bat) - 1, len(y_bat) // 2)
    row_tel = tel_df.iloc[w_idx]
    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("Cycle Index", int(row_tel["Cycle_Index"]))
    sc2.metric("Actual RUL", f"{y_bat[w_idx]:.1f} cyc")
    sc3.metric("Bi-LSTM Pred", f"{bi_bat[w_idx]:.1f} cyc")
    sc4.metric("LightGBM Pred", f"{lgb_bat[w_idx]:.1f} cyc")

    if st.button(f"Load Battery {bat_id} Cycle {int(row_tel['Cycle_Index'])} into Live Predictor"):
        st.session_state["sensor_vals"] = {
            "discharge_time": float(row_tel["Discharge Time (s)"]),
            "decrement_36_34": float(row_tel["Decrement 3.6-3.4V (s)"]),
            "max_voltage_dischar": float(row_tel["Max. Voltage Dischar. (V)"]),
            "min_voltage_charg": float(row_tel["Min. Voltage Charg. (V)"]),
            "time_at_415v": float(row_tel["Time at 4.15V (s)"]),
            "time_constant_current": float(row_tel["Time constant current (s)"]),
            "charging_time": float(row_tel["Charging time (s)"]),
            "history_offset_pct": 0.0,
            "discharge_jitter": 20.0,
        }
        st.session_state["exact_window"] = {"battery_id": bat_id, "window_index": w_idx}
        st.success(f"Loaded Battery {bat_id} Cycle {int(row_tel['Cycle_Index'])}! Switch to Tab 1 to view full 15-feature prediction.")

# ==================== TAB 3: 15-MODEL LEADERBOARD ====================
with tab3:
    st.markdown(
        """
        <div class="callout-box">
          <strong>What RMSE Means:</strong> RMSE is in <strong>battery cycles</strong> (0–1,113 cycles), <strong>NOT %</strong>!
          Champion <strong>Bi-LSTM</strong> gets <code>RMSE = 23.58 cycles</code> = <strong><code>2.13%</code> NRMSE error (<code>97.87%</code> Accuracy)</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    lb_df = bundle["leaderboard"].copy()
    p_filter = st.multiselect(
        "Filter by Paradigm",
        options=["Deep Learning", "Hybrid ML+DL", "Traditional ML"],
        default=["Deep Learning", "Hybrid ML+DL", "Traditional ML"],
    )
    filtered = lb_df[lb_df["Paradigm"].isin(p_filter)]

    fig_lb = px.bar(
        filtered.sort_values("RMSE", ascending=True),
        x="RMSE",
        y="Model Name",
        color="Paradigm",
        orientation="h",
        text="RMSE",
        color_discrete_map={
            "Deep Learning": "#ea580c",
            "Hybrid ML+DL": "#0d9488",
            "Traditional ML": "#0284c7",
        },
        title="Test RMSE Comparison (Cycles — Lower is Better)",
    )
    fig_lb.update_traces(texttemplate="%{text:.2f} cyc", textposition="outside")
    fig_lb.update_layout(yaxis=dict(autorange="reversed"), height=500)
    st.plotly_chart(fig_lb, use_container_width=True)

    st.dataframe(filtered, use_container_width=True, hide_index=True)

# ==================== TAB 4: WHY 7 -> 15 FEATURES & SHAP ====================
with tab4:
    st.subheader("How 7 Raw Sensors Become 23 Engineered -> 15 Trained Model Features")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("1. Raw Sensors", "7 Channels", "Measured per cycle")
    s2.metric("2. Engineered Features", "23 Total", "4 ratios + 12 rolling stats")
    s3.metric("3. Feature Selectors", "4 Methods", "PCA(5), MI, RFE, RF+Lasso")
    s4.metric("4. Final Model Input", "15 Features", "8 redundant dropped")

    c_kept, c_drop = st.columns(2, gap="large")
    kept_list = meta["consensus_features"]
    dropped_list = [f for f in meta["scaler_features"] if f not in kept_list]
    with c_kept:
        st.success(f"**Kept Top 15 Trained Features ({len(kept_list)})**")
        st.dataframe(
            pd.DataFrame({"#": range(1, len(kept_list) + 1), "Feature": kept_list, "Category": [feature_family(f) for f in kept_list]}),
            use_container_width=True,
            hide_index=True,
        )
    with c_drop:
        st.warning(f"**Dropped 8 Redundant Features ({len(dropped_list)})**")
        st.caption("Dropped during Notebook 1 Feature Selection because smoothed rolling versions or ratios already captured their signal better.")
        st.dataframe(
            pd.DataFrame({"#": range(1, len(dropped_list) + 1), "Dropped Feature": dropped_list, "Category": [feature_family(f) for f in dropped_list]}),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    st.subheader("Global Physical Drivers (SHAP TreeExplainer on LightGBM)")
    fig_shap = px.bar(
        bundle["shap_df"].sort_values("Mean |SHAP| (Cycles)", ascending=True),
        x="Mean |SHAP| (Cycles)",
        y="Feature",
        orientation="h",
        color="Mean |SHAP| (Cycles)",
        color_continuous_scale="Tealgrn",
        title="Average Feature Impact on Predicted RUL (All 15 Consensus Features)",
    )
    fig_shap.update_layout(height=520, coloraxis_showscale=False)
    st.plotly_chart(fig_shap, use_container_width=True)
