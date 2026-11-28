"""EV Battery Predictive Maintenance & RUL Prediction — FastAPI Backend."""

import os
import json
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "processed_data"
FRONTEND_DIR = BASE_DIR / "frontend"

RAW_SENSORS = [
    "Discharge Time (s)",
    "Decrement 3.6-3.4V (s)",
    "Max. Voltage Dischar. (V)",
    "Min. Voltage Charg. (V)",
    "Time at 4.15V (s)",
    "Time constant current (s)",
    "Charging time (s)",
]

MAX_RUL_REFERENCE = 1113.0


class NetBiLSTM(nn.Module):
    """Bidirectional 2-layer LSTM regressor matching Notebook 2 architecture."""

    def __init__(self, in_f: int = 15, hidden: int = 32, drop: float = 0.2):
        super().__init__()
        self.rnn = nn.LSTM(
            in_f, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=drop
        )
        self.btnk = nn.Sequential(nn.Linear(hidden * 2, 32), nn.ReLU())
        self.head = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(self.btnk(out[:, -1, :])).squeeze(-1)


class SensorInput(BaseModel):
    """Prediction payload supporting 7 raw sensors + trend dynamics OR direct 15 consensus values."""

    discharge_time: float = Field(..., ge=0.0, le=10000.0)
    decrement_36_34: float = Field(..., ge=-500.0, le=5000.0)
    max_voltage_dischar: float = Field(..., ge=2.5, le=4.5)
    min_voltage_charg: float = Field(..., ge=2.5, le=4.5)
    time_at_415v: float = Field(..., ge=-500.0, le=15000.0)
    time_constant_current: float = Field(..., ge=0.0, le=15000.0)
    charging_time: float = Field(..., ge=100.0, le=20000.0)
    # Multi-cycle trend parameters representing the battery's recent 15-cycle aging history
    history_offset_pct: float = Field(0.0, ge=-15.0, le=15.0)
    voltage_jitter: float = Field(0.008, ge=0.0, le=0.2)
    discharge_jitter: float = Field(22.0, ge=0.0, le=300.0)
    direct_15: dict[str, float] | None = None
    window_index: int | None = None
    battery_id: int | None = None


def _compute_train_iqr_bounds() -> dict[str, tuple[float, float]]:
    """Compute exact 1.5*IQR clipping bounds from Training batteries only."""
    df = pd.read_csv(BASE_DIR / "Battery_RUL.csv")
    df["Battery_ID"] = (df["Cycle_Index"].diff() < 0).cumsum() + 1
    train_df = df[df["Battery_ID"].isin([1, 2, 3, 4, 5, 6, 7, 8, 11, 14])]
    bounds = {}
    for col in RAW_SENSORS:
        q1, q3 = float(train_df[col].quantile(0.25)), float(train_df[col].quantile(0.75))
        iqr = q3 - q1
        bounds[col] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    return bounds


def _build_test_battery_telemetry() -> dict[int, list[dict]]:
    """Extract raw aligned sensor telemetry for unseen Test Batteries 9 & 13."""
    df = pd.read_csv(BASE_DIR / "Battery_RUL.csv")
    df["Battery_ID"] = (df["Cycle_Index"].diff() < 0).cumsum() + 1
    df = df.ffill().bfill().drop_duplicates().reset_index(drop=True)
    test_raw = {}
    for bid in (9, 13):
        sub = df[df["Battery_ID"] == bid].reset_index(drop=True)
        sub_aligned = sub.iloc[7:].reset_index(drop=True)
        test_raw[bid] = sub_aligned.to_dict(orient="records")
    return test_raw


def _load_artifacts() -> dict:
    """Load trained Bi-LSTM, LightGBM, scalers, leaderboard, SHAP, and test traces."""
    scaler = joblib.load(DATA_DIR / "scaler.joblib")
    lgbm_model = joblib.load(DATA_DIR / "lightgbm_model.joblib")

    with open(DATA_DIR / "consensus_features.json", "r", encoding="utf-8") as f:
        consensus_info = json.load(f)
    with open(DATA_DIR / "leaderboard_results.json", "r", encoding="utf-8") as f:
        leaderboard = json.load(f)
    with open(DATA_DIR / "shap_importance.json", "r", encoding="utf-8") as f:
        shap_importance = json.load(f)

    ckpt = torch.load(DATA_DIR / "bilstm_champion.pt", map_location="cpu", weights_only=True)
    bilstm = NetBiLSTM(ckpt["n_features"], ckpt["hidden"], ckpt["dropout"])
    bilstm.load_state_dict(ckpt["state_dict"])
    bilstm.eval()

    preds_npz = np.load(DATA_DIR / "test_predictions.npz")
    scaler_features = list(scaler.feature_names_in_)
    scale_idx = {name: i for i, name in enumerate(scaler_features)}

    consensus_meta = []
    for name in consensus_info["consensus_features"]:
        idx = scale_idx[name]
        family = "Rolling 15-Cycle" if "_Mean15" in name else (
            "Rolling 5-Cycle" if ("_Mean5" in name or "_Std5" in name) else (
                "Derived Ratio" if name == "Voltage_Range_V" else "Raw Sensor"
            )
        )
        consensus_meta.append({
            "name": name,
            "family": family,
            "mean": round(float(scaler.mean_[idx]), 4),
            "std": round(float(scaler.scale_[idx]), 4),
        })

    return {
        "scaler": scaler,
        "scaler_features": scaler_features,
        "scale_idx": scale_idx,
        "consensus_features": consensus_info["consensus_features"],
        "consensus_meta": consensus_meta,
        "pca_components": consensus_info["pca_components"],
        "lgbm": lgbm_model,
        "bilstm": bilstm,
        "y_mean": float(ckpt["y_mean"]),
        "y_std": float(ckpt["y_std"]),
        "time_steps": int(ckpt["time_steps"]),
        "leaderboard": leaderboard,
        "shap_importance": shap_importance,
        "iqr_bounds": _compute_train_iqr_bounds(),
        "test_npz": {k: preds_npz[k] for k in preds_npz.files},
        "test_telemetry": _build_test_battery_telemetry(),
    }


STATE: dict = {}
app = FastAPI(title="EV Battery RUL Predictive Maintenance API", version="2.0.0")
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def get_state() -> dict:
    """Lazy-load model artifacts on first request so server boots rapidly."""
    if not STATE:
        STATE.update(_load_artifacts())
    return STATE


def _feature_family(name: str) -> str:
    if "_Mean15" in name:
        return "Rolling 15-Cycle Trend"
    if "_Mean5" in name or "_Std5" in name:
        return "Rolling 5-Cycle Stat"
    if name in ("Voltage_Range_V", "Discharge_Charge_Ratio", "CC_Fraction", "High_V_Fraction"):
        return "Engineered Ratio"
    return "Raw Sensor"


def _compute_features_from_sensors(payload: SensorInput, st: dict) -> tuple[np.ndarray, dict[str, float], dict[str, float]]:
    """Expand 7 raw channels -> 23 NB1 features -> Top 15 consensus values (unscaled & scaled)."""
    raw_map = {
        "Discharge Time (s)": payload.discharge_time,
        "Decrement 3.6-3.4V (s)": payload.decrement_36_34,
        "Max. Voltage Dischar. (V)": payload.max_voltage_dischar,
        "Min. Voltage Charg. (V)": payload.min_voltage_charg,
        "Time at 4.15V (s)": payload.time_at_415v,
        "Time constant current (s)": payload.time_constant_current,
        "Charging time (s)": payload.charging_time,
    }
    clipped = {k: float(np.clip(v, *st["iqr_bounds"][k])) for k, v in raw_map.items()}

    v_range = clipped["Max. Voltage Dischar. (V)"] - clipped["Min. Voltage Charg. (V)"]
    dc_ratio = clipped["Discharge Time (s)"] / (clipped["Charging time (s)"] + 1e-3)
    cc_frac = clipped["Time constant current (s)"] / (clipped["Charging time (s)"] + 1e-3)
    hv_frac = clipped["Time at 4.15V (s)"] / (clipped["Charging time (s)"] + 1e-3)

    drift15 = 1.0 + (payload.history_offset_pct / 100.0)
    drift5 = 1.0 + (payload.history_offset_pct * 0.35 / 100.0)

    full_row = {
        **clipped,
        "Voltage_Range_V": v_range,
        "Discharge_Charge_Ratio": dc_ratio,
        "CC_Fraction": cc_frac,
        "High_V_Fraction": hv_frac,
    }
    for rcol in ["Discharge Time (s)", "Decrement 3.6-3.4V (s)", "Max. Voltage Dischar. (V)", "Time at 4.15V (s)"]:
        full_row[f"{rcol}_Mean5"] = clipped[rcol] * drift5
        full_row[f"{rcol}_Mean15"] = clipped[rcol] * drift15
        if rcol == "Max. Voltage Dischar. (V)":
            full_row[f"{rcol}_Std5"] = payload.voltage_jitter
        elif rcol == "Discharge Time (s)":
            full_row[f"{rcol}_Std5"] = payload.discharge_jitter
        else:
            full_row[f"{rcol}_Std5"] = abs(clipped[rcol]) * 0.015

    # Allow direct user overrides on any of the 15 consensus features in Advanced mode
    if payload.direct_15:
        for fname, fval in payload.direct_15.items():
            if fname in full_row:
                full_row[fname] = float(fval)

    ordered_df = pd.DataFrame([[full_row[c] for c in st["scaler_features"]]], columns=st["scaler_features"])
    scaled_23 = st["scaler"].transform(ordered_df)[0]
    scaled_map = dict(zip(st["scaler_features"], scaled_23))

    consensus_scaled = np.array([scaled_map[c] for c in st["consensus_features"]], dtype=np.float32)
    consensus_unscaled = {c: round(float(full_row[c]), 3) for c in st["consensus_features"]}

    ratios = {
        "Voltage_Range_V": round(v_range, 3),
        "Discharge_Charge_Ratio": round(dc_ratio, 3),
        "CC_Fraction": round(cc_frac, 3),
        "High_V_Fraction": round(hv_frac, 3),
    }
    return consensus_scaled, consensus_unscaled, ratios


@app.get("/")
def serve_home():
    """Serve the interactive EV Battery RUL dashboard."""
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/overview")
def api_overview():
    """Return dataset stats, 15-feature metadata, leaderboard, SHAP importances, and presets."""
    st = get_state()
    presets = [
        {
            "id": "healthy",
            "label": "Healthy Cell (~1,056 Cycles)",
            "description": "Early-life cycle from unseen Battery 9 with strong discharge & CV capacity.",
            "sensors": {
                "discharge_time": 2192.19,
                "decrement_36_34": 813.59,
                "max_voltage_dischar": 4.041,
                "min_voltage_charg": 3.390,
                "time_at_415v": 5013.41,
                "time_constant_current": 5993.41,
                "charging_time": 9179.09,
                "history_offset_pct": 1.0,
                "voltage_jitter": 0.005,
                "discharge_jitter": 18.0,
            },
        },
        {
            "id": "midlife",
            "label": "Mid-Life Cell (~546 Cycles)",
            "description": "Mid-degradation cycle from unseen Battery 9 showing ~50% fade.",
            "sensors": {
                "discharge_time": 1534.00,
                "decrement_36_34": 446.14,
                "max_voltage_dischar": 3.907,
                "min_voltage_charg": 3.549,
                "time_at_415v": 2858.31,
                "time_constant_current": 3716.31,
                "charging_time": 8406.12,
                "history_offset_pct": 1.5,
                "voltage_jitter": 0.009,
                "discharge_jitter": 24.0,
            },
        },
        {
            "id": "eol",
            "label": "End-of-Life Warning (~58 Cycles)",
            "description": "Late-stage cycle from unseen Battery 9 requiring maintenance planning.",
            "sensors": {
                "discharge_time": 885.41,
                "decrement_36_34": 228.25,
                "max_voltage_dischar": 3.799,
                "min_voltage_charg": 3.706,
                "time_at_415v": 1172.34,
                "time_constant_current": 1736.34,
                "charging_time": 7304.00,
                "history_offset_pct": 2.5,
                "voltage_jitter": 0.015,
                "discharge_jitter": 30.0,
            },
        },
    ]
    return {
        "dataset": {
            "name": "HNEI 18650 NMC-LCO Battery Dataset",
            "total_rows": 15064,
            "num_batteries": 14,
            "raw_sensor_count": len(RAW_SENSORS),
            "train_rows": 10757,
            "val_rows": 2156,
            "test_rows": 2151,
            "test_windows": int(len(st["test_npz"]["y_true"])),
            "engineered_features": len(st["scaler_features"]),
            "consensus_features": st["consensus_features"],
            "consensus_meta": st["consensus_meta"],
            "pca_components": st["pca_components"],
        },
        "leaderboard": st["leaderboard"],
        "shap_importance": st["shap_importance"],
        "presets": presets,
    }


@app.get("/api/battery-trace/{battery_id}")
def api_battery_trace(battery_id: int):
    """Return actual vs. predicted RUL curve and raw telemetry for unseen Test Battery 9 or 13."""
    if battery_id not in (9, 13):
        raise HTTPException(status_code=404, detail="Only unseen test batteries 9 and 13 are available.")
    st = get_state()
    npz = st["test_npz"]
    mask = npz["test_bat_seq"] == battery_id
    y_true = npz["y_true"][mask].tolist()
    pred_bi = npz["pred_bilstm"][mask].tolist()
    pred_lgb = npz["pred_lgbm"][mask].tolist()
    pred_grulgb = npz["pred_gru_lgbm"][mask].tolist()

    bi_err = np.array(y_true) - np.array(pred_bi)
    lgb_err = np.array(y_true) - np.array(pred_lgb)

    return {
        "battery_id": battery_id,
        "count": len(y_true),
        "rmse_bilstm": round(float(np.sqrt(np.mean(bi_err ** 2))), 2),
        "mae_bilstm": round(float(np.mean(np.abs(bi_err))), 2),
        "rmse_lgbm": round(float(np.sqrt(np.mean(lgb_err ** 2))), 2),
        "y_true": [round(float(v), 1) for v in y_true],
        "pred_bilstm": [round(float(v), 1) for v in pred_bi],
        "pred_lgbm": [round(float(v), 1) for v in pred_lgb],
        "pred_gru_lgbm": [round(float(v), 1) for v in pred_grulgb],
        "telemetry": st["test_telemetry"][battery_id],
    }


@app.post("/api/predict")
def api_predict(payload: SensorInput):
    """Run real Bi-LSTM and LightGBM inference and return all 15 active feature values."""
    st = get_state()
    consensus_scaled, consensus_unscaled, ratios = _compute_features_from_sensors(payload, st)

    used_exact_window = False
    actual_rul = None
    if payload.battery_id in (9, 13) and payload.window_index is not None:
        npz = st["test_npz"]
        mask = np.where(npz["test_bat_seq"] == payload.battery_id)[0]
        if 0 <= payload.window_index < len(mask):
            idx = int(mask[payload.window_index])
            seq_input = npz["X_te_seq"][idx : idx + 1]
            tab_input = npz["X_te_2d"][idx : idx + 1]
            actual_rul = float(npz["y_true"][idx])
            used_exact_window = True
            # Recover exact unscaled 15 consensus values from the exact window row
            for i, cname in enumerate(st["consensus_features"]):
                s_idx = st["scale_idx"][cname]
                raw_v = float(tab_input[0, i]) * float(st["scaler"].scale_[s_idx]) + float(st["scaler"].mean_[s_idx])
                consensus_unscaled[cname] = round(raw_v, 3)
        else:
            seq_input = np.repeat(consensus_scaled[None, None, :], st["time_steps"], axis=1)
            tab_input = consensus_scaled[None, :]
    else:
        seq_input = np.repeat(consensus_scaled[None, None, :], st["time_steps"], axis=1)
        tab_input = consensus_scaled[None, :]

    with torch.no_grad():
        raw_bi = float(st["bilstm"](torch.from_numpy(seq_input)).item())
        rul_bilstm = float(np.clip(raw_bi * st["y_std"] + st["y_mean"], 0.0, 1200.0))

    rul_lgbm = float(np.clip(st["lgbm"].predict(tab_input)[0], 0.0, 1200.0))

    soh_pct = float(np.clip((rul_bilstm / MAX_RUL_REFERENCE) * 100.0, 0.0, 100.0))
    if soh_pct >= 60.0:
        status, badge = "Healthy — Normal Operation", "healthy"
        advice = "Battery pack operates near nominal capacity; continue standard BMS monitoring."
    elif soh_pct >= 25.0:
        status, badge = "Moderate Aging — Monitor Closely", "warning"
        advice = "Noticeable capacity fade observed; schedule routine state-of-health inspection."
    else:
        status, badge = "Critical EOL Zone — Maintenance Required", "critical"
        advice = "Approaching end-of-life (<25% RUL remaining); plan battery servicing or replacement."

    shap_map = {row["Feature"]: float(row["Mean |SHAP| (Cycles)"]) for row in st["shap_importance"]}
    vec_1d = tab_input[0]
    active_15_features = []
    for name, z_val in zip(st["consensus_features"], vec_1d):
        w = shap_map.get(name, 1.0)
        active_15_features.append({
            "feature": name,
            "family": _feature_family(name),
            "value": consensus_unscaled[name],
            "z_score": round(float(z_val), 2),
            "importance": round(w, 2),
            "weighted_signal": round(abs(float(z_val)) * w, 2),
        })

    top_drivers = sorted(active_15_features, key=lambda d: d["weighted_signal"], reverse=True)[:5]

    return {
        "rul_bilstm": round(rul_bilstm, 1),
        "rul_lgbm": round(rul_lgbm, 1),
        "actual_rul": round(actual_rul, 1) if actual_rul is not None else None,
        "used_exact_window": used_exact_window,
        "soh_percent": round(soh_pct, 1),
        "status": status,
        "badge": badge,
        "advice": advice,
        "derived_ratios": ratios,
        "top_drivers": top_drivers,
        "active_15_features": active_15_features,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
