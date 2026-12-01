import os
import sys

# Suppress protobuf version mismatch between protobuf runtime and tensorflow gencode
os.environ["TEMPORARILY_DISABLE_PROTOBUF_VERSION_CHECK"] = "true"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, Dict, Any, List

# Internal modules
from src.data.load_data import load_fd001
from src.data.preprocess import extract_healthy, scale_data
from src.models.train import train_ae
from src.models.test import test_model
from src.evidence.failure_evidence import compute_failure_evidence
from src.prognostics.rul_estimator import estimate_rul
from src.quantum.quantum_degradation import quantum_degradation_index
from src.config.settings import SELECTED_SENSORS, DOMAIN_SHIFT_THRESHOLD
from src.utils.metrics import compute_threshold, persistence_ratio
from src.domain.domain_analyzer import domain_shift_score
from src.domain.domain_unlock import final_decision
from src.data.windowing import sliding_window
from src.health.health_index import compute_health_index
from src.health.safety_level import safety_level_from_hi
from src.failure_modes.mode_discovery import discover_failure_modes
from src.explain.xai import sensor_contribution, temporal_degradation_score
from src.explain.llm_explainer import (
    get_available_ollama_models,
    query_ollama,
    llm_explanation
)

# Initialize FastAPI App
app = FastAPI(
    title="OC-AEFP-X Diagnostic Station",
    description="One-Class AutoEncoder Failure Prognostics + GenAI Diagnostic Copilot",
    version="2.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SENSOR_LABELS = {
    's2': 'Total Temp at LPC Outlet (T24)',
    's3': 'Total Temp at HPC Outlet (T30)',
    's4': 'Total Temp at LPT Outlet (T50)',
    's7': 'Total Pressure at HPC Outlet (P30)',
    's8': 'Physical Fan Speed (Nf)',
    's9': 'Physical Core Speed (Nc)',
    's11': 'Static Pressure at HPC Outlet (Ps30)',
    's12': 'Fuel Flow to Ps30 Ratio (phi)',
    's13': 'Corrected Fan Speed (NRf)',
    's14': 'Corrected Core Speed (NRc)',
    's15': 'Bypass Ratio (BPR)',
    's17': 'Bleed Enthalpy (ht)'
}

# In-memory global state
STATE: Dict[str, Any] = {
    "train_df": None,
    "test_df": None,
    "model": None,
    "scaler": None,
    "threshold": None,
    "fei_train": None,
    "X_train": None,
    "available_units": [],
    "available_models": []
}

def initialize_system():
    if STATE["model"] is not None:
        return
    print("[INIT] Loading datasets and training One-Class Autoencoder...")
    train_df = load_fd001("data/raw/train_FD001.txt")
    test_df = load_fd001("data/raw/test_FD001.txt")
    healthy_df = extract_healthy(train_df)
    X_train, scaler = scale_data(healthy_df)
    model = train_ae(X_train)
    
    recon_train = model.predict(X_train, verbose=0)
    train_errors = np.mean((X_train - recon_train) ** 2, axis=1)
    threshold = float(compute_threshold(train_errors))
    fei_train = compute_failure_evidence(train_errors)

    STATE["train_df"] = train_df
    STATE["test_df"] = test_df
    STATE["model"] = model
    STATE["scaler"] = scaler
    STATE["threshold"] = threshold
    STATE["fei_train"] = fei_train
    STATE["X_train"] = X_train
    STATE["available_units"] = sorted([int(u) for u in test_df['id'].unique().tolist()])
    STATE["available_models"] = get_available_ollama_models()
    print(f"[INIT] System ready. Threshold: {threshold:.6f}. Units: {len(STATE['available_units'])}.")

@app.on_event("startup")
def on_startup():
    initialize_system()

# Models for Requests
class MemoRequest(BaseModel):
    unit_id: int
    model_name: Optional[str] = "qwen3:8b"
    decision: str
    top_sensors: List[str]
    trend: float
    acceleration: float

class ChatRequest(BaseModel):
    unit_id: int
    model_name: Optional[str] = "qwen3:8b"
    message: str
    context: Dict[str, Any]

# API Endpoints
@app.get("/api/status")
def get_status():
    return {
        "status": "online",
        "threshold": STATE["threshold"],
        "total_units": len(STATE["available_units"]),
        "models": STATE["available_models"]
    }

@app.get("/api/units")
def get_units():
    return {"units": STATE["available_units"]}

@app.get("/api/engine/{unit_id}")
def get_engine_diagnostics(unit_id: int):
    initialize_system()
    test_df = STATE["test_df"]
    unit_df = test_df[test_df['id'] == unit_id].copy()
    if unit_df.empty:
        raise HTTPException(status_code=404, detail=f"Engine unit {unit_id} not found")

    cycles = unit_df['cycle'].tolist()
    total_cycles = int(max(cycles))
    model = STATE["model"]
    scaler = STATE["scaler"]
    threshold = STATE["threshold"]
    X_train = STATE["X_train"]
    fei_train = STATE["fei_train"]

    # Calculate reconstruction errors across all cycles
    unit_errors = test_model(
        model=model,
        scaler=scaler,
        df=unit_df,
        sensors=SELECTED_SENSORS
    )
    unit_errors_list = [float(e) for e in unit_errors[:len(cycles)]]

    # Late stage evaluation (> 70% of life or cycle > 130)
    cutoff = max(1, int(total_cycles * 0.70))
    late_df = unit_df[unit_df['cycle'] >= cutoff]
    if len(late_df) < 5:
        late_df = unit_df

    late_errors = test_model(
        model=model,
        scaler=scaler,
        df=late_df,
        sensors=SELECTED_SENSORS
    )

    smooth_window = min(10, max(2, len(late_errors)))
    late_errors_smoothed = np.convolve(
        late_errors, np.ones(smooth_window) / smooth_window, mode="valid"
    )

    # Domain shift check
    X_test_scaled = scaler.transform(unit_df[SELECTED_SENSORS])
    shift_score = float(domain_shift_score(X_train, X_test_scaled))

    # Overall decision
    sys_decision = final_decision(
        error=np.mean(unit_errors),
        fei=np.mean(fei_train),
        threshold=threshold,
        shift_score=shift_score,
        shift_th=DOMAIN_SHIFT_THRESHOLD
    )

    # Quantum Degradation Index
    X_train_windowed = sliding_window(X_train[:1500])
    qdi_info = quantum_degradation_index(X_train_windowed)
    qdi_value = float(qdi_info["qdi"])

    # RUL Estimation
    rul_info = estimate_rul(late_errors, threshold)

    # Health Index & Persistence
    p_ratio = float(persistence_ratio(late_errors_smoothed, threshold))
    late_fei = compute_failure_evidence(late_errors_smoothed)
    HI = compute_health_index(
        recon_error=late_errors_smoothed,
        fei=late_fei,
        persistence=[p_ratio],
        qdi=[qdi_value]
    )
    avg_hi = float(HI.mean())
    safety = safety_level_from_hi(avg_hi)

    # Health state
    if p_ratio > 0.30:
        late_state = "FAILURE_ALERT"
    elif p_ratio > 0.15:
        late_state = "EARLY_WARNING"
    else:
        late_state = "NORMAL"

    # XAI Feature Contributions
    recon_train = model.predict(X_train[:2000], verbose=0)
    xai_scores_dict = sensor_contribution(X_train[:2000], recon_train, SELECTED_SENSORS)
    sorted_xai = sorted(xai_scores_dict.items(), key=lambda x: x[1], reverse=True)
    
    top_xai_list = [
        {
            "sensor": s,
            "label": SENSOR_LABELS.get(s, s),
            "score": round(float(val), 5)
        }
        for s, val in sorted_xai
    ]

    temp_xai = temporal_degradation_score(late_errors)
    failure_modes_raw = discover_failure_modes(xai_scores_dict)
    failure_modes_formatted = [
        {"mode": f"Mode {k}", "sensors": v}
        for k, v in failure_modes_raw.items()
    ]

    # Telemetry time-series for top 4 sensors
    top4_sensor_keys = [s[0] for s in sorted_xai[:4]]
    sensor_series = {}
    for s in top4_sensor_keys:
        sensor_series[s] = {
            "label": SENSOR_LABELS.get(s, s),
            "values": [float(v) for v in unit_df[s].tolist()]
        }

    return {
        "unit_id": unit_id,
        "total_cycles": total_cycles,
        "cycles": cycles,
        "reconstruction_errors": unit_errors_list,
        "threshold": threshold,
        "decision": late_state,
        "system_decision": sys_decision,
        "health_index": round(avg_hi, 4),
        "safety_level": safety,
        "rul": int(rul_info["rul"]),
        "rul_confidence": round(float(rul_info["confidence"]), 2),
        "rul_rate": round(float(rul_info["rate"]), 6),
        "qdi": round(qdi_value, 4),
        "qdi_entropy": round(float(qdi_info["entropy"]), 4),
        "qdi_coherence": round(float(qdi_info["coherence"]), 4),
        "persistence_ratio": round(p_ratio, 4),
        "domain_shift": round(shift_score, 4),
        "temporal_trend": round(float(temp_xai.get("trend", 0)), 6),
        "temporal_acceleration": round(float(temp_xai.get("acceleration", 0)), 6),
        "xai_sensors": top_xai_list,
        "failure_modes": failure_modes_formatted,
        "sensor_series": sensor_series
    }

@app.post("/api/generate-memo")
def generate_memo(req: MemoRequest):
    top_sensor_str = ", ".join(req.top_sensors[:3])
    prompt = f"""
You are an Aerospace Turbine Diagnostic Specialist.
A critical anomaly detection report has been computed for Turbofan Engine Unit #{req.unit_id}:

- Health State Decision: {req.decision}
- Dominant Deviating Sensors: {top_sensor_str}
- Temporal Degradation Trend: {req.trend:.6f}
- Acceleration: {req.acceleration:.6f}

Provide a structured, authoritative engineering memo in 4 concise sections:
1. Operational Risk Assessment (Criticality & timeline)
2. Suspected Subsystem Degradation (e.g. HPC, HPT, fan, or bearings based on sensor signals)
3. Immediate Grounding / Action Advisory
4. Recommended Non-Destructive Inspection (NDI) or Component Replacement.
"""
    response = query_ollama(prompt, model=req.model_name or "qwen3:8b")
    if not response:
        response = (
            f"### Executive Diagnostic Memo for Turbofan Unit #{req.unit_id}\n\n"
            f"**1. Operational Risk Assessment:** System decision is `{req.decision}`. Rapid divergence indicates imminent subsystem degradation.\n\n"
            f"**2. Suspected Subsystems:** Deviations in `{top_sensor_str}` suggest thermal fatigue and core compressor/turbine aerodynamic imbalance.\n\n"
            f"**3. Grounding Advisory:** Immediate inspection required. Do not dispatch for extended over-water or ETOPS flights.\n\n"
            f"**4. Recommended Action:** Schedule borescope examination of High-Pressure Turbine (HPT) stage-1 nozzles and rotor blades."
        )
    return {"memo": response, "model": req.model_name}

@app.post("/api/chat")
def chat_copilot(req: ChatRequest):
    ctx = req.context
    system_context = f"""
You are an expert Aerospace Turbofan Prognostics & Health Management Engineer.
Context of Current Aircraft Engine:
- Engine Unit: #{req.unit_id}
- Total Cycles: {ctx.get('total_cycles')}
- System Decision: {ctx.get('decision')}
- Health Index: {ctx.get('health_index')} ({ctx.get('safety_level')})
- Remaining Useful Life: {ctx.get('rul')} cycles (Confidence: {ctx.get('rul_confidence')})
- Dominant Deviating Sensors: {', '.join(ctx.get('top_sensors', []))}
- Persistence Ratio: {ctx.get('persistence_ratio')}

Answer the user's technical question accurately, authoritatively, and concisely. Keep answers practical and compliant with FAA/EASA airworthiness standards.
"""
    response = query_ollama(req.message, model=req.model_name or "qwen3:8b", system_prompt=system_context)
    if not response:
        response = f"Diagnostic Advisory for Unit #{req.unit_id}: Sensors indicate severe thermal/mechanical stress in {', '.join(ctx.get('top_sensors', []))}. Grounding and borescope overhaul are recommended."
    return {"reply": response}

# Mount static files (Frontend)
frontend_dir = os.path.join(os.path.dirname(__file__), "frontend")
os.makedirs(frontend_dir, exist_ok=True)
app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server.py:app", host="0.0.0.0", port=8000, reload=False)
