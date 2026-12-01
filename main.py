import os
import sys

# Suppress protobuf version mismatch between protobuf runtime and tensorflow gencode
os.environ["TEMPORARILY_DISABLE_PROTOBUF_VERSION_CHECK"] = "true"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

# ===================== IMPORTS =====================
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

from src.explain.xai import (
    sensor_contribution,
    temporal_degradation_score,
    xai_report
)
from src.explain.llm_explainer import llm_explanation

# ===================== START =====================
print("=== OC-AEFP-X SYSTEM START ===")

# ===================== TRAINING =====================
train_df = load_fd001("data/raw/train_FD001.txt")
healthy_df = extract_healthy(train_df)
X_train, scaler = scale_data(healthy_df)

model = train_ae(X_train)

recon = model.predict(X_train)
train_errors = np.mean((X_train - recon) ** 2, axis=1)

fei_train = compute_failure_evidence(train_errors)
threshold = compute_threshold(train_errors)

print(f"Failure threshold set at: {threshold:.6f}")
print("System trained successfully.")

# ===================== TEST =====================
test_df = load_fd001("data/raw/test_FD001.txt")

test_errors = test_model(
    model=model,
    scaler=scaler,
    df=test_df,
    sensors=SELECTED_SENSORS
)

# ===================== DOMAIN SHIFT =====================
X_test_scaled = scaler.transform(test_df[SELECTED_SENSORS])
shift_score = domain_shift_score(X_train, X_test_scaled)

decision = final_decision(
    error=np.mean(test_errors),
    fei=np.mean(fei_train),
    threshold=threshold,
    shift_score=shift_score,
    shift_th=DOMAIN_SHIFT_THRESHOLD
)

print("\nFINAL SYSTEM DECISION:", decision)

# ===================== QUANTUM DEGRADATION =====================
X_train_windowed = sliding_window(X_train)
qdi_info = quantum_degradation_index(X_train_windowed)
qdi_value = qdi_info["qdi"]

print("\n========== QUANTUM DEGRADATION ==========")
print("QDI       :", round(qdi_value, 4))
print("Entropy   :", round(qdi_info["entropy"], 4))
print("Coherence :", round(qdi_info["coherence"], 4))
print("========================================")

# ===================== LATE-STAGE ANALYSIS =====================
late_df = test_df[test_df["cycle"] > 130]

late_errors = test_model(
    model=model,
    scaler=scaler,
    df=late_df,
    sensors=SELECTED_SENSORS
)

late_errors_smoothed = np.convolve(
    late_errors, np.ones(10) / 10, mode="valid"
)

# ===================== RUL =====================
rul_info = estimate_rul(late_errors, threshold)

print("\n========== RUL ESTIMATION ==========")
print("Estimated RUL :", rul_info["rul"])
print("Rate          :", round(rul_info["rate"], 6))
print("Confidence    :", round(rul_info["confidence"], 2))
print("===================================")

# ===================== HEALTH INDEX =====================
p_ratio = persistence_ratio(late_errors_smoothed, threshold)
late_fei = compute_failure_evidence(late_errors_smoothed)

HI = compute_health_index(
    recon_error=late_errors_smoothed,
    fei=late_fei,
    persistence=[p_ratio],
    qdi=[qdi_value]
)

avg_hi = float(HI.mean())
safety = safety_level_from_hi(avg_hi)

if p_ratio > 0.30:
    late_state = "FAILURE_ALERT"
elif p_ratio > 0.15:
    late_state = "EARLY_WARNING"
else:
    late_state = "NORMAL"

print("\n========== HEALTH STATUS ==========")
print("Health Index :", round(avg_hi, 3))
print("Safety Level:", safety)
print("Decision    :", late_state)
print("==================================")

# ===================== XAI =====================
xai_scores = sensor_contribution(X_train, recon, SELECTED_SENSORS)
temp_xai = temporal_degradation_score(late_errors)

failure_modes = discover_failure_modes(xai_scores)

print("\n========== FAILURE MODES ==========")
for k, v in failure_modes.items():
    print(f"Mode {k} → {', '.join(v)}")
print("==================================")

xai_report(
    sensor_scores=xai_scores,
    temporal_info=temp_xai
)

# ===================== LLM (POST-HOC, SINGLE CALL) =====================
llm_text = llm_explanation(
    decision=late_state,
    sensor_scores=xai_scores,
    temporal_info=temp_xai,
    model_name="qwen3:8b"
)

print("\n========== LLM EXPLANATION ==========")
print(llm_text)
print("====================================")

print("\n=== OC-AEFP-X SYSTEM END ===")
