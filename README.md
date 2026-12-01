# OC-AEFP-X: Autonomous GenAI Aerospace Diagnostic Copilot
> **One-Class AutoEncoder Failure Prognostics coupled with Local LLM (Ollama) Explainer for Turbofan Aircraft Health Management**

![Light Theme UI](https://img.shields.io/badge/UI-Light_Theme_SPA-blue)
![Python](https://img.shields.io/badge/Python-3.13-green)
![Framework](https://img.shields.io/badge/Backend-FastAPI_|_TensorFlow-orange)
![GenAI](https://img.shields.io/badge/GenAI-Ollama_Qwen3_|_DeepSeek--R1-purple)

---

## 📌 Project Overview
**OC-AEFP-X** is an end-to-end Explainable Generative AI predictive maintenance system built on the **NASA C-MAPSS (FD001)** turbofan engine dataset. While traditional machine learning models act as black boxes outputting raw numbers, **OC-AEFP-X** bridges deep learning anomaly detection, explainable sensor attribution, and offline Generative AI:

1. **Analytical AI (Deep Learning):** A **One-Class Autoencoder (TensorFlow/Keras)** trained exclusively on healthy flight cycles detects subtle mechanical degradation across 14 active engine sensors.
2. **Prognostics & Physics Layer:** Computes **Health Index (HI)**, **Quantum Degradation Index (QDI)**, **Remaining Useful Life (RUL)**, and persistence ratios.
3. **Explainable AI (XAI) & Failure Modes:** Ranks per-sensor reconstruction error contributions and clusters latent failure modes using K-Means (`LPC`, `HPC`, `HPT`, `LPT`).
4. **Generative AI Copilot (Local Ollama LLM):** Runs **`qwen3:8b`** / **`deepseek-r1:8b`** completely offline to turn numerical anomalies into aviation maintenance memos and power an interactive diagnostic chat.

---

## 🚀 Quick Start & How to Run

### 1. Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) installed locally with at least one model pulled:
  ```powershell
  ollama pull qwen3:8b
  ```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Launch the Interactive Web Dashboard
Run the one-click startup script on Windows:
```powershell
run_app.bat
```
Or launch the FastAPI server manually:
```powershell
python -m uvicorn server:app --host 0.0.0.0 --port 8000
```
Then open **`http://localhost:8000`** in your browser.

### 4. Run the Headless Pipeline (CLI)
```powershell
python main.py
```

---

## 🖥️ Web Dashboard Highlights
- **Executive Health & Alert Banner:** Real-time operational status (`FAILURE_ALERT`, `EARLY_WARNING`, `NORMAL`).
- **Interactive Telemetry Charts:** Chart.js reconstruction error trajectories against statistical failure thresholds.
- **XAI Feature Attribution:** Ranked sensor contributions and failure mode clusters.
- **Autonomous GenAI Diagnostic Memo:** One-click engineering advisory synthesis with offline fallback support.
- **Interactive Q&A Copilot:** Live conversational troubleshooting grounded in the selected engine's telemetry.

---

## 📊 Reports & Figures
- Printable Academic Project Report: [`report/report.html`](report/report.html)
- Markdown Report: [`report/PROJECT_REPORT.md`](report/PROJECT_REPORT.md)
- Publication-grade 300 DPI Visualizations: [`report/figures/`](report/figures/)

---

## 🛠️ Tech Stack
- **Backend & ML:** Python 3.13, FastAPI, Uvicorn, TensorFlow / Keras, Scikit-learn, Pandas, NumPy, SciPy
- **Frontend:** HTML5, Tailwind CSS, Chart.js, Vanilla JavaScript
- **Generative AI:** `qwen3:8b` & `deepseek-r1:8b` via local Ollama REST API
- **Dataset:** NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset (FD001)
