import os
import json
import urllib.request
import urllib.error
import subprocess
import re

OLLAMA_API_BASE = "http://127.0.0.1:11434"

def get_available_ollama_models():
    """
    Returns list of installed Ollama models via API, fallback to CLI.
    """
    models = []
    # Try HTTP API
    try:
        req = urllib.request.Request(f"{OLLAMA_API_BASE}/api/tags", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            for m in data.get("models", []):
                name = m.get("name")
                if name and name not in models:
                    models.append(name)
    except Exception:
        pass

    # Fallback to CLI
    if not models:
        try:
            p = subprocess.run(
                ["ollama", "list"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=5
            )
            for line in p.stdout.strip().splitlines()[1:]:
                parts = line.split()
                if parts and parts[0] not in models:
                    models.append(parts[0])
        except Exception:
            pass

    # Default fallback list if none detected
    if not models:
        models = ["qwen3:8b", "deepseek-r1:8b"]

    return models

def query_ollama(prompt, model="qwen3:8b", system_prompt=None, timeout=300):
    """
    Queries Ollama model via HTTP API, falls back to CLI.
    Strips deepseek-r1 <think> tags for clean presentation.
    """
    clean_prompt = prompt
    if system_prompt:
        clean_prompt = f"System: {system_prompt}\n\nUser: {prompt}"

    # Try HTTP API first
    try:
        payload = {
            "model": model,
            "prompt": clean_prompt,
            "stream": False,
            "options": {
                "temperature": 0.3
            }
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{OLLAMA_API_BASE}/api/generate",
            data=data,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            res_json = json.loads(resp.read().decode("utf-8"))
            raw_text = res_json.get("response", "").strip()
            
            # Clean reasoning <think> tags if deepseek is used
            cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
            if cleaned:
                return cleaned
    except Exception as e:
        print(f"[LLM] HTTP API attempt failed ({e}), trying CLI fallback...")

    # CLI fallback
    try:
        p = subprocess.run(
            ["ollama", "run", model],
            input=clean_prompt.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout
        )
        raw_text = p.stdout.decode("utf-8", errors="ignore").strip()
        cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
        if cleaned:
            return cleaned
    except Exception as e:
        print(f"[LLM] CLI fallback error: {e}")

    return None

def llm_explanation(decision, sensor_scores, temporal_info, model_name=None):
    """
    Generates diagnostic report for the engine health state.
    """
    models = get_available_ollama_models()
    selected_model = model_name if model_name in models else models[0]
    
    top_sensors = ", ".join(list(sensor_scores.keys())[:3])

    prompt = f"""
You are an Aerospace Turbine Diagnostic Specialist.
A critical anomaly detection report has been computed for Turbofan Engine Unit:

- Health State Decision: {decision}
- Dominant Deviating Sensors: {top_sensors}
- Temporal Degradation Trend: {temporal_info.get('trend', 0):.6f}
- Acceleration: {temporal_info.get('acceleration', 0):.6f}

Provide a structured, authoritative engineering memo in 4 concise sections:
1. Operational Risk Assessment (Criticality & timeline)
2. Suspected Subsystem Degradation (e.g. HPC, HPT, fan, or bearings based on sensor signals)
3. Immediate Grounding / Action Advisory
4. Recommended Non-Destructive Inspection (NDI) or Component Replacement.
"""
    result = query_ollama(prompt, model=selected_model)
    if result:
        return result

    # Deterministic fallback
    return (
        f"**System Decision: {decision}**\n\n"
        f"- **Sensors in Anomaly:** Critical divergence detected in {top_sensors}.\n"
        f"- **Degradation Trend:** Temporal gradient is {temporal_info.get('trend', 0):.6f} with acceleration of {temporal_info.get('acceleration', 0):.6f}.\n"
        f"- **Engineering Advisory:** Pre-emptive bore-scope inspection recommended for High-Pressure Turbine (HPT) components. Schedule maintenance before next flight cycle."
    )
