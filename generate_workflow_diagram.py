import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Create High-Resolution Workflow Architecture Diagram
fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

# Style helper
box_style = dict(boxstyle="round,pad=0.5", ec="#2563eb", fc="#eff6ff", lw=1.8)
header_style = dict(fontsize=11, fontweight="bold", color="#1e3a8a", ha="center")
sub_style = dict(fontsize=8.5, color="#334155", ha="center", va="center")

def draw_step(x, y, w, h, title, lines, color_bg="#eff6ff", color_border="#2563eb"):
    rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2",
                                  ec=color_border, fc=color_bg, lw=1.6)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h - 0.35, title, fontsize=10, fontweight="bold", color="#0f172a", ha="center")
    line_y = y + h - 0.75
    for line in lines:
        ax.text(x + w/2, line_y, line, fontsize=8, color="#334155", ha="center")
        line_y -= 0.32

def draw_arrow(x1, y1, x2, y2, label=""):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.8, mutation_scale=14))
    if label:
        ax.text((x1+x2)/2 + 0.15, (y1+y2)/2, label, fontsize=7.5, color="#64748b", fontweight="bold")

# Title Header Banner
title_rect = patches.FancyBboxPatch((0.5, 9.1), 9, 0.7, boxstyle="round,pad=0.15",
                                    ec="#1e3a8a", fc="#1e3a8a", lw=1.5)
ax.add_patch(title_rect)
ax.text(5, 9.45, "OC-AEFP-X : Complete End-to-End System Workflow Architecture", 
        fontsize=12, fontweight="bold", color="#ffffff", ha="center", va="center")

# Step 1: Telemetry Data
draw_step(0.6, 7.3, 4.0, 1.4, "1. NASA C-MAPSS Telemetry", [
    "100 Commercial Turbofan Jet Engines",
    "14 Multi-Stage Operational Sensors",
    "(Temperature, Pressures, Rotational Speeds)"
], "#f8fafc", "#64748b")

# Step 2: Data Preprocessing
draw_step(5.4, 7.3, 4.0, 1.4, "2. Preprocessing & Normalization", [
    "Extract Initial Healthy Baseline (Cycles <= 50)",
    "Min-Max Normalization (0 to 1 scaling)",
    "Remove Invariant Zero-Variance Channels"
], "#f0fdf4", "#16a34a")

draw_arrow(4.6, 8.0, 5.4, 8.0, "Raw Telemetry")

# Step 3: Deep Learning Anomaly Detection
draw_step(0.6, 5.2, 4.0, 1.5, "3. Deep Learning Anomaly Model", [
    "One-Class Autoencoder (Keras / TensorFlow)",
    "Learns Healthy Machine Distribution",
    "Computes Reconstruction Mean Squared Error",
    "Sets Statistical Failure Threshold"
], "#fef3c7", "#d97706")

draw_arrow(7.4, 7.3, 7.4, 6.2)
draw_arrow(7.4, 6.2, 4.6, 6.2, "Normalized Data")

# Step 4: Prognostics & Health Index
draw_step(5.4, 5.2, 4.0, 1.5, "4. Prognostics & Health Monitoring", [
    "Moving Average Error Smoothing",
    "Persistence Ratio Tracking (>30% rule)",
    "Remaining Useful Life (RUL Estimation)",
    "Quantum Degradation Index (Entropy/Coh)"
], "#eff6ff", "#2563eb")

draw_arrow(2.6, 5.2, 2.6, 4.5)
draw_arrow(2.6, 4.5, 5.4, 4.5)

# Step 5: Explainable AI (XAI)
draw_step(0.6, 3.0, 4.0, 1.4, "5. Explainable AI (XAI Layer)", [
    "Per-Sensor Feature Attribution Scores",
    "Pinpoint Failing Component (s14, s13, s4)",
    "Discovered Failure Mode Clustering",
    "Translates Error into Physical Subsystems"
], "#faf5ff", "#9333ea")

draw_arrow(7.4, 5.2, 7.4, 3.8)
draw_arrow(7.4, 3.8, 4.6, 3.8, "Anomaly Metrics")

# Step 6: Generative AI Reasoning
draw_step(5.4, 3.0, 4.0, 1.4, "6. Generative AI Layer (Ollama)", [
    "Local LLM Agent (Qwen-8B / DeepSeek-R1)",
    "Reads XAI Sensor Attribution Context",
    "Generates Human-Readable Diagnostic Memos",
    "100% Offline & Private (Zero Cloud APIs)"
], "#fdf2f8", "#db2777")

draw_arrow(4.6, 3.7, 5.4, 3.7, "Top Faulty Sensors")

# Step 7: Web Application & Interactive Copilot
draw_step(1.5, 0.8, 7.0, 1.5, "7. Interactive Full-Stack Diagnostic Station (FastAPI + Modern Web)", [
    "FastAPI Asynchronous Backend + Modern Light-Theme Web Frontend (HTML5 / Tailwind / Chart.js)",
    "Live Engine Selector (Unit 1 to 100) | Anomaly MSE vs Threshold Curves",
    "Multi-Sensor Time-Series Traces | Autonomous Diagnostic Memos | Interactive Copilot Chat"
], "#f0fdf4", "#059669")

draw_arrow(7.4, 3.0, 7.4, 2.3)
draw_arrow(2.6, 3.0, 2.6, 2.3)

plt.tight_layout()
plt.savefig("report/figures/fig1_system_workflow.png", dpi=300, bbox_inches='tight')
plt.close()

print("fig1_system_workflow.png created successfully!")
