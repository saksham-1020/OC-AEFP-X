// ==========================================
// GLOBAL STATE & VARIABLES
// ==========================================
let currentEngineData = null;
let reconChartInstance = null;
let sensorsChartInstance = null;
let xaiChartInstance = null;

const API_BASE = "";

// ==========================================
// INITIALIZATION ON PAGE LOAD
// ==========================================
document.addEventListener("DOMContentLoaded", async () => {
  if (window.lucide) {
    lucide.createIcons();
  }

  await loadInitialStatus();
  await loadEngineData(1);

  // Setup Event Listeners
  document.getElementById("unitSelect").addEventListener("change", (e) => {
    loadEngineData(parseInt(e.target.value));
  });

  document.getElementById("modelSelect").addEventListener("change", (e) => {
    const selectedModel = e.target.value;
    document.getElementById("memoModelBadge").textContent = selectedModel;
    document.getElementById("ollamaStatusText").textContent = `Ollama: ${selectedModel}`;
  });

  document.getElementById("regenerateMemoBtn").addEventListener("click", () => {
    generateDiagnosticMemo();
  });
});

// ==========================================
// LOAD API STATUS & POPULATE DROPDOWNS
// ==========================================
async function loadInitialStatus() {
  try {
    const res = await fetch(`${API_BASE}/api/status`);
    const data = await res.json();

    // Populate Models
    const modelSelect = document.getElementById("modelSelect");
    modelSelect.innerHTML = "";
    if (data.models && data.models.length > 0) {
      data.models.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m;
        opt.textContent = m;
        modelSelect.appendChild(opt);
      });
      // Default to qwen3:8b if available
      if (data.models.includes("qwen3:8b")) {
        modelSelect.value = "qwen3:8b";
      }
    } else {
      modelSelect.innerHTML = '<option value="qwen3:8b">qwen3:8b</option>';
    }

    // Populate Units
    const unitsRes = await fetch(`${API_BASE}/api/units`);
    const unitsData = await unitsRes.json();
    const unitSelect = document.getElementById("unitSelect");
    unitSelect.innerHTML = "";
    unitsData.units.forEach((u) => {
      const opt = document.createElement("option");
      opt.value = u;
      opt.textContent = `Unit #${u}`;
      unitSelect.appendChild(opt);
    });

    document.getElementById("ollamaStatusText").textContent = `Ollama: ${modelSelect.value}`;
  } catch (err) {
    console.error("Error loading status:", err);
  }
}

// ==========================================
// FETCH ENGINE DATA & UPDATE DASHBOARD
// ==========================================
async function loadEngineData(unitId) {
  try {
    const res = await fetch(`${API_BASE}/api/engine/${unitId}`);
    const data = await res.json();
    currentEngineData = data;

    // Update Header Text & Banner
    document.getElementById("totalCyclesText").textContent = `Evaluated: ${data.total_cycles} Cycles`;
    updateAlertBanner(data);

    // Update 4 Executive KPI Cards
    updateKpis(data);

    // Update Visualizations
    renderReconChart(data);
    renderSensorsChart(data);
    renderXaiChart(data);
    renderFailureModes(data);

    // Automatically generate Memo for this unit
    generateDiagnosticMemo();

    if (window.lucide) {
      lucide.createIcons();
    }
  } catch (err) {
    console.error(`Error loading unit ${unitId}:`, err);
  }
}

// ==========================================
// UPDATE ALERT BANNER
// ==========================================
function updateAlertBanner(data) {
  const banner = document.getElementById("alertBanner");
  const badge = document.getElementById("alertBadge");
  const heading = document.getElementById("alertHeading");
  const desc = document.getElementById("alertDescription");
  const iconBox = document.getElementById("alertIconBox");

  if (data.decision === "FAILURE_ALERT") {
    banner.className = "p-4 rounded-xl border flex items-center justify-between transition-all duration-300 bg-red-50 border-red-200 text-red-900 shadow-sm";
    iconBox.className = "w-9 h-9 rounded-lg bg-red-600 text-white flex items-center justify-center flex-shrink-0";
    iconBox.innerHTML = '<i data-lucide="alert-triangle" class="w-5 h-5"></i>';
    badge.className = "font-bold text-xs uppercase px-2 py-0.5 rounded-md bg-red-200 text-red-900 tracking-wider";
    badge.textContent = "CRITICAL FAILURE ALERT";
    heading.textContent = `Turbofan Engine #${data.unit_id} Exceeds Safety Limits`;
    desc.textContent = `Reconstruction error breached statistical failure threshold (${data.threshold.toFixed(4)}) with persistence ratio ${(data.persistence_ratio * 100).toFixed(1)}%.`;
  } else if (data.decision === "EARLY_WARNING") {
    banner.className = "p-4 rounded-xl border flex items-center justify-between transition-all duration-300 bg-amber-50 border-amber-200 text-amber-900 shadow-sm";
    iconBox.className = "w-9 h-9 rounded-lg bg-amber-500 text-white flex items-center justify-center flex-shrink-0";
    iconBox.innerHTML = '<i data-lucide="alert-circle" class="w-5 h-5"></i>';
    badge.className = "font-bold text-xs uppercase px-2 py-0.5 rounded-md bg-amber-200 text-amber-900 tracking-wider";
    badge.textContent = "EARLY WARNING";
    heading.textContent = `Incipient Thermal/Mechanical Drift in Unit #${data.unit_id}`;
    desc.textContent = `Subtle telemetry anomalies detected. High-frequency sensor monitoring initiated.`;
  } else {
    banner.className = "p-4 rounded-xl border flex items-center justify-between transition-all duration-300 bg-emerald-50 border-emerald-200 text-emerald-900 shadow-sm";
    iconBox.className = "w-9 h-9 rounded-lg bg-emerald-600 text-white flex items-center justify-center flex-shrink-0";
    iconBox.innerHTML = '<i data-lucide="shield-check" class="w-5 h-5"></i>';
    badge.className = "font-bold text-xs uppercase px-2 py-0.5 rounded-md bg-emerald-200 text-emerald-900 tracking-wider";
    badge.textContent = "NOMINAL";
    heading.textContent = `Turbofan Engine #${data.unit_id} Operating Normally`;
    desc.textContent = `Autoencoder reconstruction error remains strictly below threshold limit.`;
  }
}

// ==========================================
// UPDATE 4 EXECUTIVE KPI CARDS
// ==========================================
function updateKpis(data) {
  const kpiDecision = document.getElementById("kpiDecision");
  kpiDecision.textContent = data.decision;
  if (data.decision === "FAILURE_ALERT") {
    kpiDecision.className = "text-2xl font-bold text-red-600";
  } else if (data.decision === "EARLY_WARNING") {
    kpiDecision.className = "text-2xl font-bold text-amber-600";
  } else {
    kpiDecision.className = "text-2xl font-bold text-emerald-600";
  }

  document.getElementById("kpiPersistence").textContent = `${(data.persistence_ratio * 100).toFixed(1)}%`;
  document.getElementById("kpiHealthIndex").textContent = data.health_index.toFixed(3);
  document.getElementById("kpiSafetyLevel").textContent = data.safety_level;
  document.getElementById("kpiRul").textContent = data.rul;
  document.getElementById("kpiConfidence").textContent = `${(data.rul_confidence * 100).toFixed(0)}%`;
  document.getElementById("kpiQdi").textContent = data.qdi.toFixed(2);
  document.getElementById("kpiQdiDetail").textContent = `${data.qdi_entropy.toFixed(2)} / ${data.qdi_coherence.toFixed(2)}`;
  document.getElementById("thresholdValText").textContent = data.threshold.toFixed(4);
}

// ==========================================
// RENDER RECONSTRUCTION MSE CHART
// ==========================================
function renderReconChart(data) {
  const ctx = document.getElementById("reconChart").getContext("2d");
  if (reconChartInstance) {
    reconChartInstance.destroy();
  }

  const thresholdLine = new Array(data.cycles.length).fill(data.threshold);

  reconChartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels: data.cycles,
      datasets: [
        {
          label: "Autoencoder MSE Error",
          data: data.reconstruction_errors,
          borderColor: "#2563eb",
          backgroundColor: "rgba(37, 99, 235, 0.05)",
          borderWidth: 2,
          pointRadius: 2,
          pointHoverRadius: 5,
          tension: 0.2,
          fill: true
        },
        {
          label: "Failure Threshold",
          data: thresholdLine,
          borderColor: "#ef4444",
          borderWidth: 2,
          borderDash: [5, 5],
          pointRadius: 0,
          fill: false
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: "#1e293b",
          titleFont: { family: "Inter", size: 12 },
          bodyFont: { family: "Inter", size: 12 },
          padding: 10,
          cornerRadius: 6
        }
      },
      scales: {
        x: {
          title: { display: true, text: "Operational Cycles", font: { size: 11, weight: "600" }, color: "#64748b" },
          grid: { color: "#f1f5f9" }
        },
        y: {
          title: { display: true, text: "Reconstruction Loss (MSE)", font: { size: 11, weight: "600" }, color: "#64748b" },
          grid: { color: "#f1f5f9" }
        }
      }
    }
  });
}

// ==========================================
// RENDER MULTI-SENSOR TELEMETRY CHART
// ==========================================
function renderSensorsChart(data) {
  const ctx = document.getElementById("sensorsChart").getContext("2d");
  if (sensorsChartInstance) {
    sensorsChartInstance.destroy();
  }

  const colors = ["#2563eb", "#dc2626", "#16a34a", "#9333ea"];
  const datasets = [];

  let idx = 0;
  for (const [sensorKey, sensorObj] of Object.entries(data.sensor_series)) {
    datasets.push({
      label: `${sensorKey}: ${sensorObj.label}`,
      data: sensorObj.values,
      borderColor: colors[idx % colors.length],
      borderWidth: 1.8,
      pointRadius: 0,
      tension: 0.1
    });
    idx++;
  }

  sensorsChartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels: data.cycles,
      datasets: datasets
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          position: "top",
          labels: { font: { family: "Inter", size: 11 }, boxWidth: 12 }
        },
        tooltip: {
          backgroundColor: "#1e293b",
          padding: 8
        }
      },
      scales: {
        x: {
          title: { display: true, text: "Operational Cycles", font: { size: 11 }, color: "#64748b" },
          grid: { color: "#f1f5f9" }
        },
        y: {
          title: { display: true, text: "Telemetry Reading", font: { size: 11 }, color: "#64748b" },
          grid: { color: "#f1f5f9" }
        }
      }
    }
  });
}

// ==========================================
// RENDER XAI ATTRIBUTION BAR CHART
// ==========================================
function renderXaiChart(data) {
  const ctx = document.getElementById("xaiChart").getContext("2d");
  if (xaiChartInstance) {
    xaiChartInstance.destroy();
  }

  const topSensors = data.xai_sensors.slice(0, 8);
  const labels = topSensors.map((s) => `${s.sensor} - ${s.label.split("(")[0]}`);
  const scores = topSensors.map((s) => s.score);

  xaiChartInstance = new Chart(ctx, {
    type: "bar",
    data: {
      labels: labels,
      datasets: [
        {
          label: "Attribution Score",
          data: scores,
          backgroundColor: "rgba(37, 99, 235, 0.75)",
          borderColor: "#2563eb",
          borderWidth: 1,
          borderRadius: 4
        }
      ]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: "#1e293b",
          callbacks: {
            label: (ctx) => `Contribution Score: ${ctx.raw.toFixed(5)}`
          }
        }
      },
      scales: {
        x: {
          title: { display: true, text: "Feature Importance Score (Reconstruction Divergence)", font: { size: 11 }, color: "#64748b" },
          grid: { color: "#f1f5f9" }
        },
        y: {
          grid: { display: false }
        }
      }
    }
  });
}

// ==========================================
// RENDER FAILURE MODES
// ==========================================
function renderFailureModes(data) {
  const container = document.getElementById("failureModesContainer");
  container.innerHTML = "";

  data.failure_modes.forEach((fm) => {
    const card = document.createElement("div");
    card.className = "p-3 rounded-lg border border-slate-200 bg-slate-50";
    card.innerHTML = `
      <div class="flex items-center justify-between">
        <strong class="text-xs font-bold text-blue-600 uppercase">${fm.mode}</strong>
        <span class="text-xs font-mono bg-white px-2 py-0.5 rounded border border-slate-200 text-slate-700">${fm.sensors.join(", ")}</span>
      </div>
    `;
    container.appendChild(card);
  });
}

// ==========================================
// GENERATE AUTONOMOUS DIAGNOSTIC MEMO
// ==========================================
async function generateDiagnosticMemo() {
  if (!currentEngineData) return;

  const memoBox = document.getElementById("memoContent");
  const model = document.getElementById("modelSelect").value;
  document.getElementById("memoModelBadge").textContent = model;

  memoBox.innerHTML = `
    <div class="flex items-center justify-center py-8 text-slate-500 text-xs">
      <div class="w-5 h-5 border-2 border-blue-600 border-t-transparent rounded-full animate-spin mr-2"></div>
      Ollama <strong>${model}</strong> is synthesizing diagnostic memo from telemetry...
    </div>
  `;

  try {
    const res = await fetch(`${API_BASE}/api/generate-memo`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        unit_id: currentEngineData.unit_id,
        model_name: model,
        decision: currentEngineData.decision,
        top_sensors: currentEngineData.xai_sensors.map((s) => s.sensor),
        trend: currentEngineData.temporal_trend,
        acceleration: currentEngineData.temporal_acceleration
      })
    });
    const result = await res.json();
    memoBox.innerHTML = marked.parse(result.memo);
  } catch (err) {
    memoBox.innerHTML = `<p class="text-red-500">Error generating memo: ${err.message}</p>`;
  }
}

// ==========================================
// TAB SWITCHING
// ==========================================
function switchTab(tabId) {
  document.querySelectorAll(".tab-content").forEach((el) => el.classList.add("hidden"));
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.classList.remove("border-blue-600", "text-blue-600", "active");
    btn.classList.add("border-transparent", "text-slate-500");
  });

  const activeContent = document.getElementById(`tabContent-${tabId}`);
  if (activeContent) {
    activeContent.classList.remove("hidden");
  }

  const activeBtn = document.getElementById(`tabBtn-${tabId}`);
  if (activeBtn) {
    activeBtn.classList.add("border-blue-600", "text-blue-600", "active");
    activeBtn.classList.remove("border-transparent", "text-slate-500");
  }

  if (window.lucide) {
    lucide.createIcons();
  }
}

// ==========================================
// INTERACTIVE CHAT COPILOT
// ==========================================
function sendQuickPrompt(promptText) {
  switchTab("copilot");
  document.getElementById("chatInput").value = promptText;
  handleChatSubmit(new Event("submit"));
}

async function handleChatSubmit(e) {
  if (e) e.preventDefault();
  const inputEl = document.getElementById("chatInput");
  const message = inputEl.value.trim();
  if (!message || !currentEngineData) return;

  inputEl.value = "";
  const chatMessages = document.getElementById("chatMessages");

  // Append user message
  const userMsgEl = document.createElement("div");
  userMsgEl.className = "flex items-start space-x-2.5 justify-end";
  userMsgEl.innerHTML = `
    <div class="bg-blue-600 text-white p-3 rounded-xl rounded-tr-none max-w-xl text-sm shadow-sm">
      ${escapeHtml(message)}
    </div>
    <div class="w-7 h-7 rounded-full bg-slate-300 text-slate-700 flex items-center justify-center flex-shrink-0 text-xs font-bold">U</div>
  `;
  chatMessages.appendChild(userMsgEl);
  chatMessages.scrollTop = chatMessages.scrollHeight;

  // Append thinking bubble
  const aiMsgEl = document.createElement("div");
  aiMsgEl.className = "flex items-start space-x-2.5";
  const model = document.getElementById("modelSelect").value;
  aiMsgEl.innerHTML = `
    <div class="w-7 h-7 rounded-full bg-blue-600 text-white flex items-center justify-center flex-shrink-0 text-xs">AI</div>
    <div class="bg-slate-100 p-3 rounded-xl rounded-tl-none max-w-xl text-slate-600 text-xs flex items-center">
      <div class="w-3.5 h-3.5 border-2 border-blue-600 border-t-transparent rounded-full animate-spin mr-2"></div>
      Ollama (${model}) analyzing query...
    </div>
  `;
  chatMessages.appendChild(aiMsgEl);
  chatMessages.scrollTop = chatMessages.scrollHeight;

  try {
    const res = await fetch(`${API_BASE}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        unit_id: currentEngineData.unit_id,
        model_name: model,
        message: message,
        context: {
          total_cycles: currentEngineData.total_cycles,
          decision: currentEngineData.decision,
          health_index: currentEngineData.health_index,
          safety_level: currentEngineData.safety_level,
          rul: currentEngineData.rul,
          rul_confidence: currentEngineData.rul_confidence,
          persistence_ratio: currentEngineData.persistence_ratio,
          top_sensors: currentEngineData.xai_sensors.map((s) => s.sensor)
        }
      })
    });
    const data = await res.json();
    aiMsgEl.querySelector("div:last-child").className = "bg-slate-100 p-3.5 rounded-xl rounded-tl-none max-w-xl text-slate-800 text-sm leading-relaxed prose prose-slate";
    aiMsgEl.querySelector("div:last-child").innerHTML = marked.parse(data.reply);
  } catch (err) {
    aiMsgEl.querySelector("div:last-child").innerHTML = `<span class="text-red-500">Error: ${err.message}</span>`;
  }
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function escapeHtml(text) {
  const map = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;" };
  return text.replace(/[&<>"']/g, (m) => map[m]);
}
