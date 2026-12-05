const sampleSelect = document.getElementById("sampleSelect");
const resultBody = document.getElementById("resultBody");
const sensorGrid = document.getElementById("sensorGrid");
const sensorSummary = document.getElementById("sensorSummary");
const patchChart = document.getElementById("patchChart");
const patchCtx = patchChart.getContext("2d");
const brushButtons = document.querySelectorAll(".brushButton");
const runLabel = document.getElementById("runLabel");
const ownDataset = document.getElementById("ownDataset");
const ownValues = document.getElementById("ownValues");
const ownFile = document.getElementById("ownFile");
const ownStatus = document.getElementById("ownStatus");
const driftChart = document.getElementById("driftChart");
const driftCtx = driftChart.getContext("2d");
const driftSummary = document.getElementById("driftSummary");

let session = null;
let calibration = null;
let activeSample = null;
let activeTokens = null;
let activeRunId = 0;
let activeBrush = "normal";
let isPainting = false;
let lastPaintedIndex = -1;
let sensorCells = [];
let gridCount = 0;
let savedSamples = [];
let customCounter = 0;
let autoRunCounter = 0;
let ownCounter = 0;

function cloneTokens(tokens) {
  return tokens.map((row) => row.slice());
}

function realSensorCount(sample) {
  return sample.dataset === "ai4i"
    ? calibration.ai4i.channels.length
    : calibration.secom.active_indices.length;
}

function setBrush(brush) {
  activeBrush = brush;
  brushButtons.forEach((button) => {
    button.classList.toggle("active", button.dataset.brush === brush);
  });
}

function drawLegendGradient() {
  const ctx = document.getElementById("legendGradient").getContext("2d");
  const grad = ctx.createLinearGradient(0, 0, 90, 0);
  grad.addColorStop(0, "#ececec");
  grad.addColorStop(0.25, "#b1b1b1");
  grad.addColorStop(0.5, "#767676");
  grad.addColorStop(0.75, "#3b3b3b");
  grad.addColorStop(1, "#000000");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 90, 12);
}

function buildSampleSelect() {
  SAMPLES.forEach((sample) => {
    addSelectOption(sample);
  });
  sampleSelect.value = SAMPLES[0].id;
}

function addSelectOption(sample) {
  const option = document.createElement("option");
  option.value = sample.id;
  option.textContent = sample.name;
  sampleSelect.appendChild(option);
}

function findSample(id) {
  return SAMPLES.find((sample) => String(sample.id) === String(id)) ||
    savedSamples.find((sample) => String(sample.id) === String(id));
}

function allSamples() {
  return SAMPLES.concat(savedSamples);
}

function addTableRow(sample, result) {
  const tr = document.createElement("tr");
  tr.dataset.id = sample.id;
  tr.innerHTML = `
    <td>${sample.name}</td>
    <td>${sample.true}</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  `;
  tr.addEventListener("click", () => {
    sampleSelect.value = sample.id;
    selectSample(sample, true);
  });
  resultBody.appendChild(tr);
  if (result) updateRow(sample, result);
  return tr;
}

function buildTable() {
  SAMPLES.forEach((sample) => addTableRow(sample));
}

async function runTokens(sample, tokens) {
  const flat = new Float32Array(tokens.length * 32);
  let k = 0;
  for (const row of tokens) {
    for (const value of row) {
      flat[k] = value;
      k += 1;
    }
  }

  const tensor = new ort.Tensor("float32", flat, [1, tokens.length, 32]);
  const results = await session.run({ sensor_tokens: tensor });
  const logits = Array.from(results.logits.data);
  const latent = results.latent.data;
  const recon = Number(results.recon_err.data[0]);

  const maxLogit = Math.max(logits[0], logits[1]);
  const e0 = Math.exp(logits[0] - maxLogit);
  const e1 = Math.exp(logits[1] - maxLogit);
  const sum = e0 + e1;
  const probs = [e0 / sum, e1 / sum];
  const predIndex = probs[0] > probs[1] ? 0 : 1;
  const pred = predIndex === 1 ? "Fail" : "Pass";
  const confidence = probs[predIndex];

  const ds = calibration[sample.dataset];
  const centroids = ds.centroids;
  const norm = Math.sqrt(latent.reduce((a, v) => a + v * v, 0)) + 1e-8;
  let minDist = Infinity;
  for (const row of centroids) {
    let d2 = 0;
    for (let i = 0; i < 64; i += 1) {
      const diff = latent[i] / norm - row[i];
      d2 += diff * diff;
    }
    minDist = Math.min(minDist, Math.sqrt(d2));
  }

  const score = minDist + 1.5 * recon;
  const threshold = Number(ds.threshold);
  const alert = score > threshold;
  return { pred, confidence, recon, score, threshold, alert };
}

async function runSample(sample) {
  return runTokens(sample, sample.tokens);
}

function updateDetails(sample, result) {
  document.getElementById("trueLabel").textContent = sample.true;
  document.getElementById("predLabel").textContent = result.pred;
  document.getElementById("confidence").textContent = result.confidence.toFixed(4);
  document.getElementById("recon").textContent = result.recon.toFixed(6);
  document.getElementById("score").textContent = result.score.toFixed(3);
  document.getElementById("threshold").textContent = result.threshold.toFixed(3);
  document.getElementById("alert").textContent = result.alert ? "ANOMALY ALERT" : "Normal";

  const maxMeter = 1.5;
  const fill = Math.min(result.score, maxMeter) / maxMeter * 100;
  const marker = Math.min(result.threshold, maxMeter) / maxMeter * 100;
  document.getElementById("scoreFill").style.width = fill + "%";
  document.getElementById("scoreMarker").style.left = marker + "%";
}

function updateRow(sample, result) {
  const row = document.querySelector(`tr[data-id="${sample.id}"]`);
  if (!row) return;
  const cells = row.children;
  cells[2].textContent = result.pred;
  cells[3].textContent = result.confidence.toFixed(4);
  cells[4].textContent = result.score.toFixed(3);
  cells[5].textContent = result.threshold.toFixed(3);
  cells[6].textContent = result.alert ? "ANOMALY ALERT" : "Normal";
  drawDriftChart();
}

function highlightRow(sample) {
  document.querySelectorAll("tbody tr").forEach((row) => {
    row.classList.toggle("selected", String(row.dataset.id) === String(sample.id));
  });
}

function buildSensorGrid(count) {
  sensorGrid.innerHTML = "";
  sensorCells = [];
  gridCount = count;
  for (let i = 0; i < count; i += 1) {
    const cell = document.createElement("div");
    cell.className = "sensorCell";
    cell.dataset.index = i;
    sensorCells.push(cell);
    sensorGrid.appendChild(cell);
  }
}

function updateSensorCell(index) {
  const cell = sensorCells[index];
  if (!cell) return;
  const patch = Math.floor(index / 16);
  const slot = index % 16;
  const value = activeTokens[patch][slot];
  const mask = activeTokens[patch][16 + slot];

  if (mask <= 0.5) {
    cell.className = "sensorCell missing";
    cell.style.background = "#ffffff";
    cell.title = `Sensor ${index + 1}: value 0.00, missing`;
    return;
  }

  const abs = Math.min(Math.abs(value), 4.0);
  const shade = Math.round(236 - (236 * abs / 4.0));
  cell.className = "sensorCell";
  cell.style.background = `rgb(${shade}, ${shade}, ${shade})`;
  const label = abs >= 2.0 ? "spike" : "normal";
  cell.title = `Sensor ${index + 1}: value ${value.toFixed(2)}, ${label}`;
}

function updateSensorSummary() {
  let high = 0;
  let missing = 0;
  for (let i = 0; i < gridCount; i += 1) {
    const patch = Math.floor(i / 16);
    const slot = i % 16;
    const value = activeTokens[patch][slot];
    const mask = activeTokens[patch][16 + slot];
    if (mask <= 0.5) {
      missing += 1;
    } else if (Math.abs(value) >= 2.0) {
      high += 1;
    }
  }
  const dataset = activeSample.dataset === "ai4i" ? "AI4I" : "SECOM";
  sensorSummary.textContent = `${dataset} sample, ${gridCount} sensors, ${activeTokens.length} patches, ${high} high spikes, ${missing} missing sensors.`;
}

function updatePatchChart() {
  patchCtx.clearRect(0, 0, 220, 70);
  patchCtx.fillStyle = "#ffffff";
  patchCtx.fillRect(0, 0, 220, 70);
  if (!activeTokens) return;

  const means = [];
  for (let p = 0; p < activeTokens.length; p += 1) {
    let sum = 0;
    let count = 0;
    for (let i = 0; i < 16; i += 1) {
      if (activeTokens[p][16 + i] > 0.5) {
        sum += Math.abs(activeTokens[p][i]);
        count += 1;
      }
    }
    means.push(count ? sum / count : 0);
  }

  const pad = 4;
  const chartW = 220 - pad * 2;
  const chartH = 70 - pad * 2;
  const n = means.length;
  const gap = n > 10 ? 1 : 4;
  const barW = (chartW - gap * (n - 1)) / n;
  patchCtx.fillStyle = "#000000";
  for (let i = 0; i < n; i += 1) {
    const h = Math.min(means[i], 4.0) / 4.0 * chartH;
    const x = pad + i * (barW + gap);
    const y = 70 - pad - h;
    patchCtx.fillRect(x, y, barW, h);
  }
}

function updateSensorCells() {
  for (let i = 0; i < sensorCells.length; i += 1) {
    updateSensorCell(i);
  }
  updateSensorSummary();
  updatePatchChart();
}

function drawSensorMap() {
  if (!activeSample || !activeTokens) {
    sensorGrid.innerHTML = "";
    sensorCells = [];
    gridCount = 0;
    sensorSummary.textContent = "Select a sample to see its sensor map.";
    patchCtx.clearRect(0, 0, 220, 70);
    patchCtx.fillStyle = "#ffffff";
    patchCtx.fillRect(0, 0, 220, 70);
    return;
  }

  const size = activeSample.dataset === "ai4i" ? "12px" : "10px";
  sensorGrid.style.setProperty("--cell-size", size);
  const count = realSensorCount(activeSample);
  if (count !== gridCount || sensorCells.length !== count) {
    buildSensorGrid(count);
  }
  updateSensorCells();
}

function paintSensor(index, brush) {
  if (!activeSample || !activeTokens) return;
  const patch = Math.floor(index / 16);
  const slot = index % 16;
  if (brush === "normal") {
    activeTokens[patch][slot] = 0.0;
    activeTokens[patch][16 + slot] = 1.0;
  } else if (brush === "spike") {
    activeTokens[patch][slot] = 4.0;
    activeTokens[patch][16 + slot] = 1.0;
  } else {
    activeTokens[patch][slot] = 0.0;
    activeTokens[patch][16 + slot] = 0.0;
  }
  updateSensorCell(index);
  updateSensorSummary();
  updatePatchChart();
}

function indexFromPoint(event) {
  if (!activeSample) return -1;
  const rect = sensorGrid.getBoundingClientRect();
  const size = activeSample.dataset === "ai4i" ? 12 : 10;
  const step = size + 1;
  const col = Math.floor((event.clientX - rect.left) / step);
  const row = Math.floor((event.clientY - rect.top) / step);
  if (col < 0 || col > 15 || row < 0) return -1;
  const index = row * 16 + col;
  if (index < 0 || index >= gridCount) return -1;
  return index;
}

function endPaint(event) {
  if (!isPainting) return;
  isPainting = false;
  lastPaintedIndex = -1;
  if (sensorGrid.hasPointerCapture(event.pointerId)) {
    sensorGrid.releasePointerCapture(event.pointerId);
  }
  runActiveSample(false);
}

sensorGrid.addEventListener("pointerdown", (event) => {
  if (!activeSample) return;
  const index = indexFromPoint(event);
  if (index < 0) return;
  event.preventDefault();
  isPainting = true;
  lastPaintedIndex = index;
  paintSensor(index, activeBrush);
  try {
    sensorGrid.setPointerCapture(event.pointerId);
  } catch (error) {
    // The pointer may not support capture in some test environments.
  }
});

sensorGrid.addEventListener("pointermove", (event) => {
  if (!isPainting) return;
  const index = indexFromPoint(event);
  if (index < 0 || index === lastPaintedIndex) return;
  lastPaintedIndex = index;
  paintSensor(index, activeBrush);
});

sensorGrid.addEventListener("pointerup", endPaint);
sensorGrid.addEventListener("pointercancel", endPaint);

function randomizeMap() {
  if (!activeSample) return;
  activeTokens = cloneTokens(activeSample.tokens);
  const count = realSensorCount(activeSample);
  const states = [];

  for (let i = 0; i < count; i += 1) {
    const r = Math.random();
    if (r < 0.05) {
      states.push("missing");
    } else if (r < 0.17) {
      states.push("high");
    } else {
      states.push("normal");
    }
  }

  if (!states.includes("high")) {
    const idx = states.findIndex((s) => s === "normal");
    if (idx !== -1) states[idx] = "high";
  }
  if (!states.includes("missing")) {
    const idx = states.findIndex((s) => s === "normal");
    if (idx !== -1) states[idx] = "missing";
  }

  for (let i = 0; i < count; i += 1) {
    const patch = Math.floor(i / 16);
    const slot = i % 16;
    if (states[i] === "missing") {
      activeTokens[patch][slot] = 0.0;
      activeTokens[patch][16 + slot] = 0.0;
    } else if (states[i] === "high") {
      const sign = Math.random() < 0.5 ? -1 : 1;
      activeTokens[patch][slot] = sign * (2.5 + Math.random() * 2.5);
      activeTokens[patch][16 + slot] = 1.0;
    } else {
      activeTokens[patch][slot] = Math.random() * 3 - 1.5;
      activeTokens[patch][16 + slot] = 1.0;
    }
  }

  drawSensorMap();
  runActiveSample(false);
}

function resetSample() {
  if (!activeSample) return;
  activeTokens = cloneTokens(activeSample.tokens);
  drawSensorMap();
  runActiveSample(false);
}

async function saveToTable() {
  if (!activeSample || !session) return;
  const result = await runActiveSample(false);
  if (!result) return;

  const label = runLabel.value.trim();
  customCounter += 1;
  if (!label) autoRunCounter += 1;
  const name = label || `Run ${autoRunCounter}`;
  const sample = {
    id: `custom_${customCounter}`,
    name: name,
    dataset: activeSample.dataset,
    true: "Custom",
    tokens: cloneTokens(activeTokens),
    saved: true,
  };

  savedSamples.push(sample);
  addTableRow(sample, result);
  addSelectOption(sample);
  sampleSelect.value = sample.id;
  activeSample = sample;
  activeTokens = cloneTokens(sample.tokens);
  drawSensorMap();
  updateDetails(sample, result);
  highlightRow(sample);
  runLabel.value = "";
  drawDriftChart();
}

async function runActiveSample(updateTable) {
  if (!session || !activeSample) return;
  const runId = activeRunId + 1;
  activeRunId = runId;
  const result = await runTokens(activeSample, activeTokens);
  if (runId !== activeRunId) return;
  updateDetails(activeSample, result);
  if (updateTable) updateRow(activeSample, result);
  highlightRow(activeSample);
  return result;
}

function selectSample(sample, updateTable) {
  activeSample = sample;
  activeTokens = cloneTokens(sample.tokens);
  drawSensorMap();
  highlightRow(sample);
  runActiveSample(updateTable);
}

async function runAll() {
  if (!session) return;
  activeRunId += 1;
  const button = document.getElementById("runAll");
  button.disabled = true;
  for (const sample of allSamples()) {
    sampleSelect.value = sample.id;
    activeSample = sample;
    activeTokens = cloneTokens(sample.tokens);
    drawSensorMap();
    if (!document.querySelector(`tr[data-id="${sample.id}"]`)) {
      addTableRow(sample);
    }
    const result = await runSample(sample);
    updateRow(sample, result);
    updateDetails(sample, result);
    highlightRow(sample);
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  button.disabled = false;
  drawDriftChart();
}

function parseOwnValues(text) {
  const cleaned = text.replace(/\r?\n/g, " ").trim();
  if (cleaned === "") return [];
  return cleaned.split(",").map((part) => {
    const token = part.trim();
    if (token === "" || token.toLowerCase() === "nan") return NaN;
    const value = Number(token);
    return Number.isFinite(value) ? value : NaN;
  });
}

function buildOwnTokens(values, dataset) {
  const ds = calibration[dataset];
  const expected = dataset === "ai4i"
    ? calibration.ai4i.channels.length
    : calibration.secom.active_indices.length;
  const raw = new Array(expected).fill(NaN);
  for (let i = 0; i < Math.min(values.length, expected); i += 1) {
    raw[i] = values[i];
  }

  const mask = raw.map((value) => (Number.isNaN(value) ? 0 : 1));
  const scaled = raw.map((value, i) => {
    if (Number.isNaN(value)) return 0;
    const v = (value - ds.median[i]) / ds.iqr[i];
    return Math.max(-6, Math.min(6, v));
  });

  const patchSize = calibration.patch_size;
  const minPatches = calibration.min_patches;
  const targetS = Math.max(
    patchSize * minPatches,
    Math.ceil(expected / patchSize) * patchSize
  );
  const valuesPadded = scaled.concat(new Array(targetS - expected).fill(0));
  const maskPadded = mask.concat(new Array(targetS - expected).fill(0));
  const patches = [];
  for (let p = 0; p < targetS / patchSize; p += 1) {
    const start = p * patchSize;
    patches.push(
      valuesPadded.slice(start, start + patchSize).concat(
        maskPadded.slice(start, start + patchSize)
      )
    );
  }
  return patches;
}

function loadOwnData() {
  if (!calibration || !session) return;
  const dataset = ownDataset.value;
  const values = parseOwnValues(ownValues.value);
  if (values.length === 0) {
    ownStatus.textContent = "Paste values or load a CSV file.";
    return;
  }

  const expected = dataset === "ai4i"
    ? calibration.ai4i.channels.length
    : calibration.secom.active_indices.length;
  if (values.length < expected) {
    ownStatus.textContent = `Found ${values.length} values. Padded ${expected - values.length} missing sensors.`;
  } else if (values.length > expected) {
    ownStatus.textContent = `Found ${values.length} values. Using the first ${expected}.`;
  } else {
    ownStatus.textContent = `Loaded ${expected} values.`;
  }

  const tokens = buildOwnTokens(values, dataset);
  ownCounter += 1;
  const sample = {
    id: `own_${ownCounter}`,
    name: "Own data",
    dataset: dataset,
    true: "Own data",
    tokens: tokens,
  };

  activeSample = sample;
  activeTokens = cloneTokens(tokens);
  drawSensorMap();
  highlightRow(sample);
  runActiveSample(false);
  drawDriftChart();
}

async function handleOwnFile() {
  const file = ownFile.files[0];
  if (!file) return;
  const text = await file.text();
  const lines = text.split(/\r?\n/).filter((line) => line.trim() !== "");
  let row = null;
  for (const line of lines) {
    const parts = line.split(",").map((part) => part.trim());
    const hasNumber = parts.some(
      (part) => part !== "" && part.toLowerCase() !== "nan" && Number.isFinite(Number(part))
    );
    if (hasNumber) {
      row = parts;
      break;
    }
  }
  if (!row) {
    ownStatus.textContent = "No numeric data row found in the CSV file.";
    return;
  }
  ownValues.value = row.join(", ");
  ownStatus.textContent = "Loaded the first data row from the CSV file.";
}

function drawDriftChart() {
  const rows = Array.from(resultBody.querySelectorAll("tr"));
  const data = [];
  for (const row of rows) {
    const cells = row.children;
    const score = Number(cells[4].textContent);
    if (!Number.isFinite(score)) continue;
    data.push({
      score: score,
      pred: cells[2].textContent,
      alert: cells[6].textContent === "ANOMALY ALERT",
    });
  }

  const total = data.length;
  const pass = data.filter((item) => item.pred === "Pass").length;
  const fail = data.filter((item) => item.pred === "Fail").length;
  const alerts = data.filter((item) => item.alert).length;
  driftSummary.textContent = `Total runs: ${total}, Pass: ${pass}, Fail: ${fail}, Alerts: ${alerts}`;

  driftCtx.clearRect(0, 0, 860, 160);
  driftCtx.fillStyle = "#ffffff";
  driftCtx.fillRect(0, 0, 860, 160);

  const activeThreshold = activeSample
    ? Number(calibration[activeSample.dataset].threshold)
    : 0.782;
  const maxY = Math.max(1.5, activeThreshold, ...data.map((item) => item.score)) * 1.05;
  const left = 30;
  const right = 20;
  const top = 20;
  const bottom = 20;
  const chartW = 860 - left - right;
  const chartH = 160 - top - bottom;
  const yFor = (value) => top + chartH - (Math.min(value, maxY) / maxY) * chartH;

  driftCtx.save();
  driftCtx.setLineDash([4, 4]);
  driftCtx.strokeStyle = "#000000";
  driftCtx.lineWidth = 1;
  driftCtx.beginPath();
  driftCtx.moveTo(left, yFor(activeThreshold));
  driftCtx.lineTo(860 - right, yFor(activeThreshold));
  driftCtx.stroke();
  driftCtx.restore();

  if (data.length > 0) {
    const step = data.length > 1 ? chartW / (data.length - 1) : 0;
    driftCtx.strokeStyle = "#000000";
    driftCtx.lineWidth = 1;
    driftCtx.beginPath();
    data.forEach((item, index) => {
      const x = data.length > 1 ? left + index * step : left + chartW / 2;
      const y = yFor(item.score);
      if (index === 0) driftCtx.moveTo(x, y);
      else driftCtx.lineTo(x, y);
    });
    driftCtx.stroke();

    data.forEach((item, index) => {
      const x = data.length > 1 ? left + index * step : left + chartW / 2;
      const y = yFor(item.score);
      driftCtx.beginPath();
      driftCtx.arc(x, y, 4, 0, Math.PI * 2);
      driftCtx.fillStyle = item.alert ? "#000000" : "#ffffff";
      driftCtx.fill();
      driftCtx.strokeStyle = "#000000";
      driftCtx.lineWidth = 1;
      driftCtx.stroke();
    });
  }

  driftCtx.fillStyle = "#000000";
  driftCtx.font = "10px Arial";
  driftCtx.fillText("0.0", 4, 160 - bottom);
  driftCtx.fillText(maxY.toFixed(1), 4, top + 8);
}

function clearTable() {
  resultBody.innerHTML = "";
  savedSamples = [];
  customCounter = 0;
  autoRunCounter = 0;
  sampleSelect.innerHTML = "";
  SAMPLES.forEach((sample) => addSelectOption(sample));
  sampleSelect.value = SAMPLES[0].id;
  activeSample = SAMPLES[0];
  activeTokens = cloneTokens(SAMPLES[0].tokens);
  drawSensorMap();
  runActiveSample(false);
  highlightRow(activeSample);
  runLabel.value = "";
  ownFile.value = "";
  ownStatus.textContent = "";
  drawDriftChart();
}

function csvValue(value) {
  return `"${String(value).replace(/"/g, '""')}"`;
}

function exportCsv() {
  const rows = Array.from(resultBody.querySelectorAll("tr"));
  const lines = [];
  lines.push(
    ["Sample", "True", "Pred", "Confidence", "Score", "Threshold", "Alert"]
      .map(csvValue)
      .join(",")
  );
  rows.forEach((row) => {
    const cells = Array.from(row.children).map((cell) => cell.textContent.trim());
    lines.push(cells.map(csvValue).join(","));
  });

  const blob = new Blob([lines.join("\n")], { type: "text/csv" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "fab_drift_runs.csv";
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

async function init() {
  try {
    const response = await fetch("./models/calibration.json");
    calibration = await response.json();
    session = await ort.InferenceSession.create("./models/fab_drift_int8.onnx");
    document.getElementById("statusText").textContent = "Model ready";
    drawLegendGradient();
    setBrush("normal");
    buildSampleSelect();
    buildTable();
    selectSample(SAMPLES[0], true);
  } catch (error) {
    document.getElementById("statusText").textContent = "Error loading model";
    console.error(error);
  }
}

document.getElementById("runOne").addEventListener("click", () => runActiveSample(false));
document.getElementById("runAll").addEventListener("click", runAll);
document.getElementById("randomizeMap").addEventListener("click", randomizeMap);
document.getElementById("resetSample").addEventListener("click", resetSample);
document.getElementById("saveToTable").addEventListener("click", saveToTable);
document.getElementById("loadOwnData").addEventListener("click", loadOwnData);
ownFile.addEventListener("change", handleOwnFile);
document.getElementById("clearTable").addEventListener("click", clearTable);
document.getElementById("exportCsv").addEventListener("click", exportCsv);
brushButtons.forEach((button) => {
  button.addEventListener("click", () => setBrush(button.dataset.brush));
});
sampleSelect.addEventListener("change", () => {
  const sample = findSample(sampleSelect.value);
  if (sample) selectSample(sample, true);
});
init();
