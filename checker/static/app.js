const fileInput = document.getElementById("file-input");
const dropZone = document.getElementById("drop-zone");
const fileLabel = document.getElementById("file-label");
const form = document.getElementById("check-form");
const errorBox = document.getElementById("error-box");
const loading = document.getElementById("loading");
const submitButton = form.querySelector("button[type='submit']");
const results = document.getElementById("results");

let selectedFile = null;
let checkRunning = false;

const sampleSettings = {
  "honest_realistic.csv": { variants: "3", costs: "true" },
  "overfit_lucky.csv": { variants: "1000", costs: "true" },
  "ignored_costs.csv": { variants: "2", costs: "false" },
  "too_smooth_martingale.csv": { variants: "5", costs: "true" },
  "dirty_data.csv": { variants: "3", costs: "true" },
};

function showError(message, errors = []) {
  errorBox.hidden = false;
  errorBox.replaceChildren();
  const strong = document.createElement("strong");
  strong.textContent = message;
  errorBox.appendChild(strong);
  if (errors.length) {
    const list = document.createElement("ul");
    for (const item of errors) {
      const li = document.createElement("li");
      li.textContent = item;
      list.appendChild(li);
    }
    errorBox.appendChild(list);
  }
}

function clearError() {
  errorBox.hidden = true;
  errorBox.replaceChildren();
}

function setFile(file) {
  if (!file) return;
  if (!file.name.toLowerCase().endsWith(".csv")) {
    showError("Please choose a CSV file.");
    return;
  }
  if (file.size > 2_000_000) {
    showError("The file is larger than the 2 MB v1 limit.");
    return;
  }
  selectedFile = file;
  fileLabel.textContent = `${file.name} (${Math.max(1, Math.round(file.size / 1024))} KB)`;
  clearError();
}

dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    fileInput.click();
  }
});
fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
for (const eventName of ["dragenter", "dragover"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("dragging");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragging");
  });
}
dropZone.addEventListener("drop", (event) => setFile(event.dataTransfer.files[0]));

for (const button of document.querySelectorAll("[data-sample]")) {
  button.addEventListener("click", async () => {
    clearError();
    const name = button.dataset.sample;
    try {
      button.disabled = true;
      const response = await fetch(`/static/samples/${name}`);
      if (!response.ok) throw new Error("sample missing");
      const blob = await response.blob();
      selectedFile = new File([blob], name, { type: "text/csv" });
      fileLabel.textContent = `${name} sample loaded`;
      const settings = sampleSettings[name];
      document.getElementById("variants").value = settings.variants;
      document.getElementById("costs-included").value = settings.costs;
      document.getElementById("asset-type").value = "stocks";
      document.getElementById("input-kind").value = "auto";
      await runCheck();
    } catch {
      showError("The sample file could not be loaded.");
    } finally {
      button.disabled = false;
    }
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  await runCheck();
});

async function runCheck() {
  if (checkRunning) return;
  if (!selectedFile) {
    showError("Choose a CSV first, or use one of the sample files.");
    return;
  }
  clearError();
  checkRunning = true;
  loading.hidden = false;
  submitButton.disabled = true;
  const params = new URLSearchParams();
  params.set("filename", selectedFile.name);
  params.set("asset_type", document.getElementById("asset-type").value);
  params.set("input_kind", document.getElementById("input-kind").value);
  const variants = document.getElementById("variants").value;
  const costs = document.getElementById("costs-included").value;
  const capital = document.getElementById("starting-capital").value;
  if (variants) params.set("variants_tried", variants);
  if (costs) params.set("costs_included", costs);
  if (capital) params.set("starting_capital", capital);
  try {
    const response = await fetch(`/api/v1/check?${params}`, {
      method: "POST",
      headers: { "Content-Type": "text/csv" },
      body: selectedFile,
    });
    const body = await response.json();
    if (!response.ok) {
      const detail = body.detail || {};
      showError(detail.message || "The upload could not be checked.", detail.errors || []);
      results.hidden = true;
      return;
    }
    renderReport(body);
  } catch {
    showError("The checker did not answer. Is the local server still running?");
  } finally {
    checkRunning = false;
    loading.hidden = true;
    submitButton.disabled = false;
  }
}

function pct(value, digits = 1) {
  return value === null || value === undefined ? "—" : `${(value * 100).toFixed(digits)}%`;
}
function num(value, digits = 2) {
  return value === null || value === undefined ? "—" : Number(value).toFixed(digits);
}
function integer(value) {
  return value === null || value === undefined ? "—" : Math.round(value).toLocaleString();
}

function checkNumber(check) {
  if (check.number === null || check.number === undefined) return "not available";
  if (check.id === "market") return `IR ${num(check.number)}`;
  if (check.id === "luck") return `luck-adjusted confidence ${pct(check.number, 0)}`;
  if (check.id === "costs") return `cost drag ${pct(check.number)}/yr`;
  if (check.id === "sample_size") return `${integer(check.number)} return days`;
  if (check.id === "too_good") return `Sharpe ${num(check.number)}`;
  return `${integer(check.number)} flagged row(s)`;
}

function renderReport(report) {
  results.hidden = false;
  document.getElementById("score-value").textContent = report.score.value;
  document.getElementById("verdict").textContent = report.score.verdict;
  document.getElementById("score-explanation").textContent =
    `${report.input_summary.rows} rows checked as ${report.input_summary.kind}. ${report.score.explanation}`;
  const ring = document.getElementById("score-ring");
  const degrees = Math.round(report.score.value * 3.6);
  const colour = report.score.verdict === "looks real" ? "#087f5b" : report.score.verdict === "suspicious" ? "#d08a00" : "#b42318";
  ring.style.background = `conic-gradient(${colour} ${degrees}deg, #e5eaf2 ${degrees}deg)`;

  const estimate = report.realistic_return_estimate;
  document.getElementById("realistic-range").textContent = `${pct(estimate.low)} to ${pct(estimate.high)} a year`;
  const reported = report.metrics.as_reported;
  const net = report.metrics.after_costs;
  const bench = report.metrics.benchmark;
  document.getElementById("metric-cagr").textContent = pct(reported.cagr);
  document.getElementById("metric-net").textContent = pct(net.cagr);
  document.getElementById("metric-sharpe").textContent = num(reported.sharpe);
  document.getElementById("metric-mdd").textContent = pct(reported.max_drawdown);
  document.getElementById("metric-bench").textContent = bench ? pct(bench.cagr) : "—";
  document.getElementById("metric-ir").textContent = num(report.metrics.information_ratio);

  renderChart(report.equity_curve.points);
  renderChecks(report.checks);

  const warningsPanel = document.getElementById("warnings-panel");
  const warningsList = document.getElementById("warnings-list");
  warningsList.replaceChildren();
  warningsPanel.hidden = report.warnings.length === 0;
  for (const warning of report.warnings) {
    const li = document.createElement("li");
    li.textContent = warning;
    warningsList.appendChild(li);
  }
  document.getElementById("disclaimer-text").textContent = report.disclaimer;
  results.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderChecks(checks) {
  const grid = document.getElementById("check-cards");
  grid.replaceChildren();
  for (const check of checks) {
    const card = document.createElement("article");
    card.className = `check-card ${check.status}`;
    const top = document.createElement("div");
    top.className = "check-top";
    const title = document.createElement("h3");
    title.textContent = check.title;
    const pill = document.createElement("span");
    pill.className = "status-pill";
    pill.textContent = check.status;
    top.append(title, pill);

    const reason = document.createElement("p");
    reason.className = "check-reason";
    reason.textContent = check.reason;

    const meta = document.createElement("div");
    meta.className = "check-meta";
    const number = document.createElement("span");
    number.textContent = checkNumber(check);
    const weight = document.createElement("span");
    weight.textContent = `worth ${check.weight} points`;
    meta.append(number, weight);

    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "Numbers behind this check";
    const pre = document.createElement("pre");
    pre.textContent = JSON.stringify(check.details, null, 2);
    details.append(summary, pre);
    card.append(top, reason, meta, details);
    grid.appendChild(card);
  }
}

function renderChart(points) {
  const host = document.getElementById("chart");
  host.replaceChildren();
  if (!points.length) return;
  document.getElementById("chart-start").textContent = points[0].date;
  document.getElementById("chart-end").textContent = points[points.length - 1].date;

  const width = 1000, height = 320, left = 58, right = 18, top = 18, bottom = 34;
  const values = [];
  for (const point of points) {
    for (const key of ["reported", "after_costs", "benchmark"]) {
      if (point[key] !== null && point[key] !== undefined) values.push(point[key]);
    }
  }
  let min = Math.min(...values), max = Math.max(...values);
  if (min === max) { min -= 0.01; max += 0.01; }
  const pad = (max - min) * 0.06;
  min -= pad; max += pad;
  const x = (index) => left + (index / Math.max(points.length - 1, 1)) * (width - left - right);
  const y = (value) => top + (1 - (value - min) / (max - min)) * (height - top - bottom);

  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("preserveAspectRatio", "none");
  for (let step = 0; step <= 4; step++) {
    const value = min + ((max - min) * step) / 4;
    const yy = y(value);
    const grid = document.createElementNS("http://www.w3.org/2000/svg", "line");
    grid.setAttribute("x1", left); grid.setAttribute("x2", width - right);
    grid.setAttribute("y1", yy); grid.setAttribute("y2", yy);
    grid.setAttribute("stroke", "#e1e7ef"); grid.setAttribute("stroke-width", "1");
    svg.appendChild(grid);
    const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
    label.setAttribute("x", 8); label.setAttribute("y", yy + 4);
    label.setAttribute("font-size", "12"); label.setAttribute("fill", "#65758c");
    label.textContent = value.toFixed(2);
    svg.appendChild(label);
  }

  function addSeries(key, colour, widthPx, dash = "") {
    let segment = [];
    const segments = [];
    points.forEach((point, index) => {
      const value = point[key];
      if (value === null || value === undefined) {
        if (segment.length > 1) segments.push(segment);
        segment = [];
      } else {
        segment.push(`${x(index).toFixed(2)},${y(value).toFixed(2)}`);
      }
    });
    if (segment.length > 1) segments.push(segment);
    for (const seg of segments) {
      const line = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
      line.setAttribute("points", seg.join(" "));
      line.setAttribute("fill", "none");
      line.setAttribute("stroke", colour);
      line.setAttribute("stroke-width", widthPx);
      line.setAttribute("stroke-linecap", "round");
      line.setAttribute("stroke-linejoin", "round");
      if (dash) line.setAttribute("stroke-dasharray", dash);
      svg.appendChild(line);
    }
  }

  addSeries("benchmark", "#9e6adf", 2, "6 5");
  addSeries("reported", "#65758c", 2.4);
  addSeries("after_costs", "#2457d6", 3);
  host.appendChild(svg);
}
