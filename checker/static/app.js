const fileInput = document.getElementById("file-input");
const dropZone = document.getElementById("drop-zone");
const fileLabel = document.getElementById("file-label");
const form = document.getElementById("check-form");
const errorBox = document.getElementById("error-box");
const loading = document.getElementById("loading");
const submitButton = form?.querySelector("button[type='submit']");
const results = document.getElementById("results");

let selectedFile = null;
let checkRunning = false;
let currentReport = null;
let downloadUrl = null;

const sampleSettings = {
  "example_1.csv": { variants: "3", costs: "true" },
  "example_2.csv": { variants: "1000", costs: "true" },
  "example_3.csv": { variants: "2", costs: "false" },
  "example_4.csv": { variants: "5", costs: "true" },
  "example_5.csv": { variants: "3", costs: "true" },
};

const statusCopy = {
  pass: { label: "Pass", icon: "✓" },
  warn: { label: "Needs care", icon: "!" },
  not_verified: { label: "Not verified", icon: "?" },
  fail: { label: "Red flag", icon: "×" },
};

function pct(value, digits = 1) {
  return value === null || value === undefined || Number.isNaN(Number(value)) ? "—" : `${(value * 100).toFixed(digits)}%`;
}
function num(value, digits = 2) {
  return value === null || value === undefined || Number.isNaN(Number(value)) ? "—" : Number(value).toFixed(digits);
}
function integer(value) {
  return value === null || value === undefined ? "—" : Math.round(value).toLocaleString();
}
function multiple(value) {
  return value === null || value === undefined ? "—" : `${Number(value).toFixed(2)}×`;
}
function prefersReducedMotion() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function setupTheme() {
  const button = document.querySelector("[data-theme-toggle]");
  if (!button) return;
  const icon = button.querySelector(".theme-icon");
  const text = button.querySelector(".theme-text");
  const systemDark = window.matchMedia("(prefers-color-scheme: dark)");
  function currentTheme() {
    return document.documentElement.dataset.theme || (systemDark.matches ? "dark" : "light");
  }
  function paint() {
    const theme = currentTheme();
    const dark = theme === "dark";
    button.setAttribute("aria-pressed", String(dark));
    button.setAttribute("aria-label", dark ? "Switch to light mode" : "Switch to dark mode");
    if (icon) icon.textContent = dark ? "☀" : "☾";
    if (text) text.textContent = dark ? "Light" : "Dark";
  }
  button.addEventListener("click", () => {
    const next = currentTheme() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("bhc-theme", next); } catch {}
    paint();
  });
  systemDark.addEventListener?.("change", paint);
  paint();
}

async function loadMeta() {
  try {
    const response = await fetch("/api/v1/meta");
    if (!response.ok) return;
    const meta = await response.json();
    for (const node of document.querySelectorAll("[data-app-version]")) node.textContent = meta.version;
  } catch {
    // The version label is helpful but not required for the checker to run.
  }
}

function showError(message, errors = []) {
  if (!errorBox) return;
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
  const help = document.createElement("p");
  const link = document.createElement("a");
  link.href = "#csv-help";
  link.textContent = "Open the CSV format guide";
  link.addEventListener("click", () => {
    const details = document.getElementById("csv-help");
    if (details) details.open = true;
  });
  help.appendChild(link);
  errorBox.appendChild(help);
  errorBox.focus?.();
}

function clearError() {
  if (!errorBox) return;
  errorBox.hidden = true;
  errorBox.replaceChildren();
}

function setFile(file) {
  if (!file) return;
  if (!file.name.toLowerCase().endsWith(".csv")) {
    showError("Please choose a CSV file.", ["Save or export the file as UTF-8 CSV, then try again."]);
    return;
  }
  if (file.size > 2_000_000) {
    showError("The file is larger than the 2 MB limit.", ["Remove extra rows or columns, or split out only the daily result series."]);
    return;
  }
  selectedFile = file;
  fileLabel.textContent = `${file.name} (${Math.max(1, Math.round(file.size / 1024))} KB)`;
  clearError();
}

function setupUpload() {
  if (!dropZone || !fileInput || !form) return;
  dropZone.addEventListener("click", () => fileInput.click());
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
        fileLabel.textContent = `${name} synthetic example loaded`;
        const settings = sampleSettings[name];
        document.getElementById("variants").value = settings.variants;
        document.getElementById("costs-included").value = settings.costs;
        document.getElementById("asset-type").value = "stocks";
        document.getElementById("input-kind").value = "auto";
        await runCheck();
      } catch {
        showError("The example file could not be loaded.", ["Check that the local server is still running, then try again."]);
      } finally {
        button.disabled = false;
      }
    });
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    await runCheck();
  });
}

async function runCheck() {
  if (checkRunning) return;
  if (!selectedFile) {
    showError("Choose a CSV first, or use one of the synthetic example files.", ["The accepted shapes are shown in the CSV format guide."]);
    return;
  }
  clearError();
  checkRunning = true;
  loading.hidden = false;
  submitButton.disabled = true;
  const params = new URLSearchParams();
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
      if (Array.isArray(detail)) {
        showError("The upload could not be checked.", detail.map((item) => item.msg || String(item)));
      } else {
        showError(detail.message || "The upload could not be checked.", detail.errors || []);
      }
      return;
    }
    renderReport(body);
  } catch {
    showError("The checker did not answer.", ["Check that the local server is still running, then try again."]);
  } finally {
    checkRunning = false;
    loading.hidden = true;
    submitButton.disabled = false;
  }
}

function verdictClass(verdict) {
  return verdict.toLowerCase().replaceAll(" ", "-");
}

function topSummary(report) {
  const bad = report.checks.filter((check) => check.status === "fail" || check.status === "warn");
  const unknown = report.checks.filter((check) => check.status === "not_verified");
  if (bad.length) {
    const names = bad.slice(0, 3).map((check) => check.title.toLowerCase()).join(", ");
    return `Top concern${bad.length > 1 ? "s" : ""}: ${names}.`;
  }
  if (unknown.length) {
    const names = unknown.slice(0, 3).map((check) => check.title.toLowerCase()).join(", ");
    return `No failing check was found; the main unknown${unknown.length > 1 ? "s are" : " is"}: ${names}.`;
  }
  return "All seven checks passed within their fixed thresholds.";
}

function renderScore(report) {
  const value = report.score.value;
  const radius = 64;
  const circumference = 2 * Math.PI * radius;
  const fill = document.getElementById("score-gauge-fill");
  fill.style.strokeDasharray = `${(value / 100) * circumference} ${circumference}`;
  fill.style.stroke = report.score.verdict === "No red flags found" ? "var(--pass)" :
    report.score.verdict === "Suspicious" ? "var(--warn)" : "var(--fail)";
  document.getElementById("score-value").textContent = value;
  document.getElementById("score-gauge-title").textContent = `Score ${value} out of 100`;
  const badge = document.getElementById("verdict-badge");
  badge.textContent = report.score.verdict;
  badge.className = `verdict-badge ${verdictClass(report.score.verdict)}`;
  document.getElementById("score-summary").textContent = topSummary(report);
  document.getElementById("score-explanation").textContent =
    `${report.input_summary.rows} rows checked as ${report.input_summary.kind}. ${report.score.explanation}`;
}

function renderEstimate(report) {
  const estimate = report.realistic_return_estimate;
  const range = document.getElementById("realistic-range");
  const explanation = document.getElementById("realistic-explanation");
  if (!estimate.reliable) {
    range.textContent = "Not enough reliable data";
    explanation.textContent = estimate.message;
  } else {
    range.textContent = `${pct(estimate.low)} to ${pct(estimate.high)} a year`;
    explanation.textContent = `${estimate.message} It is not a forecast or promise.`;
  }
}

function renderMetrics(report) {
  const reported = report.metrics.as_reported;
  const net = report.metrics.after_costs;
  const bench = report.metrics.benchmark;
  document.getElementById("metric-cagr").textContent = pct(reported.cagr);
  document.getElementById("metric-net").textContent = pct(net.cagr);
  document.getElementById("metric-sharpe").textContent = num(reported.sharpe);
  document.getElementById("metric-mdd").textContent = pct(reported.max_drawdown);
  document.getElementById("metric-bench").textContent = bench ? pct(bench.cagr) : "—";
  document.getElementById("metric-ir").textContent = num(report.metrics.information_ratio);
  const label = report.input_summary.benchmark_label;
  const benchmarkText = label === "your uploaded benchmark" ?
    "Benchmark supplied in the uploaded file." :
    `${label}, not the SPY fund.`;
  document.getElementById("benchmark-note").textContent = benchmarkText;
  document.getElementById("benchmark-legend").textContent = label === "your uploaded benchmark" ? "Uploaded benchmark" : "Broad US market";
}

function chartSpikes(points) {
  const spikes = [];
  for (const key of ["reported", "after_costs"]) {
    for (let i = 1; i < points.length; i += 1) {
      const before = points[i - 1][key];
      const now = points[i][key];
      if (!before || !now || before <= 0 || now <= 0) continue;
      const change = now / before - 1;
      if (Math.abs(change) >= 0.5) spikes.push({ index: i, key, change });
    }
  }
  spikes.sort((a, b) => Math.abs(b.change) - Math.abs(a.change));
  return spikes.slice(0, 3);
}

function renderChart(points, report) {
  const host = document.getElementById("chart");
  host.replaceChildren();
  const tableBody = document.querySelector("#chart-data-table tbody");
  tableBody.replaceChildren();
  if (!points.length) return;
  document.getElementById("chart-start").textContent = points[0].date;
  document.getElementById("chart-end").textContent = points[points.length - 1].date;

  for (const point of points) {
    const row = document.createElement("tr");
    for (const value of [point.date, multiple(point.reported), multiple(point.after_costs), multiple(point.benchmark)]) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.appendChild(cell);
    }
    tableBody.appendChild(row);
  }

  const width = 1000, height = 330, left = 70, right = 24, top = 24, bottom = 42;
  const values = [];
  for (const point of points) {
    for (const key of ["reported", "after_costs", "benchmark"]) {
      if (point[key] !== null && point[key] !== undefined && point[key] > 0) values.push(Math.log(point[key]));
    }
  }
  let min = Math.min(...values), max = Math.max(...values);
  if (min === max) { min -= 0.05; max += 0.05; }
  const pad = (max - min) * 0.07;
  min -= pad; max += pad;
  const x = (index) => left + (index / Math.max(points.length - 1, 1)) * (width - left - right);
  const y = (value) => top + (1 - (Math.log(Math.max(value, 1e-8)) - min) / (max - min)) * (height - top - bottom);

  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
  svg.setAttribute("aria-hidden", "true");
  const ns = svg.namespaceURI;

  for (let step = 0; step <= 4; step += 1) {
    const logValue = min + ((max - min) * step) / 4;
    const value = Math.exp(logValue);
    const yy = top + (1 - (logValue - min) / (max - min)) * (height - top - bottom);
    const grid = document.createElementNS(ns, "line");
    grid.setAttribute("x1", left); grid.setAttribute("x2", width - right);
    grid.setAttribute("y1", yy); grid.setAttribute("y2", yy);
    grid.setAttribute("stroke", "var(--chart-grid)"); grid.setAttribute("stroke-width", "1");
    svg.appendChild(grid);
    const label = document.createElementNS(ns, "text");
    label.setAttribute("x", 10); label.setAttribute("y", yy + 4);
    label.setAttribute("font-size", "12"); label.setAttribute("fill", "currentColor");
    label.textContent = `${value.toFixed(value < 1 ? 2 : 1)}×`;
    svg.appendChild(label);
  }

  const xLabel = document.createElementNS(ns, "text");
  xLabel.setAttribute("x", width - right); xLabel.setAttribute("y", height - 10);
  xLabel.setAttribute("text-anchor", "end"); xLabel.setAttribute("font-size", "12");
  xLabel.setAttribute("fill", "currentColor");
  xLabel.textContent = "date";
  svg.appendChild(xLabel);
  const yLabel = document.createElementNS(ns, "text");
  yLabel.setAttribute("x", 10); yLabel.setAttribute("y", 14);
  yLabel.setAttribute("font-size", "12"); yLabel.setAttribute("fill", "currentColor");
  yLabel.textContent = "growth (log scale)";
  svg.appendChild(yLabel);

  function addSeries(key, colour, widthPx, dash = "") {
    let segment = [];
    const segments = [];
    points.forEach((point, index) => {
      const value = point[key];
      if (value === null || value === undefined || value <= 0) {
        if (segment.length > 1) segments.push(segment);
        segment = [];
      } else {
        segment.push(`${x(index).toFixed(2)},${y(value).toFixed(2)}`);
      }
    });
    if (segment.length > 1) segments.push(segment);
    for (const seg of segments) {
      const line = document.createElementNS(ns, "polyline");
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

  addSeries("benchmark", "#8060bf", 2.2, "7 5");
  addSeries("reported", "#718096", 2.5);
  addSeries("after_costs", "var(--accent)", 3.2);

  const spikes = chartSpikes(points);
  for (const spike of spikes) {
    const point = points[spike.index];
    const value = point[spike.key];
    if (!value) continue;
    const cx = x(spike.index), cy = y(value);
    const marker = document.createElementNS(ns, "circle");
    marker.setAttribute("cx", cx); marker.setAttribute("cy", cy); marker.setAttribute("r", 7);
    marker.setAttribute("fill", "var(--fail)"); marker.setAttribute("stroke", "var(--surface)");
    marker.setAttribute("stroke-width", "2");
    svg.appendChild(marker);
    const label = document.createElementNS(ns, "text");
    label.setAttribute("x", Math.min(cx + 10, width - 145));
    label.setAttribute("y", Math.max(cy - 10, 18));
    label.setAttribute("font-size", "12"); label.setAttribute("font-weight", "700");
    label.setAttribute("fill", "var(--fail)");
    label.textContent = `possible data spike (${pct(spike.change, 0)})`;
    svg.appendChild(label);
  }

  host.appendChild(svg);
  const reportedCagr = report.metrics.as_reported.cagr;
  const netCagr = report.metrics.after_costs.cagr;
  const summary = document.getElementById("chart-summary");
  if (report.costs.cost_independent_check) {
    summary.textContent = `Costs take the annual return from ${pct(reportedCagr)} before costs to ${pct(netCagr)} after the fixed cost model.`;
  } else {
    summary.textContent = `The uploaded claim says costs are included, but that claim is not independently verified; the after-cost line is unchanged.`;
  }
  const spikeText = spikes.length ? ` One possible data spike is marked.` : "";
  host.setAttribute("aria-label", `Line chart comparing reported growth, after-cost growth, and the market benchmark. ${summary.textContent}${spikeText}`);
}

function checkNumber(check) {
  if (check.number === null || check.number === undefined) return "not available";
  if (check.id === "market") return `information ratio ${num(check.number)}`;
  if (check.id === "luck") return `luck-adjusted confidence ${pct(check.number, 0)}`;
  if (check.id === "costs") return `cost drag ${pct(check.number)}/yr`;
  if (check.id === "sample_size") return `${integer(check.number)} return days`;
  if (check.id === "too_good") return `Sharpe ratio ${num(check.number)}`;
  return `${integer(check.number)} flagged row(s)`;
}

function renderChecks(checks) {
  const grid = document.getElementById("check-cards");
  grid.replaceChildren();
  for (const check of checks) {
    const copy = statusCopy[check.status];
    const card = document.createElement("article");
    card.className = `check-card ${check.status}`;

    const top = document.createElement("div");
    top.className = "check-top";
    const title = document.createElement("h3");
    title.textContent = check.title;
    const pill = document.createElement("span");
    pill.className = "status-pill";
    pill.textContent = `${copy.icon} ${copy.label}`;
    top.append(title, pill);

    const reason = document.createElement("p");
    reason.className = "check-reason";
    reason.textContent = check.reason;

    const explain = document.createElement("dl");
    explain.className = "check-explain";
    for (const [term, text] of [["What this means", check.meaning], ["How to fix it", check.fix]]) {
      const row = document.createElement("div");
      const dt = document.createElement("dt");
      dt.textContent = term;
      const dd = document.createElement("dd");
      dd.textContent = text;
      row.append(dt, dd);
      explain.appendChild(row);
    }

    const meta = document.createElement("div");
    meta.className = "check-meta";
    const number = document.createElement("span");
    number.textContent = checkNumber(check);
    const weight = document.createElement("span");
    weight.textContent = `weight ${check.weight} points`;
    meta.append(number, weight);

    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "Numbers behind this check";
    const pre = document.createElement("pre");
    pre.textContent = JSON.stringify(check.details, null, 2);
    details.append(summary, pre);
    card.append(top, reason, explain, meta, details);
    grid.appendChild(card);
  }
}

function renderWarnings(report) {
  const warningsPanel = document.getElementById("warnings-panel");
  const warningsList = document.getElementById("warnings-list");
  warningsList.replaceChildren();
  warningsPanel.hidden = report.warnings.length === 0;
  for (const warning of report.warnings) {
    const li = document.createElement("li");
    li.textContent = warning;
    warningsList.appendChild(li);
  }
}

function renderReport(report) {
  currentReport = report;
  document.body.classList.add("report-mode");
  results.hidden = false;
  renderScore(report);
  renderEstimate(report);
  renderMetrics(report);
  renderChart(report.equity_curve.points, report);
  renderChecks(report.checks);
  renderWarnings(report);
  document.getElementById("disclaimer-text").textContent = report.disclaimer;
  document.getElementById("generated-at").textContent = report.generated_at.replace("T", " ").replace("Z", " UTC");
  results.scrollIntoView({ behavior: prefersReducedMotion() ? "auto" : "smooth", block: "start" });
  results.focus({ preventScroll: true });
}

function setupReportActions() {
  document.getElementById("new-check")?.addEventListener("click", () => {
    document.body.classList.remove("report-mode");
    results.hidden = true;
    currentReport = null;
    document.getElementById("checker")?.scrollIntoView({ behavior: prefersReducedMotion() ? "auto" : "smooth" });
    dropZone?.focus({ preventScroll: true });
  });
  document.getElementById("print-report")?.addEventListener("click", () => window.print());
  document.getElementById("download-json")?.addEventListener("click", () => {
    if (!currentReport) return;
    if (downloadUrl) URL.revokeObjectURL(downloadUrl);
    const blob = new Blob([JSON.stringify(currentReport, null, 2)], { type: "application/json" });
    downloadUrl = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = downloadUrl;
    link.download = "backtest-honesty-report.json";
    document.body.appendChild(link);
    link.click();
    link.remove();
  });
}

setupTheme();
loadMeta();
setupUpload();
setupReportActions();
