# Chart Agent Lab v8.0.0 — macOS Release Checklist

Paper-trading only. Zero paid APIs, zero real broker orders, zero required API keys.

## 1. Build the macOS `.dmg` via GitHub Actions (Recommended)

1. Merge the Chart Agent Lab PRs into `master` in order (`#38` → `#40` → `#42` → v8 PR).
2. Open **GitHub → Actions → Build Chart Agent Lab (macOS App)** (`.github/workflows/build-chart-lab-macos.yml`).
3. Click **Run workflow** on `master` (or push an annotated tag `git tag chart-lab-v8.0.0 && git push origin chart-lab-v8.0.0`).
4. Wait for the `macos-14` (`arm64`) job to complete and download the artifact:
   - `ChartAgentLab-8.0.0-arm64.dmg`
   - `ChartAgentLab-8.0.0-arm64-mac.zip`
5. Open the `.dmg`, drag **ChartAgentLab.app** to `/Applications`, and launch (first launch on unsigned builds: right-click → **Open**).

## 2. Build & Verify Locally (macOS Apple Silicon or Linux Sidecar)

```bash
# 1. Build the React/Vite frontend
cd chart_agent_lab/frontend
npm ci && npm run build

# 2. Build the standalone PyInstaller backend sidecar
cd ../..
pyinstaller --clean --noconfirm \
  --distpath chart_agent_lab/desktop/bin \
  --workpath /tmp/chart-lab-pyi-build \
  chart_agent_lab/backend/chart_lab_backend.spec

# 3. Run the automated cold-start & zero-orphan smoke test
python3 chart_agent_lab/desktop/verify_bundle.py \
  --binary chart_agent_lab/desktop/bin/chart-lab-backend

# 4. Package the macOS .dmg (on macOS)
cd chart_agent_lab/desktop
npm ci && npm run check && npm run dist:mac
```

## 3. Pre-Release Verification Gates

- [ ] `pytest chart_agent_lab/tests/ -q` — 100% pass (0 failures)
- [ ] `ruff check chart_agent_lab/` — 0 errors
- [ ] `cd chart_agent_lab/frontend && npm run build` — 0 TypeScript/Vite errors
- [ ] `node --check chart_agent_lab/desktop/main.js` — exit 0
- [ ] `verify_bundle.py` cold-start smoke test — `version: "8.0.0"`, `paper_only: true`, `price_poller_running: true`, clean shutdown
- [ ] Confirm zero changes outside `chart_agent_lab/`
