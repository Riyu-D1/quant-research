#!/usr/bin/env python3
"""Automated cold-start smoke test for the Chart Agent Lab v10 desktop backend bundle.

Verifies:
1. Cold start with a brand-new empty CHART_LAB_DATA_DIR (zero pre-existing DBs or keys).
2. /api/health returns 200 OK with version == "10.0.0", paper_only == True, and price_poller_running == True.
3. All core v10 endpoints (/api/onboarding/status, /api/diagnostics, /api/autopilot/status,
   /api/broker/state, /api/mtf/context, /api/regimes/current, /mcp/tools, /) return HTTP 200.
4. SQLite persistence databases are created cleanly inside the empty user-data directory.
5. Clean SIGTERM shutdown leaves zero orphan backend processes.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _get_json(url: str, timeout: float = 5.0) -> tuple[int, dict]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return int(resp.status), json.loads(raw)


def _get_status(url: str, timeout: float = 5.0) -> int:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return int(resp.status)


def verify_bundle(binary_path: Path | None = None, *, use_python: bool = False, timeout_sec: float = 25.0) -> dict:
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory(prefix="chart-lab-v10-coldstart-") as tmp_dir:
        env = os.environ.copy()
        env["CHART_LAB_DATA_DIR"] = tmp_dir
        env["CHART_LAB_HOST"] = "127.0.0.1"
        env["CHART_LAB_PORT"] = str(port)
        env.pop("LAB_API_TOKEN", None)

        if use_python or binary_path is None:
            repo_root = Path(__file__).resolve().parents[2]
            env["PYTHONPATH"] = str(repo_root)
            cmd = [sys.executable, "-m", "chart_agent_lab.backend.desktop_entry", "--host", "127.0.0.1", "--port", str(port)]
        else:
            cmd = [str(binary_path), "--host", "127.0.0.1", "--port", str(port)]

        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            deadline = time.time() + timeout_sec
            health_payload = None
            while time.time() < deadline:
                if proc.poll() is not None:
                    stderr = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", errors="replace")
                    raise RuntimeError(f"Backend exited prematurely (code {proc.returncode}): {stderr[-500:]}")
                try:
                    code, payload = _get_json(f"{base}/api/health", timeout=2.0)
                    if code == 200:
                        health_payload = payload
                        break
                except (urllib.error.URLError, OSError, json.JSONDecodeError):
                    time.sleep(0.25)
            if health_payload is None:
                raise RuntimeError(f"Backend did not respond to /api/health within {timeout_sec}s")

            assert health_payload.get("version") == "10.0.0", f"Expected version 10.0.0, got {health_payload}"
            assert health_payload.get("paper_only") is True, f"Expected paper_only=True, got {health_payload}"
            assert health_payload.get("price_poller_running") is True, f"Expected price_poller_running=True, got {health_payload}"

            checks = {
                "health": health_payload,
                "root_html": _get_status(f"{base}/"),
                "onboarding": _get_json(f"{base}/api/onboarding/status")[1],
                "diagnostics": _get_json(f"{base}/api/diagnostics")[1],
                "autopilot": _get_json(f"{base}/api/autopilot/status")[1],
                "broker": _get_json(f"{base}/api/broker/state")[1],
                "mtf": _get_json(f"{base}/api/mtf/context?symbol=BTCUSDT&interval=5m&source=synthetic")[1],
                "regimes": _get_json(f"{base}/api/regimes/current?symbol=BTCUSDT&interval=5m&source=synthetic")[1],
                "skills": _get_json(f"{base}/api/skills")[1],
                "protections": _get_json(f"{base}/api/protections")[1],
                "mcp_tools": len(_get_json(f"{base}/mcp/tools")[1].get("tools", [])),
            }
            assert checks["root_html"] == 200
            assert checks["onboarding"].get("zero_config_ready") is True
            assert checks["diagnostics"].get("version") == "10.0.0"
            assert len(checks["skills"].get("skills", [])) == 5
            for db_name in ("pro_broker.db", "autopilot.db", "alerts.db", "skills.db"):
                assert (Path(tmp_dir) / db_name).exists(), f"Missing cold-start SQLite DB: {db_name}"
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=8.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3.0)
            if proc.poll() is None:
                raise RuntimeError(f"Orphan backend process survived termination (pid={proc.pid})")

        return {
            "ok": True,
            "version": health_payload["version"],
            "paper_only": health_payload["paper_only"],
            "price_poller_running": health_payload["price_poller_running"],
            "mcp_tools": checks["mcp_tools"],
            "clean_shutdown_exit_code": proc.returncode,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Cold-start smoke test for Chart Agent Lab v10 bundle")
    parser.add_argument("--binary", type=Path, default=None, help="Path to PyInstaller chart-lab-backend binary")
    parser.add_argument("--python", action="store_true", help="Run via python -m chart_agent_lab.backend.desktop_entry")
    args = parser.parse_args()
    summary = verify_bundle(args.binary, use_python=args.python)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
