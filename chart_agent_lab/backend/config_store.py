"""Persistent desktop configuration and OS app-data directory management."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import requests

MASK_SENTINEL = "••••••••"


def _normalize_url(url: str) -> str:
    raw = url.strip().rstrip("/")
    if not raw:
        return ""
    parts = urlsplit(raw)
    if not parts.scheme or not parts.netloc:
        return raw
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), parts.query, parts.fragment))


def get_data_dir() -> Path:
    """Resolve persistent app-data directory.

    Priority:
    1. CHART_LAB_DATA_DIR environment variable (set by Electron wrapper to app.getPath('userData'))
    2. ~/Library/Application Support/ChartAgentLab when running as a frozen macOS bundle
    3. chart_agent_lab/data/ in local development
    """
    env_dir = os.getenv("CHART_LAB_DATA_DIR", "").strip()
    if env_dir:
        base = Path(env_dir).expanduser().resolve()
    elif getattr(sys, "frozen", False) and sys.platform == "darwin":
        base = (Path.home() / "Library" / "Application Support" / "ChartAgentLab").resolve()
    else:
        base = (Path(__file__).resolve().parents[1] / "data").resolve()
    base.mkdir(parents=True, exist_ok=True)
    return base


def get_db_path() -> Path:
    return get_data_dir() / "lab.db"


def get_exports_dir() -> Path:
    d = get_data_dir() / "exports"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_config_path() -> Path:
    return get_data_dir() / "config.json"


def _mask_secret(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 6:
        return MASK_SENTINEL
    return f"{value[:3]}{MASK_SENTINEL}{value[-3:]}"


def _defaults() -> dict[str, Any]:
    return {
        "llm_base_url": os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
        "llm_api_key": os.getenv("LLM_API_KEY", ""),
        "llm_model": os.getenv("LLM_MODEL", "qwen2.5:7b"),
        "lab_api_token": os.getenv("LAB_API_TOKEN", ""),
        "swarm_concurrency": int(os.getenv("SWARM_CONCURRENCY", "4")),
        "default_fee_bps": float(os.getenv("DEFAULT_FEE_BPS", "10.0")),
        "default_slippage_bps": float(os.getenv("DEFAULT_SLIPPAGE_BPS", "5.0")),
    }


def _apply_env(cfg: dict[str, Any]) -> None:
    if cfg.get("llm_base_url"):
        os.environ["LLM_BASE_URL"] = str(cfg["llm_base_url"])
    if cfg.get("llm_model"):
        os.environ["LLM_MODEL"] = str(cfg["llm_model"])
    if cfg.get("llm_api_key"):
        os.environ["LLM_API_KEY"] = str(cfg["llm_api_key"])
    elif "LLM_API_KEY" in os.environ and cfg.get("_clear_llm_api_key"):
        os.environ.pop("LLM_API_KEY", None)
    if cfg.get("lab_api_token"):
        os.environ["LAB_API_TOKEN"] = str(cfg["lab_api_token"])
    elif "LAB_API_TOKEN" in os.environ and cfg.get("_clear_lab_api_token"):
        os.environ.pop("LAB_API_TOKEN", None)


class ConfigStore:
    """File-backed JSON settings store under get_data_dir()."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self._explicit_dir = data_dir

    @property
    def data_dir(self) -> Path:
        if self._explicit_dir is not None:
            self._explicit_dir.mkdir(parents=True, exist_ok=True)
            return self._explicit_dir
        return get_data_dir()

    @property
    def config_path(self) -> Path:
        return self.data_dir / "config.json"

    def load_raw(self) -> dict[str, Any]:
        cfg = _defaults()
        if self.config_path.exists():
            try:
                stored = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(stored, dict):
                    cfg.update({k: v for k, v in stored.items() if k in cfg})
            except (OSError, json.JSONDecodeError):
                pass
        cfg["swarm_concurrency"] = max(1, min(16, int(cfg.get("swarm_concurrency", 4))))
        cfg["default_fee_bps"] = max(0.0, min(200.0, float(cfg.get("default_fee_bps", 10.0))))
        cfg["default_slippage_bps"] = max(0.0, min(200.0, float(cfg.get("default_slippage_bps", 5.0))))
        return cfg

    def load_public(self) -> dict[str, Any]:
        cfg = self.load_raw()
        api_key = str(cfg.get("llm_api_key", ""))
        token = str(cfg.get("lab_api_token", ""))
        return {
            "llm_base_url": str(cfg.get("llm_base_url", "")),
            "llm_model": str(cfg.get("llm_model", "")),
            "has_llm_api_key": bool(api_key),
            "llm_api_key_set": bool(api_key),
            "llm_api_key_masked": _mask_secret(api_key),
            "has_lab_api_token": bool(token),
            "lab_api_token_set": bool(token),
            "lab_api_token_masked": _mask_secret(token),
            "swarm_concurrency": int(cfg["swarm_concurrency"]),
            "default_fee_bps": float(cfg["default_fee_bps"]),
            "default_slippage_bps": float(cfg["default_slippage_bps"]),
            "data_dir": str(self.data_dir),
            "db_path": str(self.data_dir / "lab.db"),
        }

    def save(self, updates: dict[str, Any], sync_env: bool = True) -> dict[str, Any]:
        current = self.load_raw()
        clear_flags: dict[str, bool] = {}

        prev_url = _normalize_url(str(current.get("llm_base_url") or ""))
        url_changed = False
        if "llm_base_url" in updates and isinstance(updates["llm_base_url"], str):
            new_url = updates["llm_base_url"].strip()
            url_changed = bool(_normalize_url(new_url) != prev_url)
            current["llm_base_url"] = new_url
        if "llm_model" in updates and isinstance(updates["llm_model"], str):
            current["llm_model"] = updates["llm_model"].strip()

        raw_key_in = updates.get("llm_api_key")
        provided_new_key = isinstance(raw_key_in, str) and bool(raw_key_in.strip()) and MASK_SENTINEL not in raw_key_in
        if updates.get("clear_llm_api_key") or (url_changed and not provided_new_key):
            current["llm_api_key"] = ""
            clear_flags["_clear_llm_api_key"] = True
        elif provided_new_key:
            current["llm_api_key"] = str(raw_key_in).strip()

        if updates.get("clear_lab_api_token"):
            current["lab_api_token"] = ""
            clear_flags["_clear_lab_api_token"] = True
        elif "lab_api_token" in updates and isinstance(updates["lab_api_token"], str):
            val = updates["lab_api_token"].strip()
            if val and MASK_SENTINEL not in val:
                current["lab_api_token"] = val

        if "swarm_concurrency" in updates:
            current["swarm_concurrency"] = max(1, min(16, int(updates["swarm_concurrency"])))
        if "default_fee_bps" in updates:
            current["default_fee_bps"] = max(0.0, min(200.0, float(updates["default_fee_bps"])))
        if "default_slippage_bps" in updates:
            current["default_slippage_bps"] = max(0.0, min(200.0, float(updates["default_slippage_bps"])))

        tmp = self.config_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(current, indent=2, sort_keys=True), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        tmp.replace(self.config_path)

        if sync_env:
            _apply_env({**current, **clear_flags})
        return self.load_public()

    def sync_from_disk(self) -> dict[str, Any]:
        cfg = self.load_raw()
        _apply_env(cfg)
        return cfg

    def test_llm_connection(self, override: dict[str, Any] | None = None) -> dict[str, Any]:
        cfg = self.load_raw()
        saved_url = str(cfg.get("llm_base_url") or "").strip().rstrip("/")
        override_url = str((override or {}).get("llm_base_url") or "").strip().rstrip("/")
        base_url = override_url or saved_url
        model = str((override or {}).get("llm_model") or cfg.get("llm_model") or "").strip()
        raw_key = str((override or {}).get("llm_api_key") or "").strip()
        url_changed = bool(override_url and _normalize_url(override_url) != _normalize_url(saved_url))
        if raw_key and MASK_SENTINEL not in raw_key:
            api_key = raw_key
        elif url_changed:
            # Never send a saved API key to a different override URL
            api_key = ""
        else:
            api_key = str(cfg.get("llm_api_key") or "")

        if not base_url:
            return {"ok": False, "status_code": 0, "model": model, "latency_ms": 0, "message": "LLM base URL is required"}
        is_local = base_url.startswith(("http://localhost", "http://127.0.0.1"))
        if not is_local and not api_key:
            return {"ok": False, "status_code": 0, "model": model, "latency_ms": 0, "message": "API key required for non-local endpoint"}

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        t0 = time.perf_counter()
        try:
            resp = requests.post(
                f"{base_url}/chat/completions",
                headers=headers,
                json={
                    "model": model or "default",
                    "messages": [{"role": "user", "content": "Reply with OK"}],
                    "max_tokens": 5,
                    "temperature": 0,
                },
                timeout=10,
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            if resp.status_code == 200:
                data = resp.json()
                has_choices = isinstance(data, dict) and bool(data.get("choices"))
                if has_choices:
                    return {"ok": True, "status_code": 200, "model": model, "latency_ms": latency_ms, "message": f"Connected ({latency_ms} ms)"}
                return {"ok": False, "status_code": 200, "model": model, "latency_ms": latency_ms, "message": "Endpoint returned 200 but no chat completion choices"}
            return {
                "ok": False,
                "status_code": resp.status_code,
                "model": model,
                "latency_ms": latency_ms,
                "message": f"HTTP {resp.status_code}: {resp.text[:140]}",
            }
        except requests.RequestException as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            return {"ok": False, "status_code": 0, "model": model, "latency_ms": latency_ms, "message": f"Connection failed: {type(exc).__name__}"}

    def discover_ollama_models(self, ollama_url: str = "http://localhost:11434") -> dict[str, Any]:
        """Auto-discover locally installed Ollama models via /api/tags."""
        base = (ollama_url or "http://localhost:11434").strip().rstrip("/").removesuffix("/v1")
        try:
            resp = requests.get(f"{base}/api/tags", timeout=2.0)
            if resp.status_code != 200:
                return {
                    "reachable": False,
                    "base_url": f"{base}/v1",
                    "models": [],
                    "message": f"Ollama returned HTTP {resp.status_code}",
                }
            data = resp.json()
            raw_models = data.get("models") if isinstance(data, dict) else []
            models = []
            for item in raw_models or []:
                if not isinstance(item, dict) or not item.get("name"):
                    continue
                size_bytes = float(item.get("size") or 0.0)
                models.append({
                    "name": str(item["name"]),
                    "size_gb": round(size_bytes / (1024**3), 2) if size_bytes > 0 else 0.0,
                    "modified_at": str(item.get("modified_at") or ""),
                })
            return {
                "reachable": True,
                "base_url": f"{base}/v1",
                "models": models,
                "message": f"Found {len(models)} local Ollama model(s)" if models else "Ollama running (no models pulled yet)",
            }
        except requests.RequestException:
            return {
                "reachable": False,
                "base_url": f"{base}/v1",
                "models": [],
                "message": "Local Ollama not detected on http://localhost:11434",
            }
