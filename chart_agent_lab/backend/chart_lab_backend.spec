# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building the standalone Chart Agent Lab backend binary."""

from pathlib import Path

block_cipher = None

SPEC_DIR = Path(SPECPATH).resolve()
LAB_DIR = SPEC_DIR.parent
REPO_ROOT = LAB_DIR.parent
FRONTEND_DIST = LAB_DIR / "frontend" / "dist"
SKILLS_DIR = LAB_DIR / "skills"

datas = []
if FRONTEND_DIST.exists():
    datas.append((str(FRONTEND_DIST), "frontend_dist"))
if SKILLS_DIR.exists():
    datas.append((str(SKILLS_DIR), "skills"))

hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.protocols.websockets.websockets_impl",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    "websockets",
    "websockets.legacy",
    "websockets.legacy.client",
    "websockets.legacy.server",
    "httpx",
    "httpcore",
    "anyio",
    "anyio._backends._asyncio",
    "chart_agent_lab.backend.alerts",
    "chart_agent_lab.backend.app",
    "chart_agent_lab.backend.api",
    "chart_agent_lab.backend.autopilot",
    "chart_agent_lab.backend.autopilot_runner",
    "chart_agent_lab.backend.config_store",
    "chart_agent_lab.backend.confluence",
    "chart_agent_lab.backend.engine",
    "chart_agent_lab.backend.export_dataset",
    "chart_agent_lab.backend.learner",
    "chart_agent_lab.backend.llm",
    "chart_agent_lab.backend.markets",
    "chart_agent_lab.backend.mcp_server",
    "chart_agent_lab.backend.memory",
    "chart_agent_lab.backend.mtf",
    "chart_agent_lab.backend.orderflow",
    "chart_agent_lab.backend.paper_broker",
    "chart_agent_lab.backend.patterns",
    "chart_agent_lab.backend.price_poller",
    "chart_agent_lab.backend.regime_context",
    "chart_agent_lab.backend.regimes",
    "chart_agent_lab.backend.rule_strategies",
    "chart_agent_lab.backend.replay",
    "chart_agent_lab.backend.risk_guard",
    "chart_agent_lab.backend.sizing",
    "chart_agent_lab.backend.skills",
    "chart_agent_lab.backend.strategy_sandbox",
    "chart_agent_lab.backend.swarm",
    "chart_agent_lab.backend.tournament",
]

a = Analysis(
    [str(SPEC_DIR / "desktop_entry.py")],
    pathex=[str(REPO_ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["torch", "scipy", "matplotlib", "pandas", "sklearn", "tkinter"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="chart-lab-backend",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)
