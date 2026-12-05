from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from checker.config import load_config
from checker.ingest import InputError, parse_upload
from checker.report import analyze

STATIC = Path(__file__).resolve().parent / "static"


def _tri_state(value: str | None) -> bool | None:
    if value is None or value == "" or value.lower() in {"unknown", "not_sure"}:
        return None
    if value.lower() in {"true", "1", "yes"}:
        return True
    if value.lower() in {"false", "0", "no"}:
        return False
    raise InputError(["costs_included must be true, false, or unknown."])


def create_app(cfg: dict | None = None, benchmark_fetcher: Callable[[], pd.Series] | None = None) -> FastAPI:
    cfg = cfg or load_config()
    app = FastAPI(
        title="Backtest Honesty Checker",
        version="1.0.0",
        description="Deterministic checks of uploaded backtest evidence. Not investment advice.",
    )
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/v1/health")
    def health() -> dict:
        return {"status": "ok", "schema_version": cfg["schema_version"]}

    @app.post("/api/v1/check")
    async def check(
        request: Request,
        filename: str = Query("upload.csv", max_length=120),
        variants_tried: int | None = Query(None, ge=1, le=100000),
        costs_included: str | None = Query(None),
        asset_type: str = Query("stocks"),
        starting_capital: float | None = Query(None, gt=0, le=1e12),
        input_kind: str = Query("auto"),
    ) -> JSONResponse:
        content = await request.body()
        try:
            included = _tri_state(costs_included)
            if asset_type not in cfg["costs"]["asset_types"]:
                raise InputError([f"asset_type must be one of: {', '.join(cfg['costs']['asset_types'])}."])
            if input_kind not in {"auto", "returns", "equity", "trades"}:
                raise InputError(["input_kind must be auto, returns, equity, or trades."])
            safe_name = Path(filename).name or "upload.csv"
            data, facts = parse_upload(
                content, safe_name, cfg, asset_type=asset_type,
                starting_capital=starting_capital, input_kind=input_kind,
            )
            report = await asyncio.to_thread(
                analyze, data, facts, cfg,
                variants_tried=variants_tried,
                costs_included=included,
                benchmark_fetcher=benchmark_fetcher,
            )
            return JSONResponse(report)
        except InputError as exc:
            return JSONResponse(
                status_code=422,
                content={"detail": {"message": "The upload could not be checked. Please fix the CSV and try again.",
                                    "errors": exc.errors}},
            )

    return app


app = create_app()
