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


def _too_large(limit: int) -> InputError:
    return InputError([f"The file is too large. The limit is {limit // 1_000_000} MB."])


async def read_capped_body(request: Request, limit: int) -> bytes:
    """Read at most `limit` bytes, using Content-Length when present.

    FastAPI's `request.body()` buffers the complete upload first. Streaming here
    keeps the byte cap enforceable while the body is being received.
    """
    length = request.headers.get("content-length")
    if length:
        try:
            declared = int(length)
        except ValueError:
            raise InputError(["The upload length header was invalid. Try the upload again."]) from None
        if declared > limit:
            raise _too_large(limit)
    parts: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > limit:
            raise _too_large(limit)
        parts.append(chunk)
    return b"".join(parts)


def _validation_response(exc: InputError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"detail": {"message": "The upload could not be checked. Please fix the CSV and try again.",
                            "errors": exc.errors}},
    )


def create_app(cfg: dict | None = None, benchmark_fetcher: Callable[[], pd.Series] | None = None) -> FastAPI:
    cfg = cfg or load_config()
    app = FastAPI(
        title="Backtest Honesty Checker",
        version=str(cfg["app_version"]),
        description="Deterministic checks of uploaded backtest evidence. Not investment advice.",
    )
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/methodology", include_in_schema=False)
    def methodology() -> FileResponse:
        return FileResponse(STATIC / "methodology.html")

    @app.get("/privacy", include_in_schema=False)
    def privacy() -> FileResponse:
        return FileResponse(STATIC / "privacy.html")

    @app.get("/api/v1/health")
    def health() -> dict:
        return {"status": "ok", "schema_version": cfg["schema_version"], "version": str(cfg["app_version"])}

    @app.get("/api/v1/meta")
    def meta() -> dict:
        return {
            "version": str(cfg["app_version"]),
            "schema_version": cfg["schema_version"],
            "benchmark_name": cfg["benchmark"]["name"],
            "disclaimer": "Not financial advice.",
        }

    @app.post("/api/v1/check")
    async def check(
        request: Request,
        variants_tried: int | None = Query(None, ge=1, le=100000),
        costs_included: str | None = Query(None),
        asset_type: str = Query("stocks"),
        starting_capital: float | None = Query(None, gt=0, le=1e12),
        input_kind: str = Query("auto"),
    ) -> JSONResponse:
        try:
            content = await read_capped_body(request, int(cfg["limits"]["max_file_bytes"]))
            included = _tri_state(costs_included)
            if asset_type not in cfg["costs"]["asset_types"]:
                raise InputError([f"asset_type must be one of: {', '.join(cfg['costs']['asset_types'])}."])
            if input_kind not in {"auto", "returns", "equity", "trades"}:
                raise InputError(["input_kind must be auto, returns, equity, or trades."])
            data, facts = parse_upload(
                content, cfg, asset_type=asset_type,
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
            return _validation_response(exc)
        except Exception:  # noqa: BLE001 — the public error boundary must not leak file contents
            # A validation error may quote the broken value back to the person
            # who uploaded it, but an unexpected exception must never echo file
            # contents or a stack trace into the browser or server response.
            return JSONResponse(
                status_code=500,
                content={"detail": {
                    "message": "The checker hit an unexpected problem while reading the file.",
                    "errors": ["Try a smaller or simpler CSV, or compare it with one of the templates. No file details are shown here."],
                }},
            )

    return app


app = create_app()
