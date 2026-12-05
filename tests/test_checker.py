from __future__ import annotations

import ast
import asyncio
import inspect
import io
import json
import logging
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator, FormatChecker

import checker.app as app_module
from checker import benchmark as bm
from checker import checks as CK
from checker.app import create_app, read_capped_body
from checker.config import load_config
from checker.guidance import GUIDANCE, STATUSES
from checker.ingest import InputError, parse_upload
from checker.pagegen import render_methodology, render_privacy
from checker.report import analyze

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()
SAMPLES = REPO / "checker" / "static" / "samples"
SCHEMA = json.loads((REPO / "api" / "v1" / "schemas" / "checker-report.schema.json").read_text())

SAMPLE_OPTIONS = {
    "example_1.csv": ("No red flags found", 3, True),
    "example_2.csv": ("Suspicious", 1000, True),
    "example_3.csv": ("Suspicious", 2, False),
    "example_4.csv": ("Suspicious", 5, True),
    "example_5.csv": ("Serious red flags", 3, True),
}


def analyse_bytes(content: bytes, variants=3, included=True):
    data, facts = parse_upload(content, CFG, asset_type="stocks", starting_capital=10000)
    return analyze(data, facts, CFG, variants_tried=variants, costs_included=included)


@pytest.fixture(scope="module")
def sample_reports():
    out = {}
    for name, (_verdict, variants, included) in SAMPLE_OPTIONS.items():
        content = (SAMPLES / name).read_bytes()
        data, facts = parse_upload(content, CFG, asset_type="stocks")
        out[name] = analyze(data, facts, CFG, variants_tried=variants, costs_included=included)
    return out


def returns_csv(rows: int = 300, value: float = 0.001) -> bytes:
    days = pd.bdate_range("2021-01-04", periods=rows)
    text = "date,return\n" + "\n".join(f"{d.date()},{value}" for d in days)
    return text.encode()


def test_benchmark_parser_and_offline_fetcher():
    csv_text = "header\n,Mkt-RF,SMB,HML,RF\n20200102,1.00,0.1,0.1,0.01\n20200103,-0.50,0.1,0.1,0.01\n"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("ff.csv", csv_text)
    series = bm.ken_french_market(buf.getvalue())
    assert series.iloc[0] == pytest.approx(0.0101)
    fetched = bm.fetch_market_returns(CFG, offline={CFG["benchmark"]["url"]: buf.getvalue()})
    assert fetched.equals(series)
    r = pd.Series(0.001, index=pd.bdate_range("2020-01-02", periods=2))
    aligned, info = bm.align_benchmark(r, series, min_overlap=40)
    assert aligned is None and info["overlap_days"] == 2


def test_parse_equity_and_returns_inputs():
    data, facts = parse_upload(returns_csv(), CFG)
    assert data.kind == "returns" and len(data.returns) == 300 and facts["duplicate_rows"] == 0
    days = pd.bdate_range("2021-01-04", periods=10)
    text = "date,value\n" + "\n".join(f"{d.date()},{100000 * 1.001 ** i}" for i, d in enumerate(days))
    data, _facts = parse_upload(text.encode(), CFG)
    assert data.kind == "equity" and len(data.returns) == 9
    assert data.returns.iloc[0] == pytest.approx(0.001, rel=1e-4)


def test_parse_trade_list_derives_equity_turnover_and_cost_inputs():
    content = b"""date,symbol,side,qty,price,fees
2020-01-02,AAA,buy,100,10,1
2020-01-03,AAA,sell,50,11,1
2020-01-06,AAA,sell,50,12,0
"""
    data, facts = parse_upload(content, CFG, starting_capital=10000, input_kind="trades")
    assert data.kind == "trades" and data.n_trades == 3
    assert data.equity.iloc[0] == pytest.approx(10000)
    assert data.equity.iloc[-1] == pytest.approx(10148)
    assert data.turnover.max() == pytest.approx(0.1)
    assert facts["weekend_rows"] == 0
    assert any("approximation" in a for a in data.assumptions)


def test_upload_validation_errors_are_plain_and_specific():
    with pytest.raises(InputError, match="date column"):
        parse_upload(b"value\n1\n2\n3\n", CFG)
    with pytest.raises(InputError, match="could not be read|is not a number"):
        parse_upload(b"date,return\n2020-01-01,abc\n2020-01-02,abc\n2020-01-03,abc\n", CFG)
    with pytest.raises(InputError, match="-100%"):
        parse_upload(b"date,return\n2020-01-01,-1.2\n2020-01-02,0\n2020-01-03,0\n", CFG)
    with pytest.raises(InputError, match="too large"):
        parse_upload(b"x" * (CFG["limits"]["max_file_bytes"] + 1), CFG)


def test_market_check_flags_extreme_outperformance():
    metrics = {"ir": 3.4, "ar": 1.8, "te": 0.1}
    bench = {"ar": 0.08}
    out = CK.check_market(metrics, bench, CFG)
    assert out["status"] == "fail" and out["number"] == pytest.approx(3.4)


def test_luck_check_penalizes_many_variants():
    rng = np.random.default_rng(4)
    r = pd.Series(rng.normal(0.0, 0.008, 300) + 0.0003, index=pd.bdate_range("2021-01-04", periods=300))
    metrics = {"sharpe": float(r.mean() / r.std() * math.sqrt(252))}
    few = CK.check_luck(r, metrics, 1, False, CFG)
    many = CK.check_luck(r, metrics, 10000, False, CFG)
    assert few["status"] in {"pass", "warn"}
    assert many["status"] == "fail"
    assert many["details"]["variants_counted"] == 10000


def test_cost_check_flags_costs_that_remove_the_positive_return():
    before = {"ar": 0.10}
    after = {"ar": -0.01}
    details = {"cost_drag_annual": 0.12, "turnover_annual": 8.0, "roundtrip_bps": 16,
               "cost_independent_check": True, "costs_were_said_included": False}
    out = CK.check_costs(before, after, details, CFG)
    assert out["status"] == "fail" and "costs" in out["reason"]


def test_sample_size_check_flags_short_records():
    r = pd.Series(0.001, index=pd.bdate_range("2024-01-02", periods=40))
    out = CK.check_sample_size(r, 0, None, CFG)
    assert out["status"] == "fail" and out["details"]["return_days"] == 40


def test_too_good_check_flags_smoothness_and_tail_shape():
    days = pd.bdate_range("2020-01-02", periods=300)
    smooth = pd.Series(0.0008, index=days) + pd.Series(np.linspace(-0.00001, 0.00001, 300), index=days)
    smooth.iloc[100] = -0.06
    stats = CK.distribution_stats(smooth)
    assert stats["tail_ratio"] > 20
    out = CK.check_too_good(smooth, {"sharpe": 1.2, "mdd": -0.08}, CFG)
    assert out["status"] == "fail"
    assert any("large losses" in x for x in out["details"]["red_flags"])


def test_data_hygiene_flags_dirty_inputs():
    days = list(pd.bdate_range("2021-01-04", periods=120))
    values = []
    equity = 100000.0
    for i, day in enumerate(days):
        equity *= 1.001 if i != 60 else 2.5
        if i == 61:
            equity /= 2.5
        values.append(equity)
    rows = [f"{d.date()},{v}" for d, v in zip(days, values)]
    rows += [rows[40], rows[40], rows[41]]
    content = ("date,equity\n" + "\n".join(rows)).encode()
    data, facts = parse_upload(content, CFG)
    out = CK.check_data_hygiene(data.returns, facts, data.rows, CFG, "stocks")
    assert facts["duplicate_rows"] == 3
    assert out["status"] == "fail"
    assert out["details"]["extreme_jump_rows"] >= 1


def test_lookahead_check_uses_optional_fill_evidence_and_labels_it_a_hint():
    trades = pd.DataFrame({
        "_parsed_date": pd.to_datetime(["2021-01-04", "2021-01-05"]),
        "price": [101.0, 99.0], "high": [100.0, 101.0], "low": [90.0, 91.0],
        "close": [100.0, 99.0],
    })
    out = CK.check_lookahead(trades, CFG)
    assert out["status"] == "fail"
    assert out["details"]["hint_only"] is True
    assert out["details"]["outside_day_range_rows"] == 1


def test_five_samples_get_their_expected_verdicts_and_validate_against_schema(sample_reports):
    validator = Draft202012Validator(SCHEMA, format_checker=FormatChecker())
    for name, (verdict, _variants, _included) in SAMPLE_OPTIONS.items():
        report = sample_reports[name]
        validator.validate(report)
        assert report["score"]["verdict"] == verdict, name
        assert report["schema_version"] == "checker-report-v1"
        assert len(report["checks"]) == 7
        assert report["equity_curve"]["points"]


def test_report_text_contains_no_trade_recommendations_or_promises(sample_reports):
    forbidden = re.compile(
        r"\b(?:you should|we recommend|recommended|recommendation to|consider)\s+(?:buy|sell|hold|invest|trade)|"
        r"\b(?:buy|sell|trade|invest in)\s+(?:now|today|this|these|shares?|stocks?|crypto)\b|"
        r"\bwill\s+(?:make money|be profitable|earn|beat the market)\b|\bguaranteed (?:returns?|profits?)\b|\brisk-free profit\b|\bcannot lose\b",
        re.IGNORECASE,
    )

    def strings(obj):
        if isinstance(obj, str):
            yield obj
        elif isinstance(obj, dict):
            for value in obj.values():
                yield from strings(value)
        elif isinstance(obj, list):
            for value in obj:
                yield from strings(value)

    for report in sample_reports.values():
        assert "not investment advice" in report["disclaimer"]
        for text in strings(report):
            assert not forbidden.search(text), text


def test_api_check_endpoint_accepts_raw_csv_and_returns_versioned_report():
    client = TestClient(create_app())
    content = (SAMPLES / "example_1.csv").read_bytes()
    response = client.post(
        "/api/v1/check?variants_tried=3&costs_included=true&asset_type=stocks",
        content=content,
        headers={"Content-Type": "text/csv"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["schema_version"] == "checker-report-v1"
    assert body["score"]["verdict"] == "No red flags found"
    Draft202012Validator(SCHEMA, format_checker=FormatChecker()).validate(body)


def test_api_validation_and_limits_are_clear():
    client = TestClient(create_app())
    bad = client.post("/api/v1/check", content=b"not,a,csv\n1,2,3\n")
    assert bad.status_code == 422
    detail = bad.json()["detail"]
    assert detail["message"] == "The upload could not be checked. Please fix the CSV and try again."
    assert detail["errors"]
    wrong_asset = client.post("/api/v1/check?asset_type=moon", content=returns_csv())
    assert wrong_asset.status_code == 422
    assert "asset_type" in wrong_asset.json()["detail"]["errors"][0]
    too_big = client.post("/api/v1/check", content=b"x" * (CFG["limits"]["max_file_bytes"] + 1))
    assert too_big.status_code == 422
    assert "too large" in too_big.json()["detail"]["errors"][0]
    many_rows = returns_csv(CFG["limits"]["max_rows"] + 1)
    too_many = client.post("/api/v1/check", content=many_rows)
    assert too_many.status_code == 422
    assert "rows" in too_many.json()["detail"]["errors"][0]


def test_health_endpoint():
    client = TestClient(create_app())
    assert client.get("/api/v1/health").json()["schema_version"] == "checker-report-v1"


def test_self_reported_costs_are_not_verified_and_never_full_credit(sample_reports):
    before = {"ar": 0.10}
    after = {"ar": 0.09}
    details = {"cost_drag_annual": 0.0, "turnover_annual": None, "roundtrip_bps": 16,
               "cost_independent_check": False, "costs_were_said_included": True}
    out = CK.check_costs(before, after, details, CFG)
    assert out["status"] == "not_verified"
    assert "cannot independently prove" in out["reason"]
    report = sample_reports["example_1.csv"]
    cost_check = next(c for c in report["checks"] if c["id"] == "costs")
    assert cost_check["status"] == "not_verified"
    assert report["score"]["credits"]["costs"] == pytest.approx(cost_check["weight"] * CFG["credit"]["not_verified"])
    assert report["score"]["credits"]["costs"] < cost_check["weight"]


def test_missing_fill_evidence_is_not_verified_not_a_pass():
    out = CK.check_lookahead(None, CFG)
    assert out["status"] == "not_verified"
    assert out["meaning"] and out["fix"]


def test_dirty_data_range_is_suppressed_and_clean_range_is_bounded(sample_reports):
    dirty = sample_reports["example_5.csv"]["realistic_return_estimate"]
    assert dirty["reliable"] is False
    assert dirty["low"] is None and dirty["high"] is None
    assert dirty["message"] == "Not enough reliable data to estimate a realistic annual return range."
    clean = sample_reports["example_1.csv"]["realistic_return_estimate"]
    assert clean["reliable"] is True
    assert clean["low"] >= -0.99
    assert clean["high"] <= sample_reports["example_1.csv"]["metrics"]["after_costs"]["cagr"] + 1e-12


class FakeStreamRequest:
    def __init__(self, chunks: list[bytes], content_length: int | None = None):
        self.headers = {} if content_length is None else {"content-length": str(content_length)}
        self.chunks = chunks
        self.yielded = 0

    async def stream(self):
        for chunk in self.chunks:
            self.yielded += 1
            yield chunk


def test_request_body_cap_uses_content_length_before_reading():
    limit = CFG["limits"]["max_file_bytes"]
    request = FakeStreamRequest([b"x" * 100], content_length=limit + 1)

    async def run():
        with pytest.raises(InputError, match="too large"):
            await read_capped_body(request, limit)

    asyncio.run(run())
    assert request.yielded == 0


def test_request_body_cap_stops_streaming_after_cap():
    limit = 100
    request = FakeStreamRequest([b"x" * 90, b"x" * 20, b"never-read"])

    async def run():
        with pytest.raises(InputError, match="too large"):
            await read_capped_body(request, limit)

    asyncio.run(run())
    assert request.yielded == 2


def test_exact_size_body_is_streamed_and_returned():
    request = FakeStreamRequest([b"abc", b"def"], content_length=6)

    async def run():
        return await read_capped_body(request, 6)

    assert asyncio.run(run()) == b"abcdef"
    assert request.yielded == 2


def test_upload_is_not_written_to_disk(monkeypatch):
    writes = []

    def record_write_bytes(self, data, *args, **kwargs):
        writes.append((str(self), "bytes", len(data)))
        raise AssertionError(f"unexpected write_bytes to {self}")

    def record_write_text(self, data, *args, **kwargs):
        writes.append((str(self), "text", len(data)))
        raise AssertionError(f"unexpected write_text to {self}")

    def public_benchmark():
        return pd.Series(0.0002, index=pd.bdate_range("2020-01-02", periods=782))

    monkeypatch.setattr(Path, "write_bytes", record_write_bytes)
    monkeypatch.setattr(Path, "write_text", record_write_text)
    client = TestClient(create_app(benchmark_fetcher=public_benchmark))
    response = client.post(
        "/api/v1/check?variants_tried=3&costs_included=true&asset_type=stocks",
        content=returns_csv(300),
        headers={"Content-Type": "text/csv"},
    )
    assert response.status_code == 200
    assert response.json()["input_summary"]["benchmark_source"] == "ken-french-us-market"
    assert writes == []


def test_checker_modules_do_not_make_network_calls_outside_benchmark():
    for path in (REPO / "checker").glob("*.py"):
        tree = ast.parse(path.read_text())
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".")[0])
        network_libraries = {"requests", "httpx", "httpx2", "aiohttp", "urllib3"}
        if path.name == "benchmark.py":
            assert "requests" in imports
        else:
            assert not imports & network_libraries, path


def test_benchmark_fetcher_asks_only_for_the_public_benchmark_file(monkeypatch, tmp_path):
    csv_text = "header\n,Mkt-RF,SMB,HML,RF\n20200102,1.00,0.1,0.1,0.01\n"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("ff.csv", csv_text)
    calls = []

    class FakeFetcher:
        def __init__(self, web, cache_dir=None, offline=None):
            assert cache_dir == tmp_path

        def get(self, url, ttl_s=None):
            calls.append(url)
            return bm.webdata.Resp(buf.getvalue())

    monkeypatch.setattr(bm.webdata, "Fetcher", FakeFetcher)
    series = bm.fetch_market_returns(CFG, cache_dir=tmp_path)
    assert len(series) == 1
    assert calls == [CFG["benchmark"]["url"]]


def test_filename_is_not_sent_or_returned(sample_reports):
    js = (REPO / "checker" / "static" / "app.js").read_text()
    assert 'params.set("filename"' not in js
    assert "filename" not in SCHEMA["properties"]["input_summary"]["properties"]
    for report in sample_reports.values():
        assert "filename" not in report["input_summary"]
    app = create_app()
    route = next(r for r in app.routes if getattr(r, "path", None) == "/api/v1/check" and "POST" in r.methods)
    assert "filename" not in inspect.signature(route.endpoint).parameters


def test_unexpected_error_does_not_echo_upload_content(monkeypatch, caplog):
    marker = "UNIQUE_UPLOAD_MARKER_8f3d2"

    def boom(*_args, **_kwargs):
        raise RuntimeError(marker)

    monkeypatch.setattr(app_module, "parse_upload", boom)
    client = TestClient(create_app())
    with caplog.at_level(logging.ERROR):
        response = client.post("/api/v1/check", content=returns_csv())
    assert response.status_code == 500
    assert marker not in response.text
    assert marker not in caplog.text
    assert "unexpected problem" in response.json()["detail"]["message"]


def test_templates_parse_cleanly():
    shapes = {"template_returns.csv": "returns", "template_equity.csv": "equity", "template_trades.csv": "trades"}
    for name, kind in shapes.items():
        content = (REPO / "checker" / "static" / "templates" / name).read_bytes()
        data, _facts = parse_upload(content, CFG, input_kind=kind, starting_capital=10000)
        assert data.kind == kind
        assert len(data.returns) >= 2


def test_every_check_and_status_has_meaning_and_fix_text(sample_reports):
    assert set(GUIDANCE) == set(CFG["weights"])
    for check_id, rows in GUIDANCE.items():
        assert set(rows) == set(STATUSES)
        for status, copy in rows.items():
            assert len(copy["meaning"]) >= 20, (check_id, status)
            assert len(copy["fix"]) >= 20, (check_id, status)
    for report in sample_reports.values():
        for check in report["checks"]:
            assert check["meaning"] and check["fix"]


def iter_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from iter_strings(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from iter_strings(value)


def no_advice_pattern():
    return re.compile(
        r"\b(?:you should|we recommend|recommended|recommendation to|consider)\s+(?:buy|sell|hold|invest|trade)|"
        r"\b(?:buy|sell|trade|invest in)\s+(?:now|today|this|these|shares?|stocks?|crypto)\b|"
        r"\bwill\s+(?:make money|be profitable|earn|beat the market)\b|\bguaranteed (?:returns?|profits?)\b|\brisk-free profit\b|\bcannot lose\b",
        re.IGNORECASE,
    )


def test_static_html_and_report_text_contain_no_trade_advice(sample_reports):
    forbidden = no_advice_pattern()
    for name in ("index.html", "methodology.html", "privacy.html"):
        text = (REPO / "checker" / "static" / name).read_text()
        assert not forbidden.search(text), name
    for report in sample_reports.values():
        assert "not investment advice" in report["disclaimer"]
        for text in iter_strings(report):
            assert not forbidden.search(text), text


def test_ui_never_uses_accusatory_labels():
    forbidden = re.compile(r"\b(?:fake|fraud)\b", re.IGNORECASE)
    for name in ("index.html", "methodology.html", "privacy.html", "app.js"):
        assert not forbidden.search((REPO / "checker" / "static" / name).read_text()), name
    assert forbidden.search(json.dumps(GUIDANCE)) is None


def test_validation_message_names_row_column_bad_value_and_fix():
    content = b"date,return\n2020-13-01,0.01\n2020-01-02,0.01\n2020-01-03,0.01\n"
    with pytest.raises(InputError) as caught:
        parse_upload(content, CFG)
    message = caught.value.errors[0]
    assert "Row 2" in message
    assert "column 'date'" in message
    assert "2020-13-01" in message
    assert "not a real date" in message
    assert "YYYY-MM-DD" in message


def test_methodology_and_privacy_pages_are_generated_and_current():
    assert (REPO / "checker" / "static" / "methodology.html").read_text() == render_methodology(CFG)
    assert (REPO / "checker" / "static" / "privacy.html").read_text() == render_privacy()
    methodology = render_methodology(CFG)
    assert "not implemented" in methodology and "PBO" in methodology
    assert "PBO score" not in methodology
    assert str(CFG["thresholds"]["market"]["ir_warn"]) in methodology
    assert "broad US market, not the SPY fund" in methodology


def test_accessibility_and_print_features_are_present_in_static_assets():
    index = (REPO / "checker" / "static" / "index.html").read_text()
    css = (REPO / "checker" / "static" / "styles.css").read_text()
    for name in ("index.html", "methodology.html", "privacy.html"):
        html = (REPO / "checker" / "static" / name).read_text()
        assert "github.com" not in html.lower()
        assert "open source" not in html.lower()
    assert "skip-link" in index
    assert 'role="alert"' in index
    assert "aria-live" in index
    assert "chart-data-table" in index
    assert "@media print" in css
    assert "prefers-color-scheme" in css
    assert "prefers-reduced-motion" in css
    assert "@media (max-width: 480px)" in css


def test_meta_endpoint_exposes_single_version_source():
    client = TestClient(create_app())
    response = client.get("/api/v1/meta")
    assert response.status_code == 200
    assert response.json()["version"] == str(CFG["app_version"])
    assert response.json()["benchmark_name"] == CFG["benchmark"]["name"]
