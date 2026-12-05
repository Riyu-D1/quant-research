from __future__ import annotations

import io
import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator, FormatChecker

from checker import benchmark as bm
from checker import checks as CK
from checker.app import create_app
from checker.config import load_config
from checker.ingest import InputError, parse_upload
from checker.report import analyze

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()
SAMPLES = REPO / "checker" / "static" / "samples"
SCHEMA = json.loads((REPO / "api" / "v1" / "schemas" / "checker-report.schema.json").read_text())

SAMPLE_OPTIONS = {
    "honest_realistic.csv": ("looks real", 3, True),
    "overfit_lucky.csv": ("suspicious", 1000, True),
    "ignored_costs.csv": ("suspicious", 2, False),
    "too_smooth_martingale.csv": ("suspicious", 5, True),
    "dirty_data.csv": ("likely fake", 3, True),
}


def analyse_bytes(content: bytes, variants=3, included=True):
    data, facts = parse_upload(content, "test.csv", CFG, asset_type="stocks", starting_capital=10000)
    return analyze(data, facts, CFG, variants_tried=variants, costs_included=included)


@pytest.fixture(scope="module")
def sample_reports():
    out = {}
    for name, (_verdict, variants, included) in SAMPLE_OPTIONS.items():
        content = (SAMPLES / name).read_bytes()
        data, facts = parse_upload(content, name, CFG, asset_type="stocks")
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
    data, facts = parse_upload(returns_csv(), "r.csv", CFG)
    assert data.kind == "returns" and len(data.returns) == 300 and facts["duplicate_rows"] == 0
    days = pd.bdate_range("2021-01-04", periods=10)
    text = "date,value\n" + "\n".join(f"{d.date()},{100000 * 1.001 ** i}" for i, d in enumerate(days))
    data, _facts = parse_upload(text.encode(), "e.csv", CFG)
    assert data.kind == "equity" and len(data.returns) == 9
    assert data.returns.iloc[0] == pytest.approx(0.001, rel=1e-4)


def test_parse_trade_list_derives_equity_turnover_and_cost_inputs():
    content = b"""date,symbol,side,qty,price,fees
2020-01-02,AAA,buy,100,10,1
2020-01-03,AAA,sell,50,11,1
2020-01-06,AAA,sell,50,12,0
"""
    data, facts = parse_upload(content, "t.csv", CFG, starting_capital=10000, input_kind="trades")
    assert data.kind == "trades" and data.n_trades == 3
    assert data.equity.iloc[0] == pytest.approx(10000)
    assert data.equity.iloc[-1] == pytest.approx(10148)
    assert data.turnover.max() == pytest.approx(0.1)
    assert facts["weekend_rows"] == 0
    assert any("approximation" in a for a in data.assumptions)


def test_upload_validation_errors_are_plain_and_specific():
    with pytest.raises(InputError, match="date column"):
        parse_upload(b"value\n1\n2\n3\n", "bad.csv", CFG)
    with pytest.raises(InputError, match="could not be read|not numbers"):
        parse_upload(b"date,return\n2020-01-01,abc\n2020-01-02,abc\n2020-01-03,abc\n", "bad.csv", CFG)
    with pytest.raises(InputError, match="-100%"):
        parse_upload(b"date,return\n2020-01-01,-1.2\n2020-01-02,0\n2020-01-03,0\n", "bad.csv", CFG)
    with pytest.raises(InputError, match="too large"):
        parse_upload(b"x" * (CFG["limits"]["max_file_bytes"] + 1), "big.csv", CFG)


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
    data, facts = parse_upload(content, "dirty.csv", CFG)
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
        r"\b(?:you should|we recommend|recommended|recommendation to|consider)\s+(?:buy|sell|hold)|"
        r"\b(?:buy|sell)\s+(?:now|today|this|these|shares?|stocks?|crypto)\b|"
        r"\bwill\s+(?:make money|be profitable|earn)\b|\bguaranteed returns?\b",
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
    content = (SAMPLES / "honest_realistic.csv").read_bytes()
    response = client.post(
        "/api/v1/check?filename=honest.csv&variants_tried=3&costs_included=true&asset_type=stocks",
        content=content,
        headers={"Content-Type": "text/csv"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["schema_version"] == "checker-report-v1"
    assert body["score"]["verdict"] == "looks real"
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
