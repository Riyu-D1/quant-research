"""Product API tests — static JSON, schema validation, freshness and leak checks.

All inputs are synthetic ledger files. No network, broker, account or secret is
needed; the API must be a read-only view of the same data as the public
scorecard, never a wider view of the paper account.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import meta_api as MA
import meta_dashboard as MD

SCHEMAS = REPO / "api" / "v1" / "schemas"
SHA = "0123456789abcdef" * 4


def write_scorecard_state(root: Path) -> Path:
    state = root / "state"
    state.mkdir()
    (state / "meta_daily.csv").write_text(
        "date,ret,equity,transfer_cost\n"
        "2026-11-27,0.01,101000,0\n"
        "2026-11-30,-0.02,98980,0.0001\n"
        "2026-12-01,0.005,99474.9,0\n"
    )
    (state / "expert_returns_wide.csv").write_text(
        "date,SPY,QV50p\n"
        "2026-11-27,0.008,0.01\n"
        "2026-11-30,-0.01,-0.02\n"
        "2026-12-01,0.002,0.004\n"
    )
    (state / "net_trades.csv").write_text(
        "session,sym,qty,notional,cost_usd,price,side,reason\n"
        "2026-11-30,SPY,1,100,1.25,100,buy,x\n"
        "2026-11-30,AAPL,1,100,0.5,100,buy,x\n"
        "2026-12-01,SPY,1,100,2.0,100,sell,x\n"
    )
    (state / "state.json").write_text(json.dumps({"config_sha256": SHA, "meta": {"equity": 99474.9}}))
    return state


def registry() -> Registry:
    resources = []
    for path in SCHEMAS.glob("*.json"):
        schema = json.loads(path.read_text())
        resources.append((schema["$id"], Resource.from_contents(schema, default_specification=DRAFT202012)))
    return Registry().with_resources(resources)


def validate(obj: dict, schema_name: str, reg: Registry) -> None:
    schema = json.loads((SCHEMAS / schema_name).read_text())
    Draft202012Validator(schema, registry=reg, format_checker=FormatChecker()).validate(obj)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def test_generated_endpoints_validate_against_schemas(tmp_path):
    state = write_scorecard_state(tmp_path)
    out = MA.build_api(state, tmp_path / "site", "2026-12-02T12:00:00Z")
    reg = registry()

    mapping = {
        "index.json": "index.schema.json",
        "bots.json": "bots.schema.json",
        "bots/meta-paper.json": "bot-summary.schema.json",
        "bots/meta-paper/equity.json": "equity.schema.json",
    }
    for endpoint, schema in mapping.items():
        validate(load_json(out / endpoint), schema, reg)
        body = load_json(out / endpoint)
        assert body["status"] == "UNVALIDATED paper results, not advice"
        assert "not investment advice" in body["disclaimer"]

    assert (out / "openapi.json").exists()
    assert (out / "schemas" / "bot-summary.schema.json").exists()
    bots = load_json(out / "bots.json")["bots"]
    assert [b["id"] for b in bots] == ["meta-paper"]
    assert bots[0]["paper_only"] is True and bots[0]["validation_status"] == "unvalidated"

    summary = load_json(out / "bots" / "meta-paper.json")
    met = summary["metrics"]
    assert summary["config_sha256"] == SHA
    assert met["sessions"] == 3 and met["trades_count"] == 3
    assert "net META shadow fills" in met["trades_count_basis"]
    assert met["meta_total_return"] == pytest.approx(-0.005251)
    assert met["spy_total_return"] == pytest.approx(-0.00008416)
    assert met["excess_return"] == pytest.approx(-0.00516684)
    assert met["meta_max_drawdown"] == pytest.approx(-0.02)
    assert met["spy_max_drawdown"] == pytest.approx(-0.01)
    assert met["fees"]["net_trade_cost_usd"] == pytest.approx(3.75)
    assert met["fees"]["transfer_cost_usd"] == pytest.approx(10.1)
    assert met["fees"]["total_usd"] == pytest.approx(13.85)

    rows = load_json(out / "bots" / "meta-paper" / "equity.json")["series"]
    assert [r["date"] for r in rows] == ["2026-11-27", "2026-11-30", "2026-12-01"]
    assert rows[0]["meta_growth_of_100"] == pytest.approx(101.0)
    assert rows[1]["spy_growth_of_100"] == pytest.approx(99.792)
    assert rows[2]["meta_drawdown"] == pytest.approx(-0.0151)


def test_freshness_is_calculated_from_the_new_york_close(tmp_path):
    state = write_scorecard_state(tmp_path)
    fresh = MA.build_api(state, tmp_path / "fresh", "2026-12-02T12:00:00Z")
    q = load_json(fresh / "bots.json")["data_quality"]
    assert q["freshness"] == "fresh"
    assert q["last_close_processed"] == "2026-12-01"
    assert q["age_hours_since_close"] == pytest.approx(15.0)       # 16:00 ET is 21:00 UTC in December

    stale = MA.build_api(state, tmp_path / "stale", "2026-12-06T12:00:00Z")
    q = load_json(stale / "bots.json")["data_quality"]
    assert q["freshness"] == "stale" and q["age_hours_since_close"] > q["freshness_threshold_hours"]
    assert any("older than the freshness threshold" in w for w in q["warnings"])

    future = MA.build_api(state, tmp_path / "future", "2026-12-01T12:00:00Z")
    assert load_json(future / "bots.json")["data_quality"]["freshness"] == "future-dated"

    empty = MA.build_api(tmp_path / "no-state", tmp_path / "empty", "2026-12-02T12:00:00Z")
    body = load_json(empty / "bots" / "meta-paper.json")
    assert body["data_quality"]["freshness"] == "empty"
    assert body["metrics"]["sessions"] == 0 and body["metrics"]["trades_count"] == 0
    assert load_json(empty / "bots" / "meta-paper" / "equity.json")["series"] == []
    validate(body, "bot-summary.schema.json", registry())


def test_no_broker_ids_position_sizes_or_secret_material_leak(tmp_path, monkeypatch):
    state = write_scorecard_state(tmp_path)
    st = json.loads((state / "state.json").read_text())
    st["broker"] = {"account_id": "acct_secret_123", "api_key": "STATE_SECRET_VALUE"}
    (state / "state.json").write_text(json.dumps(st))
    (state / "order_status.csv").write_text("client_order_id,sym,filled_qty\nord_secret_123,AAPL,10\n")
    (state / "account_positions.csv").write_text("sym,qty,market_value\nAAPL,10,123456\n")
    (state / "real_equity.csv").write_text("date,equity\n2026-12-01,123456\n")
    monkeypatch.setenv("ALPACA_META_KEY", "FAKE_META_KEY")
    monkeypatch.setenv("ALPACA_META_SECRET", "FAKE_META_SECRET")

    out = MA.build_api(state, tmp_path / "site", "2026-12-02T12:00:00Z")
    text = "".join((out / p).read_text() for p in
                   ("index.json", "bots.json", "bots/meta-paper.json", "bots/meta-paper/equity.json"))
    forbidden = [
        "acct_secret_123", "ord_secret_123", "STATE_SECRET_VALUE", "FAKE_META_KEY", "FAKE_META_SECRET",
        "client_order_id", "order_status", "account_positions", "real_equity", "portfolio_value",
        "market_value", "filled_qty", "qty",
    ]
    for needle in forbidden:
        assert needle not in text


def test_openapi_describes_the_static_endpoints_and_its_example_is_valid():
    openapi = load_json(REPO / "api" / "v1" / "openapi.json")
    assert openapi["openapi"] == "3.1.0"
    assert openapi["x-status"] == "UNVALIDATED paper results, not advice"
    assert set(openapi["paths"]) == {"/index.json", "/bots.json", "/bots/meta-paper.json",
                                     "/bots/meta-paper/equity.json"}
    reg = registry()
    seen_refs = []
    for path in openapi["paths"].values():
        content = path["get"]["responses"]["200"]["content"]["application/json"]
        ref = content["schema"]["$ref"]
        seen_refs.append(ref)
        assert (REPO / "api" / "v1" / ref).exists(), ref
    example = openapi["paths"]["/bots.json"]["get"]["responses"]["200"]["content"]["application/json"]["example"]
    validate(example, "bots.schema.json", reg)
    assert len(set(seen_refs)) == 4


def test_dashboard_build_writes_the_api_next_to_the_html(tmp_path):
    state = write_scorecard_state(tmp_path)
    page = MD.build(state, tmp_path / "site", tmp_path / "noreplay", tmp_path / "p16")
    assert "api/v1/index.json" in page.read_text()
    assert (tmp_path / "site" / "api" / "v1" / "index.json").exists()
    assert (tmp_path / "site" / "api" / "v1" / "bots" / "meta-paper" / "equity.json").exists()
