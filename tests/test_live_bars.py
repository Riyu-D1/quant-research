import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quant_research import live as LV  # noqa: E402


def fake_pages(*_args, **_kwargs):
    yield {"AAA": [
        {"t": "2026-01-02T05:00:00Z", "c": 10.0},
        {"t": "2026-01-05T05:00:00Z", "c": 11.0},
    ]}


def test_alpaca_bars_normalises_05z_stamps_to_eastern_trading_dates(monkeypatch):
    monkeypatch.setattr(LV, "_bar_pages", fake_pages)
    closes = LV.alpaca_bars(
        "k", "s", ["AAA"], pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-05"),
        now=pd.Timestamp("2026-01-05T22:30:00Z"))
    assert list(closes.index) == [pd.Timestamp("2026-01-02"), pd.Timestamp("2026-01-05")]
    assert closes.loc[pd.Timestamp("2026-01-05"), "AAA"] == 11.0


def test_alpaca_bars_drops_todays_unfinished_bar_but_keeps_it_after_close(monkeypatch):
    monkeypatch.setattr(LV, "_bar_pages", fake_pages)
    preclose = LV.alpaca_bars(
        "k", "s", ["AAA"], pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-05"),
        now=pd.Timestamp("2026-01-05T20:00:00Z"))
    assert list(preclose.index) == [pd.Timestamp("2026-01-02")]
    postclose = LV.alpaca_bars(
        "k", "s", ["AAA"], pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-05"),
        now=pd.Timestamp("2026-01-05T21:30:00Z"))
    assert list(postclose.index) == [pd.Timestamp("2026-01-02"), pd.Timestamp("2026-01-05")]
