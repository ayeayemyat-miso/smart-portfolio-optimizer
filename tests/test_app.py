import io

import numpy as np
import openpyxl
import pytest

from app import dashboard
from core import market_data

ARGS = dict(start="2024-01-01", end="2025-11-28", tickers=["AAPL", "MSFT", "JPM", "JNJ"], goal="sharpe", rf=3,
            benchmark="SPY", capital=10000)


@pytest.fixture(autouse=True)
def offline(monkeypatch, prices):
    monkeypatch.setattr(market_data, "_download", lambda *a: prices)


def text(c):
    if c is None or isinstance(c, (str, int, float)):
        return str(c or "")
    if isinstance(c, (list, tuple)):
        return " ".join(map(text, c))
    return text(getattr(c, "children", None)) + " " + str(getattr(c, "data", ""))


def run(tab, **kw):
    return text(dashboard.show(tab, **{**ARGS, **kw}))


@pytest.mark.parametrize("tab", ["markowitz", "treynor", "value", "monte", "compare"])
@pytest.mark.parametrize("goal", ["sharpe", "min_vol", "equal"])
def test_every_tab_opens(tab, goal):
    assert "went wrong" not in run(tab, goal=goal) and len(run(tab, goal=goal)) > 200


def test_impossible_target_says_so(monkeypatch, prices):
    c, d = prices
    monkeypatch.setattr(market_data, "_download", lambda *a: (c.mul(0.998 ** np.arange(len(c)), axis=0), d))
    for tab in ("markowitz", "monte", "compare"):
        assert "not achievable" in run(tab, goal="target_20", tickers=["AAPL", "MSFT"])


@pytest.mark.parametrize("bad", [dict(start=None), dict(start="2025-12-01"), dict(end="2099-01-01"),
                                 dict(tickers=[]), dict(tickers=None), dict(tickers=["AAPL"])])
def test_bad_input_gives_a_message(bad):
    out = run("markowitz", **bad)
    assert len(out) < 200 and "went wrong" not in out
    assert dashboard.download(1, **{**ARGS, **bad})[0] is None


def test_treynor_in_a_falling_market_still_shows_the_alphas(monkeypatch, prices):
    c, d = prices
    monkeypatch.setattr(market_data, "_download", lambda *a: (c.mul(0.998 ** np.arange(len(c)), axis=0), d))
    out = run("treynor")
    assert "Alpha per year" in out and "did not beat" in out


def test_empty_amount_is_fine():
    assert "Position sizes" not in run("markowitz", capital=None)


def test_excel_report():
    market, rf = dashboard.read_inputs(ARGS["tickers"], "SPY", ARGS["start"], ARGS["end"], 3)
    book = openpyxl.load_workbook(io.BytesIO(dashboard.excel_report(market, "sharpe", rf, "SPY", 10000)))
    assert book.sheetnames == ["Portfolio", "Performance", "Inputs"]
    assert sum(r[2].value for r in book["Portfolio"].iter_rows(min_row=2)) == pytest.approx(1)
