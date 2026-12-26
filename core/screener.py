"""Value ranking: how cheap each stock is compared with the others in the app.

Three factors, each turned into a rank from 0 (most expensive) to 100 (cheapest)
and averaged with equal weight:
    earnings yield = EPS of the last 12 months / price  (P/E upside down, so losses rank last)
    book yield     = book value / price (P/B upside down)
    dividend yield = dividends paid in the last 12 months / price
It is a ranking, not a buy or sell recommendation.
"""
from pathlib import Path

import pandas as pd

from core.universe import STOCKS, name, sector

FILE = Path(__file__).resolve().parents[1] / "data" / "fundamentals.csv"
MIN_FACTORS = 2


def load_fundamentals(path=FILE):
    return pd.read_csv(path, index_col="ticker")


def screen(close, dividends, fundamentals=None):
    """Rank every stock that has a price. close/dividends are the full tables."""
    f = load_fundamentals() if fundamentals is None else fundamentals
    tickers = [t for t in STOCKS if t in close.columns and close[t].notna().any()]
    f = f.reindex(tickers)
    price = close[tickers].ffill().iloc[-1]
    year_ago = close.index[-1] - pd.DateOffset(years=1)
    out = pd.DataFrame(index=tickers)
    out["name"] = [name(t) for t in tickers]
    out["sector"] = [sector(t) for t in tickers]
    out["price"] = price
    out["period_end"] = f["period_end"]
    out["earnings_yield"] = f["eps_12m"] / price
    # Negative book value (heavy share buybacks) says nothing about cheapness.
    out["book_yield"] = (f["book_value_per_share"] / price).where(f["book_value_per_share"] > 0)
    if close.index[0] <= year_ago + pd.Timedelta(days=7):
        paid = dividends.reindex(columns=tickers).loc[lambda d: d.index > year_ago].sum()
        out["dividend_yield"] = paid / price
    else:
        out["dividend_yield"] = float("nan")
    out["pe"] = (1 / out["earnings_yield"]).where(out["earnings_yield"] > 0)
    out["pb"] = 1 / out["book_yield"]
    factors = out[["earnings_yield", "book_yield", "dividend_yield"]]
    ranks = factors.rank(method="average")
    ranks = (ranks - 1) / (factors.notna().sum() - 1) * 100
    out["factors_used"] = factors.notna().sum(axis=1)
    out["score"] = ranks.mean(axis=1).where(out["factors_used"] >= MIN_FACTORS)
    return out.sort_values("score", ascending=False, na_position="last")
