"""Daily prices from Yahoo Finance.

There is no made-up fallback: if real prices cannot be loaded the caller gets a
DataError with a message for the user. Nothing is kept in shared variables that
one visitor could change for another; the cache is keyed by the date range.
"""
import threading
import time
from dataclasses import dataclass, field
from datetime import date, timedelta

import pandas as pd
import yfinance as yf

from core.universe import BENCHMARKS, STOCKS

MIN_RETURNS = 126          # about six months
CACHE_SECONDS = 60 * 60
CACHE_ENTRIES = 6

_cache = {}
_lock = threading.Lock()


class DataError(Exception):
    """A problem the user should read about."""


@dataclass
class Market:
    returns: pd.DataFrame      # selected stocks, daily
    benchmark: pd.Series       # daily
    last_price: pd.Series      # selected stocks, last close
    start: date                # first return actually used
    end: date
    notes: list = field(default_factory=list)


def _download(tickers, start, end):
    # yfinance leaves the end date out, so ask for one day more.
    raw = yf.download(tickers, start=start, end=end + timedelta(days=1),
                      auto_adjust=True, actions=True, progress=False,
                      threads=False, group_by="column")
    if raw is None or raw.empty:
        return pd.DataFrame(), pd.DataFrame()
    close = raw["Close"].dropna(axis=1, how="all")
    dividends = raw["Dividends"] if "Dividends" in raw else pd.DataFrame()
    return close, dividends


def load_prices(start, end, download=None):
    """All stocks and benchmarks for a date range: (close, dividends)."""
    key = (start, end)
    with _lock:
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < CACHE_SECONDS:
            return hit[1], hit[2]
        fetch = download or _download
        tickers = list(STOCKS) + list(BENCHMARKS)
        try:
            close, dividends = fetch(tickers, start, end)
            missing = [t for t in tickers if t not in close.columns]
            if missing and not close.empty:
                more, more_div = fetch(missing, start, end)
                if not more.empty:
                    close = close.join(more, how="outer")
                    extra = [c for c in more_div.columns if c not in dividends.columns]
                    dividends = dividends.join(more_div[extra], how="outer")
        except Exception as exc:
            raise DataError("Yahoo Finance could not be reached. Please try again in a few minutes.") from exc
        if close.empty:
            raise DataError("Yahoo Finance returned no prices for these dates. "
                            "Please try again in a few minutes or choose other dates.")
        close.index = pd.to_datetime(close.index).tz_localize(None)
        dividends.index = pd.to_datetime(dividends.index).tz_localize(None)
        if all(t in close.columns for t in tickers):     # never keep a partial answer
            _cache[key] = (time.time(), close, dividends)
            while len(_cache) > CACHE_ENTRIES:
                del _cache[min(_cache, key=lambda k: _cache[k][0])]
        return close, dividends


def check_dates(start, end, today=None):
    today = today or date.today()
    if not start or not end:
        raise DataError("Choose a start date and an end date.")
    if start >= end:
        raise DataError("The end date must be after the start date.")
    if end > today:
        raise DataError("The end date cannot be in the future.")


def get_market(tickers, benchmark, start, end, download=None, today=None):
    """Aligned returns for the chosen stocks and benchmark only."""
    check_dates(start, end, today)
    tickers = [t for t in dict.fromkeys(tickers or []) if t in STOCKS]
    if len(tickers) < 2:
        raise DataError("Choose at least two stocks.")
    if benchmark not in BENCHMARKS:
        raise DataError("Choose a benchmark.")
    close, _ = load_prices(start, end, download)
    notes = []
    absent = [t for t in tickers if t not in close.columns]
    if absent:
        notes.append(f"No prices were available for {', '.join(absent)}, so they are left out.")
        tickers = [t for t in tickers if t not in absent]
        if len(tickers) < 2:
            raise DataError("Fewer than two of the chosen stocks have prices for these dates.")
    if benchmark not in close.columns:
        raise DataError("Prices for the chosen benchmark are not available for these dates.")
    prices = close[tickers + [benchmark]].dropna()
    returns = prices.pct_change().dropna()
    if len(returns) < MIN_RETURNS:
        raise DataError(f"Only {len(returns)} days have prices for every chosen stock. "
                        f"At least {MIN_RETURNS} (about six months) are needed for a meaningful result.")
    first = prices.index[0].date()
    if (first - start).days > 10:
        notes.append(f"The analysis starts on {first:%d %b %Y}, the first day with prices for every chosen stock.")
    return Market(returns=returns[tickers], benchmark=returns[benchmark],
                  last_price=prices[tickers].iloc[-1], start=returns.index[0].date(),
                  end=returns.index[-1].date(), notes=notes)
