"""Rebuild data/fundamentals.csv from SEC filings (public data).

Run by hand every quarter:  python tools/build_fundamentals.py
Takes each company's latest 10-K and 10-Q:
  EPS, last 12 months = last full year + this year so far - same months last year
  book value per share = latest common equity / diluted shares of that period
"""
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import requests
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.universe import STOCKS  # noqa: E402

# SEC company numbers. The company name SEC returns is printed so they can be checked.
CIKS = {
    "AAPL": 320193, "MSFT": 789019, "NVDA": 1045810, "ORCL": 1341439, "CRM": 1108524, "ADBE": 796343,
    "AMD": 2488, "INTC": 50863, "QCOM": 804328, "TXN": 97476, "GOOGL": 1652044, "META": 1326801,
    "JPM": 19617, "BAC": 70858, "GS": 886982, "AXP": 4962, "V": 1403161, "MA": 1141391,
    "JNJ": 200406, "UNH": 731766, "PFE": 78003, "MRK": 310158, "ABBV": 1551152, "LLY": 59478,
    "WMT": 104169, "COST": 909832, "PG": 80424, "KO": 21344, "HD": 354950, "MCD": 63908,
    "XOM": 34088, "CVX": 93410, "CAT": 18230, "BA": 12927, "GE": 40545,
}
NAMES = {}
UA = {"User-Agent": "portfolio-optimizer-student-project/1.0"}


def facts(cik, tag, unit):
    r = requests.get(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/us-gaap/{tag}.json",
                     headers=UA, timeout=30)
    time.sleep(0.15)
    if r.status_code == 404:
        return []
    r.raise_for_status()
    NAMES[cik] = r.json()["entityName"]
    return [f for f in r.json()["units"].get(unit, []) if f["form"].startswith(("10-K", "10-Q"))]


def by_period(rows):
    """{(start, end): (value, filed)}, keeping the latest filing of each period."""
    return {(date.fromisoformat(f["start"]), date.fromisoformat(f["end"])): (f["val"], f["filed"])
            for f in sorted(rows, key=lambda f: f["filed"]) if "start" in f}


def last_12_months(eps):
    """(EPS, period end, filing date) or None."""
    years = [p for p in eps if 350 <= (p[1] - p[0]).days <= 380]
    if not years:
        return None
    year = max(years, key=lambda p: p[1])
    total, filed = eps[year]
    so_far = [p for p in eps if abs((p[0] - year[1]).days - 1) <= 3 and p[1] > year[1]]
    if not so_far:
        return total, year[1], filed
    now = max(so_far, key=lambda p: p[1])
    before = [p for p in eps if abs((p[0] - year[0]).days) <= 3
              and abs((p[1] - p[0]).days - (now[1] - now[0]).days) <= 8]
    if not before:
        return None
    return total + eps[now][0] - eps[before[0]][0], now[1], eps[now][1]


def instant(rows):
    return {date.fromisoformat(f["end"]): f["val"] for f in sorted(rows, key=lambda f: f["filed"])}


EQUITY = ["StockholdersEquity",
          # Used only where the first is not reported; includes minority interests.
          "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]
SHARES = ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"]


def one(t):
    cik = CIKS[t]
    blank = {"ticker": t, "period_end": "", "eps_12m": "", "book_value_per_share": ""}
    ttm = last_12_months(by_period(facts(cik, "EarningsPerShareDiluted", "USD/shares")))
    if ttm is None or (date.today() - ttm[1]).days > 200:
        return blank        # nothing recent reported in a form we can use
    eps, end, filed = ttm
    shares = equity = None
    for tag in SHARES:
        found = {p: v for p, v in by_period(facts(cik, tag, "shares")).items() if p[1] == end}
        if found:
            value = found[max(found, key=lambda p: p[0])][0]    # the shortest period
            if value > 1e7:     # a few filings give millions by mistake
                shares = value
                break
    for tag in EQUITY:
        equity = instant(facts(cik, tag, "USD")).get(end)
        if equity is not None:
            break
    preferred = instant(facts(cik, "PreferredStockValue", "USD")).get(end, 0)
    factor = 1.0            # splits after the filing are not in its figures yet
    for day, ratio in yf.Ticker(t).splits.items():
        if day.date().isoformat() > filed:
            factor *= ratio
    bvps = round((equity - preferred) / shares / factor, 4) if equity is not None and shares else ""
    return {"ticker": t, "period_end": end.isoformat(), "eps_12m": round(eps / factor, 4),
            "book_value_per_share": bvps}


def main():
    with ThreadPoolExecutor(4) as pool:     # stays well under SEC's 10 requests a second
        rows = list(pool.map(one, STOCKS))
    for r in rows:
        print(NAMES.get(CIKS[r["ticker"]]), r)
    with open(ROOT / "data" / "fundamentals.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
