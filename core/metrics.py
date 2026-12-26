"""Performance and risk measures. Everything is a decimal (0.12 means 12%);
the screens do the formatting. rf is an annual rate."""
import numpy as np
import pandas as pd

DAYS = 252


def expected_return(r):
    """Average daily return x 252: the input to portfolio theory."""
    return r.mean() * DAYS


def realised_return(r):
    """Compound growth per year that an investor would really have had."""
    return (1 + r).prod() ** (DAYS / len(r)) - 1


def volatility(r):
    return r.std() * np.sqrt(DAYS)


def sharpe(r, rf):
    v = volatility(r)
    return (expected_return(r) - rf) / v if v > 1e-12 else np.nan


def sortino(r, rf):
    shortfall = np.minimum(r - rf / DAYS, 0)
    d = np.sqrt((shortfall ** 2).mean()) * np.sqrt(DAYS)
    return (expected_return(r) - rf) / d if d > 1e-12 else np.nan


def max_drawdown(r):
    wealth = np.concatenate([[1.0], (1 + np.asarray(r)).cumprod()])
    return (wealth / np.maximum.accumulate(wealth) - 1).min()


def calmar(r):
    d = max_drawdown(r)
    return realised_return(r) / abs(d) if d < 0 else np.nan


def information_ratio(r, benchmark):
    active = r - benchmark
    te = active.std() * np.sqrt(DAYS)
    return active.mean() * DAYS / te if te > 1e-12 else np.nan


def var_cvar(r, confidence=0.95):
    """One-day historical VaR and CVaR, both as losses (positive = loss)."""
    cut = np.percentile(r, (1 - confidence) * 100)
    return -cut, -np.asarray(r)[np.asarray(r) <= cut].mean()


def rolling_sharpe(r, rf, window=63):
    roll = r.rolling(window)
    return ((roll.mean() * DAYS - rf) / (roll.std() * np.sqrt(DAYS))).dropna()


def summary(r, benchmark, rf):
    v95, c95 = var_cvar(r, 0.95)
    v99, _ = var_cvar(r, 0.99)
    return {
        "Realised return (per year)": (realised_return(r), "pct"),
        "Volatility (per year)": (volatility(r), "pct"),
        "Sharpe ratio": (sharpe(r, rf), "num"),
        "Sortino ratio": (sortino(r, rf), "num"),
        "Maximum drawdown": (max_drawdown(r), "pct"),
        "Calmar ratio": (calmar(r), "num"),
        "Information ratio": (information_ratio(r, benchmark), "num"),
        "1-day VaR 95% (loss)": (v95, "pct"),
        "1-day CVaR 95% (loss)": (c95, "pct"),
        "1-day VaR 99% (loss)": (v99, "pct"),
        "Skewness": (pd.Series(r).skew(), "num"),
        "Excess kurtosis": (pd.Series(r).kurt(), "num"),
    }
