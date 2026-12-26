"""Treynor-Black: tilt an index holding towards stocks with significant alpha.

For each stock:  R_i - rf = alpha_i + beta_i (R_M - rf) + e_i
With the residuals independent of each other, the best mix holds
    stock i : s_i = alpha_i / var(e_i)
    index   : s_M = E(R_M - rf) / var(R_M) - sum(beta_i s_i)
each divided by the total. This is the textbook result
    w0 = (alpha_A / var(e_A)) / (E(R_M - rf) / var(R_M)),  w_A = w0 / (1 + (1 - beta_A) w0)
written so that it does not break when the alphas nearly cancel out.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from core.metrics import DAYS

SIGNIFICANCE = 0.10


class TreynorBlackError(Exception):
    pass


@dataclass
class ActivePortfolio:
    stats: pd.DataFrame        # one row per stock
    stock_weights: pd.Series   # weight in the final portfolio (0 = not used)
    index_weight: float
    active_weight: float
    sharpe_index: float        # annual
    sharpe_combined: float     # annual, from the model
    returns: pd.Series         # daily, combined portfolio


def alpha_table(returns, market, rf, significance=SIGNIFICANCE):
    rf_d = rf / DAYS
    x = sm.add_constant((market - rf_d).to_numpy())
    rows = {}
    for t in returns.columns:
        fit = sm.OLS((returns[t] - rf_d).to_numpy(), x).fit()
        rows[t] = {"alpha": fit.params[0], "beta": fit.params[1], "p_value": fit.pvalues[0],
                   "resid_var": fit.mse_resid, "significant": bool(fit.pvalues[0] < significance)}
    return pd.DataFrame.from_dict(rows, orient="index")


def build(returns, market, rf, significance=SIGNIFICANCE):
    stats = alpha_table(returns, market, rf, significance)
    excess, var_m = market.mean() - rf / DAYS, market.var()
    if excess <= 0:
        raise TreynorBlackError("The benchmark did not beat the risk-free rate in this period, "
                                "so the model has no sensible index holding to tilt.")
    used = stats[stats["significant"]]
    s = used["alpha"] / used["resid_var"]
    s_index = excess / var_m - (used["beta"] * s).sum()
    total = s.sum() + s_index
    if total <= 0:
        raise TreynorBlackError("The short positions outweigh the long ones, so no fully invested portfolio exists.")
    weights = (s / total).reindex(stats.index).fillna(0.0)
    index_weight = float(s_index / total)
    info = (used["alpha"] ** 2 / used["resid_var"]).sum()
    sr2 = excess ** 2 / var_m
    return ActivePortfolio(
        stats=stats, stock_weights=weights, index_weight=index_weight, active_weight=1 - index_weight,
        sharpe_index=float(np.sqrt(sr2 * DAYS)), sharpe_combined=float(np.sqrt((sr2 + info) * DAYS)),
        returns=returns @ weights + market * index_weight)
