"""One-year Monte Carlo: normal daily returns, rebalanced daily to fixed weights."""
import numpy as np

from core.metrics import DAYS


def simulate(returns, weights, n=10_000, seed=42):
    """Final value of 1 invested. With fixed weights only the portfolio's own
    mean and variance matter, so it is drawn directly."""
    mean = float(returns.mean() @ weights)
    sd = float(np.sqrt(weights @ returns.cov().to_numpy() @ weights))
    rng = np.random.default_rng(seed)
    final = np.ones(n)
    for _ in range(DAYS):
        final *= 1 + rng.normal(mean, sd, n)
    return final


def describe(final):
    q = np.percentile(final, [1, 2.5, 5, 50, 97.5])
    return {"mean": final.mean(), "median": q[3], "low": q[1], "high": q[4],
            "var95": 1 - q[2], "var99": 1 - q[0],
            "p_loss": (final < 1).mean(), "p_gain20": (final > 1.2).mean()}
