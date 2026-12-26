"""Markowitz optimisation: long-only, fully invested, annual decimals."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from core.metrics import DAYS


class OptimisationError(Exception):
    """The optimiser did not find an answer. Never replaced by a guess."""


class InfeasibleTarget(OptimisationError):
    def __init__(self, target, highest):
        self.target, self.highest = target, highest
        super().__init__(f"A {target:.0%} return is not achievable with these stocks: "
                         f"the highest any mix reached was {highest:.1%} a year.")


class PortfolioOptimizer:
    def __init__(self, returns, rf=0.03):
        self.names = list(returns.columns)
        self.mu = returns.mean().to_numpy() * DAYS
        self.cov = returns.cov().to_numpy() * DAYS
        self.rf = rf
        self.n = len(self.names)

    def performance(self, w):
        ret = float(w @ self.mu)
        vol = float(np.sqrt(w @ self.cov @ w))
        return ret, vol, (ret - self.rf) / vol

    def _solve(self, fun, jac, extra=(), starts=()):
        constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(self.n)}, *extra]
        best = None
        for x0 in [np.full(self.n, 1 / self.n), *starts]:
            res = minimize(fun, x0, jac=jac, method="SLSQP", bounds=[(0, 1)] * self.n,
                           constraints=constraints, options={"ftol": 1e-10, "maxiter": 500})
            if res.success and (best is None or res.fun < best.fun):
                best = res
        if best is None:
            raise OptimisationError("The optimiser did not find an answer for these inputs.")
        w = np.clip(best.x, 0, 1)
        w[w < 1e-6] = 0
        return w / w.sum()

    def equal_weight(self):
        return np.full(self.n, 1 / self.n)

    def max_sharpe(self):
        def fun(w):
            return -self.performance(w)[2]

        def jac(w):
            ret, vol, _ = self.performance(w)
            return -(self.mu / vol - (ret - self.rf) * (self.cov @ w) / vol ** 3)

        best_single = np.eye(self.n)[np.argmax((self.mu - self.rf) / np.sqrt(np.diag(self.cov)))]
        return self._solve(fun, jac, starts=[best_single])

    def min_volatility(self):
        return self._solve(lambda w: w @ self.cov @ w, lambda w: 2 * self.cov @ w)

    def target_return(self, target):
        """Least risky mix whose average annual return is at least the target."""
        highest = self.mu.max()
        if target > highest + 1e-9:
            raise InfeasibleTarget(target, highest)
        best_asset = np.eye(self.n)[np.argmax(self.mu)]
        need = {"type": "ineq", "fun": lambda w: w @ self.mu - target, "jac": lambda w: self.mu}
        return self._solve(lambda w: w @ self.cov @ w, lambda w: 2 * self.cov @ w,
                           extra=[need], starts=[best_asset])

    def efficient_frontier(self, points=30):
        """From the minimum-volatility portfolio up; what lies below is not efficient."""
        low = self.performance(self.min_volatility())[0]
        rows = []
        for t in np.linspace(low, self.mu.max(), points):
            ret, vol, s = self.performance(self.target_return(min(t, self.mu.max())))
            rows.append({"return": ret, "volatility": vol, "sharpe": s})
        return pd.DataFrame(rows)


def whole_shares(weights, prices, capital):
    """Turn weights into whole shares. The rest stays as cash."""
    shares = np.floor(weights * capital / prices).astype(int)
    value = shares * prices
    table = pd.DataFrame({"weight": weights, "price": prices, "shares": shares, "value": value})
    return table, float(capital - value.sum())
