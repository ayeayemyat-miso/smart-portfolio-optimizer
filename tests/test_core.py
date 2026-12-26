from datetime import date

import numpy as np
import pandas as pd
import pytest

from core import market_data as md
from core import metrics, screener, simulation, treynor_black
from core.optimizer import InfeasibleTarget, PortfolioOptimizer, whole_shares

T = ["AAPL", "MSFT", "JPM", "JNJ", "XOM"]
S, E, NOW = date(2024, 1, 1), date(2025, 11, 28), date(2026, 1, 1)


@pytest.fixture
def market(prices):
    return md.get_market(T, "SPY", S, E, download=lambda *a: prices, today=NOW)


# ---- metrics, worked by hand ----

def test_metrics_by_hand():
    r = pd.Series([0.10, -0.20, 0.05])
    assert metrics.max_drawdown(r) == pytest.approx(-0.20)
    assert metrics.max_drawdown(pd.Series([-0.10, 0.05])) == pytest.approx(-0.10)   # a loss on day one counts
    assert metrics.realised_return(pd.Series([0.001] * 252)) == pytest.approx(1.001 ** 252 - 1)
    assert metrics.volatility(r) == pytest.approx(np.std([0.10, -0.20, 0.05], ddof=1) * 252 ** 0.5)
    assert metrics.sortino(r, 0) == pytest.approx(r.mean() * 252 / (np.sqrt(0.04 / 3) * 252 ** 0.5))


def test_var_is_a_positive_loss_and_cvar_is_worse():
    r = pd.Series(np.arange(-50, 51) / 1000)
    var, cvar = metrics.var_cvar(r, 0.95)
    assert var == pytest.approx(0.045) and cvar == pytest.approx(0.0475)


def test_rolling_sharpe_ends_at_the_sharpe_of_the_last_window(market):
    r = market.returns["AAPL"]
    assert metrics.rolling_sharpe(r, 0.03).iloc[-1] == pytest.approx(metrics.sharpe(r.iloc[-63:], 0.03))


# ---- optimiser ----

def test_optimiser_and_metrics_agree_on_units(market):
    opt = PortfolioOptimizer(market.returns, 0.03)
    w = opt.max_sharpe()
    ret, vol, sr = opt.performance(w)
    port = market.returns @ w
    assert ret == pytest.approx(metrics.expected_return(port))
    assert vol == pytest.approx(metrics.volatility(port))
    assert sr == pytest.approx(metrics.sharpe(port, 0.03))


def test_no_random_portfolio_beats_the_optimum(market):
    opt = PortfolioOptimizer(market.returns, 0.03)
    best, calm = opt.performance(opt.max_sharpe())[2], opt.performance(opt.min_volatility())[1]
    for w in np.random.default_rng(0).dirichlet(np.ones(5) * 0.5, 4000):
        _, vol, sr = opt.performance(w)
        assert sr <= best + 1e-6 and vol >= calm - 1e-6


def test_two_asset_minimum_variance_matches_the_formula():
    rng = np.random.default_rng(3)
    r = pd.DataFrame(rng.normal(0, [0.01, 0.015], (800, 2)), columns=["A", "B"])
    c = r.cov().to_numpy()
    expected = (c[1, 1] - c[0, 1]) / (c[0, 0] + c[1, 1] - 2 * c[0, 1])
    assert PortfolioOptimizer(r).min_volatility()[0] == pytest.approx(expected, abs=1e-4)


def test_target_return_is_met_or_refused(market):
    opt = PortfolioOptimizer(market.returns, 0.03)
    low, high = opt.performance(opt.min_volatility())[0], opt.mu.max()
    target = (low + high) / 2
    assert opt.performance(opt.target_return(target))[0] >= target - 1e-6
    np.testing.assert_allclose(opt.target_return(low - 0.05), opt.min_volatility(), atol=1e-3)
    with pytest.raises(InfeasibleTarget):
        opt.target_return(high + 0.01)


def test_frontier_has_only_the_efficient_half(market):
    f = PortfolioOptimizer(market.returns).efficient_frontier()
    assert (f["return"].diff().dropna() > -1e-6).all() and (f["volatility"].diff().dropna() > -1e-6).all()


def test_whole_shares_never_overspend():
    t, cash = whole_shares(pd.Series({"A": 0.6, "B": 0.4}), pd.Series({"A": 70.0, "B": 33.0}), 1000)
    assert list(t["shares"]) == [8, 12] and cash == pytest.approx(1000 - 560 - 396)


# ---- Treynor-Black ----

def tb_data(alphas, seed=1):
    rng = np.random.default_rng(seed)
    m = pd.Series(rng.normal(0, 0.01, 750))
    m += 0.0006 - m.mean()
    return pd.DataFrame({f"S{i}": a + b * m + rng.normal(0, 0.01, 750)
                         for i, (a, b) in enumerate(alphas)}), m


def test_treynor_black_equals_the_textbook_formula():
    r, m = tb_data([(0.002, 1.3), (0.0015, 0.7), (-0.0015, 1.0)])
    p = treynor_black.build(r, m, 0.03)
    u = p.stats[p.stats["significant"]]
    assert len(u) >= 2
    w = u["alpha"] / u["resid_var"]
    w /= w.sum()
    a, b, v = (w * u["alpha"]).sum(), (w * u["beta"]).sum(), (w ** 2 * u["resid_var"]).sum()
    w0 = (a / v) / ((m.mean() - 0.03 / 252) / m.var())
    active = w0 / (1 + (1 - b) * w0)
    assert p.active_weight == pytest.approx(active)
    np.testing.assert_allclose(p.stock_weights[u.index], active * w)
    assert p.stock_weights.sum() + p.index_weight == pytest.approx(1)


def test_treynor_black_ignores_stocks_without_significant_alpha():
    r, m = tb_data([(0.002, 1.0), (0.0, 1.0)])
    p = treynor_black.build(r, m, 0.03)
    for t, row in p.stats.iterrows():
        assert (p.stock_weights[t] != 0) == row["significant"]


def test_treynor_black_holds_the_index_when_nothing_is_significant():
    r, m = tb_data([(0.002, 1.0)])
    p = treynor_black.build(r, m, 0.03, significance=0.0)
    assert p.index_weight == 1 and p.sharpe_combined == pytest.approx(p.sharpe_index)


def test_treynor_black_refuses_a_falling_market():
    r, m = tb_data([(0.002, 1.0)])
    with pytest.raises(treynor_black.TreynorBlackError):
        treynor_black.build(r, m - 0.001, 0.03)


# ---- simulation ----

def test_simulation_mean_matches_theory(market):
    w = np.full(5, 0.2)
    d = simulation.describe(simulation.simulate(market.returns, w))
    assert d["mean"] == pytest.approx((1 + (market.returns @ w).mean()) ** 252, rel=0.01)
    assert d["var99"] > d["var95"]


# ---- data ----

def test_failed_download_is_an_error_not_invented_prices():
    empty = pd.DataFrame()
    with pytest.raises(md.DataError):
        md.get_market(T, "SPY", S, E, download=lambda *a: (empty, empty), today=NOW)


@pytest.mark.parametrize("start,end", [(E, S), (S, date(2026, 6, 1)), (None, E)])
def test_bad_dates_are_refused(start, end):
    with pytest.raises(md.DataError):
        md.get_market(T, "SPY", start, end, download=lambda *a: pytest.fail("should not download"), today=NOW)


def test_short_history_is_refused(prices):
    c, d = prices
    with pytest.raises(md.DataError, match="At least"):
        md.get_market(T, "SPY", S, E, download=lambda *a: (c.iloc[:50], d.iloc[:50]), today=NOW)


def test_one_visitor_cannot_change_anothers_result(prices):
    c, d = prices
    early = (c.iloc[:200], d.iloc[:200])
    fetch = lambda t, s, e: prices if s == S else early  # noqa: E731
    first = md.get_market(T, "SPY", S, E, download=fetch, today=NOW).returns
    md.get_market(T, "SPY", date(2024, 1, 2), E, download=fetch, today=NOW)
    pd.testing.assert_frame_equal(first, md.get_market(T, "SPY", S, E, download=fetch, today=NOW).returns)


def test_an_unselected_stock_does_not_shorten_the_history(prices):
    c, d = prices
    c = c.copy()
    c.loc[c.index[:300], "META"] = np.nan
    m = md.get_market(T, "SPY", S, E, download=lambda *a: (c, d), today=NOW)
    assert len(m.returns) == 499
    m = md.get_market(T + ["META"], "SPY", S, E, download=lambda *a: (c, d), today=NOW)
    assert len(m.returns) == 199 and m.notes


def test_missing_stock_is_reported_and_partial_data_not_cached(prices):
    c, d = prices
    part = c.drop(columns="XOM")
    m = md.get_market(T, "SPY", S, E, download=lambda t, *a: (part, d) if len(t) > 1 else (pd.DataFrame(), pd.DataFrame()), today=NOW)
    assert "XOM" not in m.returns and "XOM" in m.notes[0] and not md._cache


def test_benchmark_choice_changes_the_benchmark(prices):
    a, b = (md.get_market(T, x, S, E, download=lambda *a: prices, today=NOW).benchmark for x in ("SPY", "QQQ"))
    assert not np.allclose(a, b)


# ---- screener ----

def test_screener_ranks_and_missing_data(prices):
    c, d = prices
    f = screener.load_fundamentals()
    out = screener.screen(c, d, f)
    assert out.loc["V", "factors_used"] < 2 and np.isnan(out.loc["V", "score"])
    assert np.isnan(out.loc["ABBV", "pb"]) and np.isnan(out.loc["INTC", "pe"])   # negative book value, loss
    assert out["score"].dropna().between(0, 100).all()
    cheap = f.copy()
    cheap.loc["AAPL", ["eps_12m", "book_value_per_share"]] = 1e4
    assert screener.screen(c, d, cheap).loc["AAPL", "score"] > out.loc["AAPL", "score"]


def test_dividend_yield_is_a_plain_fraction(prices):
    c, d = prices
    d = d.copy()
    d.loc[d.index[-10], "KO"] = 2.0
    d.loc[d.index[0], "KO"] = 50.0      # more than a year ago
    out = screener.screen(c, d)
    assert out.loc["KO", "dividend_yield"] == pytest.approx(2 / c["KO"].iloc[-1])
