import numpy as np
import pandas as pd
import pytest

from capstone import portfolio as pf


@pytest.fixture(scope="module")
def returns(cleaned):
    return pd.DataFrame({t: d["simple_return"] for t, d in cleaned[0].items()}).iloc[1:]


@pytest.fixture(scope="module")
def flat(returns):
    """Neutral stand-ins for the forecasts, so the engine can be tested without the models."""
    return pd.DataFrame(25.0, index=returns.index, columns=returns.columns), pd.DataFrame(0.5, index=returns.index, columns=returns.columns)


def test_min_variance_matches_the_closed_form():
    cov = np.diag([0.04, 0.09, 0.16])
    w = pf.min_variance(cov, 1.0)
    inv = 1 / np.diag(cov)
    np.testing.assert_allclose(w, inv / inv.sum(), atol=1e-4)


def test_max_sharpe_matches_the_tangency_portfolio():
    cov = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.16]])
    mu = np.array([0.12, 0.15, 0.18])
    w = pf.max_sharpe(mu, cov, 1.0, 0.06, None, 0.0)
    z = np.linalg.solve(cov, mu - 0.06)
    np.testing.assert_allclose(w, z / z.sum(), atol=1e-3)


def test_max_sharpe_falls_back_when_nothing_beats_cash():
    cov = np.diag([0.04, 0.09])
    np.testing.assert_allclose(pf.max_sharpe(np.array([0.01, 0.02]), cov, 1.0, 0.06, None, 0.0), pf.min_variance(cov, 1.0))


def test_weights_respect_every_constraint(cfg, returns, flat):
    for s in pf.STRATEGIES:
        w = pf.target_weights(cfg, s, pd.Timestamp("2024-06-28"), returns, *flat, None, 0.2, 0.0017)
        assert abs(w.sum() - 1) < 1e-9 and w.min() >= -1e-12 and w.max() <= 0.2 + 1e-6


def test_weights_ignore_the_future(cfg, returns, flat):
    t = pd.Timestamp("2024-06-28")
    shocked = returns.copy()
    shocked.loc[shocked.index > t] = 0.09
    for s in pf.STRATEGIES:
        a = pf.target_weights(cfg, s, t, returns, *flat, None, 0.2, 0.0017)
        b = pf.target_weights(cfg, s, t, shocked, *flat, None, 0.2, 0.0017)
        np.testing.assert_allclose(a, b)


def test_equal_weight_backtest_against_a_plain_loop(cfg, returns, flat):
    run = pf.backtest(cfg, "Equal weight", returns, *flat, cost=0.001)
    trades = set(run["trades"]["trade_date"])
    value, hold = cfg["portfolio"]["initial_capital"], None
    for day in run["value"].index:
        if hold is not None:
            hold = hold * (1 + returns.loc[day])
            value = hold.sum()
        if day in trades:
            now = hold / value if hold is not None else pd.Series(0.0, index=returns.columns)
            value *= 1 - 0.001 * (0.1 - now).abs().sum()
            hold = pd.Series(value / 10, index=returns.columns)
        assert run["value"][day] == pytest.approx(value, rel=1e-12)


def test_costs_only_ever_hurt(cfg, returns, flat):
    free, paid = (pf.backtest(cfg, "Equal weight", returns, *flat, cost=c)["value"].iloc[-1] for c in (0.0, 0.0034))
    assert paid < free


def test_trades_come_one_session_after_the_decision(cfg, returns, flat):
    t = pf.backtest(cfg, "Equal weight", returns, *flat)["trades"]
    pos = returns.index.get_indexer(t["trade_date"]) - returns.index.get_indexer(t["decision_date"])
    assert (pos == 1).all()


def test_performance_on_a_known_path():
    d = pd.Series([0.10, -0.50, 0.20])
    p = pf.performance(d, 0.0)
    assert p["cumulative_return"] == pytest.approx(1.1 * 0.5 * 1.2 - 1)
    assert p["max_drawdown"] == pytest.approx(-0.5)


def test_an_impossible_weight_cap_is_explained():
    with pytest.raises(ValueError, match="cannot be fully invested"):
        pf.min_variance(np.eye(6) * 0.04, 0.15)
