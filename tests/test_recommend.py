import numpy as np
import pandas as pd
import pytest

from capstone import recommend as rc


def _measures(cfg, **changes):
    n = len(cfg.tickers)
    m = pd.DataFrame({"price": 100.0, "forecast_volatility": np.linspace(0.15, 0.24, n), "one_year_drawdown": -0.10, "traded_value_cr": 500.0,
                      "momentum": np.linspace(-0.1, 0.3, n), "p_up": 0.52, "forecast_return_1m": 0.01, "data_gap_share": 0.0}, index=cfg.tickers)
    for k, (t, v) in changes.items():
        m.loc[t, k] = v
    return m


def test_score_weights_sum_to_one(cfg):
    for p in cfg["recommendation"]["profiles"].values():
        assert sum(p["score_weights"].values()) == pytest.approx(1)


def test_points_add_up_to_the_score(cfg):
    s = rc.score(_measures(cfg), cfg["recommendation"]["profiles"]["balanced"]["score_weights"])
    np.testing.assert_allclose(s[[f"points_{c}" for c in rc.COMPONENTS]].sum(axis=1), s["score"])
    assert s["score"].between(0, 100).all()


@pytest.mark.parametrize("column,value,word", [
    ("traded_value_cr", 20.0, "crore"), ("forecast_volatility", 0.60, "volatility"), ("data_gap_share", 0.05, "missing"), ("one_year_drawdown", -0.35, "peak")])
def test_each_hard_rule_excludes_and_says_why(cfg, column, value, word):
    t = cfg.tickers[0]
    f = rc.apply_filters(cfg, _measures(cfg, **{column: (t, value)}), rc.Investor.create(cfg, "conservative"))
    assert f.loc[t, "excluded"] and word in f.loc[t, "exclusion_reasons"]
    assert not f.drop(t)["excluded"].any()


def test_reasons_never_contradict_the_numbers(cfg):
    prof = cfg["recommendation"]["profiles"]["growth"]
    m = _measures(cfg)
    t = m.join(rc.score(m, prof["score_weights"])).join(rc.apply_filters(cfg, m, rc.Investor.create(cfg, "growth")))
    t["weight"] = 0.1
    for _, r in t.iterrows():
        text = rc._reason(r, prof, 4)
        assert not ("stronger momentum" in text and r["pct_momentum"] < 60)
        assert not ("weaker momentum" in text and r["pct_momentum"] > 40)


def test_capped_weights_leave_the_rest_in_cash():
    w = rc.capped_weights(pd.Series([5.0, 1.0, 1.0]), 0.4)
    np.testing.assert_allclose(w, [0.4, 0.3, 0.3])
    assert rc.capped_weights(pd.Series([1.0, 1.0]), 0.2).sum() == pytest.approx(0.4)


def test_a_tighter_drawdown_limit_never_means_more_stock(cfg, cleaned):
    stocks = cleaned[0]
    r = pd.DataFrame({t: d["simple_return"] for t, d in stocks.items()}).dropna()
    w, vol = pd.Series(0.1, index=r.columns), pd.Series(0.25, index=r.columns)
    shares = [rc.equity_share(cfg, w, r, vol, rc.Investor.create(cfg, "balanced", max_drawdown=d))[0] for d in (0.05, 0.10, 0.20, 0.40)]
    assert shares == sorted(shares) and shares[0] < shares[-1]


def test_bad_inputs_are_refused(cfg):
    for kw in ({"profile": "reckless"}, {"profile": "growth", "max_drawdown": 20.0}, {"profile": "growth", "universe": ["AAPL"]}, {"profile": "growth", "horizon_months": 90}):
        with pytest.raises(ValueError):
            rc.Investor.create(cfg, **kw)


def test_measures_stop_at_the_date(cfg, cleaned):
    stocks, d = cleaned[0], pd.Timestamp("2024-06-28")
    flat = pd.Series(1.0, index=cfg.tickers)
    a = rc.measure(cfg, stocks, d, 126, flat, flat, flat)
    b = rc.measure(cfg, {t: x.loc[:d] for t, x in stocks.items()}, d, 126, flat, flat, flat)
    pd.testing.assert_frame_equal(a, b)
