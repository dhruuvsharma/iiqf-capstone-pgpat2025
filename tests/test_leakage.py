"""The tests that matter most: no feature may depend on anything after its own date."""

import numpy as np
import pandas as pd
import pytest

from capstone import splits
from capstone.indicators import FEATURES, TIE, build_dataset, model_features, raw_indicators


@pytest.mark.parametrize("cut", ["2022-03-15", "2023-08-01", "2025-06-02", "2026-06-30"])
def test_features_do_not_change_when_the_future_is_deleted(cfg, cleaned, cut):
    stocks, _, bench = cleaned
    for t in ("RELIANCE.NS", "TATASTEEL.NS"):
        d = stocks[t]
        full = model_features(d, raw_indicators(d), bench)
        dc, bc = d.loc[:cut], bench.loc[:cut]
        part = model_features(dc, raw_indicators(dc), bc)
        pd.testing.assert_frame_equal(full.loc[:cut, FEATURES], part[FEATURES], check_freq=False, rtol=1e-9)


def test_features_do_not_depend_on_later_dividends(cleaned):
    """Adj Close rescales old prices after each dividend. Scale-free features must not notice."""
    stocks, _, bench = cleaned
    d = stocks["NTPC.NS"].copy()
    base = model_features(d, raw_indicators(d), bench)
    for c in ("Adj Open", "Adj High", "Adj Low", "Adj Close"):
        d[c] = d[c] * 0.83
    pd.testing.assert_frame_equal(base, model_features(d, raw_indicators(d), bench), rtol=1e-8)


def test_target_is_the_next_session(cfg, cleaned, dataset):
    stocks = cleaned[0]
    for t in cfg.tickers[:3]:
        c = stocks[t]["Adj Close"]
        rows = dataset[(dataset["Ticker"] == t) & dataset["target"].notna()]
        now = c.loc[rows["Date"]].to_numpy()
        nxt = c.loc[rows["fwd_date"]].to_numpy()
        np.testing.assert_array_equal(rows["target"].to_numpy(), (nxt / now - 1 > TIE).astype(float))


def test_last_session_has_no_target(cfg, dataset):
    last = dataset[dataset["Date"] == cfg.end]
    assert len(last) == len(cfg.tickers) and last["target"].isna().all()


def test_no_future_column_is_a_feature():
    assert not [f for f in FEATURES if f.startswith("fwd") or f == "target"]


def test_splits_never_overlap(cfg, dataset):
    dev, tst = splits.development(cfg, dataset), splits.test(cfg, dataset)
    assert dev["fwd_date"].max() < cfg.test_start <= tst["Date"].min()
    folds = splits.walk_forward(cfg, dev)
    for f in folds:
        assert dev["fwd_date"].iloc[f.train].max() < dev["Date"].iloc[f.valid].min()
    for a, b in zip(folds, folds[1:]):
        assert set(a.train) < set(b.train) and a.valid_end < b.valid_start


def test_no_row_is_lost_except_the_warmup(cfg, cleaned, dataset):
    sessions = cleaned[0][cfg.tickers[0]].index
    assert dataset["Date"].min() == sessions[199]
    assert len(dataset) == (len(sessions) - 199) * len(cfg.tickers)
