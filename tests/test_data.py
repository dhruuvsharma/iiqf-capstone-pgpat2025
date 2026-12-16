import numpy as np
import pandas as pd

from capstone import data


def test_one_shared_sorted_calendar(cfg, cleaned):
    stocks, _, bench = cleaned
    first = stocks[cfg.tickers[0]].index
    assert first.is_monotonic_increasing and first.is_unique
    assert all(d.index.equals(first) for d in stocks.values())
    assert bench.index.equals(first) and bench.notna().all().all()


def test_window_is_six_years(cfg, cleaned):
    idx = cleaned[0][cfg.tickers[0]].index
    assert idx[0] == cfg.start and idx[-1] == cfg.end
    assert cfg.start + pd.DateOffset(years=6) - pd.Timedelta(days=1) == cfg.end


def test_placeholder_sessions_are_removed(cfg, cleaned):
    stocks, removed, _ = cleaned
    assert set(removed["date"].astype(str)) == {"2025-03-18", "2026-01-15"}
    for d in stocks.values():
        assert not d.index.isin(removed["date"]).any()
        assert (d["Volume"] > 0).all()


def test_adjusted_bar_stays_consistent(cleaned):
    for d in cleaned[0].values():
        assert (d["Adj High"] >= d[["Adj Open", "Adj Close"]].max(axis=1) * (1 - 1e-6)).all()
        assert (d["Adj Low"] <= d[["Adj Open", "Adj Close"]].min(axis=1) * (1 + 1e-6)).all()


def test_log_and_simple_returns_agree(cleaned):
    for d in cleaned[0].values():
        np.testing.assert_allclose(np.expm1(d["log_return"].dropna()), d["simple_return"].dropna(), rtol=1e-9, atol=1e-12)


def test_panel_keeps_every_row_and_ticker(cfg, cleaned):
    panel = data.combine(cleaned[0])
    assert len(panel) == sum(len(d) for d in cleaned[0].values())
    assert set(panel.index.get_level_values("Ticker")) == set(cfg.tickers)


def test_corporate_actions_may_be_empty(cfg, frames, monkeypatch):
    quiet = "INFY.NS"  # no split and no demerger in the window
    monkeypatch.setitem(cfg.raw["universe"], "tickers", {quiet: cfg["universe"]["tickers"][quiet]})
    assert data.corporate_actions(cfg, frames).empty


def test_extending_settings_changes_only_what_is_listed(cfg):
    from capstone.config import ROOT, load_config

    other = load_config(ROOT / "config_other_stocks.yaml")
    assert not set(other.tickers) & set(cfg.tickers)
    assert other.tables != cfg.tables and other.data_processed != cfg.data_processed
    for key in ("window", "splits", "costs", "forecast", "portfolio", "recommendation", "classification", "seed"):
        assert other[key] == cfg[key]
