"""Hand-written indicators against the independent ``ta`` package."""

import numpy as np
import pytest

from capstone.indicators import raw_indicators

ta = pytest.importorskip("ta")


@pytest.fixture(scope="module")
def bar(cleaned):
    d = cleaned[0]["INFY.NS"]
    return d, raw_indicators(d)


def _close(ours, theirs, tail=1200, rtol=1e-6, atol=1e-8):
    """Compare after the seeding of exponential averages has washed out."""
    np.testing.assert_allclose(ours.iloc[-tail:], theirs.iloc[-tail:], rtol=rtol, atol=atol)


def test_against_ta(bar):
    d, x = bar
    h, l, c, v = d["Adj High"], d["Adj Low"], d["Adj Close"], d["Volume"]
    _close(x["RSI_14"], ta.momentum.rsi(c, 14))
    _close(x["SMA_200"], ta.trend.sma_indicator(c, 200))
    _close(x["EMA_26"], ta.trend.ema_indicator(c, 26))
    _close(x["MACD"], ta.trend.macd(c))
    _close(x["MACD_signal"], ta.trend.macd_signal(c), atol=1e-4)
    _close(x["ATR_14"], ta.volatility.average_true_range(h, l, c, 14))
    _close(x["ADX_14"], ta.trend.adx(h, l, c, 14), atol=1e-3)
    _close(x["BB_upper"], ta.volatility.bollinger_hband(c, 20, 2))
    _close(x["BB_lower"], ta.volatility.bollinger_lband(c, 20, 2))
    _close(x["WILLIAMS_R"], ta.momentum.williams_r(h, l, c, 14), atol=1e-6)
    _close(x["STOCH_K"], ta.momentum.stoch_signal(h, l, c, 14, 3))
    # An unchanged typical price is neutral here; ta lets rounding noise sign it. That moves the
    # value only while such a day sits inside the 14-day window, so almost every day must agree.
    gap = (x["MFI_14"] - ta.volume.money_flow_index(h, l, c, v, 14)).abs().iloc[-1200:]
    assert (gap < 1e-6).mean() > 0.95
    _close(x["ROC_10"], ta.momentum.roc(c, 10), atol=1e-6)


def test_bounds(bar):
    _, x = bar
    assert x["RSI_14"].dropna().between(0, 100).all()
    assert x["STOCH_K"].dropna().between(0, 100).all()
    assert x["WILLIAMS_R"].dropna().between(-100, 0).all()
    assert x["ADX_14"].dropna().between(0, 100).all()
    assert (x["MDD_60"].dropna() <= 0).all()


def test_warmup_is_blank_not_filled(bar):
    _, x = bar
    assert x["SMA_200"].iloc[:199].isna().all() and x["SMA_200"].iloc[199:].notna().all()
    assert x["RSI_14"].iloc[:13].isna().all()
