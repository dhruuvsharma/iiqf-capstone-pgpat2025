"""Phase B: technical indicators and the leakage-safe next-session target.

Timing. The decision is made after the close of session t and before the open of t+1. Every feature
in row t therefore uses bars up to and including t, and the target is the move from close t to
close t+1. ``tests/test_leakage.py`` proves it: cutting the history at any date leaves every earlier
feature unchanged.

Two tables come out of this module:
  * ``raw_indicators``   - the indicators as traders quote them (SMA in rupees, OBV in shares, ...).
  * ``model_features``   - the same information made scale-free, so that a Rs 150 stock and a
                           Rs 12,000 stock can share one pooled model and no price level leaks in.

All formulas are written out with pandas. No indicator library is used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config


# ---------------------------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------------------------
TIE = 1e-6  # relative price change treated as "unchanged": adjusted prices carry rounding noise


def direction(s: pd.Series) -> pd.Series:
    """+1, 0 or -1 for the move since the previous session, with ties treated as ties."""
    change = s.pct_change()
    return np.sign(change.where(change.abs() > TIE, 0.0)).where(change.notna())


def ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False, min_periods=span).mean()


def wilder(s: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing, an exponential average with alpha = 1/n (RSI, ATR and ADX use it)."""
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def true_range(h: pd.Series, l: pd.Series, c: pd.Series) -> pd.Series:
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.where(pc.notna())


def rsi(c: pd.Series, n: int = 14) -> pd.Series:
    d = c.diff()
    gain, loss = wilder(d.clip(lower=0), n), wilder((-d).clip(lower=0), n)
    out = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    return out.where(loss != 0, 100.0).where(loss.notna())  # no losing day in memory reads 100


def adx(h: pd.Series, l: pd.Series, c: pd.Series, n: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    up, down = h.diff(), -l.diff()
    tie = TIE * c
    plus_dm = up.where((up > down + tie) & (up > tie), 0.0).where(up.notna())
    minus_dm = down.where((down > up + tie) & (down > tie), 0.0).where(down.notna())
    atr = wilder(true_range(h, l, c), n)
    plus_di, minus_di = 100 * wilder(plus_dm, n) / atr, 100 * wilder(minus_dm, n) / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    return wilder(dx, n), plus_di, minus_di


def stochastic(h: pd.Series, l: pd.Series, c: pd.Series, n: int = 14) -> tuple[pd.Series, pd.Series]:
    """Slow stochastic: %K is the raw position in the n-day range averaged over 3 days."""
    lo, hi = l.rolling(n).min(), h.rolling(n).max()
    k = (100 * (c - lo) / (hi - lo)).rolling(3).mean()
    return k, k.rolling(3).mean()


def williams_r(h: pd.Series, l: pd.Series, c: pd.Series, n: int = 14) -> pd.Series:
    lo, hi = l.rolling(n).min(), h.rolling(n).max()
    return -100 * (hi - c) / (hi - lo)


def mfi(h: pd.Series, l: pd.Series, c: pd.Series, v: pd.Series, n: int = 14) -> pd.Series:
    tp = (h + l + c) / 3
    flow, d = tp * v, direction(tp)
    pos = flow.where(d > 0, 0.0).where(d.notna()).rolling(n).sum()
    neg = flow.where(d < 0, 0.0).where(d.notna()).rolling(n).sum()
    return 100 * pos / (pos + neg)


def rolling_max_drawdown(c: pd.Series, n: int) -> pd.Series:
    """Worst peak-to-trough fall inside the last n sessions (0 or negative)."""

    def mdd(w: np.ndarray) -> float:
        return float((w / np.maximum.accumulate(w) - 1).min())

    return c.rolling(n).apply(mdd, raw=True)


# ---------------------------------------------------------------------------------------------
# Indicator tables
# ---------------------------------------------------------------------------------------------
def raw_indicators(d: pd.DataFrame) -> pd.DataFrame:
    """Indicators for one stock, in their usual units, on the adjusted series."""
    o, h, l, c, v = d["Adj Open"], d["Adj High"], d["Adj Low"], d["Adj Close"], d["Volume"].astype(float)
    r = c.pct_change()
    x = pd.DataFrame(index=d.index)
    for n in (10, 20, 50, 100, 200):
        x[f"SMA_{n}"] = c.rolling(n).mean()
    x["EMA_12"], x["EMA_26"] = ema(c, 12), ema(c, 26)
    x["MACD"] = x["EMA_12"] - x["EMA_26"]
    x["MACD_signal"] = ema(x["MACD"].dropna(), 9).reindex(x.index)
    x["ADX_14"], x["PLUS_DI_14"], x["MINUS_DI_14"] = adx(h, l, c)
    x["RSI_14"] = rsi(c)
    x["ROC_10"] = 100 * (c / c.shift(10) - 1)
    x["STOCH_K"], x["STOCH_D"] = stochastic(h, l, c)
    x["WILLIAMS_R"] = williams_r(h, l, c)
    sd = c.rolling(20).std(ddof=0)
    x["BB_middle"] = x["SMA_20"]
    x["BB_upper"], x["BB_lower"] = x["SMA_20"] + 2 * sd, x["SMA_20"] - 2 * sd
    x["BB_width"] = (x["BB_upper"] - x["BB_lower"]) / x["BB_middle"]
    x["ATR_14"] = wilder(true_range(h, l, c), 14)
    x["STD_20"] = r.rolling(20).std()
    x["OBV"] = (direction(c).fillna(0) * v).cumsum()
    x["VOLUME_MA_20"] = v.rolling(20).mean()
    x["VOLUME_CHANGE"] = v.pct_change()
    x["MFI_14"] = mfi(h, l, c, v)
    x["RET_1"], x["RET_5"], x["RET_20"] = r, c.pct_change(5), c.pct_change(20)
    x["VOL_60"] = r.rolling(60).std() * np.sqrt(252)
    x["MDD_60"] = rolling_max_drawdown(c, 60)
    x["GAP"] = o / c.shift(1) - 1
    x["OPEN_TO_CLOSE"] = c / o - 1
    return x


def model_features(d: pd.DataFrame, raw: pd.DataFrame, bench: pd.DataFrame) -> pd.DataFrame:
    """Scale-free version of the indicators, plus a little market context."""
    c, v = d["Adj Close"], d["Volume"].astype(float)
    r = c.pct_change()
    f = pd.DataFrame(index=d.index)
    for n in (10, 20, 50, 100, 200):
        f[f"px_to_sma{n}"] = c / raw[f"SMA_{n}"] - 1
    f["ema12_to_ema26"] = raw["EMA_12"] / raw["EMA_26"] - 1
    f["macd_signal_pct"] = raw["MACD_signal"] / c
    f["macd_hist_pct"] = (raw["MACD"] - raw["MACD_signal"]) / c
    f["adx14"] = raw["ADX_14"]
    f["di_spread14"] = raw["PLUS_DI_14"] - raw["MINUS_DI_14"]
    f["rsi14"] = raw["RSI_14"]
    f["roc10"] = raw["ROC_10"] / 100
    f["stoch_k"], f["stoch_d"] = raw["STOCH_K"], raw["STOCH_D"]
    f["williams_r"] = raw["WILLIAMS_R"]
    f["bb_position"] = (c - raw["BB_lower"]) / (raw["BB_upper"] - raw["BB_lower"])
    f["bb_width"] = raw["BB_width"]
    f["atr_pct"] = raw["ATR_14"] / c
    f["std20"] = raw["STD_20"]
    f["obv_flow20"] = raw["OBV"].diff(20) / v.rolling(20).sum()
    f["volume_ratio20"] = np.log(v / raw["VOLUME_MA_20"])
    f["volume_change"] = np.log(v / v.shift(1))
    f["mfi14"] = raw["MFI_14"]
    f["ret1"], f["ret5"], f["ret20"] = raw["RET_1"], raw["RET_5"], raw["RET_20"]
    f["vol_ratio_20_60"] = raw["STD_20"] * np.sqrt(252) / raw["VOL_60"]
    f["mdd60"] = raw["MDD_60"]
    f["gap"], f["open_to_close"] = raw["GAP"], raw["OPEN_TO_CLOSE"]
    n_ret = bench["index"].pct_change()
    f["nifty_ret1"], f["nifty_ret5"] = n_ret, bench["index"].pct_change(5)
    f["rel_strength20"] = c.pct_change(20) - bench["index"].pct_change(20)
    f["vix"] = bench["vix"]
    f["vix_change5"] = np.log(bench["vix"] / bench["vix"].shift(5))
    return f


FEATURES = [
    "px_to_sma10", "px_to_sma20", "px_to_sma50", "px_to_sma100", "px_to_sma200", "ema12_to_ema26",
    "macd_signal_pct", "macd_hist_pct", "adx14", "di_spread14", "rsi14", "roc10", "stoch_k", "stoch_d",
    "williams_r", "bb_position", "bb_width", "atr_pct", "std20", "obv_flow20", "volume_ratio20",
    "volume_change", "mfi14", "ret1", "ret5", "ret20", "vol_ratio_20_60", "mdd60", "gap",
    "open_to_close", "nifty_ret1", "nifty_ret5", "rel_strength20", "vix", "vix_change5",
]

# name -> (family, look-back, formula, what it is meant to capture)
CATALOGUE: dict[str, tuple[str, str, str, str]] = {
    "px_to_sma10": ("Trend", "10", "Close / SMA(10) - 1", "Distance from the two-week average; stretched prices tend to snap back"),
    "px_to_sma20": ("Trend", "20", "Close / SMA(20) - 1", "Distance from the one-month average"),
    "px_to_sma50": ("Trend", "50", "Close / SMA(50) - 1", "Medium-term trend: above zero is an uptrend"),
    "px_to_sma100": ("Trend", "100", "Close / SMA(100) - 1", "Slower trend filter"),
    "px_to_sma200": ("Trend", "200", "Close / SMA(200) - 1", "The classic bull/bear dividing line"),
    "ema12_to_ema26": ("Trend", "12, 26", "EMA(12) / EMA(26) - 1  (MACD as a share of price)", "Fast average pulling away from the slow one means the trend is gaining speed"),
    "macd_signal_pct": ("Trend", "12, 26, 9", "EMA(9) of MACD / Close", "Smoothed MACD, the trend's recent average pace"),
    "macd_hist_pct": ("Trend", "12, 26, 9", "(MACD - signal) / Close", "Whether momentum is building or fading"),
    "adx14": ("Trend", "14", "Wilder average of |+DI - -DI| / (+DI + -DI)", "Strength of a trend, whatever its direction"),
    "di_spread14": ("Trend", "14", "+DI(14) - -DI(14)", "Direction of the trend that ADX measures"),
    "rsi14": ("Momentum", "14", "100 - 100 / (1 + average gain / average loss), Wilder", "Overbought above 70, oversold below 30"),
    "roc10": ("Momentum", "10", "Close / Close(t-10) - 1", "Speed of the move over two weeks"),
    "stoch_k": ("Momentum", "14, 3", "3-day mean of (Close - low14) / (high14 - low14)", "Where the close sits in its recent range"),
    "stoch_d": ("Momentum", "14, 3, 3", "3-day mean of %K", "Smoothed %K, used as its signal line"),
    "williams_r": ("Momentum", "14", "-100 x (high14 - Close) / (high14 - low14)", "Unsmoothed position in the range; near 0 is overbought"),
    "bb_position": ("Volatility", "20, 2 sd", "(Close - lower) / (upper - lower)", "Position inside the Bollinger Bands"),
    "bb_width": ("Volatility", "20, 2 sd", "(upper - lower) / middle", "Narrow bands mark a quiet market, often before a large move"),
    "atr_pct": ("Volatility", "14", "Wilder ATR(14) / Close", "Typical daily range including gaps"),
    "std20": ("Volatility", "20", "Standard deviation of daily returns", "Recent realised volatility"),
    "obv_flow20": ("Volume", "20", "Change in OBV over 20 days / 20-day volume", "Net share of volume on up days: accumulation or distribution"),
    "volume_ratio20": ("Volume", "20", "ln(Volume / 20-day mean volume)", "Unusual participation today"),
    "volume_change": ("Volume", "1", "ln(Volume / Volume(t-1))", "Day-on-day change in participation"),
    "mfi14": ("Volume", "14", "Positive money flow / total money flow x 100", "RSI weighted by volume"),
    "ret1": ("Return and risk", "1", "Close / Close(t-1) - 1", "One-day reversal or continuation"),
    "ret5": ("Return and risk", "5", "Close / Close(t-5) - 1", "One-week move"),
    "ret20": ("Return and risk", "20", "Close / Close(t-20) - 1", "One-month momentum"),
    "vol_ratio_20_60": ("Return and risk", "20, 60", "20-day volatility / 60-day volatility", "Volatility rising or falling against its own norm"),
    "mdd60": ("Return and risk", "60", "Worst fall from a peak in 60 days", "Depth of the recent fall (0 means none); deep falls can rebound"),
    "gap": ("Return and risk", "1", "Open / Close(t-1) - 1", "Overnight news"),
    "open_to_close": ("Return and risk", "1", "Close / Open - 1", "Buying or selling pressure during the session"),
    "nifty_ret1": ("Market context", "1", "NIFTY 50 one-day return", "The whole market's move today"),
    "nifty_ret5": ("Market context", "5", "NIFTY 50 five-day return", "The whole market's move this week"),
    "rel_strength20": ("Market context", "20", "20-day return less the NIFTY's", "Leading or lagging the market"),
    "vix": ("Market context", "level", "India VIX close", "Expected market volatility from option prices"),
    "vix_change5": ("Market context", "5", "ln(VIX / VIX(t-5))", "Fear rising or falling"),
}


def build_dataset(cfg: Config, stocks: dict[str, pd.DataFrame], bench: pd.DataFrame) -> pd.DataFrame:
    """Pooled panel: features at t, target and forward returns for t+1.

    Columns starting with ``fwd_`` describe the future. They are outcomes for scoring, never inputs.
    Rows still inside a rolling warm-up are dropped; nothing is filled backwards.
    """
    parts = []
    for t, d in stocks.items():
        f = model_features(d, raw_indicators(d), bench)
        c, o = d["Adj Close"], d["Adj Open"]
        f["fwd_return"] = c.shift(-1) / c - 1
        f["fwd_open_to_open"] = o.shift(-2) / o.shift(-1) - 1  # what a next-open trader can earn
        f["fwd_date"] = d.index.to_series().shift(-1)
        f["target"] = np.where(f["fwd_return"].notna(), (f["fwd_return"] > TIE).astype(float), np.nan)
        f.insert(0, "Ticker", t)
        parts.append(f)
    ds = pd.concat(parts).reset_index().rename(columns={"index": "Date"})
    ds[FEATURES] = ds[FEATURES].replace([np.inf, -np.inf], np.nan)
    ds = ds.dropna(subset=FEATURES)
    return ds.sort_values(["Date", "Ticker"]).reset_index(drop=True)


def catalogue_table() -> pd.DataFrame:
    df = pd.DataFrame.from_dict(CATALOGUE, orient="index", columns=["family", "lookback", "formula", "intuition"])
    df.index.name = "feature"
    return df.loc[FEATURES]


def run(cfg: Config, stocks: dict[str, pd.DataFrame], bench: pd.DataFrame) -> dict:
    """Phase B end to end."""
    raw = {t: raw_indicators(d) for t, d in stocks.items()}
    pd.concat(raw, names=["Ticker"]).reset_index().to_parquet(cfg.data_processed / "raw_indicators.parquet")
    ds = build_dataset(cfg, stocks, bench)
    ds.to_parquet(cfg.data_processed / "dataset.parquet")
    cat = cfg.save_table(catalogue_table(), "b_indicator_catalogue")
    total = sum(len(d) for d in stocks.values())
    info = {
        "rows_before_warmup": total,
        "rows_after_warmup": len(ds),
        "rows_dropped": total - len(ds),
        "first_usable_date": ds["Date"].min(),
        "last_usable_date": ds["Date"].max(),
        "features": len(FEATURES),
        "up_share": float(ds["target"].mean()),
    }
    cfg.save_json(info, "b_dataset_info")
    return {"raw": raw, "dataset": ds, "catalogue": cat, "info": info}
