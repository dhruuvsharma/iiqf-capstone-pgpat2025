"""Phase A: acquire, clean and document six years of daily data.

Two price series are kept. ``Close`` is what Yahoo reports (split-adjusted). ``Adj Close`` is also
adjusted for dividends, and it is the MODELLING series: every return, indicator and target is built
on it. Open, high and low are scaled by the same daily factor so that the bar stays consistent.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .config import Config

FIELDS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]

# NSE ran these sessions on a weekend or for one hour only. They explain gaps and thin volume.
SPECIAL_SESSIONS = {
    "2021-11-04": "Muhurat (one-hour Diwali session)",
    "2022-10-24": "Muhurat (one-hour Diwali session)",
    "2023-11-12": "Muhurat (one-hour Diwali session, Sunday)",
    "2024-01-20": "Special Saturday session",
    "2024-03-02": "Special Saturday session (disaster-recovery drill)",
    "2024-05-18": "Special Saturday session (disaster-recovery drill)",
    "2024-11-01": "Muhurat (one-hour Diwali session)",
    "2025-02-01": "Union Budget, Saturday",
    "2025-10-21": "Muhurat (one-hour Diwali session)",
    "2026-02-01": "Union Budget, Sunday",
}

# Spin-offs are the one corporate action that Yahoo treats inconsistently, so they are checked by hand.
DEMERGERS = {
    ("RELIANCE.NS", "2023-07-20"): ("Jio Financial Services demerged", "Yahoo scaled earlier prices: no artificial gap"),
    ("HINDUNILVR.NS", "2025-12-05"): ("Kwality Wall's (India) demerged", "Yahoo did NOT adjust: part of this day's fall is the spun-off business, not a loss"),
}


# ---------------------------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------------------------
def download(cfg: Config, refresh: bool = False) -> dict[str, pd.DataFrame]:
    """One raw frame per symbol. Uses the CSV snapshot in data/raw unless ``refresh`` is set."""
    symbols = cfg.tickers + list(cfg["benchmark"].values())
    frames: dict[str, pd.DataFrame] = {}
    if not refresh:
        for s in symbols:
            path = cfg.data_raw / f"{_file_name(s)}.csv"
            if path.exists():
                frames[s] = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
        if len(frames) == len(symbols):
            return frames

    import yfinance as yf

    raw = yf.download(
        symbols,
        start=str(cfg.start.date()),
        end=str((cfg.end + pd.Timedelta(days=1)).date()),  # Yahoo's end date is exclusive
        auto_adjust=False,
        actions=True,
        group_by="ticker",
        progress=False,
    )
    meta = []
    for s in symbols:
        df = raw[s].copy()
        df = df.loc[df[FIELDS].notna().any(axis=1)]
        df.index = pd.DatetimeIndex(df.index).tz_localize(None).as_unit("ns")
        df.index.name = "Date"
        df.columns.name = None
        df.insert(0, "Ticker", s)
        df.to_csv(cfg.data_raw / f"{_file_name(s)}.csv", float_format="%.6f", lineterminator="\n")
        frames[s] = df
        info = yf.Ticker(s).fast_info
        meta.append({"symbol": s, "exchange": info["exchange"], "currency": info["currency"], "type": info["quoteType"]})
    cfg.save_table(pd.DataFrame(meta), "a_symbol_check", index=False)
    (cfg.data_raw / "SNAPSHOT.txt").write_text(
        f"Yahoo Finance daily data downloaded {dt.date.today()} with yfinance {yf.__version__}.\n"
        f"Window {cfg.start.date()} to {cfg.end.date()} inclusive. Symbols: {', '.join(symbols)}\n",
        encoding="utf-8",
        newline="\n",
    )
    return frames


def _file_name(symbol: str) -> str:
    return symbol.replace("^", "IDX_").replace(".", "_")


# ---------------------------------------------------------------------------------------------
# Quality checks and cleaning
# ---------------------------------------------------------------------------------------------
def quality_report(cfg: Config, frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Checks on the raw data, before anything is changed."""
    calendar = _union_calendar(cfg, frames)
    rows = []
    for t in cfg.tickers:
        d = frames[t]
        px = d[["Open", "High", "Low", "Close", "Adj Close"]]
        bar_top, bar_bottom = d[["Open", "Close"]].max(axis=1), d[["Open", "Close"]].min(axis=1)
        vol_ratio = d["Volume"] / d["Volume"].rolling(60, min_periods=20).median()
        r = d["Adj Close"].pct_change()
        rows.append(
            {
                "ticker": t,
                "rows": len(d),
                "first_date": d.index.min().date(),
                "last_date": d.index.max().date(),
                "duplicate_dates": int(d.index.duplicated().sum()),
                "out_of_order": int((~(d.index.to_series().diff().dropna() > pd.Timedelta(0))).sum()),
                "missing_vs_calendar": len(calendar.difference(d.index)),
                "missing_values": int(d[FIELDS].isna().sum().sum()),
                "non_positive_prices": int((px <= 0).sum().sum()),
                "broken_bars": int(((d["High"] < bar_top * (1 - 1e-6)) | (d["Low"] > bar_bottom * (1 + 1e-6))).sum()),
                "zero_volume": int((d["Volume"] == 0).sum()),
                "flat_bars": int((d["High"] == d["Low"]).sum()),
                "volume_under_15pct_of_median": int(((vol_ratio < 0.15) & (d["Volume"] > 0)).sum()),
                "volume_over_5x_median": int((vol_ratio > 5).sum()),
                "splits": int((d["Stock Splits"] != 0).sum()),
                "dividends": int((d["Dividends"] != 0).sum()),
                "largest_daily_move_pct": float(100 * r.loc[r.abs().idxmax()]),
                "largest_move_date": r.abs().idxmax().date(),
            }
        )
    return pd.DataFrame(rows).set_index("ticker")


def _union_calendar(cfg: Config, frames: dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex([])
    for t in cfg.tickers:
        idx = idx.union(frames[t].index)
    return idx


def placeholder_sessions(cfg: Config, frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Sessions where Yahoo repeated the previous close instead of reporting a bar.

    A placeholder has zero volume and high == low. If at least half the universe shows one, the
    session is unusable for a balanced panel, whether the market was shut or the feed failed.
    """
    flags = pd.DataFrame(
        {t: (frames[t]["Volume"] == 0) & (frames[t]["High"] == frames[t]["Low"]) for t in cfg.tickers}
    )
    share = flags.mean(axis=1)
    bad = share[share >= 0.5]
    index_dates = frames[cfg["benchmark"]["index"]].index
    rows = []
    for d, s in bad.items():
        traded = d in index_dates
        rows.append(
            {
                "date": d,
                "stocks_affected": int(flags.loc[d].sum()),
                "index_traded": traded,
                "diagnosis": "NSE open, Yahoo bar missing" if traded else "Not a trading day, Yahoo filled it",
                "action": "session removed for every stock",
            }
        )
    return pd.DataFrame(rows, columns=["date", "stocks_affected", "index_traded", "diagnosis", "action"])


def clean(cfg: Config, frames: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """One clean frame per stock, all on the same sessions, oldest first. No value is invented."""
    removed = placeholder_sessions(cfg, frames)
    out = {}
    for t in cfg.tickers:
        d = frames[t].copy()
        d = d[~d.index.duplicated(keep="first")].sort_index()
        d = d.loc[cfg.start : cfg.end]
        d = d.drop(index=d.index.intersection(pd.DatetimeIndex(removed["date"])))
        d = d[(d[["Open", "High", "Low", "Close", "Adj Close"]] > 0).all(axis=1)]
        factor = d["Adj Close"] / d["Close"]
        for c in ("Open", "High", "Low"):
            d[f"Adj {c}"] = d[c] * factor
        d["simple_return"] = d["Adj Close"].pct_change()
        d["log_return"] = np.log(d["Adj Close"]).diff()
        d["traded_value_cr"] = d["Close"] * d["Volume"] / 1e7
        d["special_session"] = d.index.strftime("%Y-%m-%d").isin(list(SPECIAL_SESSIONS))
        out[t] = d
    lengths = {len(d) for d in out.values()}
    if len(lengths) != 1:
        raise ValueError(f"Stocks do not share one calendar after cleaning: {lengths}")
    return out, removed


def combine(stocks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Long panel indexed by (Date, Ticker)."""
    panel = pd.concat(stocks.values()).reset_index().set_index(["Date", "Ticker"]).sort_index()
    if panel.index.duplicated().any():
        raise ValueError("Duplicate (Date, Ticker) rows")
    return panel


def clean_benchmarks(cfg: Config, frames: dict[str, pd.DataFrame], calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Index, ETF and India VIX closes on the stock calendar. Gaps take the LAST known value only."""
    out = pd.DataFrame(index=calendar)
    for role, symbol in cfg["benchmark"].items():
        s = frames[symbol]["Adj Close"]
        out[role] = s[~s.index.duplicated()].reindex(calendar.union(s.index)).ffill().reindex(calendar)
    return out


def calendar_notes(cfg: Config, frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    have = _union_calendar(cfg, frames)
    rows = [
        {"date": d, "session": why, "in_yahoo_data": pd.Timestamp(d) in have}
        for d, why in SPECIAL_SESSIONS.items()
    ]
    return pd.DataFrame(rows)


def corporate_actions(cfg: Config, frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Splits and bonus issues found in the data, plus the demergers, with the return on the day."""
    rows = []
    for t in cfg.tickers:
        r, sp = 100 * frames[t]["Adj Close"].pct_change(), frames[t]["Stock Splits"]
        rows += [{"ticker": t, "date": d.date(), "event": f"Split or bonus, {v:g} for 1", "return_pct": r[d], "treatment": "Prices and volume adjusted by Yahoo"}
                 for d, v in sp[sp != 0].items()]
        rows += [{"ticker": t, "date": pd.Timestamp(d).date(), "event": e, "return_pct": r[d], "treatment": how}
                 for (k, d), (e, how) in DEMERGERS.items() if k == t]
    return pd.DataFrame(rows, columns=["ticker", "date", "event", "return_pct", "treatment"]).sort_values("date").reset_index(drop=True)


def return_summary(stocks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = {}
    for t, d in stocks.items():
        r, lr = d["simple_return"].dropna(), d["log_return"].dropna()
        wealth = d["Adj Close"] / d["Adj Close"].iloc[0]
        rows[t] = {
            "annual_return": wealth.iloc[-1] ** (252 / (len(d) - 1)) - 1,
            "annual_volatility": lr.std() * np.sqrt(252),
            "daily_mean": r.mean(),
            "daily_std": r.std(),
            "skew": lr.skew(),
            "excess_kurtosis": lr.kurt(),
            "worst_day": r.min(),
            "best_day": r.max(),
            "max_drawdown": (wealth / wealth.cummax() - 1).min(),
            "up_day_share": (r > 0).mean(),
            "median_traded_value_cr": d["traded_value_cr"].median(),
        }
    return pd.DataFrame(rows).T


def run(cfg: Config, refresh: bool = False) -> dict:
    """Phase A end to end."""
    frames = download(cfg, refresh)
    quality = cfg.save_table(quality_report(cfg, frames), "a_quality_report")
    stocks, removed = clean(cfg, frames)
    cfg.save_table(removed, "a_removed_sessions", index=False)
    notes = cfg.save_table(calendar_notes(cfg, frames), "a_calendar_notes", index=False)
    actions = cfg.save_table(corporate_actions(cfg, frames), "a_corporate_actions", index=False)
    panel = combine(stocks)
    bench = clean_benchmarks(cfg, frames, stocks[cfg.tickers[0]].index)
    summary = cfg.save_table(return_summary(stocks), "a_return_summary")
    panel.to_parquet(cfg.data_processed / "panel.parquet")
    bench.to_parquet(cfg.data_processed / "benchmarks.parquet")
    return {"stocks": stocks, "panel": panel, "benchmarks": bench, "quality": quality,
            "removed": removed, "calendar_notes": notes, "actions": actions, "summary": summary}
