"""Phase G: monthly allocation across the ten stocks, back-tested with costs.

Decision at the close of the last session of each month, trade at the next session's close. Means,
covariances and forecasts use data up to the decision only. Long-only, fully invested, no leverage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from .config import Config

ANN = 252
STRATEGIES = ["Equal weight", "Minimum variance", "Maximum Sharpe", "Forecast min variance", "Model-informed Sharpe"]


# ---------------------------------------------------------------------------------------------
# Estimates
# ---------------------------------------------------------------------------------------------
def covariance(window: pd.DataFrame) -> np.ndarray:
    """Annualised Ledoit-Wolf covariance: the sample matrix pulled toward a simple target."""
    return LedoitWolf().fit(window.to_numpy()).covariance_ * ANN


def with_forecast_vol(cov: np.ndarray, vol: np.ndarray) -> np.ndarray:
    """Keep the correlations, replace each stock's volatility with its forecast."""
    sd = np.sqrt(np.diag(cov))
    return cov / np.outer(sd, sd) * np.outer(vol, vol)


def shrunk_mean(window: pd.DataFrame, shrink: float) -> np.ndarray:
    mu = window.mean().to_numpy() * ANN
    return (1 - shrink) * mu + shrink * mu.mean()


# ---------------------------------------------------------------------------------------------
# Optimisers (long-only, sum to one, capped)
# ---------------------------------------------------------------------------------------------
def _solve(objective, n: int, cap: float, starts: list[np.ndarray]) -> np.ndarray:
    if cap * n < 1 - 1e-9:
        raise ValueError(f"{n} stocks with at most {cap:.0%} each cannot be fully invested. Raise max_weight or add stocks.")
    best, value = None, np.inf
    for w0 in starts:
        res = minimize(objective, w0, method="SLSQP", bounds=[(0.0, cap)] * n,
                       constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0}, options={"maxiter": 500, "ftol": 1e-10})
        if res.success and res.fun < value - 1e-12:
            best, value = res.x, res.fun
    if best is None:
        raise RuntimeError("Optimiser failed from every starting point")
    w = np.clip(best, 0, cap)
    return w / w.sum()


def min_variance(cov: np.ndarray, cap: float) -> np.ndarray:
    n = len(cov)
    return _solve(lambda w: 100 * w @ cov @ w, n, cap, [np.full(n, 1 / n)])


def max_sharpe(mu: np.ndarray, cov: np.ndarray, cap: float, rf: float, prev: np.ndarray | None, cost: float) -> np.ndarray:
    """Highest (return - risk-free - trading cost) / volatility. The cost is the next rebalance's,
    scaled to a year, so a trade must earn its keep. Falls back to minimum variance when no stock is
    expected to beat cash, because a Sharpe ratio cannot be maximised sensibly below zero."""
    if mu.max() <= rf:
        return min_variance(cov, cap)
    n = len(mu)
    held = np.full(n, 1 / n) if prev is None else prev

    def objective(w):
        trade = np.sqrt((w - held) ** 2 + 1e-8).sum() if prev is not None else 0.0
        return -(w @ mu - rf - 12 * cost * trade) / np.sqrt(w @ cov @ w)

    best = np.argsort(-mu)[: int(np.ceil(1 / cap))]
    corner = np.zeros(n)
    corner[best] = 1 / len(best)
    starts = [np.full(n, 1 / n), corner, min_variance(cov, cap)]
    return _solve(objective, n, cap, starts)


# ---------------------------------------------------------------------------------------------
# Targets at each decision date
# ---------------------------------------------------------------------------------------------
def target_weights(cfg: Config, strategy: str, t: pd.Timestamp, returns: pd.DataFrame, vol_fc: pd.DataFrame,
                   p_up: pd.DataFrame, prev: np.ndarray | None, cap: float, cost: float) -> np.ndarray:
    pc, n = cfg["portfolio"], returns.shape[1]
    if strategy == "Equal weight":
        return np.full(n, 1 / n)
    window = returns.loc[:t].iloc[-pc["lookback"]:]
    if len(window) < pc["lookback"]:
        raise ValueError(f"Not enough history at {t.date()}")
    cov = covariance(window)
    if strategy == "Minimum variance":
        return min_variance(cov, cap)
    mu = shrunk_mean(window, pc["mean_shrinkage"])
    if strategy == "Maximum Sharpe":
        return max_sharpe(mu, cov, cap, pc["risk_free"], prev, cost)
    vol = vol_fc.loc[t].to_numpy() / 100
    cov = with_forecast_vol(cov, vol)
    if strategy == "Forecast min variance":
        return min_variance(cov, cap)
    if strategy == "Model-informed Sharpe":
        signal = p_up.loc[:t].iloc[-pc["signal_window"]:].mean().to_numpy()
        z = (signal - signal.mean()) / signal.std() if signal.std() > 0 else np.zeros(n)
        alpha = np.sqrt(12) * pc["assumed_ic"] * vol * z  # Grinold: skill x volatility x score, annualised
        return max_sharpe(mu + alpha, cov, cap, pc["risk_free"], prev, cost)
    raise KeyError(strategy)


def decision_dates(sessions: pd.DatetimeIndex, start: pd.Timestamp, every_months: int = 1) -> pd.DatetimeIndex:
    """Last session of each month, from the one before ``start``. The final month needs a next session."""
    last = pd.Series(sessions, index=sessions).groupby(sessions.to_period("M")).max()
    last = last[(last >= start - pd.Timedelta(days=7)) & (last < sessions[-1])]
    return pd.DatetimeIndex(last.iloc[::every_months])


# ---------------------------------------------------------------------------------------------
# Back-test engine
# ---------------------------------------------------------------------------------------------
def backtest(cfg: Config, strategy: str, returns: pd.DataFrame, vol_fc: pd.DataFrame, p_up: pd.DataFrame,
             cap: float | None = None, cost: float | None = None, every_months: int = 1) -> dict:
    pc = cfg["portfolio"]
    cap, cost = cap or pc["max_weight"], cfg.cost_per_side if cost is None else cost
    sessions, n = returns.index, returns.shape[1]
    dates = decision_dates(sessions, cfg.first_validation, every_months)
    execute = {sessions[sessions.get_loc(d) + pc["execution_lag"]]: d for d in dates}
    first = min(execute)
    value, held = float(pc["initial_capital"]), np.zeros(n)  # rupees per stock
    cash, prev = value, None
    path, weights, trades = {}, [], []
    for day in sessions[sessions >= first]:
        held = held * (1 + returns.loc[day].to_numpy())       # drift through the session first
        value = held.sum() + cash
        if day in execute:
            decided = execute[day]
            target = target_weights(cfg, strategy, decided, returns, vol_fc, p_up, prev, cap, cost)
            now = held / value
            turnover = np.abs(target - now).sum()
            fee = turnover * cost * value
            value -= fee
            held, cash = target * value, 0.0
            prev = target
            weights.append(pd.Series(target, index=returns.columns, name=day))
            trades.append({"decision_date": decided, "trade_date": day, "turnover": turnover, "cost_inr": fee, "value_inr": value})
        path[day] = value
    v = pd.Series(path)
    daily = v.pct_change()
    daily.iloc[0] = v.iloc[0] / pc["initial_capital"] - 1  # day one only pays the entry cost
    return {"value": v, "daily": daily, "weights": pd.DataFrame(weights), "trades": pd.DataFrame(trades)}


def buy_and_hold(price: pd.Series, first: pd.Timestamp, capital: float, cost: float) -> dict:
    p = price.loc[first:]
    v = capital * (1 - cost) * p / p.iloc[0]
    daily = v.pct_change()
    daily.iloc[0] = v.iloc[0] / capital - 1
    return {"value": v, "daily": daily}


# ---------------------------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------------------------
def performance(daily: pd.Series, rf: float) -> dict:
    r = daily.dropna()
    wealth = (1 + r).cumprod()
    excess = r - rf / ANN
    downside = np.sqrt((np.minimum(excess, 0) ** 2).mean()) * np.sqrt(ANN)
    peak = np.maximum(wealth.cummax(), 1.0)
    vol = r.std() * np.sqrt(ANN)
    return {"cumulative_return": wealth.iloc[-1] - 1, "annual_return": wealth.iloc[-1] ** (ANN / len(r)) - 1, "annual_volatility": vol,
            "sharpe": excess.mean() * ANN / vol, "sortino": excess.mean() * ANN / downside, "max_drawdown": (wealth / peak - 1).min(),
            "worst_day": r.min(), "sessions": len(r)}


def summarise(cfg: Config, runs: dict[str, dict]) -> pd.DataFrame:
    rf, rows = cfg["portfolio"]["risk_free"], []
    segs = {"validation": lambda i: i < cfg.test_start, "test": lambda i: i >= cfg.test_start, "full": lambda i: np.ones(len(i), bool)}
    for seg, keep in segs.items():
        for name, run in runs.items():
            d = run["daily"][keep(run["daily"].index)]
            row = {"segment": seg, "strategy": name, **performance(d, rf)}
            if "trades" in run:
                t = run["trades"]
                t = t[keep(pd.DatetimeIndex(t["trade_date"]))]
                row["annual_turnover"] = t["turnover"].sum() * ANN / len(d)
                row["total_cost_inr"] = t["cost_inr"].sum()
                row["average_largest_weight"] = run["weights"].loc[t["trade_date"]].max(axis=1).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def sharpe_difference_intervals(cfg: Config, runs: dict[str, dict], versus: str, draws: int = 5000, block: int = 21) -> pd.DataFrame:
    """Circular block bootstrap of the Sharpe difference, both legs on the same resampled days."""
    rng, rf, rows = np.random.default_rng(cfg.seed), cfg["portfolio"]["risk_free"] / ANN, []
    for seg in ("validation", "test", "full"):
        base = runs[versus]["daily"]
        keep = np.ones(len(base), bool) if seg == "full" else ((base.index >= cfg.test_start) == (seg == "test"))
        b = base[keep].to_numpy() - rf
        n = len(b)
        idx = ((rng.integers(0, n, size=(draws, n // block + 1))[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]

        def sharpe(x):
            return x.mean(axis=-1) / x.std(axis=-1, ddof=1) * np.sqrt(ANN)

        for name, run in runs.items():
            if name == versus:
                continue
            a = run["daily"].reindex(base.index)[keep].to_numpy() - rf
            diff = sharpe(a[idx]) - sharpe(b[idx])
            rows.append({"segment": seg, "strategy": name, "versus": versus, "sharpe_difference": sharpe(a) - sharpe(b),
                         "low": np.quantile(diff, 0.025), "high": np.quantile(diff, 0.975), "share_of_draws_above_zero": (diff > 0).mean()})
    return pd.DataFrame(rows)


def run(cfg: Config, stocks, bench: pd.DataFrame, vol: pd.DataFrame, vol_model: str, p_up: pd.DataFrame) -> dict:
    """Phase G end to end."""
    returns = pd.DataFrame({t: d["simple_return"] for t, d in stocks.items()}).iloc[1:]
    vol_fc = vol.pivot(index="origin_date", columns="Ticker", values=vol_model)[returns.columns]
    signal = p_up.pivot(index="Date", columns="Ticker", values="p_up")[returns.columns]
    runs = {s: backtest(cfg, s, returns, vol_fc, signal) for s in STRATEGIES}
    first, capital = runs["Equal weight"]["value"].index[0], cfg["portfolio"]["initial_capital"]
    runs["NIFTY 50 ETF"] = buy_and_hold(bench["investable"], first, capital, cfg.cost_per_side)
    runs["NIFTY 50 index"] = buy_and_hold(bench["index"], first, capital, 0.0)
    table = cfg.save_table(summarise(cfg, runs), "g_performance", index=False)
    ci = cfg.save_table(sharpe_difference_intervals(cfg, runs, "Equal weight"), "g_sharpe_difference", index=False)
    w = pd.concat({k: v["weights"] for k, v in runs.items() if "weights" in v}, names=["strategy", "trade_date"])
    cfg.save_table(w.reset_index(), "g_weights", index=False)
    tr = pd.concat({k: v["trades"] for k, v in runs.items() if "trades" in v}, names=["strategy"]).reset_index(level=0)
    cfg.save_table(tr, "g_trades", index=False)

    # What each method would hold if it were rebalanced at the last close of the window.
    today, cap, held = returns.index[-1], cfg["portfolio"]["max_weight"], {}
    for s in STRATEGIES:
        prev = runs[s]["weights"].iloc[-1].to_numpy()
        held[s] = pd.Series(target_weights(cfg, s, today, returns, vol_fc, signal, prev, cap, cfg.cost_per_side), index=returns.columns)
    latest = cfg.save_table(pd.DataFrame(held), "g_latest_targets")

    rows = []
    settings = [("base case", {})] + [(f"cost {b} bps per side", {"cost": b / 1e4}) for b in (0, 34, 50)]
    settings += [(f"maximum weight {int(c * 100)}%", {"cap": c}) for c in (0.15, 0.30, 1.0) if c * returns.shape[1] >= 1] + [("quarterly rebalancing", {"every_months": 3})]
    for label, kw in settings:
        for s in STRATEGIES:
            r = runs[s] if not kw else backtest(cfg, s, returns, vol_fc, signal, **kw)
            for seg, keep in (("validation", r["daily"].index < cfg.test_start), ("test", r["daily"].index >= cfg.test_start)):
                p = performance(r["daily"][keep], cfg["portfolio"]["risk_free"])
                rows.append({"setting": label, "strategy": s, "segment": seg, "sharpe": p["sharpe"], "annual_return": p["annual_return"], "max_drawdown": p["max_drawdown"]})
    sens = cfg.save_table(pd.DataFrame(rows), "g_sensitivity", index=False)
    values = pd.DataFrame({k: v["value"] for k, v in runs.items()})
    values.to_parquet(cfg.data_processed / "portfolio_values.parquet")
    return {"runs": runs, "performance": table, "intervals": ci, "weights": w, "trades": tr, "sensitivity": sens, "values": values, "latest_targets": latest,
            "returns": returns, "vol_fc": vol_fc, "signal": signal}
