"""Phase H: a transparent recommendation engine.

Steps: measure every stock, drop the ones that break a hard risk rule, score the rest with stated
weights, size positions by score and forecast risk, then hold enough cash that the portfolio should
stay inside the investor's drawdown limit. Each step is printed with its reason.

Research prototype. Forecasts are uncertain. This is not personalised financial advice.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import Config

DISCLAIMER = (
    "Research prototype, not personalised financial advice. Forecasts are uncertain and past results do not "
    "guarantee future ones. Users must independently assess whether any investment is suitable for them."
)
COMPONENTS = ["low_volatility", "shallow_drawdown", "liquidity", "momentum", "up_probability", "forecast_return"]
PLAIN = {  # every component is relative to the other stocks in the universe
    "low_volatility": ("lower forecast volatility", "higher forecast volatility"), "shallow_drawdown": ("a smaller one-year fall", "a deeper one-year fall"),
    "liquidity": ("higher traded value", "lower traded value"), "momentum": ("stronger momentum", "weaker momentum"),
    "up_probability": ("a higher P(UP)", "a lower P(UP)"), "forecast_return": ("a higher forecast return", "a lower forecast return"),
}


@dataclass(frozen=True)
class Investor:
    """The four inputs the engine asks for."""

    profile: str
    horizon_months: int
    max_drawdown: float
    universe: tuple[str, ...]

    @classmethod
    def create(cls, cfg: Config, profile: str, horizon_months: int | None = None, max_drawdown: float | None = None,
               universe: list[str] | None = None) -> "Investor":
        profiles = cfg["recommendation"]["profiles"]
        if profile not in profiles:
            raise ValueError(f"Unknown profile '{profile}'. Choose one of: {', '.join(profiles)}")
        p = profiles[profile]
        horizon = horizon_months or p["horizon_months"]
        limit = max_drawdown or p["max_drawdown"]
        if not 1 <= horizon <= 36:
            raise ValueError("Horizon must be between 1 and 36 months")
        if not 0.02 <= limit <= 0.9:
            raise ValueError("Maximum drawdown must be a fraction between 0.02 and 0.90, for example 0.20")
        chosen = tuple(universe or cfg.tickers)
        unknown = set(chosen) - set(cfg.tickers)
        if unknown:
            raise ValueError(f"Not in the approved universe: {', '.join(sorted(unknown))}")
        return cls(profile, horizon, limit, chosen)


# ---------------------------------------------------------------------------------------------
# Measurements, point in time
# ---------------------------------------------------------------------------------------------
def measure(cfg: Config, stocks: dict[str, pd.DataFrame], date: pd.Timestamp, momentum_sessions: int, p_up: pd.Series,
            vol: pd.Series, forecast_return: pd.Series, gap_share: pd.Series | None = None) -> pd.DataFrame:
    """Everything the score needs, from data up to ``date`` only."""
    rc, rows = cfg["recommendation"], {}
    for t, d in stocks.items():
        c = d.loc[:date, "Adj Close"]
        year = c.iloc[-rc["drawdown_window"]:]
        skip = 21 if momentum_sessions > 126 else 5  # leave out the latest days, where returns tend to reverse
        rows[t] = {
            "price": d.loc[:date, "Close"].iloc[-1],
            "forecast_volatility": vol[t] / 100,
            "one_year_drawdown": (year / year.cummax() - 1).min(),
            "traded_value_cr": d.loc[:date, "traded_value_cr"].iloc[-rc["liquidity_window"]:].median(),
            "momentum": c.iloc[-1 - skip] / c.iloc[-1 - momentum_sessions] - 1,
            "p_up": p_up[t],
            "forecast_return_1m": forecast_return[t] / 100,
            "data_gap_share": 0.0 if gap_share is None else gap_share[t],
        }
    return pd.DataFrame(rows).T


def score(m: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    """Each component is a 0-100 percentile inside the universe; the score is their weighted mean."""
    if abs(sum(weights.values()) - 1) > 1e-9 or set(weights) != set(COMPONENTS):
        raise ValueError("Score weights must cover every component and sum to 1")
    raw = pd.DataFrame({"low_volatility": -m["forecast_volatility"], "shallow_drawdown": m["one_year_drawdown"], "liquidity": m["traded_value_cr"],
                        "momentum": m["momentum"], "up_probability": m["p_up"], "forecast_return": m["forecast_return_1m"]})
    pct = 100 * (raw.rank() - 1) / max(len(raw) - 1, 1)
    out = pct.add_prefix("pct_")
    for c in COMPONENTS:
        out[f"points_{c}"] = pct[c] * weights[c]
    out["score"] = out[[f"points_{c}" for c in COMPONENTS]].sum(axis=1)
    return out


def apply_filters(cfg: Config, m: pd.DataFrame, investor: Investor) -> pd.DataFrame:
    """Hard rules exclude a stock whatever its score. Soft rules only attach a flag."""
    rc = cfg["recommendation"]
    prof, limit = rc["profiles"][investor.profile], investor.max_drawdown
    cap, deepest = prof["vol_cap"], prof["stock_drawdown_cap"]
    rows = {}
    for t, r in m.iterrows():
        stop, flag = [], []
        if r["traded_value_cr"] < rc["min_adv_crore"]:
            stop.append(f"trades only Rs {r['traded_value_cr']:.0f} crore a day (minimum {rc['min_adv_crore']})")
        if r["forecast_volatility"] > cap:
            stop.append(f"forecast volatility {r['forecast_volatility']:.1%} is above the {cap:.0%} cap")
        if r["data_gap_share"] > rc["max_data_gap_share"]:
            stop.append(f"{r['data_gap_share']:.1%} of last year's sessions are missing")
        fall = -r["one_year_drawdown"]
        if fall > deepest:
            stop.append(f"fell {fall:.1%} from its one-year peak, beyond the {deepest:.0%} cap for a single stock")
        elif fall > limit:
            flag.append(f"on its own it fell {fall:.1%} from its one-year peak, more than the {limit:.0%} set for the portfolio")
        if r["p_up"] < 0.5 - rc["neutral_band"]:
            flag.append(f"the classifier leans DOWN for the next session (P(UP) {r['p_up']:.1%})")
        rows[t] = {"excluded": bool(stop), "exclusion_reasons": "; ".join(stop), "flags": "; ".join(flag)}
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------------------------
# Sizing
# ---------------------------------------------------------------------------------------------
def capped_weights(raw: pd.Series, cap: float) -> pd.Series:
    """Proportional weights with a cap. Excess is passed to uncapped names; what no name can take
    stays in cash, so the result may sum to less than one."""
    w = pd.Series(0.0, index=raw.index)
    left, free = 1.0, raw[raw > 0].copy()
    while len(free) and left > 1e-12:
        step = left * free / free.sum()
        over = step[step > cap + 1e-12]
        if over.empty:
            w[free.index] = step
            break
        w[over.index] = cap
        left -= cap * len(over)
        free = free.drop(over.index)
    return w


def simulated_drawdown(returns: np.ndarray, sessions: int, sims: int, seed: int, block: int = 21) -> np.ndarray:
    """Worst peak-to-trough fall on each simulated path, from blocks of past portfolio returns."""
    rng, n = np.random.default_rng(seed), len(returns)
    starts = rng.integers(0, n, size=(sims, sessions // block + 1))
    paths = returns[(starts[:, :, None] + np.arange(block)) % n].reshape(sims, -1)[:, :sessions]
    wealth = np.concatenate([np.ones((sims, 1)), np.cumprod(1 + paths, axis=1)], axis=1)
    return (wealth / np.maximum.accumulate(wealth, axis=1) - 1).min(axis=1)


def equity_share(cfg: Config, w: pd.Series, returns: pd.DataFrame, vol: pd.Series, investor: Investor) -> tuple[float, dict]:
    """Largest share in stocks (the rest in cash) that keeps 95% of simulated paths inside the limit.

    Past returns are rescaled to today's forecast volatility and their average is set to zero, so
    the test does not lean on past gains continuing."""
    rc, hist = cfg["recommendation"], returns.iloc[-756:][w.index]
    z = (hist - hist.mean()) / hist.std()
    book = (z * (vol[w.index] / np.sqrt(252)) * w).sum(axis=1).to_numpy()
    sessions = 21 * investor.horizon_months
    for share in np.arange(1.0, 0.04, -0.05):
        dd = simulated_drawdown(share * book, sessions, rc["simulations"], cfg.seed)
        bad = -np.quantile(dd, 1 - rc["drawdown_confidence"])
        if bad <= investor.max_drawdown:
            break
    stats = {"simulated_median_drawdown": float(-np.median(dd)), "simulated_95pct_drawdown": float(bad),
             "portfolio_forecast_volatility": float(share * book.std() * np.sqrt(252))}
    return round(float(share), 2), stats


# ---------------------------------------------------------------------------------------------
# The recommendation
# ---------------------------------------------------------------------------------------------
def recommend(cfg: Config, investor: Investor, stocks, measures: dict[str, pd.DataFrame], drivers: pd.DataFrame, version: dict) -> dict:
    """``measures`` is keyed by profile because the momentum window depends on it."""
    prof = cfg["recommendation"]["profiles"][investor.profile]
    m = measures[investor.profile].loc[list(investor.universe)]
    s, f = score(m, prof["score_weights"]), apply_filters(cfg, m, investor)
    table = m.join(s).join(f).sort_values(["excluded", "score"], ascending=[True, False])
    passing = table[~table["excluded"].astype(bool)]
    chosen = passing.head(prof["names"])
    weights, share, risk = pd.Series(0.0, index=table.index), 0.0, {}
    if len(chosen):
        base = capped_weights(chosen["score"].astype(float) / chosen["forecast_volatility"].astype(float), prof["max_weight"])
        returns = pd.DataFrame({t: stocks[t]["simple_return"] for t in chosen.index}).dropna()
        share, risk = equity_share(cfg, base, returns, chosen["forecast_volatility"].astype(float), investor)
        weights.loc[base.index] = base * share
    table["weight"] = weights
    table["decision"] = np.where(table["excluded"].astype(bool), "Excluded", np.where(table["weight"] > 0, "Include", "Watchlist"))
    table["reason"] = [_reason(r, prof, len(chosen)) for _, r in table.iterrows()]
    table["key_indicators"] = [drivers.loc[t, "key_indicators"] for t in table.index]
    table.insert(0, "rank", range(1, len(table) + 1))
    risk = {"invested_share": float(table["weight"].sum()), "cash_share": float(1 - table["weight"].sum()), **risk,
            "drawdown_limit": investor.max_drawdown}
    return {"investor": investor, "table": table, "risk": risk, "model": version, "score_weights": prof["score_weights"], "disclaimer": DISCLAIMER}


def _reason(r: pd.Series, prof: dict, n: int) -> str:
    if r["excluded"]:
        return f"Excluded: {r['exclusion_reasons']}."
    # What lifts or lowers this score against an average stock: weight x distance from the middle.
    pull = {c: prof["score_weights"][c] * (r[f"pct_{c}"] - 50) for c in COMPONENTS}
    up = [PLAIN[c][0] for c in sorted(pull, key=pull.get, reverse=True) if r[f"pct_{c}"] >= 60][:2]
    down = [PLAIN[c][1] for c in sorted(pull, key=pull.get) if r[f"pct_{c}"] <= 40][:2]
    text = f"Score {r['score']:.0f}/100."
    if up:
        text += f" Helped by {' and '.join(up)} than most of the universe."
    if down:
        text += f" Held back by {' and '.join(down)}."
    if r["weight"] == 0:
        text += f" Passed every filter but ranked outside the top {n}."
    return text + (f" Flag: {r['flags']}." if r["flags"] else "")


def render(rec: dict, names: dict[str, str]) -> str:
    """The Markdown a person reads."""
    i, k, v = rec["investor"], rec["risk"], rec["model"]
    lines = [f"# Recommendation: {i.profile} investor", "",
             f"Horizon {i.horizon_months} months, maximum acceptable drawdown {i.max_drawdown:.0%}, universe of {len(i.universe)} stocks.  ",
             f"Data as of {v['as_of']}. Model: {v['recipe']}, recipe {v['recipe_sha']}, trained through {v['trained_through']}.", "",
             "| Rank | Stock | Decision | Weight | Score | P(UP) next session | Forecast volatility | One-year drawdown |",
             "|---:|---|---|---:|---:|---:|---:|---:|"]
    for t, r in rec["table"].iterrows():
        lines.append(f"| {r['rank']} | {names[t]} | {r['decision']} | {r['weight']:.1%} | {r['score']:.0f} | {r['p_up']:.1%} | {r['forecast_volatility']:.1%} | {r['one_year_drawdown']:.1%} |")
    lines += ["", f"Cash: {k['cash_share']:.1%}", "", "## Risk summary", ""]
    if "simulated_95pct_drawdown" in k:
        lines += [f"- Forecast portfolio volatility, cash included: {k['portfolio_forecast_volatility']:.1%} a year",
                  f"- Simulated worst fall over the horizon: {k['simulated_median_drawdown']:.1%} on a typical path, {k['simulated_95pct_drawdown']:.1%} on a bad one (95th percentile), against a limit of {k['drawdown_limit']:.0%}"]
    else:
        lines += ["- No stock passed the filters. The engine recommends holding cash."]
    lines += ["", "## Why", ""]
    lines += [f"- **{names[t]}**: {r['reason']} Next-session model drivers: {r['key_indicators']}." for t, r in rec["table"].iterrows()]
    w = ", ".join(f"{c.replace('_', ' ')} {x:.0%}" for c, x in rec["score_weights"].items())
    return "\n".join(lines + ["", f"Score weights: {w}.", "", f"_{rec['disclaimer']}_", ""])


# ---------------------------------------------------------------------------------------------
# Explaining today's direction call
# ---------------------------------------------------------------------------------------------
def prediction_drivers(pipe, latest_rows: pd.DataFrame, features: list[str], top: int = 3) -> pd.DataFrame:
    """The indicators pushing each stock's latest P(UP) the most, by SHAP."""
    import shap

    x = pipe.named_steps["pre"].transform(latest_rows[features + ["Ticker"]])
    v = shap.TreeExplainer(pipe.named_steps["model"]).shap_values(x)
    v = v[1] if isinstance(v, list) else (v[..., 1] if np.ndim(v) == 3 else v)
    sv = pd.DataFrame(v, columns=x.columns, index=latest_rows["Ticker"])
    rows = {}
    for t, r in sv.iterrows():
        big = r[features].abs().nlargest(top).index
        rows[t] = {"key_indicators": ", ".join(f"{f} ({'up' if r[f] > 0 else 'down'})" for f in big), **r[features].to_dict()}
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------------------------
# Would the score have worked? Monthly, point in time
# ---------------------------------------------------------------------------------------------
def validate_scores(cfg: Config, stocks, p_up: pd.DataFrame, vol_fc: pd.DataFrame, fr: pd.DataFrame, dates: pd.DatetimeIndex, horizon: int = 21) -> pd.DataFrame:
    """Rank correlation between each month's score and the next 21 sessions' return, per profile."""
    close = pd.DataFrame({t: d["Adj Close"] for t, d in stocks.items()})
    fwd = close.shift(-horizon - 1) / close.shift(-1) - 1  # bought one session after the decision
    fvol = close.pct_change().rolling(horizon).std().shift(-horizon - 1)
    rows = []
    for name, prof in cfg["recommendation"]["profiles"].items():
        for d in dates:
            if fwd.loc[d].isna().any():
                continue
            m = measure(cfg, stocks, d, prof["momentum_sessions"], p_up.loc[d], vol_fc.loc[d], fr.loc[d])
            s = score(m, prof["score_weights"])["score"]
            top = s.nlargest(prof["names"]).index
            rows.append({"profile": name, "date": d, "segment": "test" if d >= cfg.test_start else "validation",
                         "rank_ic": spearmanr(s, fwd.loc[d]).statistic, "top_minus_universe": fwd.loc[d, top].mean() - fwd.loc[d].mean(),
                         "rank_ic_volatility": spearmanr(s, fvol.loc[d]).statistic})
    return pd.DataFrame(rows)


def summarise_validation(v: pd.DataFrame) -> pd.DataFrame:
    def stats(g):
        return pd.Series({"months": len(g), "mean_rank_ic": g["rank_ic"].mean(),
                          "t_stat": g["rank_ic"].mean() / (g["rank_ic"].std(ddof=1) / np.sqrt(len(g))),
                          "top_minus_universe_monthly": g["top_minus_universe"].mean(), "mean_rank_ic_with_volatility": g["rank_ic_volatility"].mean(),
                          "t_stat_volatility": g["rank_ic_volatility"].mean() / (g["rank_ic_volatility"].std(ddof=1) / np.sqrt(len(g)))})

    cols = ["rank_ic", "top_minus_universe", "rank_ic_volatility"]
    return pd.concat([x.groupby(["profile", "segment"])[cols].apply(stats).reset_index() for x in (v, v.assign(segment="full"))], ignore_index=True)


def run(cfg: Config, state: dict) -> dict:
    """Phase H end to end, for the three standard profiles."""
    stocks, last = state["A"]["stocks"], state["A"]["panel"].index.get_level_values("Date").max()
    vol_fc, names = state["G"]["vol_fc"], {t: v["name"] for t, v in cfg["universe"]["tickers"].items()}
    p_now = state["latest_p"].set_index("Ticker")["p_up"]
    fr_now = state["F"]["latest"]["arima_h_return"].astype(float)
    year = stocks[cfg.tickers[0]].index[-cfg["recommendation"]["drawdown_window"]]
    removed = pd.to_datetime(state["A"]["removed"]["date"])
    lost = int(((removed > year) & state["A"]["removed"]["index_traded"].astype(bool)).sum())
    gaps = pd.Series(lost / cfg["recommendation"]["drawdown_window"], index=cfg.tickers)
    measures = {k: measure(cfg, stocks, last, p["momentum_sessions"], p_now, vol_fc.loc[last], fr_now, gaps)
                for k, p in cfg["recommendation"]["profiles"].items()}
    ds = state["B"]["dataset"]
    drivers = prediction_drivers(state["production"], ds[ds["Date"] == last], state["T"]["spec"]["selected_indicators"])
    recs = {}
    for k in cfg["recommendation"]["profiles"]:
        recs[k] = recommend(cfg, Investor.create(cfg, k), stocks, measures, drivers, state["model_version"])
        cfg.save_table(recs[k]["table"], f"h_recommendation_{k}")
        (cfg.tables / f"h_recommendation_{k}.md").write_text(render(recs[k], names), encoding="utf-8", newline="\n")
    fr = state["F"]["returns"].pivot(index="origin_date", columns="Ticker", values="ARIMA_h")[cfg.tickers]
    p_up = state["p_up"].pivot(index="Date", columns="Ticker", values="p_up")[cfg.tickers]
    dates = pd.DatetimeIndex(state["G"]["runs"]["Equal weight"]["trades"]["decision_date"])
    # The last development session has no score of its own (purged), so it uses the day before's.
    p_up = p_up.reindex(p_up.index.union(dates)).ffill(limit=1).dropna()
    history = validate_scores(cfg, stocks, p_up, vol_fc, fr, dates.intersection(p_up.index).intersection(fr.index))
    summary = cfg.save_table(summarise_validation(history), "h_score_validation", index=False)
    cfg.save_table(history, "h_score_validation_monthly", index=False)
    return {"recommendations": recs, "measures": measures, "drivers": drivers, "history": history, "validation": summary, "names": names}
