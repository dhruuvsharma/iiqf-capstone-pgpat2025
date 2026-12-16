"""Phase I: the research process as task-specific agents under a supervisor and a human.

Design choices
  * Agents are deterministic programs with a narrow job, not language models. Every number can be
    traced to code, and the same input gives the same output.
  * An agent declares what it needs and what it must deliver. The supervisor refuses to start it
    when an input is missing, and checks its output before anyone else may use it.
  * Three decisions belong to a person: accepting the data, opening the test period, and releasing
    the recommendation. An unattended run continues past the first two only because it records them
    as unreviewed, and it can never release a recommendation.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import time
import warnings
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from . import pipeline as P
from .config import Config
from .indicators import CATALOGUE, FEATURES

FAIL, WARN, OK = "FAIL", "WARN", "OK"


@dataclass
class Check:
    name: str
    level: str
    detail: str


@dataclass
class Result:
    agent: str
    task: str
    status: str
    seconds: float
    summary: str
    checks: list[Check] = field(default_factory=list)


class Halt(RuntimeError):
    """Raised by the supervisor to stop the workflow."""


def check(name: str, passed: bool, detail: str, otherwise: str = FAIL) -> Check:
    return Check(name, OK if passed else otherwise, detail)


# ---------------------------------------------------------------------------------------------
# The seven working agents
# ---------------------------------------------------------------------------------------------
@dataclass
class Agent:
    name: str
    task: str
    needs: tuple[str, ...]
    delivers: tuple[str, ...]
    work: Callable[[Config, dict], None]
    review: Callable[[Config, dict], tuple[str, list[Check]]]


def review_data(cfg: Config, s: dict):
    a, q = s["A"], s["A"]["quality"]
    last = {t: d.index[-1] for t, d in a["stocks"].items()}
    removed = a["removed"]
    return (
        f"{len(a['stocks'])} stocks, {len(a['panel'])} clean rows, {len(removed)} sessions removed",
        [
            check("approved tickers only", set(a["stocks"]) == set(cfg.tickers), ", ".join(cfg.label(t) for t in a["stocks"])),
            check("full six-year coverage", q["missing_vs_calendar"].max() == 0, f"most sessions missing for one stock: {q['missing_vs_calendar'].max()}", WARN),
            check("no duplicates or broken bars", q[["duplicate_dates", "broken_bars", "non_positive_prices"]].to_numpy().sum() == 0, "duplicate dates, inconsistent bars, non-positive prices"),
            check("data reach the end date", all(d == cfg.end for d in last.values()), f"last session {max(last.values()).date()}"),
            check("no feed failures", not removed["index_traded"].any(), f"{int(removed['index_traded'].sum())} session(s) where NSE traded but Yahoo had no bar", WARN),
        ],
    )


def review_indicators(cfg: Config, s: dict):
    ds, dev, tst = s["B"]["dataset"], s["dev"], s["tst"]
    return (
        f"{len(FEATURES)} features, {len(ds)} rows after a {s['B']['info']['rows_dropped']}-row warm-up",
        [
            check("no blanks or infinities", np.isfinite(ds[FEATURES].to_numpy(float)).all(), "all features finite"),
            check("outcome is later than the features", bool((ds["fwd_date"].dropna() > ds.loc[ds["fwd_date"].notna(), "Date"]).all()), "target date after feature date on every row"),
            check("development ends before the test", dev["fwd_date"].max() < tst["Date"].min(), f"{dev['fwd_date'].max().date()} < {tst['Date'].min().date()}"),
            check("every feature is documented", set(CATALOGUE) == set(FEATURES), "formula, look-back and intuition recorded"),
        ],
    )


def review_classifiers(cfg: Config, s: dict):
    m = s["C"]["metrics"].drop(index="Majority class")["cv_auc"].astype(float)
    return (
        f"best of {len(m)} models is {m.idxmax()}, walk-forward ROC-AUC {m.max():.3f}",
        [
            check("beats a coin toss in validation", m.max() > 0.5, f"{m.max():.3f}", WARN),
            check("not suspiciously good", m.max() < 0.60, "an AUC above 0.60 on next-day direction would point to leakage"),
        ],
    )


def review_explain(cfg: Config, s: dict):
    d = s["D"]
    off = d["stability"].to_numpy()[~np.eye(len(d["stability"]), dtype=bool)]
    causal = re.compile(r"\b(causes?|caused|because of|leads? to|proves?)\b", re.I)
    text = " ".join(d["ranking"]["business_meaning"]) + " " + " ".join(d["ranking"]["reading"])
    return (
        f"{len(d['selected'])} indicators kept: {', '.join(d['selected'])}",
        [
            check("one indicator per correlated group", d["clusters"][d["selected"]].is_unique, "no two selected indicators share a cluster"),
            check("ranking is stable over time", off.mean() > 0.4, f"mean rank correlation between folds {off.mean():.2f}", WARN),
            check("no causal language", not causal.search(text), "explanations describe association only"),
        ],
    )


def review_networks(cfg: Config, s: dict):
    t, best = s["E"]["search"], s["C"]["grid"]["cv_auc"].max()
    top = t["cv_auc_all_sessions"].max()
    return (
        f"{len(t)} networks tried, best walk-forward ROC-AUC {top:.3f}",
        [check("improves on the conventional model", top > best, f"network {top:.3f} against {best:.3f}", WARN)],
    )


def review_test(cfg: Config, s: dict):
    t, name = s["T"], s["T"]["primary"]
    ci = t["intervals"].loc[name]
    p = s["p_up"]["p_up"]
    return (
        f"{name}: test ROC-AUC {ci['roc_auc']:.3f} (95% interval {ci['auc_low']:.3f} to {ci['auc_high']:.3f})",
        [
            check("sealed specification was used", t["sha"] == s["frozen"]["sha256_16"], f"fingerprint {t['sha']}"),
            check("probabilities are valid", bool(p.between(0, 1).all()), f"range {p.min():.3f} to {p.max():.3f}"),
            check("skill is distinguishable from chance", ci["auc_low"] > 0.5, "lower end of the interval against 0.5", WARN),
            check("profitable after costs", t["economics"].loc[name, "net_annual_return"] > t["economics"].loc[name, "always_long_annual_return"],
                  f"net {t['economics'].loc[name, 'net_annual_return']:.1%} a year against {t['economics'].loc[name, 'always_long_annual_return']:.1%} for holding", WARN),
        ],
    )


def review_forecast(cfg: Config, s: dict):
    f, chosen = s["F"], s["F"]["choice"]["volatility_model"]
    now = s["F"]["volatility"].query("origin_date == @cfg.end").set_index("Ticker")
    gap = (now[chosen] / now["GARCH(1,1)"] - 1).abs()
    r = f["return_scores"].query("segment == 'test'").set_index("model")
    cover = f["garch_interval"].loc["test", "coverage_95"]
    return (
        f"volatility model {chosen}; latest forecasts {now[chosen].min():.0f}% to {now[chosen].max():.0f}% a year",
        [
            check("forecasts exist for the as-of date", len(now) == len(cfg.tickers), f"{len(now)} stocks at {cfg.end.date()}"),
            check("volatility in a sane range", bool(now[chosen].between(5, 100).all()), "between 5% and 100% a year"),
            check("interval coverage is honest", 0.92 <= cover <= 0.98, f"95% interval held {cover:.1%} of test returns", WARN),
            check("return forecast beats zero", r.loc[["ARIMA", "SARIMAX"], "RMSE_pct"].min() < r.loc["Zero", "RMSE_pct"], "ARIMA and SARIMAX against a forecast of zero", WARN),
            check("volatility models agree", gap.max() < 0.5, f"largest gap to GARCH {gap.max():.0%} ({cfg.label(gap.idxmax())})", WARN),
        ],
    )


def review_portfolio(cfg: Config, s: dict):
    g, cap = s["G"], cfg["portfolio"]["max_weight"]
    w = g["weights"]
    t = g["performance"].query("segment == 'test'").set_index("strategy")
    lag = (pd.DatetimeIndex(g["trades"]["trade_date"]) > pd.DatetimeIndex(g["trades"]["decision_date"])).all()
    return (
        f"{len(g['runs']) - 2} strategies, {g['trades']['trade_date'].nunique()} rebalances",
        [
            check("weights sum to one", bool(np.allclose(w.sum(axis=1), 1)), "every strategy, every date"),
            check("long-only and capped", bool((w >= -1e-9).all().all() and (w <= cap + 1e-6).all().all()), f"between 0 and {cap:.0%}"),
            check("trades follow decisions", bool(lag), "executed at least one session later"),
            check("costs were charged", bool((g["trades"]["cost_inr"] > 0).all()), f"Rs {g['trades']['cost_inr'].sum():,.0f} across all strategies"),
            check("model-informed portfolio beat equal weight", t.loc["Model-informed Sharpe", "sharpe"] > t.loc["Equal weight", "sharpe"],
                  f"test Sharpe {t.loc['Model-informed Sharpe', 'sharpe']:.2f} against {t.loc['Equal weight', 'sharpe']:.2f}", WARN),
        ],
    )


def review_recommend(cfg: Config, s: dict):
    h, out, odd = s["H"], [], []
    for k, rec in h["recommendations"].items():
        t, cap = rec["table"], cfg["recommendation"]["profiles"][k]["max_weight"]
        out += [
            check(f"{k}: weights and cash add up", abs(t["weight"].sum() + rec["risk"]["cash_share"] - 1) < 1e-9 and t["weight"].max() <= cap + 1e-9, f"{t['weight'].sum():.0%} invested, largest position {t['weight'].max():.0%}"),
            check(f"{k}: excluded stocks get nothing", bool((t.loc[t["excluded"].astype(bool), "weight"] == 0).all()), f"{int(t['excluded'].sum())} excluded"),
            check(f"{k}: simulated drawdown inside the limit", rec["risk"].get("simulated_95pct_drawdown", 0) <= rec["risk"]["drawdown_limit"] + 1e-9, f"{rec['risk'].get('simulated_95pct_drawdown', 0):.1%} against {rec['risk']['drawdown_limit']:.0%}"),
            check(f"{k}: every stock has a reason", bool(t["reason"].str.len().gt(20).all()), "reason and disclaimer attached"),
        ]
        inc = t[t["decision"] == "Include"]
        odd += [f"{k}/{cfg.label(x)}" for x in inc.index[(inc["p_up"] < 0.5 - cfg["recommendation"]["neutral_band"]) & (inc["forecast_return_1m"] < 0)]]
    out.append(check("included stocks have no double-negative signal", not odd, "; ".join(odd) or "none has both a DOWN lean and a negative return forecast", WARN))
    v = h["validation"].query("segment == 'full'").set_index("profile")["mean_rank_ic"]
    out.append(check("score has ranked stocks usefully", bool((v > 0).all()), ", ".join(f"{k} IC {x:+.2f}" for k, x in v.items()), WARN))
    return "; ".join(f"{k}: {(r['table']['decision'] == 'Include').sum()} stocks, {r['risk']['cash_share']:.0%} cash" for k, r in h["recommendations"].items()), out


def _networks_and_freeze(cfg: Config, s: dict) -> None:
    P.step_networks(cfg, s)
    P.step_freeze(cfg, s)


WORKFLOW = [
    Agent("Data Acquisition Agent", "download, check and clean", (), ("A",), P.step_data, review_data),
    Agent("Indicator Engineering Agent", "build features and splits", ("A",), ("B", "dev", "tst", "folds"), P.step_indicators, review_indicators),
    Agent("Market Prediction Agent", "compare classifiers on development data", ("B", "dev", "folds"), ("C",), P.step_classifiers, review_classifiers),
    Agent("Explainability Agent", "rank indicators and pick the compact set", ("dev", "folds", "C"), ("D",), P.step_explain, review_explain),
    Agent("Market Prediction Agent", "choose networks and seal the specification", ("D",), ("E", "frozen"), _networks_and_freeze, review_networks),
    Agent("Market Prediction Agent", "score the sealed specification on the test period", ("frozen", "tst"), ("T", "p_up", "latest_p", "model_version"), P.step_test, review_test),
    Agent("Forecasting Agent", "forecast returns and volatility", ("A", "D"), ("F",), P.step_forecast, review_forecast),
    Agent("Portfolio Agent", "allocate and back-test", ("F", "p_up"), ("G",), P.step_portfolio, review_portfolio),
    Agent("Recommendation Agent", "rank stocks for three investor profiles", ("G", "latest_p", "model_version"), ("H",), P.step_recommend, review_recommend),
]

RELEASE = "Release the recommendation"
GATES = {  # position in WORKFLOW after which a person decides
    0: ("Accept the data", "Are the universe, the date window and the two removed sessions acceptable?"),
    4: ("Open the test period", "The specification is sealed. After this point it must not change."),
    8: (RELEASE, "Release the recommendations to their reader?"),
}


# ---------------------------------------------------------------------------------------------
# Supervisor
# ---------------------------------------------------------------------------------------------
class Supervisor:
    """Orders the work, enforces contracts, asks the human, and writes the report."""

    def __init__(self, cfg: Config, ask: Callable[[str, str], tuple[bool, str]] | None = None,
                 workflow: list[Agent] | None = None, gates: dict[int, tuple[str, str]] | None = None):
        self.cfg, self.ask = cfg, ask
        self.workflow, self.gates = workflow or WORKFLOW, GATES if gates is None else gates
        self.results: list[Result] = []
        self.decisions: list[dict] = []
        self.halted = ""

    def run(self, state: dict | None = None, reuse: bool = False) -> dict:
        """``reuse`` re-checks a saved run instead of recomputing it."""
        s = state if state is not None else {}
        try:
            for i, agent in enumerate(self.workflow):
                self._run_agent(agent, s, reuse)
                if i in self.gates:
                    self._gate(*self.gates[i])
        except Halt as e:
            self.halted = str(e)
            P.say(f"HALTED: {e}")
        return s

    def _run_agent(self, agent: Agent, s: dict, reuse: bool) -> None:
        missing = [k for k in agent.needs if k not in s]
        if missing:
            raise Halt(f"{agent.name} cannot start: missing upstream output {', '.join(missing)}")
        P.say(f"{agent.name}: {agent.task}")
        start = time.perf_counter()
        if not (reuse and all(k in s for k in agent.delivers)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                agent.work(self.cfg, s)
        absent = [k for k in agent.delivers if k not in s]
        if absent:
            raise Halt(f"{agent.name} did not deliver {', '.join(absent)}")
        summary, checks = agent.review(self.cfg, s)
        levels = {c.level for c in checks}
        status = FAIL if FAIL in levels else WARN if WARN in levels else OK
        self.results.append(Result(agent.name, agent.task, status, round(time.perf_counter() - start, 1), summary, checks))
        P.say(f"  {status}: {summary}")
        if status == FAIL:
            raise Halt(f"{agent.name} failed: " + "; ".join(f"{c.name} ({c.detail})" for c in checks if c.level == FAIL))

    def _gate(self, title: str, question: str) -> None:
        if self.ask is None:
            self.decisions.append({"gate": title, "decision": "not reviewed (unattended run)", "by": "nobody", "at": _now()})
            return
        approved, who = self.ask(title, question)
        self.decisions.append({"gate": title, "decision": "approved" if approved else "rejected", "by": who, "at": _now()})
        if not approved:
            raise Halt(f"{who} rejected the gate '{title}'")

    @property
    def status(self) -> str:
        if self.halted:
            return f"HALTED: {self.halted}"
        last = self.decisions[-1] if self.decisions else {}
        released = last.get("gate") == RELEASE and last["decision"] == "approved"
        return f"RELEASED by {last['by']}" if released else "DRAFT, PENDING HUMAN REVIEW"

    def report(self, s: dict) -> str:
        out = self.cfg.tables.parent / "agents"
        out.mkdir(exist_ok=True)
        warnings_ = [(r.agent, c) for r in self.results for c in r.checks if c.level == WARN]
        lines = ["# Supervisor report", "", f"**Status: {self.status}**  ", f"Prepared {_now()}. Data as of {self.cfg.end.date()}.", "", "## Agents", "",
                 "| Agent | Task | Status | Seconds | Result |", "|---|---|---|---:|---|"]
        lines += [f"| {r.agent} | {r.task} | {r.status} | {r.seconds} | {r.summary} |" for r in self.results]
        lines += ["", "## What the reviewer should weigh", ""]
        lines += [f"- **{a}, {c.name}:** {c.detail}" for a, c in warnings_] or ["- No warnings."]
        lines += ["", "## Human gates", "", "| Gate | Decision | By | At |", "|---|---|---|---|"]
        lines += [f"| {d['gate']} | {d['decision']} | {d['by']} | {d['at']} |" for d in self.decisions]
        lines += ["", "## Every check", "", "| Agent | Check | Level | Detail |", "|---|---|---|---|"]
        lines += [f"| {r.agent} | {c.name} | {c.level} | {c.detail} |" for r in self.results for c in r.checks]
        if "H" in s:
            lines += ["", "Recommendations: `outputs/tables/h_recommendation_*.md`.", "", f"_{next(iter(s['H']['recommendations'].values()))['disclaimer']}_"]
        text = "\n".join(lines) + "\n"
        (out / "supervisor_report.md").write_text(text, encoding="utf-8", newline="\n")
        log = {"status": self.status, "decisions": self.decisions, "results": [asdict(r) for r in self.results], "outputs_sha": outputs_digest(self.cfg)}
        (out / "run_log.json").write_text(json.dumps(log, indent=2, default=str), encoding="utf-8", newline="\n")
        return text


def outputs_digest(cfg: Config) -> str:
    """One fingerprint for the recommendation files, so a signature belongs to exact content.

    Read as text, because Git may change line endings without changing the content."""
    h = hashlib.sha256()
    for p in sorted(cfg.tables.glob("h_recommendation_*.md")):
        h.update(p.read_text(encoding="utf-8").encode())
    return h.hexdigest()[:16]


def sign_off(cfg: Config, name: str) -> str:
    """Record that a person read the draft and releases it. Gates that nobody reviewed while the run
    was going stay on record as unreviewed: they cannot be approved after the fact."""
    out = cfg.tables.parent / "agents"
    log_path = out / "run_log.json"
    if not log_path.exists():
        raise FileNotFoundError("Nothing to approve. Run the agents first: python -m capstone agents")
    log = json.loads(log_path.read_text(encoding="utf-8"))
    if log["status"].startswith("HALTED"):
        raise RuntimeError("A halted run cannot be approved")
    if log["outputs_sha"] != outputs_digest(cfg):
        raise RuntimeError("The recommendation files changed after the report was written. Re-run the agents.")
    release = next((d for d in log["decisions"] if d["gate"] == RELEASE), None)
    if release is None:
        raise RuntimeError("The run never reached the release gate")
    old_row = f"| {RELEASE} | {release['decision']} | {release['by']} | {release['at']} |"
    release.update(decision="approved", by=name, at=_now())
    old, log["status"] = log["status"], f"RELEASED by {name}"
    log_path.write_text(json.dumps(log, indent=2), encoding="utf-8", newline="\n")
    report = out / "supervisor_report.md"
    text = report.read_text(encoding="utf-8").replace(f"**Status: {old}**", f"**Status: {log['status']}** ({_now()})")
    text = text.replace(old_row, f"| {RELEASE} | approved | {name} | {_now()} |")
    report.write_text(text, encoding="utf-8", newline="\n")
    return log["status"]


def ask_in_terminal(title: str, question: str) -> tuple[bool, str]:
    print(f"\n=== HUMAN GATE: {title} ===\n{question}")
    ok = input("Type 'approve' to continue, anything else to stop: ").strip().lower() == "approve"
    return ok, input("Your name: ").strip() or "unnamed reviewer"


def _now() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M")
