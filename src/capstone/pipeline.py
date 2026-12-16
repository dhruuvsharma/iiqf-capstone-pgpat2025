"""The phases as named steps, in the only order that keeps the test period honest.

Each step reads what earlier steps left in ``s`` and adds its own result. ``run_all`` runs them
straight through. ``agents.py`` runs the same steps with checks and human gates around them.
"""

from __future__ import annotations

import pickle
import random
import time
import warnings

import numpy as np

from . import data, explain, final_test, forecast, indicators, models, neural, portfolio, recommend, splits
from .config import Config


def step_data(cfg: Config, s: dict, refresh: bool = False) -> None:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    s["A"] = data.run(cfg, refresh)


def step_indicators(cfg: Config, s: dict) -> None:
    s["B"] = indicators.run(cfg, s["A"]["stocks"], s["A"]["benchmarks"])
    ds = s["B"]["dataset"]
    s["dev"], s["tst"] = splits.development(cfg, ds), splits.test(cfg, ds)
    s["folds"] = splits.walk_forward(cfg, s["dev"])
    s["splits"] = cfg.save_table(splits.describe(cfg, ds), "c_splits", index=False)


def step_classifiers(cfg: Config, s: dict) -> None:
    s["C"] = models.run(cfg, s["dev"], s["folds"])


def step_explain(cfg: Config, s: dict) -> None:
    s["D"] = explain.run(cfg, s["dev"], s["folds"], s["C"])


def step_networks(cfg: Config, s: dict) -> None:
    s["E"] = neural.run(cfg, s["dev"], s["folds"], s["D"]["selected"])


def step_freeze(cfg: Config, s: dict) -> None:
    s["frozen"] = final_test.freeze_all(cfg, s["C"], s["D"], s["E"])


def step_test(cfg: Config, s: dict) -> None:
    s["T"] = final_test.run(cfg, s["dev"], s["tst"])
    s["p_up"] = final_test.walk_forward_probabilities(cfg, s["dev"], s["folds"], s["T"]["predictions"], s["T"]["spec"])
    s["p_up"].to_parquet(cfg.data_processed / "p_up.parquet")
    s["production"], s["latest_p"], s["model_version"] = final_test.production_model(cfg, s["B"]["dataset"], s["T"]["spec"])
    cfg.save_table(s["latest_p"], "h_latest_probabilities", index=False)
    cfg.save_json(s["model_version"], "h_model_version")
    preds = s["T"]["predictions"]
    s["market_call"] = final_test.market_call(cfg, preds.assign(p_up=preds[s["T"]["primary"]]), s["latest_p"])
    cfg.save_json(s["market_call"], "h_market_call")


def step_forecast(cfg: Config, s: dict) -> None:
    s["F"] = forecast.run(cfg, s["A"]["stocks"], s["A"]["benchmarks"], s["D"]["selected"])


def step_portfolio(cfg: Config, s: dict) -> None:
    s["G"] = portfolio.run(cfg, s["A"]["stocks"], s["A"]["benchmarks"], s["F"]["volatility"], s["F"]["choice"]["volatility_model"], s["p_up"])


def step_recommend(cfg: Config, s: dict) -> None:
    s["H"] = recommend.run(cfg, s)


STEPS = [
    ("Phase A  data", step_data),
    ("Phase B  indicators", step_indicators),
    ("Phase C  classifiers, walk-forward on the development period", step_classifiers),
    ("Phase D  explainability and compact indicator set", step_explain),
    ("Phase E  neural networks, walk-forward on the development period", step_networks),
    ("          specification sealed", step_freeze),
    ("          test period opened", step_test),
    ("Phase F  rolling-origin return and volatility forecasts", step_forecast),
    ("Phase G  portfolios", step_portfolio),
    ("Phase H  recommendations", step_recommend),
]


def say(text: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def run_all(cfg: Config, refresh: bool = False) -> dict:
    s: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for label, step in STEPS:
            say(label)
            step(cfg, s, refresh) if step is step_data else step(cfg, s)
    save_state(cfg, s)
    return s


def save_state(cfg: Config, s: dict) -> None:
    with open(cfg.models / "state.pkl", "wb") as f:
        pickle.dump(s, f)


def load_state(cfg: Config) -> dict:
    path = cfg.models / "state.pkl"
    if not path.exists():
        raise FileNotFoundError("No saved run. Start with: python -m capstone run")
    with open(path, "rb") as f:
        return pickle.load(f)
