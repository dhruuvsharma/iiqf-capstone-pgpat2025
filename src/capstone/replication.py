"""Robustness check: does anything found on the ten stocks hold on six others?

Runs phases A to G again from the start with ``config_other_stocks.yaml``. Nothing is carried over:
models, indicators and the volatility model are chosen afresh on that data.
"""

from __future__ import annotations

import pandas as pd

from .config import ROOT, Config, load_config


def _row(cfg: Config) -> dict:
    primary = cfg.load_json("frozen_specification")["specification"]["primary_model"]
    ci = cfg.load_table("t_test_intervals", index_col=0).loc[primary]
    e = cfg.load_table("t_test_economics_next_open", index_col=0).loc[primary]
    v = cfg.load_table("f_volatility_scores").query("segment == 'test'").set_index("model")["QLIKE"]
    r = cfg.load_table("f_return_scores").query("segment == 'test'").set_index("model")["RMSE_pct"]
    g = cfg.load_table("g_performance").query("segment == 'test'").set_index("strategy")["sharpe"]
    chosen = cfg.load_json("f_choice")["volatility_model"]
    return {
        "stocks": ", ".join(cfg.label(t) for t in cfg.tickers), "primary_model": primary,
        "roc_auc": ci["roc_auc"], "auc_low": ci["auc_low"], "auc_high": ci["auc_high"],
        "net_annual_return": e["net_annual_return"], "holding_annual_return": e["always_long_annual_return"],
        "return_model_beats_zero": bool(min(r["ARIMA"], r["SARIMAX"]) < r["Zero"]),
        "volatility_model": chosen, "qlike_reduction_vs_rolling": 1 - v[chosen] / v["Rolling 21-day"],
        "sharpe_equal_weight": g["Equal weight"], "sharpe_model_informed": g["Model-informed Sharpe"],
        "best_optimised": g[["Minimum variance", "Maximum Sharpe", "Forecast min variance", "Model-informed Sharpe"]].idxmax(),
    }


def run(cfg: Config) -> pd.DataFrame:
    from .pipeline import STEPS, say, step_recommend
    import warnings

    other, s = load_config(ROOT / "config_other_stocks.yaml"), {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for label, step in STEPS:
            if step is not step_recommend:
                say(label)
                step(other, s)
    table = pd.DataFrame({"Original ten": _row(cfg), "Six others": _row(other)})
    table.index.name = "measure"
    return cfg.save_table(table, "r_other_stocks")
