"""One scoring of the untouched test period, after every specification is frozen.

``freeze_all`` records what will be tested and fingerprints it. ``run`` checks the fingerprint,
trains each frozen specification on the development period and scores the test period.
"""

from __future__ import annotations

import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from .config import Config
from .evaluate import auc, bootstrap_intervals, classification_metrics, signal_backtest
from .indicators import FEATURES
from .models import BASELINE, build
from .neural import NetSpec, train_ensemble

ENSEMBLE_SEEDS = 5


def _digest(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:16]


def freeze_all(cfg: Config, phase_c: dict, phase_d: dict, phase_e: dict) -> dict:
    spec = {
        "primary_model": f"{phase_d['explained_model']} (compact)",
        "conventional": phase_c["best_params"],
        "selected_indicators": phase_d["selected"],
        "compact_models": [phase_d["explained_model"], "Logistic regression"],
        "networks": {k: {**v, "hidden": list(v["hidden"])} for k, v in phase_e["specs"].items()},
        "development_end": str((cfg.test_start - pd.Timedelta(days=1)).date()),
        "threshold": cfg["classification"]["threshold"],
        "seed": cfg.seed,
    }
    spec = json.loads(json.dumps(spec, default=str))
    record = {"specification": spec, "sha256_16": _digest(spec)}
    cfg.save_json(record, "frozen_specification")
    return record


def run(cfg: Config, dev: pd.DataFrame, tst: pd.DataFrame) -> dict:
    record = cfg.load_json("frozen_specification")
    spec = record["specification"]
    if _digest(spec) != record["sha256_16"]:
        raise RuntimeError("The frozen specification was edited after it was sealed. Re-run phases C to E.")
    if not dev["fwd_date"].max() < tst["Date"].min():
        raise RuntimeError("Development outcomes overlap the test period.")

    y_dev, sel, thr = dev["target"].astype(int), spec["selected_indicators"], spec["threshold"]
    p_test, p_train, fitted = {}, {}, {}
    plan = [(name, name, FEATURES) for name in spec["conventional"]]
    plan += [(f"{name} (compact)", name, sel) for name in spec["compact_models"]]
    for label, name, feats in plan:
        cols = feats + ["Ticker"]
        pipe = build(name, spec["conventional"][name], feats, spec["seed"]).fit(dev[cols], y_dev)
        p_test[label], p_train[label] = pipe.predict_proba(tst[cols])[:, 1], pipe.predict_proba(dev[cols])[:, 1]
        fitted[label] = pipe
    seeds = [spec["seed"] + s for s in range(ENSEMBLE_SEEDS)]
    seed_rows, nets = [], {}
    for kind, s in spec["networks"].items():
        net = train_ensemble(NetSpec(**{**s, "hidden": tuple(s["hidden"])}), dev, sel, cfg.tickers, seeds)
        nets[kind] = net
        p_test[f"{kind} (compact)"], p_train[f"{kind} (compact)"] = net.predict(tst).to_numpy(), net.predict(dev).to_numpy()
        for seed, m in zip(seeds, net.members):
            q = m.predict(tst)
            ok = q.notna()
            h = m.history
            seed_rows.append({"network": kind, "seed": seed, "best_epoch": m.best_epoch, "epochs_run": len(h),
                              "train_loss": h.loc[m.best_epoch - 1, "train_loss"], "validation_loss": h.loc[m.best_epoch - 1, "validation_loss"],
                              "test_auc": auc(tst.loc[ok, "target"].to_numpy(int), q[ok].to_numpy())})

    seq = max(m.spec.seq_len for n in nets.values() for m in n.members)
    session = tst["Date"].rank(method="dense").to_numpy()
    common = session >= seq
    y = tst["target"].to_numpy(int)
    rows, rows_common, money, money_ideal = {}, {}, {}, {}
    for label, p in p_test.items():
        ok = ~np.isnan(p)
        rows[label] = classification_metrics(y[ok], p[ok], thr)
        ok_tr = ~np.isnan(p_train[label])
        rows[label]["train_auc"] = auc(y_dev.to_numpy()[ok_tr], p_train[label][ok_tr])
        rows_common[label] = classification_metrics(y[common], p[common], thr)
        t = tst[common]
        money[label], _ = signal_backtest(t, p[common], cfg.cost_per_side, thr, "fwd_open_to_open")
        money_ideal[label], _ = signal_backtest(t, p[common], cfg.cost_per_side, thr, "fwd_return")
    table = cfg.save_table(pd.DataFrame(rows).T, "t_test_metrics_all_sessions")
    table_common = cfg.save_table(pd.DataFrame(rows_common).T, "t_test_metrics_common_sessions")
    econ = cfg.save_table(pd.DataFrame(money).T, "t_test_economics_next_open")
    econ_ideal = cfg.save_table(pd.DataFrame(money_ideal).T, "t_test_economics_same_close")
    c = cfg["classification"]
    ci = bootstrap_intervals(tst["Date"][common], y[common], {k: p[common] for k, p in p_test.items()}, thr,
                             c["bootstrap_draws"], c["bootstrap_block_days"], cfg.seed)
    cfg.save_table(ci, "t_test_intervals")
    seeds_table = cfg.save_table(pd.DataFrame(seed_rows), "e_seed_spread", index=False)

    primary = spec["primary_model"]
    by_stock = pd.DataFrame({t: classification_metrics(g["target"], p_test[primary][g.index], thr)
                             for t, g in tst.groupby("Ticker")}).T[["n", "accuracy", "balanced_accuracy", "f1_up", "f1_down", "roc_auc", "actual_up_share"]]
    cfg.save_table(by_stock, "t_test_primary_by_stock")
    preds = tst[["Date", "Ticker", "target", "fwd_return"]].assign(**{k: v for k, v in p_test.items()})
    preds.to_parquet(cfg.data_processed / "test_predictions.parquet")
    joblib.dump(fitted[primary], cfg.models / "primary_frozen.joblib")
    return {"metrics": table, "metrics_common": table_common, "economics": econ, "economics_ideal": econ_ideal, "intervals": ci,
            "by_stock": by_stock, "predictions": preds, "fitted": fitted, "networks": nets, "seed_spread": seeds_table,
            "primary": primary, "baseline": BASELINE, "common_from_session": seq, "spec": spec, "sha": record["sha256_16"]}


def market_call(cfg: Config, scored: pd.DataFrame, latest: pd.DataFrame) -> dict:
    """Question 1 for the universe as a whole: is the ten-stock basket more likely to rise or fall?

    ``scored`` holds Date, Ticker, p_up and fwd_return for the test period. The basket's forecast is
    the plain average of the ten probabilities."""
    day = scored.groupby("Date").agg(p=("p_up", "mean"), r=("fwd_return", "mean"))
    y, up = (day["r"] > 0).to_numpy(int), (day["p"] > 0.5).to_numpy()
    c = cfg["classification"]
    ci = bootstrap_intervals(day.index, y, {"basket": day["p"].to_numpy()}, 0.5, c["bootstrap_draws"], c["bootstrap_block_days"], cfg.seed).loc["basket"]
    now = float(latest["p_up"].mean())
    return {"as_of": str(latest["Date"].iloc[0].date()), "average_p_up": now, "stocks_above_half": int((latest["p_up"] > 0.5).sum()),
            "call": "UP" if now > 0.5 else "DOWN", "test_sessions": len(day), "hit_rate": float((up == y).mean()), "hit_rate_low": ci["acc_low"],
            "hit_rate_high": ci["acc_high"], "always_up_hit_rate": float(y.mean()), "auc": ci["roc_auc"], "auc_low": ci["auc_low"], "auc_high": ci["auc_high"],
            "share_of_days_called_up": float(up.mean()), "rise_rate_after_up_call": float(y[up].mean()), "rise_rate_after_down_call": float(y[~up].mean())}


def walk_forward_probabilities(cfg: Config, dev, folds, tst_preds: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """P(UP) of the primary model on every scored date: out-of-fold before the test, frozen model in it."""
    from .models import oof_predictions

    name = spec["primary_model"].replace(" (compact)", "")
    oof = oof_predictions(dev, folds, name, spec["conventional"][name], spec["selected_indicators"], cfg.seed)
    a = dev[["Date", "Ticker"]].assign(p_up=oof).dropna()
    b = tst_preds[["Date", "Ticker"]].assign(p_up=tst_preds[spec["primary_model"]])
    return pd.concat([a, b]).sort_values(["Date", "Ticker"]).reset_index(drop=True)


def production_model(cfg: Config, ds: pd.DataFrame, spec: dict) -> tuple[object, pd.DataFrame, dict]:
    """The frozen recipe refitted on every labelled row, used only for the forward-looking answer.

    Its accuracy is unknown until the future arrives. The test metrics describe the recipe."""
    name, sel = spec["primary_model"].replace(" (compact)", ""), spec["selected_indicators"]
    labelled, last = ds[ds["target"].notna()], ds[ds["Date"] == ds["Date"].max()]
    cols = sel + ["Ticker"]
    pipe = build(name, spec["conventional"][name], sel, spec["seed"]).fit(labelled[cols], labelled["target"].astype(int))
    out = last[["Date", "Ticker"]].assign(p_up=pipe.predict_proba(last[cols])[:, 1]).reset_index(drop=True)
    version = {"recipe": spec["primary_model"], "recipe_sha": _digest(spec), "trained_through": str(labelled["Date"].max().date()),
               "as_of": str(ds["Date"].max().date()), "rows": len(labelled)}
    joblib.dump(pipe, cfg.models / "primary_production.joblib")
    return pipe, out, version
