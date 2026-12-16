"""Phase C: conventional classifiers for the next-session direction, pooled across the ten stocks.

Ticker identity enters as one-hot columns. Imputation, scaling and encoding sit inside a
scikit-learn Pipeline, so each fold learns them from its own training rows only.
"""

from __future__ import annotations

import warnings
from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import Config
from .evaluate import auc, bootstrap_intervals, classification_metrics, signal_backtest
from .indicators import FEATURES
from .splits import Fold

BASELINE = "Majority class"


def candidates(seed: int) -> dict[str, tuple]:
    """Model name -> (estimator, small grid). Grids are coarse and strongly regularised on purpose:
    daily direction is close to noise, and a wide search would only find luck."""
    return {
        BASELINE: (DummyClassifier(strategy="prior"), {}),
        "Logistic regression": (LogisticRegression(max_iter=3000), {"C": [0.0003, 0.001, 0.01, 0.1, 1.0]}),
        "Decision tree": (DecisionTreeClassifier(random_state=seed), {"max_depth": [2, 3, 5], "min_samples_leaf": [50, 200]}),
        "Random forest": (RandomForestClassifier(n_estimators=400, max_features="sqrt", random_state=seed, n_jobs=1),
                          {"max_depth": [3, 5, 8], "min_samples_leaf": [50, 150]}),
        "Gradient boosting": (GradientBoostingClassifier(learning_rate=0.03, subsample=0.7, max_features="sqrt",
                                                         min_samples_leaf=100, random_state=seed),
                              {"max_depth": [2, 3], "n_estimators": [60, 200]}),
        "HistGradientBoosting": (HistGradientBoostingClassifier(learning_rate=0.03, min_samples_leaf=100,
                                                                early_stopping=False, random_state=seed),
                                 {"max_leaf_nodes": [4, 8], "max_iter": [60, 200], "l2_regularization": [10.0]}),
        "XGBoost": (XGBClassifier(learning_rate=0.03, subsample=0.7, colsample_bytree=0.5, min_child_weight=50,
                                  reg_lambda=10.0, eval_metric="logloss", random_state=seed, n_jobs=1),
                    {"max_depth": [2, 3], "n_estimators": [60, 200]}),
        "LightGBM": (LGBMClassifier(learning_rate=0.03, subsample=0.7, subsample_freq=1, colsample_bytree=0.5,
                                    min_child_samples=100, reg_lambda=10.0, random_state=seed, n_jobs=1, verbose=-1,
                                    deterministic=True, force_row_wise=True),
                     {"num_leaves": [4, 8], "n_estimators": [60, 200]}),
    }


def make_pipeline(estimator, features: list[str]) -> Pipeline:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    pre = ColumnTransformer(
        [("num", numeric, features), ("ticker", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Ticker"])],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    return Pipeline([("pre", pre), ("model", estimator)])


def build(name: str, params: dict, features: list[str], seed: int) -> Pipeline:
    return make_pipeline(candidates(seed)[name][0].set_params(**params), features)


def _fit_score(name, params, features, seed, train, valid):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe = build(name, params, features, seed).fit(train[features + ["Ticker"]], train["target"].astype(int))
        return pipe.predict_proba(valid[features + ["Ticker"]])[:, 1]


def oof_predictions(dev: pd.DataFrame, folds: list[Fold], name: str, params: dict, features: list[str], seed: int,
                    parallel: Parallel | None = None) -> np.ndarray:
    """Out-of-fold probabilities: each validation block is scored by a model trained on its past."""
    run = parallel or Parallel(n_jobs=1)
    preds = run(delayed(_fit_score)(name, params, features, seed, dev.iloc[f.train], dev.iloc[f.valid]) for f in folds)
    out = np.full(len(dev), np.nan)
    for f, p in zip(folds, preds):
        out[f.valid] = p
    return out


def tune(cfg: Config, dev: pd.DataFrame, folds: list[Fold], features: list[str] | None = None, n_jobs: int = 6) -> dict:
    """Walk-forward grid search on the development period. Selection metric: mean fold ROC-AUC."""
    features = features or FEATURES
    grid = []
    for name, (_, space) in candidates(cfg.seed).items():
        keys = list(space)
        grid += [(name, dict(zip(keys, v))) for v in product(*space.values())]
    jobs = [(g, f) for g in range(len(grid)) for f in range(len(folds))]
    preds = Parallel(n_jobs=n_jobs)(
        delayed(_fit_score)(grid[g][0], grid[g][1], features, cfg.seed, dev.iloc[folds[f].train], dev.iloc[folds[f].valid])
        for g, f in jobs
    )
    y = dev["target"].to_numpy(int)
    rows, oof = [], {}
    for g, (name, params) in enumerate(grid):
        p = np.full(len(dev), np.nan)
        fold_auc = []
        for f, fold in enumerate(folds):
            p[fold.valid] = preds[g * len(folds) + f]
            fold_auc.append(auc(y[fold.valid], p[fold.valid]))
        rows.append({"model": name, "params": params, "cv_auc": np.mean(fold_auc), "cv_auc_sd": np.std(fold_auc, ddof=1),
                     **{f"auc_fold{i + 1}": a for i, a in enumerate(fold_auc)}})
        oof[g] = p
    table = pd.DataFrame(rows)
    best, best_oof = {}, {}
    for name in candidates(cfg.seed):
        g = table[table["model"] == name]["cv_auc"].idxmax()
        best[name], best_oof[name] = table.loc[g, "params"], oof[g]
    return {"grid": table, "best_params": best, "oof": best_oof, "features": features}


def run(cfg: Config, dev: pd.DataFrame, folds: list[Fold]) -> dict:
    """Phase C on development data only. The test period is not touched here."""
    tuned = tune(cfg, dev, folds)
    grid = tuned["grid"].copy()
    grid["params"] = grid["params"].astype(str)
    cfg.save_table(grid.sort_values("cv_auc", ascending=False), "c_grid_search", index=False)

    scored = np.concatenate([f.valid for f in folds])
    v, thr = dev.iloc[scored], cfg["classification"]["threshold"]
    rows, money = {}, {}
    for name, p in tuned["oof"].items():
        rows[name] = classification_metrics(v["target"], p[scored], thr)
        rows[name]["cv_auc"] = tuned["grid"].query("model == @name")["cv_auc"].max()
        money[name], _ = signal_backtest(v, p[scored], cfg.cost_per_side, thr, "fwd_open_to_open")
    table = cfg.save_table(pd.DataFrame(rows).T, "c_validation_metrics")
    cfg.save_table(pd.DataFrame(money).T, "c_validation_economics")
    cls = cfg["classification"]
    ci = bootstrap_intervals(v["Date"], v["target"], {k: p[scored] for k, p in tuned["oof"].items()}, thr,
                             cls["bootstrap_draws"], cls["bootstrap_block_days"], cfg.seed)
    cfg.save_table(ci, "c_validation_intervals")
    champion = table.drop(index=BASELINE)["cv_auc"].astype(float).idxmax()
    cfg.save_json({"champion": champion, "params": tuned["best_params"], "chosen_on": "mean walk-forward ROC-AUC, development period only"},
                  "c_champion")
    return {**tuned, "metrics": table, "intervals": ci, "economics": pd.DataFrame(money).T, "champion": champion, "scored_rows": scored}
