"""Phase D: which indicators matter, how much, and in which direction.

Four views are combined, because each one fails differently:
  * permutation importance - loss of validation AUC when one column is scrambled
  * SHAP                   - average size of each feature's push on validation predictions
  * L1 logistic regression - size of the coefficient that survives a sparsity penalty
  * RFE                    - order in which a linear model gives features up

Everything here is computed on the walk-forward validation blocks of the development period. A high
rank means "useful to this model", never "causes the price to move".
"""

from __future__ import annotations

import hashlib
import json
import warnings

import numpy as np
import pandas as pd
import shap
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .config import Config
from .evaluate import auc
from .indicators import CATALOGUE, FEATURES
from .models import build, oof_predictions
from .splits import Fold

TREE_MODELS = {"Decision tree", "Random forest", "Gradient boosting", "XGBoost", "LightGBM"}


# ---------------------------------------------------------------------------------------------
# The four views
# ---------------------------------------------------------------------------------------------
def permutation_importance(dev, folds, name, params, seed, repeats=20, groups: dict[str, list[str]] | None = None,
                           n_jobs=4) -> pd.DataFrame:
    """Fall in validation AUC when a column (or a whole correlated group) is shuffled."""
    groups = groups or {f: [f] for f in FEATURES}

    def one_fold(k: int, fold: Fold) -> np.ndarray:
        train, valid = dev.iloc[fold.train], dev.iloc[fold.valid]
        cols = FEATURES + ["Ticker"]
        pipe = build(name, params, FEATURES, seed).fit(train[cols], train["target"].astype(int))
        y, base = valid["target"].to_numpy(int), valid[cols]
        ref = auc(y, pipe.predict_proba(base)[:, 1])
        rng, drops = np.random.default_rng(seed + k), np.zeros((len(groups), repeats))
        for g, members in enumerate(groups.values()):
            for r in range(repeats):
                x = base.copy()
                order = rng.permutation(len(x))
                x[members] = base[members].to_numpy()[order]
                drops[g, r] = ref - auc(y, pipe.predict_proba(x)[:, 1])
        return drops.mean(axis=1)

    per_fold = np.array(Parallel(n_jobs=n_jobs)(delayed(one_fold)(k, f) for k, f in enumerate(folds)))
    return pd.DataFrame({"mean": per_fold.mean(axis=0), "sd": per_fold.std(axis=0, ddof=1),
                         "folds_positive": (per_fold > 0).sum(axis=0)}, index=list(groups))


def shap_values(dev, folds, name, params, seed, features=None) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """SHAP values (log-odds units for boosting) for every validation row, by the model of its fold."""
    features = features or FEATURES
    if name not in TREE_MODELS:
        raise ValueError(f"TreeExplainer needs a tree model, not {name}")
    sv, xs, models = [], [], []
    for fold in folds:
        train, valid = dev.iloc[fold.train], dev.iloc[fold.valid]
        cols = features + ["Ticker"]
        pipe = build(name, params, features, seed).fit(train[cols], train["target"].astype(int))
        x = pipe.named_steps["pre"].transform(valid[cols])
        explainer = shap.TreeExplainer(pipe.named_steps["model"])
        v = explainer.shap_values(x)
        v = v[1] if isinstance(v, list) else (v[..., 1] if np.ndim(v) == 3 else v)
        sv.append(pd.DataFrame(v, columns=x.columns, index=valid.index))
        xs.append(valid[cols])
        models.append((pipe, explainer))
    return pd.concat(sv), pd.concat(xs), models


def l1_and_rfe(dev, folds, strength: float = 0.02) -> pd.DataFrame:
    """Linear views, fitted on each fold's training rows only."""
    coefs, ranks = [], []
    for fold in folds:
        train = dev.iloc[fold.train]
        x, y = StandardScaler().fit_transform(train[FEATURES]), train["target"].astype(int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            coefs.append(LogisticRegression(l1_ratio=1.0, solver="liblinear", C=strength, max_iter=2000).fit(x, y).coef_[0])
            ranks.append(RFE(LogisticRegression(C=0.01, max_iter=2000), n_features_to_select=1).fit(x, y).ranking_)
    coefs, ranks = np.array(coefs), np.array(ranks)
    return pd.DataFrame({"l1_coef": coefs.mean(axis=0), "l1_kept_folds": (coefs != 0).sum(axis=0),
                         "rfe_rank": ranks.mean(axis=0)}, index=FEATURES)


# ---------------------------------------------------------------------------------------------
# Correlation, consensus, compact set
# ---------------------------------------------------------------------------------------------
def correlation_clusters(dev: pd.DataFrame, limit: float = 0.70) -> tuple[pd.DataFrame, pd.Series]:
    """Groups of indicators that say nearly the same thing (average-linkage, |Spearman| above limit)."""
    corr = dev[FEATURES].corr(method="spearman")
    dist = 1 - corr.abs().to_numpy()
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0)
    labels = fcluster(linkage(squareform(dist, checks=False), method="average"), t=1 - limit, criterion="distance")
    return corr, pd.Series(labels, index=FEATURES, name="cluster")


def consensus(perm: pd.DataFrame, sv: pd.DataFrame, xs: pd.DataFrame, linear: pd.DataFrame, clusters: pd.Series) -> pd.DataFrame:
    t = pd.DataFrame(index=FEATURES)
    t["permutation_auc_drop"], t["permutation_folds_positive"] = perm["mean"], perm["folds_positive"]
    t["mean_abs_shap"] = sv[FEATURES].abs().mean()
    t = t.join(linear)
    score = pd.concat([
        t["permutation_auc_drop"].rank(pct=True), t["mean_abs_shap"].rank(pct=True),
        t["l1_coef"].abs().rank(pct=True), (-t["rfe_rank"]).rank(pct=True)], axis=1)
    t["importance_score"] = 100 * score.mean(axis=1)
    rho = {f: spearmanr(xs[f], sv[f]).statistic if sv[f].abs().sum() > 0 else 0.0 for f in FEATURES}
    t["shap_direction"] = pd.Series(rho)
    t["reading"] = [_reading(r) for r in t["shap_direction"]]
    t["cluster"] = clusters
    t["family"] = [CATALOGUE[f][0] for f in FEATURES]
    t["business_meaning"] = [CATALOGUE[f][3] for f in FEATURES]
    t = t.sort_values("importance_score", ascending=False)
    t.insert(0, "rank", range(1, len(t) + 1))
    t.index.name = "indicator"
    return t


def _reading(rho: float) -> str:
    if rho > 0.3:
        return "Higher value raises P(UP)"
    if rho < -0.3:
        return "Higher value lowers P(UP)"
    return "No single direction"


def choose_compact_set(cfg, dev, folds, ranking: pd.DataFrame, name, params, sizes=(4, 6, 8, 10, 12, 15, 18)) -> tuple[list[str], pd.DataFrame]:
    """One indicator per correlated group, best first, then the size with the best validation AUC."""
    reps = ranking.drop_duplicates("cluster").index.tolist()
    y = dev["target"].to_numpy(int)
    options = [(f"top {k}", reps[:k]) for k in sizes if k < len(reps)]
    options += [(f"one per group ({len(reps)})", reps), (f"all ({len(FEATURES)})", FEATURES)]
    rows = []
    with Parallel(n_jobs=4) as par:
        for label, feats in options:
            row = {"set": label, "n_features": len(feats)}
            for m, p in ((name, params[name]), ("Logistic regression", params["Logistic regression"])):
                oof = oof_predictions(dev, folds, m, p, feats, cfg.seed, par)
                a = [auc(y[f.valid], oof[f.valid]) for f in folds]
                row[f"{m} AUC"], row[f"{m} sd"] = np.mean(a), np.std(a, ddof=1)
            rows.append(row)
    table = pd.DataFrame(rows)
    compact = table[table["n_features"] <= 18]
    best = compact.loc[compact[f"{name} AUC"].idxmax()]
    return reps[: int(best["n_features"])], table


# ---------------------------------------------------------------------------------------------
# Freezing
# ---------------------------------------------------------------------------------------------
def freeze(cfg: Config, name: str, **spec) -> dict:
    """Write a specification with its fingerprint. The test stage refuses to run without it."""
    body = json.dumps(spec, sort_keys=True, default=str)
    record = {**spec, "frozen_before_test": True, "sha256": hashlib.sha256(body.encode()).hexdigest()[:16]}
    cfg.save_json(record, name)
    return record


def run(cfg: Config, dev: pd.DataFrame, folds: list[Fold], phase_c: dict) -> dict:
    """Phase D on development data only."""
    name, params = phase_c["champion"], phase_c["best_params"]
    explained = name if name in TREE_MODELS else phase_c["metrics"].loc[list(TREE_MODELS), "cv_auc"].astype(float).idxmax()
    corr, clusters = correlation_clusters(dev)
    cfg.save_table(corr, "d_feature_correlation")
    perm = permutation_importance(dev, folds, explained, params[explained], cfg.seed)
    sv, xs, models = shap_values(dev, folds, explained, params[explained], cfg.seed)
    ranking = consensus(perm, sv, xs, l1_and_rfe(dev, folds), clusters)
    cfg.save_table(ranking, "d_indicator_ranking")

    members = clusters.groupby(clusters).apply(lambda s: list(s.index))
    groups = {" + ".join(m): m for m in members}
    group_perm = permutation_importance(dev, folds, explained, params[explained], cfg.seed, groups=groups)
    group_perm.index.name = "group"
    cfg.save_table(group_perm.sort_values("mean", ascending=False), "d_group_importance")

    # Does the ranking survive from one period to the next?
    by_fold = pd.DataFrame({f.name: sv.loc[dev.index[f.valid], FEATURES].abs().mean() for f in folds})
    stability = by_fold.corr(method="spearman")
    cfg.save_table(stability, "d_shap_rank_stability")

    selected, sizes = choose_compact_set(cfg, dev, folds, ranking, explained, params)
    cfg.save_table(sizes, "d_compact_set_search", index=False)
    cfg.save_json({"selected_indicators": selected}, "d_selected_indicators")
    return {"ranking": ranking, "corr": corr, "clusters": clusters, "groups": group_perm, "shap": sv, "shap_x": xs,
            "fold_models": models, "explained_model": explained, "selected": selected, "sizes": sizes, "stability": stability}
