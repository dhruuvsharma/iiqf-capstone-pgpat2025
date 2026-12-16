"""Scoring shared by every classifier: metrics, uncertainty and money after costs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn import metrics as skm


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """ROC-AUC by ranks. Returns 0.5 for a constant score, NaN when one class is missing."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def classification_metrics(y, p, threshold: float = 0.5) -> dict:
    y, p = np.asarray(y, int), np.asarray(p, float)
    hat = (p > threshold).astype(int)
    tn, fp, fn, tp = skm.confusion_matrix(y, hat, labels=[0, 1]).ravel()
    q = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "n": len(y),
        "accuracy": (tp + tn) / len(y),
        "balanced_accuracy": 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)),
        "precision_up": tp / (tp + fp) if tp + fp else np.nan,
        "recall_up": tp / max(tp + fn, 1),
        "f1_up": 2 * tp / max(2 * tp + fp + fn, 1),
        "precision_down": tn / (tn + fn) if tn + fn else np.nan,
        "recall_down": tn / max(tn + fp, 1),
        "f1_down": 2 * tn / max(2 * tn + fp + fn, 1),
        "f1_macro": tp / max(2 * tp + fp + fn, 1) + tn / max(2 * tn + fp + fn, 1),
        "roc_auc": auc(y, p),
        "log_loss": float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean()),
        "brier": float(((p - y) ** 2).mean()),
        "predicted_up_share": hat.mean(),
        "actual_up_share": y.mean(),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def block_bootstrap_days(dates, draws: int, block: int, seed: int) -> list[np.ndarray]:
    """Row positions for resampled histories.

    Ten stocks on one day share most of their move, so rows are not independent. Whole days are
    drawn, in runs of ``block`` consecutive sessions, which keeps both kinds of dependence.
    """
    codes, days = pd.factorize(pd.Series(dates), sort=True)
    rows = [np.flatnonzero(codes == i) for i in range(len(days))]
    n, rng = len(days), np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        starts = rng.integers(0, n, size=int(np.ceil(n / block)))
        picked = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
        out.append(np.concatenate([rows[i] for i in picked]))
    return out


def bootstrap_intervals(dates, y, scores: dict[str, np.ndarray], threshold: float, draws: int, block: int,
                        seed: int) -> pd.DataFrame:
    """95% intervals for ROC-AUC and accuracy, plus the chance that each beats its naive value."""
    y = np.asarray(y, int)
    idx = block_bootstrap_days(dates, draws, block, seed)
    majority = np.full(len(y), int(y.mean() > 0.5))
    rows = []
    for name, p in scores.items():
        p = np.asarray(p, float)
        hit, base = ((p > threshold) == y).astype(float), (majority == y).astype(float)
        a = np.array([auc(y[i], p[i]) for i in idx])
        acc = np.array([hit[i].mean() for i in idx])
        edge = np.array([(hit[i] - base[i]).mean() for i in idx])
        rows.append({
            "model": name, "roc_auc": auc(y, p),
            "auc_low": np.nanquantile(a, 0.025), "auc_high": np.nanquantile(a, 0.975),
            "share_of_draws_auc_at_or_below_half": float((a <= 0.5).mean()),
            "accuracy": hit.mean(), "acc_low": np.quantile(acc, 0.025), "acc_high": np.quantile(acc, 0.975),
            "edge_vs_best_constant": (hit - base).mean(),
            "edge_low": np.quantile(edge, 0.025), "edge_high": np.quantile(edge, 0.975),
        })
    return pd.DataFrame(rows).set_index("model")


def signal_backtest(df: pd.DataFrame, p: np.ndarray, cost_per_side: float, threshold: float = 0.5,
                    returns: str = "fwd_return") -> tuple[dict, pd.Series]:
    """Hold each stock at 1/N when P(UP) is above the threshold, otherwise hold cash at 0%.

    ``fwd_return`` assumes the order fills at the same close that produced the signal: optimistic.
    ``fwd_open_to_open`` fills at the next open: achievable.
    """
    w = df[["Date", "Ticker", returns]].copy()
    w["pos"] = (np.asarray(p) > threshold).astype(float)
    w = w.dropna(subset=[returns])
    pos = w.pivot(index="Date", columns="Ticker", values="pos")
    ret = w.pivot(index="Date", columns="Ticker", values=returns)
    n = pos.shape[1]
    turnover = pos.diff().fillna(pos).abs().sum(axis=1) / n  # value traded as a share of capital
    gross = (pos * ret).sum(axis=1) / n
    net = gross - turnover * cost_per_side
    always = ret.mean(axis=1)
    ann = 252 / len(net)
    g_ann, n_ann = (1 + gross).prod() ** ann - 1, (1 + net).prod() ** ann - 1
    # Edge over simply holding the same average exposure all the time, per rupee traded.
    timing = gross.mean() - pos.to_numpy().mean() * always.mean()
    return {
        "gross_annual_return": g_ann,
        "net_annual_return": n_ann,
        "always_long_annual_return": (1 + always).prod() ** ann - 1,
        "net_annual_volatility": net.std() * np.sqrt(252),
        "net_return_over_risk": net.mean() / net.std() * np.sqrt(252) if net.std() > 0 else np.nan,
        "average_exposure": pos.to_numpy().mean(),
        "annual_turnover": turnover.mean() * 252,
        "annual_cost": turnover.mean() * 252 * cost_per_side,
        "break_even_cost_bps": 1e4 * timing / turnover.mean() if turnover.mean() > 1e-9 else np.nan,
    }, net
