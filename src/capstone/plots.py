"""Every figure in the report and the notebook. One look: white surface, thin marks, quiet grid.

Colours are a colour-blind-checked categorical set used in a fixed order. A series keeps its colour
in every figure it appears in. Ten stocks are never ten colours: they get one panel each.
"""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from PIL import Image

from .config import Config

INK, MUTED, GRID, GREY = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
LIGHT_BLUE = "#a9cdf5"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("div", [BLUE, "#efefef", RED])
DASH = (0, (5, 3))
STRATEGY_COLOURS = {"Equal weight": INK, "Minimum variance": BLUE, "Maximum Sharpe": ORANGE, "Forecast min variance": AQUA,
                    "Model-informed Sharpe": VIOLET, "NIFTY 50 ETF": GREY}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white",
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlesize": 10, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0, "lines.linewidth": 1.6,
    "lines.solid_capstyle": "round", "legend.frameon": False, "legend.fontsize": 8.5,
})


def _save(cfg: Config, fig, name: str):
    """Save with a 256-colour palette: the same picture at about a third of the size."""
    path = cfg.figures / f"{name}.png"
    buffer = io.BytesIO()
    fig.savefig(buffer)
    plt.close(fig)
    Image.open(buffer).convert("RGB").quantize(256, dither=Image.Dither.NONE).save(path, optimize=True, dpi=(160, 160))
    return path


def _years(ax):
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _mark_test(ax, cfg: Config, label: bool = True):
    ax.axvline(cfg.test_start, color=MUTED, lw=1.2, ls=DASH)
    if label:
        ax.annotate("test period", (cfg.test_start, 1), xycoords=("data", "axes fraction"), xytext=(4, -10), textcoords="offset points", color=MUTED, fontsize=8)


def _vline(ax, x: float, text: str = ""):
    ax.axvline(x, color=MUTED, lw=1.2, ls=DASH, zorder=1)
    if text:
        ax.annotate(text, (x, 1), xycoords=("data", "axes fraction"), xytext=(3, 3), textcoords="offset points", color=MUTED, fontsize=8)


def _hline(ax, y: float, text: str = ""):
    ax.axhline(y, color=MUTED, lw=1.2, ls=DASH, zorder=1)
    if text:
        ax.annotate(text, (1, y), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points", ha="right", color=MUTED, fontsize=8)


def _name(cfg: Config, ticker: str) -> str:
    return cfg["universe"]["tickers"][ticker]["name"]


def _example(cfg: Config, preferred: str) -> str:
    """The stock used for single-stock charts; the first one if the universe was changed."""
    return preferred if preferred in cfg.tickers else cfg.tickers[0]


def _panels(cfg: Config, stocks, title: str, draw, sharey=False, height=1.55):
    fig, axes = plt.subplots(5, 2, figsize=(9, 5 * height), sharex=True, sharey=sharey)
    for ax, (t, d) in zip(axes.flat, stocks.items()):
        draw(ax, t, d)
        ax.set_title(_name(cfg, t), fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    return fig


# --- Phase A ---------------------------------------------------------------------------------
def prices(cfg, s):
    def draw(ax, t, d):
        ax.plot(d.index, d["Close"], color=BLUE, lw=1.2, label="Close")
        ax.plot(d.index, d["Adj Close"], color=ORANGE, lw=1.2, label="Adjusted close")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        _years(ax)

    fig = _panels(cfg, s["A"]["stocks"], "Closing price and dividend-adjusted price (INR)", draw)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=2)
    return _save(cfg, fig, "a_prices")


def returns(cfg, s):
    def draw(ax, t, d):
        ax.vlines(d.index, 0, 100 * d["simple_return"], color=BLUE, lw=0.5)
        ax.set_ylim(-16, 16)
        _years(ax)

    return _save(cfg, _panels(cfg, s["A"]["stocks"], "Daily simple return (%)", draw, sharey=True), "a_returns")


def rolling_volatility(cfg, s):
    def draw(ax, t, d):
        ax.plot(d.index, 100 * d["log_return"].rolling(21).std() * np.sqrt(252), color=BLUE, lw=1.2)
        ax.set_ylim(0, 75)
        _years(ax)

    return _save(cfg, _panels(cfg, s["A"]["stocks"], "Rolling 21-session volatility (% a year)", draw, sharey=True), "a_volatility")


def volume(cfg, s):
    def draw(ax, t, d):
        v = d["Volume"] / 1e6
        ax.fill_between(d.index, 0, v, color=BLUE, alpha=0.25, lw=0)
        ax.plot(d.index, v.rolling(50).mean(), color=BLUE, lw=1.4)
        ax.set_ylim(0, v.quantile(0.995) * 1.1)
        _years(ax)

    return _save(cfg, _panels(cfg, s["A"]["stocks"], "Shares traded a day (millions) and their 50-session average", draw), "a_volume")


def return_distribution(cfg, s):
    from scipy import stats

    r = s["A"]["panel"]["log_return"].dropna()
    z = r.groupby("Ticker").transform(lambda x: (x - x.mean()) / x.std())
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.1))
    a.hist(z, bins=np.linspace(-6, 6, 97), density=True, color=BLUE, alpha=0.35, label="Ten stocks, standardised")
    x = np.linspace(-6, 6, 400)
    a.plot(x, stats.norm.pdf(x), color=ORANGE, label="Normal")
    a.set(xlabel="standard deviations", yticks=[], ylim=(0, 0.66))
    a.set_title("Daily log returns: tall middle, fat tails")
    a.legend(loc="upper left")
    q = np.linspace(0.0005, 0.9995, 400)
    b.plot(stats.norm.ppf(q), z.quantile(q), color=BLUE, label="Observed")
    b.plot([-4, 4], [-4, 4], color=ORANGE, label="If returns were normal")
    b.set(xlabel="normal quantile", ylabel="observed quantile")
    b.set_title("Quantiles against the normal")
    b.legend(loc="upper left")
    fig.tight_layout()
    return _save(cfg, fig, "a_distribution")


def correlation(cfg, s):
    c = pd.DataFrame({cfg.label(t): d["log_return"] for t, d in s["A"]["stocks"].items()}).corr()
    fig, ax = plt.subplots(figsize=(5.6, 4.7))
    im = ax.imshow(c, cmap=SEQUENTIAL, vmin=0, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(c)), c.index)
    ax.grid(False)
    for i in range(len(c)):
        for j in range(i):
            ax.text(j, i, f"{c.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if c.iloc[i, j] > 0.6 else INK)
    ax.set_title("Correlation of daily returns")
    fig.colorbar(im, shrink=0.8).outline.set_visible(False)
    return _save(cfg, fig, "a_correlation")


# --- Phase B ---------------------------------------------------------------------------------
def indicator_example(cfg, s):
    ticker = _example(cfg, "RELIANCE.NS")
    d, x = s["A"]["stocks"][ticker].iloc[-252:], s["B"]["raw"][ticker].iloc[-252:]
    fig, ax = plt.subplots(4, 1, figsize=(9, 7.6), sharex=True, height_ratios=[2.2, 1, 1, 1])
    ax[0].fill_between(x.index, x["BB_lower"], x["BB_upper"], color=BLUE, alpha=0.10, lw=0, label="Bollinger Bands (20, 2)")
    ax[0].plot(d.index, d["Adj Close"], color=INK, lw=1.3, label="Adjusted close")
    ax[0].plot(x.index, x["SMA_50"], color=BLUE, label="SMA 50")
    ax[0].plot(x.index, x["SMA_200"], color=ORANGE, label="SMA 200")
    ax[0].set_title(f"{_name(cfg, ticker)}, last 252 sessions (INR)")
    ax[0].margins(y=0.14)
    ax[0].legend(ncols=4, loc="upper left")
    ax[1].vlines(x.index, 0, x["MACD"] - x["MACD_signal"], color="#b5b5b5", lw=1.4)
    ax[1].plot(x.index, x["MACD"], color=BLUE, label="MACD")
    ax[1].plot(x.index, x["MACD_signal"], color=ORANGE, label="Signal")
    ax[1].set_title("MACD (12, 26, 9)")
    ax[1].margins(y=0.25)
    ax[1].legend(ncols=2, loc="upper left")
    ax[2].plot(x.index, x["RSI_14"], color=BLUE)
    _hline(ax[2], 70)
    _hline(ax[2], 30)
    ax[2].set(ylim=(10, 90), yticks=[30, 50, 70])
    ax[2].set_title("RSI (14), with the usual 30 and 70 lines")
    ax[3].plot(x.index, x["ADX_14"], color=INK, label="ADX")
    ax[3].plot(x.index, x["PLUS_DI_14"], color=BLUE, lw=1.1, label="+DI")
    ax[3].plot(x.index, x["MINUS_DI_14"], color=ORANGE, lw=1.1, label="-DI")
    ax[3].set_title("ADX (14): trend strength")
    ax[3].margins(y=0.3)
    ax[3].legend(ncols=3, loc="upper left")
    ax[3].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.tight_layout()
    return _save(cfg, fig, "b_indicators")


# --- Phase C and the test period -------------------------------------------------------------
def walk_forward_scheme(cfg, s):
    t = s["splits"]
    fig, ax = plt.subplots(figsize=(9, 2.3))
    for i, r in t.iterrows():
        a, b, c, d = (mdates.date2num(pd.Timestamp(r[k])) for k in ("train_start", "train_end", "score_start", "score_end"))
        ax.barh(i, b - a, left=a, height=0.5, color="#cfcfcf", label="Train" if i == 0 else None)
        ax.barh(i, d - c - 6, left=c + 6, height=0.5, color=ORANGE if r["split"] == "final test" else BLUE,
                label={0: "Validate", len(t) - 1: "Test, sealed until the end"}.get(i))
    ax.set_yticks(range(len(t)), t["split"].str.capitalize())
    ax.invert_yaxis()
    ax.xaxis_date()
    _years(ax)
    ax.grid(axis="y", visible=False)
    ax.set_title("Expanding-window validation, then one untouched test period")
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    return _save(cfg, fig, "c_scheme")


CONVENTIONAL = ["Majority class", "Logistic regression", "Decision tree", "Random forest", "Gradient boosting", "HistGradientBoosting", "XGBoost", "LightGBM"]


def model_auc(cfg, s):
    v, t, primary = s["C"]["intervals"], s["T"]["intervals"], s["T"]["primary"]
    extra = [k for k in t.index if k not in CONVENTIONAL]
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.0), sharex=True)
    plan = ((ax[0], v, CONVENTIONAL, "Walk-forward validation, Jun 2023 to May 2025"), (ax[1], t, CONVENTIONAL + extra, "Final test, Jun 2025 to Nov 2026"))
    for a, tab, names, title in plan:
        for i, n in enumerate(names):
            c = ORANGE if n == primary else BLUE
            a.plot([tab.loc[n, "auc_low"], tab.loc[n, "auc_high"]], [i, i], color=c, lw=2, alpha=0.45)
            a.plot(tab.loc[n, "roc_auc"], i, "o", ms=7, color=c, mec="white", mew=1.2)
        _vline(a, 0.5, "chance 0.50")
        a.set_yticks(range(len(names)), names)
        a.invert_yaxis()
        a.grid(axis="y", visible=False)
        a.set_title(title, pad=16)
        a.set_xlabel("ROC-AUC with 95% interval (orange: the model chosen in advance)" if a is ax[1] else "ROC-AUC with 95% interval")
    fig.tight_layout()
    return _save(cfg, fig, "c_auc")


def confusion(cfg, s):
    m, name = s["T"]["metrics_common"], s["T"]["primary"]
    nets = [k for k in m.index if k.split()[0] in ("MLP", "GRU", "LSTM")]
    names = ["Majority class", name, *nets]
    fig, axes = plt.subplots(1, len(names), figsize=(9.4, 2.6))
    for ax, n in zip(axes, names):
        r = m.loc[n]
        c = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]], float)
        share = c / c.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=SEQUENTIAL, vmin=0, vmax=1.2)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(c[i, j]):,}\n{share[i, j]:.0%}", ha="center", va="center", fontsize=8.5, color="white" if share[i, j] > 0.6 else INK)
        ax.set_xticks([0, 1], ["DOWN", "UP"])
        ax.set_yticks([0, 1], ["DOWN", "UP"])
        ax.grid(False)
        ax.set_title(n, fontsize=9)
        ax.set_xlabel("predicted")
    axes[0].set_ylabel("actual")
    fig.tight_layout()
    return _save(cfg, fig, "t_confusion")


def economics(cfg, s):
    e = s["T"]["economics"]
    names = [n for n in e.index if n != "Majority class"]
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    y = np.arange(len(names))
    ax.barh(y - 0.19, 100 * e.loc[names, "gross_annual_return"], height=0.34, color=LIGHT_BLUE, label="Before costs")
    ax.barh(y + 0.19, 100 * e.loc[names, "net_annual_return"], height=0.34, color=BLUE, label=f"After costs of {1e4 * cfg.cost_per_side:.0f} bps a side")
    hold = 100 * e["always_long_annual_return"].iloc[0]
    _vline(ax, hold, f"hold all ten stocks {hold:.1f}%")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("annual return in the test period (%), orders filled at the next open")
    ax.set_title("Trading the daily signal, before and after costs", pad=16)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.12), ncols=2)
    return _save(cfg, fig, "t_economics")


# --- Phase D ---------------------------------------------------------------------------------
def ranking(cfg, s):
    r = s["D"]["ranking"].iloc[:18].iloc[::-1]
    sel = set(s["D"]["selected"])
    fig, ax = plt.subplots(figsize=(7.6, 4.9))
    ax.barh(r.index, r["importance_score"], height=0.6, color=[ORANGE if i in sel else BLUE for i in r.index])
    for i, v in enumerate(r["importance_score"]):
        ax.text(v + 1, i, f"{v:.0f}", va="center", fontsize=8, color=MUTED)
    ax.grid(axis="y", visible=False)
    ax.set(xlim=(0, 100), xlabel="importance score (mean percentile over four methods)")
    ax.set_title("Most useful indicators, development period")
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (ORANGE, BLUE)]
    ax.legend(h, ["Kept in the compact set", "Not kept"], loc="lower right")
    return _save(cfg, fig, "d_ranking")


def _indicator_columns(sv: pd.DataFrame) -> list[str]:
    return [c for c in sv if not c.startswith("Ticker")]


def shap_summary(cfg, s):
    sv, xs = s["D"]["shap"], s["D"]["shap_x"]
    order = sv[_indicator_columns(sv)].abs().mean().nlargest(12).index[::-1]
    rng = np.random.default_rng(0)
    pick = rng.choice(len(sv), 2500, replace=False)
    cmap = LinearSegmentedColormap.from_list("v", [BLUE, "#d9d9d9", RED])
    fig, ax = plt.subplots(figsize=(8, 4.9))
    for i, f in enumerate(order):
        v, x = sv[f].to_numpy()[pick], xs[f].rank(pct=True).to_numpy()[pick]
        sc = ax.scatter(v, i + rng.uniform(-0.28, 0.28, len(v)), c=x, cmap=cmap, s=5, lw=0, alpha=0.7, rasterized=True)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(order)), order)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("SHAP value: push on the log-odds of UP")
    ax.set_title(f"What moves the {s['D']['explained_model']} forecast, validation rows")
    cb = fig.colorbar(sc, shrink=0.7, ticks=[0.02, 0.98])
    cb.ax.set_yticklabels(["low", "high"])
    cb.set_label("indicator value")
    cb.outline.set_visible(False)
    return _save(cfg, fig, "d_shap")


def shap_cases(cfg, s):
    """Two single forecasts taken apart: the most confident hit and the most confident miss."""
    dev, sv = s["dev"], s["D"]["shap"]
    p = pd.Series(s["C"]["oof"][s["D"]["explained_model"]], index=dev.index).loc[sv.index]
    y = dev.loc[sv.index, "target"]
    cases = [(p[y == 1].idxmax(), "Most confident hit"), (p[y == 0].idxmax(), "Most confident miss")]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
    for ax, (i, title) in zip(axes, cases):
        r = sv.loc[i, _indicator_columns(sv)]
        r = r[r.abs().nlargest(8).index][::-1]
        ax.barh(r.index, r, height=0.6, color=[BLUE if v > 0 else RED for v in r])
        ax.axvline(0, color=INK, lw=0.8)
        ax.grid(axis="y", visible=False)
        row = dev.loc[i]
        ax.set_title(f"{title}: {cfg.label(row['Ticker'])}, {row['Date']:%d %b %Y}\nP(UP) {p[i]:.0%}, next session {100 * row['fwd_return']:+.1f}%", fontsize=9)
        ax.set_xlabel("push toward DOWN (red) or UP (blue)")
    fig.tight_layout()
    return _save(cfg, fig, "d_shap_cases")


def feature_correlation(cfg, s):
    c = s["D"]["corr"]
    order = s["D"]["clusters"].sort_values(kind="stable").index
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    im = ax.imshow(c.loc[order, order], cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(order)), order, rotation=90, fontsize=7)
    ax.set_yticks(range(len(order)), order, fontsize=7)
    ax.grid(False)
    ax.set_title("Rank correlation between indicators, grouped by cluster")
    fig.colorbar(im, shrink=0.7).outline.set_visible(False)
    return _save(cfg, fig, "d_correlation")


def compact_search(cfg, s):
    t, name, k = s["D"]["sizes"], s["D"]["explained_model"], len(s["D"]["selected"])
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    for m, c in ((name, BLUE), ("Logistic regression", ORANGE)):
        ax.plot(t["n_features"], t[f"{m} AUC"], "-o", color=c, ms=6, mec="white", mew=1, label=m)
    ax.set_ylim(0.495, 0.552)
    _vline(ax, k, f"frozen: {k} indicators")
    _hline(ax, 0.5, "chance 0.50")
    ax.set(xlabel="number of indicators", ylabel="mean validation ROC-AUC")
    ax.set_title("Validation score against the size of the indicator set", pad=16)
    ax.legend(loc="upper right")
    return _save(cfg, fig, "d_compact_set")


# --- Phase E ---------------------------------------------------------------------------------
def learning_curves(cfg, s):
    nets = s["T"]["networks"]
    fig, axes = plt.subplots(1, len(nets), figsize=(9.2, 3.2), sharey=True, squeeze=False)
    for ax, (kind, net) in zip(axes[0], nets.items()):
        for j, m in enumerate(net.members):
            h = m.history
            ax.plot(h["epoch"], h["train_loss"], color=BLUE, lw=1.2, alpha=0.75, label="Training loss" if j == 0 else None)
            ax.plot(h["epoch"], h["validation_loss"], color=ORANGE, lw=1.2, alpha=0.75, label="Validation loss" if j == 0 else None)
            ax.plot(m.best_epoch, h.loc[m.best_epoch - 1, "validation_loss"], "o", ms=6, color=ORANGE, mec="white", mew=1, label="Weights kept" if j == 0 else None)
        _hline(ax, np.log(2), "coin toss 0.693")
        ax.set_title(f"{kind}, five seeds")
        ax.set_xlabel("epoch")
    axes[0][0].set_ylabel("binary cross-entropy")
    axes[0][-1].legend(loc="upper right", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    return _save(cfg, fig, "e_learning")


# --- Phase F ---------------------------------------------------------------------------------
def acf_pacf(cfg, s):
    from statsmodels.tsa.stattools import acf, pacf

    ticker = _example(cfg, "HDFCBANK.NS")
    d = s["A"]["stocks"][ticker]
    r = d.loc[d.index < cfg.first_validation, "log_return"].dropna()
    band = 1.96 / np.sqrt(len(r))
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.7), sharey=True)
    plan = ((acf(r, nlags=20), "ACF of returns"), (pacf(r, nlags=20), "PACF of returns"), (acf(r**2, nlags=20), "ACF of squared returns"))
    for ax, (v, title) in zip(axes, plan):
        ax.axhspan(-band, band, color=BLUE, alpha=0.10, lw=0)
        ax.vlines(range(1, 21), 0, v[1:], color=BLUE, lw=2)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set(xlabel="lag (sessions)", ylim=(-0.25, 0.25))
        ax.set_title(title)
    fig.suptitle(f"{_name(cfg, ticker)}, before the first forecast (shaded: 95% band for no correlation)", x=0.01, ha="left", fontsize=9, color=MUTED)
    fig.tight_layout()
    return _save(cfg, fig, "f_acf")


def return_forecast(cfg, s):
    ticker = _example(cfg, "RELIANCE.NS")
    r, v = s["F"]["returns"], s["F"]["volatility"]
    r = r[(r["Ticker"] == ticker) & (r["segment"] == "test")]
    v = v[(v["Ticker"] == ticker) & (v["segment"] == "test")].dropna(subset=["next_return"])
    sessions = s["A"]["stocks"][ticker].index
    target = sessions[sessions.get_indexer(v["origin_date"]) + 1]  # plot each forecast on the day it is for
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.9), sharex=True, sharey=True)
    plan = (
        (axes[0], r["target_date"], r["ARIMA"], r["z"] * r["ARIMA_se"], r["actual"], ORANGE, "ARIMA: a nearly flat forecast with an interval of constant width"),
        (axes[1], target, v["garch_mean"], v["garch_q"] * v["garch_sd1"], v["next_return"], BLUE, "GARCH(1,1): the interval moves with recent turbulence"),
    )
    for ax, x, mean, half, actual, c, title in plan:
        ax.fill_between(x, mean - half, mean + half, color=c, alpha=0.15, lw=0, label="95% interval")
        ax.plot(x, actual, ".", color="#8a8a8a", ms=4, label="Actual return")
        ax.plot(x, mean, color=c, lw=1.4, label="Forecast")
        ax.set_title(title)
        ax.set_ylabel("next-session return (%)")
        ax.margins(y=0.2)
    axes[0].legend(ncols=3, loc="upper left", fontsize=8)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.suptitle(_name(cfg, ticker) + ", test period", x=0.01, ha="left", fontsize=9, color=MUTED)
    fig.tight_layout()
    return _save(cfg, fig, "f_return_forecast")


def volatility_forecast(cfg, s):
    v, chosen = s["F"]["volatility"], s["F"]["choice"]["volatility_model"]
    fig, axes = plt.subplots(5, 2, figsize=(9, 8.4), sharex=True, sharey=True)
    for ax, t in zip(axes.flat, cfg.tickers):
        g = v[v["Ticker"] == t]
        ax.plot(g["origin_date"], g["realised"], color=GREY, lw=1.2, label="Realised over the next 21 sessions")
        ax.plot(g["origin_date"], g[chosen], color=BLUE, lw=1.4, label=f"{chosen} forecast")
        ax.set_title(_name(cfg, t), fontsize=9)
        ax.set_ylim(0, 60)
        _mark_test(ax, cfg, label=t == cfg.tickers[0])
        _years(ax)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=2)
    fig.suptitle("Volatility, % a year", x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    return _save(cfg, fig, "f_volatility")


def volatility_scores(cfg, s):
    t = s["F"]["volatility_scores"].pivot(index="model", columns="segment", values="QLIKE")
    order = t["validation"].sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(7.6, 3.1))
    y = np.arange(len(order))
    ax.barh(y - 0.19, t.loc[order, "validation"], height=0.34, color=LIGHT_BLUE, label="Validation")
    ax.barh(y + 0.19, t.loc[order, "test"], height=0.34, color=BLUE, label="Test")
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("QLIKE loss, lower is better")
    ax.set_title("Error of the 21-session volatility forecasts")
    ax.legend(loc="lower right")
    return _save(cfg, fig, "f_volatility_scores")


# --- Phase G ---------------------------------------------------------------------------------
def equity_curves(cfg, s):
    capital = cfg["portfolio"]["initial_capital"] / 1e5
    v = s["G"]["values"] / 1e5
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.8), sharex=True, height_ratios=[1.7, 1])
    for n, c in STRATEGY_COLOURS.items():
        ax[0].plot(v.index, v[n], color=c, lw=1.7, label=n)
        ax[1].plot(v.index, 100 * (v[n] / v[n].cummax().clip(lower=capital) - 1), color=c, lw=1.1)
    ax[0].set_title(f"Value of Rs {capital:.0f} lakh after costs (Rs lakh)")
    ax[0].set_ylim(bottom=7.5 * capital / 10)
    ax[0].legend(ncols=3, loc="lower right")
    ax[1].set_title("Fall from the previous peak (%)")
    _mark_test(ax[0], cfg)
    _mark_test(ax[1], cfg, label=False)
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.tight_layout()
    return _save(cfg, fig, "g_equity")


def weights(cfg, s):
    w = s["G"]["weights"]
    names = [n for n in STRATEGY_COLOURS if n in w.index.get_level_values(0) and n != "Equal weight"]
    fig, axes = plt.subplots(len(names), 1, figsize=(9, 7.8), sharex=True, layout="constrained")
    for ax, n in zip(axes, names):
        g = w.loc[n]
        im = ax.imshow(100 * g.T, aspect="auto", cmap=SEQUENTIAL, vmin=0, vmax=100 * cfg["portfolio"]["max_weight"])
        ax.set_yticks(range(g.shape[1]), [cfg.label(t) for t in g.columns], fontsize=7)
        ax.grid(False)
        ax.set_title(n, fontsize=9)
    k = np.arange(0, len(g), 6)
    axes[-1].set_xticks(k, [f"{g.index[i]:%b %Y}" for i in k])
    fig.colorbar(im, ax=axes, shrink=0.4, label="weight (%)").outline.set_visible(False)
    fig.suptitle("Weights at each monthly rebalance", x=0.01, ha="left", fontsize=11, fontweight="semibold")
    return _save(cfg, fig, "g_weights")


# --- Phase H ---------------------------------------------------------------------------------
def workflow(cfg, s=None):
    """The project on one page, for the guide: ten steps, three human gates, one supervisor."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    top = [("Phase A", "Data", "Download, check,\nclean"), ("Phase B", "Indicators", "35 features and\nthe UP/DOWN target"), ("Phase C", "Classifiers", "Eight models,\nwalk-forward"),
           ("Phase D", "Explain", "Rank indicators,\nkeep eight"), ("Phase E", "Networks", "MLP, LSTM, GRU")]
    low = [("", "Seal", "Save the final\nspecification"), ("Test", "Score once sealed", "Jun 2025 to\nNov 2026"), ("Phase F", "Forecasts", "Return and\nvolatility"),
           ("Phase G", "Portfolios", "Five strategies,\nwith costs"), ("Phase H", "Recommend", "Three investor\nprofiles")]
    fig, ax = plt.subplots(figsize=(9.6, 4.5))
    ax.set(xlim=(0, 100), ylim=(0, 47))
    ax.axis("off")
    w, h, xs = 16, 11.5, [1 + 20.5 * i for i in range(5)]
    for row, y, fill in ((top, 30, "#eaf3fe"), (low, 11, "#fef0e8")):
        for x, (phase, name, text) in zip(xs, row):
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=fill, ec="none"))
            ax.text(x + 1.2, y + h - 1.4, phase, fontsize=7.5, color=MUTED, va="top")
            ax.text(x + 1.2, y + h - (3.7 if phase else 1.6), name, fontsize=9.5, fontweight="semibold", va="top")
            ax.text(x + 1.2, y + 1.2, text, fontsize=8, color=INK, va="bottom", linespacing=1.25)
        for a, b in zip(xs, xs[1:]):
            ax.add_patch(FancyArrowPatch((a + w + 0.4, y + h / 2), (b - 0.4, y + h / 2), arrowstyle="-|>", mutation_scale=10, color=MUTED, lw=1.2))
    ax.plot([xs[4] + w / 2] * 2 + [xs[0] + w / 2] * 2, [29.6, 26.2, 26.2, 25.4], color=MUTED, lw=1.2)
    ax.add_patch(FancyArrowPatch((xs[0] + w / 2, 25.8), (xs[0] + w / 2, 22.9), arrowstyle="-|>", mutation_scale=10, color=MUTED, lw=1.2))
    for x, y in ((xs[0], 41.5), (xs[0], 22.5), (xs[4], 22.5)):
        ax.plot(x + w - 1.6, y - 1.9, "o", ms=8, color=ORANGE, mec="white", mew=1.2)
    ax.text(xs[0], 44.6, "Uses data up to May 2025 to choose models", fontsize=8.5, color=MUTED)
    ax.add_patch(FancyBboxPatch((xs[0], 2), xs[4] + w - xs[0], 5, boxstyle="round,pad=0,rounding_size=1", fc="#f1f1f1", ec="none"))
    ax.text(xs[0] + 1.2, 4.5, "Phase I", fontsize=7.5, color=MUTED, va="center")
    ax.text(xs[0] + 7.5, 4.5, "Agents run the same steps. A supervisor checks each result.", fontsize=8.8, va="center")
    ax.plot(xs[3] + 3.4, 4.5, "o", ms=8, color=ORANGE, mec="white", mew=1.2)
    ax.text(xs[3] + 5, 4.5, "A person decides here", fontsize=8.8, va="center")
    return _save(cfg, fig, "workflow")


SCORE_COLOURS = {"low_volatility": BLUE, "shallow_drawdown": ORANGE, "liquidity": AQUA, "momentum": YELLOW, "up_probability": MAGENTA, "forecast_return": GREEN}


def recommendation_scores(cfg, s):
    recs = s["H"]["recommendations"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9))
    for ax, (k, rec) in zip(axes, recs.items()):
        t = rec["table"].sort_values("score")
        left = np.zeros(len(t))
        for c, colour in SCORE_COLOURS.items():
            x = t[f"points_{c}"].to_numpy(float)
            ax.barh(range(len(t)), x, left=left, color=colour, height=0.62, edgecolor="white", lw=0.8, label=c.replace("_", " ").capitalize())
            left += x
        ax.set_yticks(range(len(t)), [f"{cfg.label(i)}{' *' if e else ''}" for i, e in zip(t.index, t["excluded"])], fontsize=7.5)
        ax.grid(axis="y", visible=False)
        ax.set(xlim=(0, 100), xlabel="score")
        ax.set_title(k.capitalize())
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=6, loc="lower center", fontsize=8)
    fig.suptitle("Where each score comes from (* excluded by a risk rule)", x=0.01, ha="left", fontsize=10, fontweight="semibold")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return _save(cfg, fig, "h_scores")


ALL = [prices, returns, rolling_volatility, volume, return_distribution, correlation, indicator_example, walk_forward_scheme, model_auc, confusion,
       economics, ranking, shap_summary, shap_cases, feature_correlation, compact_search, learning_curves, acf_pacf, return_forecast,
       volatility_forecast, volatility_scores, equity_curves, weights, recommendation_scores, workflow]


def draw_all(cfg: Config, s: dict) -> list:
    return [f(cfg, s) for f in ALL]
