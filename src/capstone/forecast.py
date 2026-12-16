"""Phase F: rolling-origin forecasts of next-session return and 21-session volatility.

Horizons
  * Return, 1 session ahead: ARIMA, and SARIMAX with indicators known at the forecast origin.
  * Volatility, 21 sessions ahead (one portfolio holding period): GARCH(1,1), GJR-GARCH(1,1), a
    HAR regression and a pooled GRU, against rolling and EWMA baselines. GARCH also gives the
    1-session interval.

Every forecast is made at the close of its origin date from data up to that close. Parameters are
re-estimated every 21 sessions on an expanding window and held fixed in between.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from joblib import Parallel, delayed
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.arima_process import arma2ma
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss

from .config import Config
from .indicators import model_features, raw_indicators
from .neural import JOBS

ANN = np.sqrt(252)
RETURN_MODELS = ["Zero", "Historical mean", "ARIMA", "SARIMAX"]
VOL_MODELS = ["Rolling 21-day", "EWMA 0.94", "HAR", "GARCH(1,1)", "GJR-GARCH", "GRU"]


# ---------------------------------------------------------------------------------------------
# Diagnostics, on data before the first forecast origin only
# ---------------------------------------------------------------------------------------------
def diagnostics(stocks: dict[str, pd.DataFrame], before: pd.Timestamp) -> pd.DataFrame:
    rows = {}
    for t, d in stocks.items():
        d = d.loc[d.index < before]
        lp, r = np.log(d["Adj Close"]), d["log_return"].dropna() * 100
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # KPSS warns when its p-value is outside the table
            rows[t] = {
                "adf_p_log_price": adfuller(lp)[1], "kpss_p_log_price": kpss(lp, nlags="auto")[1],
                "adf_p_return": adfuller(r)[1], "kpss_p_return": kpss(r, nlags="auto")[1],
                "ljung_box_p_return": acorr_ljungbox(r, lags=[10])["lb_pvalue"].iloc[0],
                "ljung_box_p_squared": acorr_ljungbox(r**2, lags=[10])["lb_pvalue"].iloc[0],
                "arch_lm_p": het_arch(r - r.mean(), nlags=10)[1],
            }
    return pd.DataFrame(rows).T


def choose_order(r: pd.Series) -> tuple[tuple[int, int, int], float]:
    """(p, 0, q) with p, q up to 2 by AIC. d = 0 because returns are already stationary."""
    best, best_aic = (0, 0, 0), np.inf
    for p in range(3):
        for q in range(3):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    aic = SARIMAX(r, order=(p, 0, q), trend="c").fit(disp=False, maxiter=200).aic
                except Exception:  # a non-invertible start: that order is simply not a candidate
                    continue
            if aic < best_aic - 1e-6:
                best, best_aic = (p, 0, q), aic
    return best, best_aic


# ---------------------------------------------------------------------------------------------
# Realised volatility proxies
# ---------------------------------------------------------------------------------------------
def daily_variance_proxy(d: pd.DataFrame) -> pd.Series:
    """Overnight gap squared plus Garman-Klass intraday variance, in percent squared.

    Far less noisy than one squared close-to-close return, and it covers the same 24 hours."""
    o, h, l, c = (np.log(d[f"Adj {x}"]) for x in ("Open", "High", "Low", "Close"))
    gk = 0.5 * (h - l) ** 2 - (2 * np.log(2) - 1) * (c - o) ** 2
    return 1e4 * ((o - c.shift(1)) ** 2 + gk.clip(lower=0))


def future_realised_vol(r: pd.Series, h: int) -> pd.Series:
    """Annualised volatility of sessions t+1 .. t+h, dated t. An outcome, never an input."""
    s = (r**2).rolling(h).sum().shift(-h)
    return np.sqrt(s * 252 / h)


def cumulative_forecast(full, i: int, j: int, h: int) -> np.ndarray:
    """Expected sum of the next h returns for each origin i-1 .. j-2, by iterating the state forward
    from the filtered prediction. Uses the same fixed parameters as the one-step forecast."""
    m = full.model
    t_mat, c, z = (m[k][..., -1] if m[k].ndim > (2 if k != "state_intercept" else 1) else m[k] for k in ("transition", "state_intercept", "design"))
    a, total = full.predicted_state[:, i:j].copy(), 0.0
    for _ in range(h):
        total = total + (z @ a).ravel()
        a = t_mat @ a + c.reshape(-1, 1)
    return total


# ---------------------------------------------------------------------------------------------
# One stock, all origins
# ---------------------------------------------------------------------------------------------
def walk_stock(t: str, d: pd.DataFrame, exog: pd.DataFrame, first_origin: pd.Timestamp, every: int, h: int,
               lam: float, level: float) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    r = (d["log_return"] * 100).dropna()
    rv = daily_variance_proxy(d).reindex(r.index)
    x_known = exog.shift(1).reindex(r.index)  # indicators at t-1 explain the return of t
    first_x = x_known.dropna().index[0]
    i0 = r.index.searchsorted(first_origin)   # first TARGET position; its origin is the session before
    order, _ = choose_order(r.iloc[:i0])
    z, n = stats.norm.ppf(0.5 + level / 2), len(r)
    ret_rows, vol_rows = [], []

    # HAR regressors, known at each date
    har_x = pd.DataFrame({"c": 1.0, "d": rv, "w": rv.rolling(5).mean(), "m": rv.rolling(21).mean()})
    har_y = (r**2).rolling(h).sum().shift(-h) / h
    ewma = (r**2).ewm(alpha=1 - lam, adjust=False).mean()
    roll = (r**2).rolling(21).mean()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(i0, n + 1, every):
            j = min(i + every, n)
            # ---- returns: targets i .. j-1, origins i-1 .. j-2
            if j > i:
                blk = pd.DataFrame({"target_date": r.index[i:j], "origin_date": r.index[i - 1 : j - 1], "actual": r.iloc[i:j].to_numpy()})
                blk["Zero"] = 0.0
                blk["Historical mean"] = r.expanding().mean().shift(1).iloc[i:j].to_numpy()
                fit = SARIMAX(r.iloc[:i], order=order, trend="c").fit(disp=False, maxiter=200)
                full = SARIMAX(r.iloc[:j], order=order, trend="c").filter(fit.params)
                pr = full.get_prediction(start=i, end=j - 1)  # one-step-ahead, parameters from data before i
                blk["ARIMA"], blk["ARIMA_se"] = pr.predicted_mean.to_numpy(), np.sqrt(pr.var_pred_mean.to_numpy())
                blk["ARIMA_h"] = cumulative_forecast(full, i, j, h)
                xtr = x_known.loc[first_x : r.index[i - 1]]
                mu, sd = xtr.mean(), xtr.std()
                xs = (x_known.loc[first_x : r.index[j - 1]] - mu) / sd
                ys, k = r.loc[first_x : r.index[j - 1]], len(xtr)
                fitx = SARIMAX(ys.iloc[:k], exog=xs.iloc[:k], order=order, trend="c").fit(disp=False, maxiter=200)
                fullx = SARIMAX(ys, exog=xs, order=order, trend="c").filter(fitx.params)
                prx = fullx.get_prediction(start=k, end=len(ys) - 1)
                blk["SARIMAX"], blk["SARIMAX_se"] = prx.predicted_mean.to_numpy(), np.sqrt(prx.var_pred_mean.to_numpy())

            # ---- volatility: origins i-1 .. j-2 (and the last session of all, once)
            a, b = i - 1, (j - 1 if j < n else n)  # positions [a, b)
            vb = pd.DataFrame({"origin_date": r.index[a:b]})
            vb["Rolling 21-day"], vb["EWMA 0.94"] = (np.sqrt(252 * s.iloc[a:b].to_numpy()) for s in (roll, ewma))
            known = har_x.iloc[: a - h + 1].dropna().index  # outcome finished on or before the origin
            beta, *_ = np.linalg.lstsq(har_x.loc[known].to_numpy(), har_y.loc[known].to_numpy(), rcond=None)
            floor = har_y.loc[known].min()
            vb["HAR"] = np.sqrt(252 * np.maximum(har_x.iloc[a:b].to_numpy() @ beta, floor))
            for label, o in (("GARCH(1,1)", 0), ("GJR-GARCH", 1)):
                am = arch_model(r.iloc[:b], mean="Constant", vol="GARCH", p=1, o=o, q=1, dist="t", rescale=False)
                res = am.fit(last_obs=r.index[i] if i < b else None, disp="off")
                fc = res.forecast(horizon=h, start=r.index[a], reindex=False)
                v = fc.variance.to_numpy()
                vb[label] = np.sqrt(252 * v.mean(axis=1))
                if label == "GARCH(1,1)":
                    nu = res.params["nu"]
                    vb["garch_mean"], vb["garch_sd1"] = fc.mean["h.01"].to_numpy(), np.sqrt(v[:, 0])
                    vb["garch_q"] = stats.t.ppf(0.5 + level / 2, nu) * np.sqrt((nu - 2) / nu)
                    vb["persistence"] = res.params["alpha[1]"] + res.params["beta[1]"]
                else:
                    vb["asymmetry"] = res.params["gamma[1]"]
            vol_rows.append(vb)
            if j > i:
                ret_rows.append(blk)
            if j >= n:
                break
    ret = pd.concat(ret_rows).assign(Ticker=t, z=z)
    vol = pd.concat(vol_rows).drop_duplicates("origin_date").assign(Ticker=t)
    vol["realised"] = future_realised_vol(r, h).reindex(vol["origin_date"]).to_numpy()
    vol["realised_var1"] = rv.shift(-1).reindex(vol["origin_date"]).to_numpy()
    vol["next_return"] = r.shift(-1).reindex(vol["origin_date"]).to_numpy()

    # Today's multi-step return path: the mean forecast and its interval at h sessions
    final = SARIMAX(r.to_numpy(), order=order, trend="c").fit(disp=False, maxiter=200)
    path = final.forecast(h)
    # Errors at neighbouring horizons are correlated, so the variance of the SUM needs the
    # cumulative moving-average weights, not the sum of the single-step variances.
    cumulative = np.cumsum(arma2ma(final.polynomial_ar, final.polynomial_ma, h))
    latest = {"order": order, "arima_next": float(path[0]), "arima_h_return": float(path.sum()),
              "arima_h_se": float(np.sqrt(final.params[-1] * (cumulative**2).sum()))}
    return ret, vol, latest


# ---------------------------------------------------------------------------------------------
# Pooled GRU for volatility
# ---------------------------------------------------------------------------------------------
GRU_INPUTS = ["log_rv", "log_rv5", "log_rv21", "ret1", "nifty_ret1", "log_vix"]


def gru_volatility(cfg: Config, stocks, bench, refit_dates: list[pd.Timestamp], seq: int = 20) -> pd.Series:
    """Log 21-session realised variance from the last 20 sessions of range, return and VIX data.

    Re-trained at each date in ``refit_dates`` with only finished outcomes. Windows look back, so an
    early forecast in a block reads inputs from before the block; those are past data, not a leak.
    """
    h, parts = cfg["forecast"]["horizon_vol"], []
    for k, (t, d) in enumerate(stocks.items()):
        r, rv = d["log_return"] * 100, daily_variance_proxy(d)
        f = pd.DataFrame({"log_rv": np.log(rv + 1e-3), "log_rv5": np.log(rv.rolling(5).mean()), "log_rv21": np.log(rv.rolling(21).mean()),
                          "ret1": r, "nifty_ret1": 100 * bench["index"].pct_change(), "log_vix": np.log(bench["vix"])})
        f["y"] = np.log((r**2).rolling(h).sum().shift(-h) / h)
        f["done"] = d.index.to_series().shift(-h)
        parts.append(f.dropna(subset=GRU_INPUTS).assign(Ticker=t, k=k))
    data = pd.concat(parts).rename_axis("Date").reset_index()
    edges = refit_dates + [cfg.end + pd.Timedelta(days=1)]
    jobs = [(i, s) for i in range(len(refit_dates)) for s in range(3)]
    out = Parallel(n_jobs=JOBS)(delayed(_gru_block)(data, edges[i], edges[i + 1], seq, cfg.seed + s) for i, s in jobs)
    df = pd.concat(out).groupby(["Ticker", "Date"])["log_var"].mean()
    return np.sqrt(252 * np.exp(df)).rename("GRU")


def _gru_block(data: pd.DataFrame, start: pd.Timestamp, stop: pd.Timestamp, seq: int, seed: int) -> pd.DataFrame:
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    train = data[data["done"] < start]
    dates = np.sort(train["Date"].unique())
    cut = dates[int(len(dates) * 0.85)]
    fit_rows = train["done"] < cut
    mean, std = train.loc[fit_rows, GRU_INPUTS].mean(), train.loc[fit_rows, GRU_INPUTS].std()
    ym, ys = train.loc[fit_rows, "y"].mean(), train.loc[fit_rows, "y"].std()

    def windows(mask: pd.Series):
        xs, yy, lab = [], [], []
        for t, g in data.groupby("Ticker"):
            w = np.lib.stride_tricks.sliding_window_view(((g[GRU_INPUTS] - mean) / std).to_numpy(np.float32), seq, axis=0).swapaxes(1, 2)
            ok = mask.loc[g.index].to_numpy()[seq - 1:]
            xs.append(w[ok])
            yy.append(((g["y"] - ym) / ys).to_numpy(np.float32)[seq - 1:][ok])
            lab.append(g[["Ticker", "Date"]].iloc[seq - 1:][ok])
        return torch.from_numpy(np.concatenate(xs).copy()), torch.from_numpy(np.concatenate(yy)), pd.concat(lab)

    xf, yf, _ = windows(data["done"] < cut)
    xv, yv, _ = windows((data["Date"] >= cut) & (data["done"] < start))
    xt, _, labels = windows((data["Date"] >= start) & (data["Date"] < stop))

    class G(nn.Module):
        def __init__(self):
            super().__init__()
            self.g, self.d, self.o = nn.GRU(len(GRU_INPUTS), 16, batch_first=True), nn.Dropout(0.2), nn.Linear(16, 1)

        def forward(self, x):
            return self.o(self.d(self.g(x)[0][:, -1])).squeeze(1)

    net, gen = G(), torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-3)
    best, state, wait = np.inf, None, 0
    for _ in range(80):
        net.train()
        order = torch.randperm(len(xf), generator=gen)
        for b in order.split(256):
            opt.zero_grad()
            nn.functional.mse_loss(net(xf[b]), yf[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = nn.functional.mse_loss(net(xv), yv).item()
        if v < best - 1e-4:
            best, state, wait = v, {k: p.clone() for k, p in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 8:
                break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        resid = float((net(xf) - yf).var()) * ys**2
        labels["log_var"] = net(xt).numpy() * ys + ym + resid / 2  # mean of a log-normal, not its median
    return labels


# ---------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------
def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, lags: int) -> tuple[float, float]:
    """Negative statistic: A has the smaller loss. Newey-West variance on the daily mean difference."""
    d = (loss_a - loss_b).dropna().to_numpy()
    n, e = len(d), d - d.mean()
    v = e @ e / n + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lags + 1))
    s = d.mean() / np.sqrt(v / n) if v > 0 else 0.0
    return float(s), float(2 * stats.norm.sf(abs(s)))


def segment(cfg: Config, dates: pd.Series) -> np.ndarray:
    return np.where(pd.to_datetime(dates) >= cfg.test_start, "test", "validation")


def score_returns(cfg: Config, ret: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for seg, g in ret.groupby("segment"):
        sq = {m: ((g["actual"] - g[m]) ** 2) for m in RETURN_MODELS}
        for m in RETURN_MODELS:
            e = g["actual"] - g[m]
            dm = (np.nan, np.nan) if m == "Zero" else diebold_mariano(sq[m].groupby(g["target_date"]).mean(), sq["Zero"].groupby(g["target_date"]).mean(), 5)
            row = {"segment": seg, "model": m, "n": len(g), "MAE_pct": e.abs().mean(), "RMSE_pct": np.sqrt((e**2).mean()),
                   "R2_vs_zero": 1 - (e**2).sum() / (g["actual"] ** 2).sum(), "DM_vs_zero": dm[0], "DM_p": dm[1],
                   "direction_hit_rate": np.nan if m == "Zero" else ((g[m] > 0) == (g["actual"] > 0)).mean()}
            if f"{m}_se" in g:
                half = g["z"] * g[f"{m}_se"]
                row["coverage_95"], row["interval_width_pct"] = (e.abs() <= half).mean(), (2 * half).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def score_volatility(cfg: Config, vol: pd.DataFrame) -> pd.DataFrame:
    rows, h = [], cfg["forecast"]["horizon_vol"]
    for seg, g in vol.dropna(subset=["realised"]).groupby("segment"):
        q = {m: (g["realised"] / g[m]) ** 2 - np.log((g["realised"] / g[m]) ** 2) - 1 for m in VOL_MODELS}
        base = q["EWMA 0.94"].groupby(g["origin_date"]).mean()
        for m in VOL_MODELS:
            e = g["realised"] - g[m]
            dm = (np.nan, np.nan) if m == "EWMA 0.94" else diebold_mariano(q[m].groupby(g["origin_date"]).mean(), base, h)
            rows.append({"segment": seg, "model": m, "n": len(g), "MAE_vol_points": e.abs().mean(), "RMSE_vol_points": np.sqrt((e**2).mean()),
                         "QLIKE": q[m].mean(), "bias_vol_points": -e.mean(), "correlation": np.corrcoef(g[m], g["realised"])[0, 1],
                         "DM_vs_EWMA": dm[0], "DM_p": dm[1]})
    return pd.DataFrame(rows)


def score_garch_interval(vol: pd.DataFrame) -> pd.DataFrame:
    v = vol.dropna(subset=["next_return"])
    half = v["garch_q"] * v["garch_sd1"]
    hit = (v["next_return"] - v["garch_mean"]).abs() <= half
    return pd.DataFrame({"coverage_95": hit.groupby(v["segment"]).mean(), "interval_width_pct": (2 * half).groupby(v["segment"]).mean(),
                         "QLIKE_1day": (v["realised_var1"] / v["garch_sd1"] ** 2 - np.log(v["realised_var1"] / v["garch_sd1"] ** 2) - 1).groupby(v["segment"]).mean()})


def run(cfg: Config, stocks, bench, selected: list[str]) -> dict:
    """Phase F end to end. ``selected`` comes from Phase D; its first four indicators drive SARIMAX."""
    fc, exog_names = cfg["forecast"], selected[:4]
    diag = cfg.save_table(diagnostics(stocks, cfg.first_validation), "f_diagnostics")
    exog = {t: model_features(d, raw_indicators(d), bench)[exog_names] for t, d in stocks.items()}
    out = Parallel(n_jobs=JOBS)(
        delayed(walk_stock)(t, d, exog[t], cfg.first_validation, fc["refit_every"], fc["horizon_vol"], fc["ewma_lambda"], fc["interval"])
        for t, d in stocks.items())
    ret = pd.concat([o[0] for o in out], ignore_index=True)
    vol = pd.concat([o[1] for o in out], ignore_index=True)
    latest = pd.DataFrame({t: o[2] for t, o in zip(stocks, out)}).T
    sessions = stocks[cfg.tickers[0]].index
    blocks = np.array_split(sessions[(sessions >= cfg.first_validation) & (sessions < cfg.test_start)], cfg["splits"]["validation_folds"])
    tests = np.array_split(sessions[sessions >= cfg.test_start], 3)
    first = sessions[sessions < cfg.first_validation][-1]  # the first origin is the session before
    gru = gru_volatility(cfg, stocks, bench, [first] + [b[0] for b in blocks[1:]] + [b[0] for b in tests])
    vol = vol.merge(gru.reset_index().rename(columns={"Date": "origin_date"}), on=["Ticker", "origin_date"], how="left")
    ret["segment"], vol["segment"] = segment(cfg, ret["target_date"]), segment(cfg, vol["origin_date"])
    ret.to_parquet(cfg.data_processed / "return_forecasts.parquet")
    vol.to_parquet(cfg.data_processed / "volatility_forecasts.parquet")
    cfg.save_table(latest, "f_latest_return_path")
    rs = cfg.save_table(score_returns(cfg, ret), "f_return_scores", index=False)
    vs = cfg.save_table(score_volatility(cfg, vol), "f_volatility_scores", index=False)
    gi = cfg.save_table(score_garch_interval(vol), "f_garch_interval")
    val = vs[vs["segment"] == "validation"].set_index("model")["QLIKE"]
    chosen = {"volatility_model": val.idxmin(), "chosen_on": "QLIKE, validation segment", "exogenous": exog_names,
              "arima_orders": latest["order"].astype(str).to_dict()}
    cfg.save_json(chosen, "f_choice")
    return {"diagnostics": diag, "returns": ret, "volatility": vol, "latest": latest, "return_scores": rs, "volatility_scores": vs,
            "garch_interval": gi, "choice": chosen}
