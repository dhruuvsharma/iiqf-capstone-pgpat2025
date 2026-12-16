"""Phase E: neural networks on the frozen indicator set, for the same UP/DOWN question.

Two families: a feed-forward network on today's indicators, and an LSTM/GRU on the last 20-60
sessions. Both end in one sigmoid unit and are trained with binary cross-entropy and Adam. The
newest 15% of each training period is held back for early stopping. Scaling comes from the rest.

Sequence windows never cross a split: a validation or test window only contains sessions of that
split, so its first ``seq_len - 1`` sessions have no sequence forecast.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from torch import nn

from .config import Config
from .evaluate import auc
from .splits import Fold

torch.set_num_threads(1)  # these networks are tiny; running several at once is far faster
JOBS = 8


@dataclass(frozen=True)
class NetSpec:
    kind: str                    # "MLP", "LSTM" or "GRU"
    hidden: tuple[int, ...]
    dropout: float
    weight_decay: float = 1e-3   # L2
    learning_rate: float = 1e-3
    batch_size: int = 256
    max_epochs: int = 150
    patience: int = 12
    seq_len: int = 1
    early_stop_share: float = 0.15

    @property
    def label(self) -> str:
        body = "x".join(map(str, self.hidden))
        seq = f", {self.seq_len} sessions" if self.kind != "MLP" else ""
        return f"{self.kind} {body}, dropout {self.dropout}{seq}"


class Net(nn.Module):
    """One class for both families. The output is a logit; ``predict`` applies the sigmoid."""

    def __init__(self, spec: NetSpec, n_features: int, n_static: int):
        super().__init__()
        self.spec = spec
        if spec.kind == "MLP":
            layers, width = [], n_features + n_static
            for h in spec.hidden:
                layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(spec.dropout)]
                width = h
            self.body, self.head = nn.Sequential(*layers), nn.Linear(width, 1)
        else:
            cell = {"LSTM": nn.LSTM, "GRU": nn.GRU}[spec.kind]
            self.rnn = cell(n_features, spec.hidden[0], batch_first=True)
            self.drop, self.head = nn.Dropout(spec.dropout), nn.Linear(spec.hidden[0] + n_static, 1)

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        if self.spec.kind == "MLP":
            return self.head(self.body(torch.cat([x[:, -1], s], dim=1))).squeeze(1)
        out, _ = self.rnn(x)
        return self.head(torch.cat([self.drop(out[:, -1]), s], dim=1)).squeeze(1)


# ---------------------------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------------------------
def make_windows(df: pd.DataFrame, features: list[str], tickers: list[str], seq_len: int, target: str = "target"):
    """Windows built from the rows of ONE split only. Returns X, static, y, row labels of ``df``."""
    xs, ss, ys, idx = [], [], [], []
    for k, t in enumerate(tickers):
        d = df[df["Ticker"] == t].sort_values("Date")
        if len(d) < seq_len:
            continue
        w = np.lib.stride_tricks.sliding_window_view(d[features].to_numpy(np.float32), seq_len, axis=0)
        xs.append(np.swapaxes(w, 1, 2))
        s = np.zeros((len(w), len(tickers)), np.float32)
        s[:, k] = 1
        ss.append(s)
        ys.append(d[target].to_numpy(np.float32)[seq_len - 1:])
        idx.append(d.index.to_numpy()[seq_len - 1:])
    return np.concatenate(xs), np.concatenate(ss), np.concatenate(ys), np.concatenate(idx)


def split_for_early_stopping(train: pd.DataFrame, share: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The newest ``share`` of the training dates, separated by one session because of the target."""
    dates = np.sort(train["Date"].unique())
    cut = dates[int(len(dates) * (1 - share))]
    return train[train["fwd_date"] < cut], train[train["Date"] >= cut]


# ---------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------
class Trained:
    def __init__(self, net: Net, mean, std, features, tickers, spec: NetSpec, history: pd.DataFrame, best_epoch: int):
        self.net, self.mean, self.std = net, mean, std
        self.features, self.tickers, self.spec = features, tickers, spec
        self.history, self.best_epoch = history, best_epoch

    def predict(self, df: pd.DataFrame) -> pd.Series:
        """P(UP) for each row that has a full window inside ``df``; NaN for the others."""
        d = df.assign(target=0.0) if "target" not in df else df
        d = d.assign(**{f: (d[f] - self.mean[f]) / self.std[f] for f in self.features})
        x, s, _, idx = make_windows(d, self.features, self.tickers, self.spec.seq_len)
        self.net.eval()
        with torch.no_grad():
            p = torch.sigmoid(self.net(torch.from_numpy(x.copy()), torch.from_numpy(s))).numpy()
        return pd.Series(p, index=idx).reindex(df.index).astype(float)


def train_net(spec: NetSpec, train: pd.DataFrame, features: list[str], tickers: list[str], seed: int) -> Trained:
    torch.manual_seed(seed)
    fit, stop = split_for_early_stopping(train, spec.early_stop_share)
    mean, std = fit[features].mean(), fit[features].std().replace(0, 1.0)  # fitted part only

    def tensors(d: pd.DataFrame):
        d = d.assign(**{f: (d[f] - mean[f]) / std[f] for f in features})
        x, s, y, _ = make_windows(d, features, tickers, spec.seq_len)
        return torch.from_numpy(x.copy()), torch.from_numpy(s), torch.from_numpy(y)

    (xf, sf, yf), (xv, sv, yv) = tensors(fit), tensors(stop)
    net = Net(spec, len(features), len(tickers))
    opt = torch.optim.Adam(net.parameters(), lr=spec.learning_rate, weight_decay=spec.weight_decay)
    loss_fn, gen = nn.BCEWithLogitsLoss(), torch.Generator().manual_seed(seed)
    best, best_state, best_epoch, history = np.inf, None, 0, []
    for epoch in range(1, spec.max_epochs + 1):
        net.train()
        order = torch.randperm(len(xf), generator=gen)  # order of batches only; the split is by date
        for i in range(0, len(order), spec.batch_size):
            b = order[i : i + spec.batch_size]
            opt.zero_grad()
            loss_fn(net(xf[b], sf[b]), yf[b]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            row = {"epoch": epoch, "train_loss": loss_fn(net(xf, sf), yf).item(), "validation_loss": loss_fn(net(xv, sv), yv).item()}
        history.append(row)
        if row["validation_loss"] < best - 1e-5:
            best, best_epoch = row["validation_loss"], epoch
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        elif epoch - best_epoch >= spec.patience:
            break
    net.load_state_dict(best_state)
    return Trained(net, mean, std, features, tickers, spec, pd.DataFrame(history), best_epoch)


class Ensemble:
    """Average probability over several seeds. One seed alone is too noisy to judge."""

    def __init__(self, members: list[Trained]):
        self.members = members

    def predict(self, df: pd.DataFrame) -> pd.Series:
        return pd.concat([m.predict(df) for m in self.members], axis=1).mean(axis=1, skipna=False)


def train_ensemble(spec, train, features, tickers, seeds) -> Ensemble:
    return Ensemble(Parallel(n_jobs=min(JOBS, len(seeds)))(
        delayed(train_net)(spec, train, features, tickers, s) for s in seeds))


def _train_and_score(spec, train, valid, features, tickers, seed) -> pd.Series:
    torch.set_num_threads(1)
    return train_net(spec, train, features, tickers, seed).predict(valid)


# ---------------------------------------------------------------------------------------------
# Architecture search on the development period
# ---------------------------------------------------------------------------------------------
SEARCH = [
    NetSpec("MLP", (16,), 0.2), NetSpec("MLP", (16,), 0.5),
    NetSpec("MLP", (32, 16), 0.2), NetSpec("MLP", (32, 16), 0.5),
    NetSpec("LSTM", (16,), 0.3, seq_len=20), NetSpec("LSTM", (16,), 0.3, seq_len=40), NetSpec("LSTM", (16,), 0.3, seq_len=60),
    NetSpec("GRU", (16,), 0.3, seq_len=20), NetSpec("GRU", (16,), 0.3, seq_len=40), NetSpec("GRU", (16,), 0.3, seq_len=60),
]


def search(cfg: Config, dev: pd.DataFrame, folds: list[Fold], features: list[str], seeds=(0, 1, 2)) -> tuple[pd.DataFrame, dict]:
    """Walk-forward comparison. Sequence models are ranked on the sessions that all of them can score."""
    longest = max(s.seq_len for s in SEARCH)
    jobs = [(spec, k, cfg.seed + s) for spec in SEARCH for k in range(len(folds)) for s in seeds]
    scored = Parallel(n_jobs=JOBS)(
        delayed(_train_and_score)(spec, dev.iloc[folds[k].train], dev.iloc[folds[k].valid], features, cfg.tickers, s)
        for spec, k, s in jobs)
    rows, oof = [], {}
    for spec in SEARCH:
        preds, own, common = [], [], []
        for k, fold in enumerate(folds):
            valid = dev.iloc[fold.valid]
            p = pd.concat([r for r, j in zip(scored, jobs) if j[0] == spec and j[1] == k], axis=1).mean(axis=1, skipna=False)
            y, ok = valid["target"].to_numpy(), p.notna().to_numpy()
            late = valid["Date"].rank(method="dense").to_numpy() >= longest
            own.append(auc(y[ok], p.to_numpy()[ok]))
            common.append(auc(y[ok & late], p.to_numpy()[ok & late]))
            preds.append(p)
        oof[spec] = pd.concat(preds)
        rows.append({"network": spec.label, "kind": spec.kind, "cv_auc_all_sessions": np.mean(own),
                     "cv_auc_sd": np.std(own, ddof=1), "cv_auc_common_sessions": np.mean(common),
                     "parameters": sum(p.numel() for p in Net(spec, len(features), len(cfg.tickers)).parameters())})
    return pd.DataFrame(rows), oof


def run(cfg: Config, dev: pd.DataFrame, folds: list[Fold], features: list[str]) -> dict:
    """Phase E on development data only: choose one MLP and one recurrent network."""
    table, oof = search(cfg, dev, folds, features)
    cfg.save_table(table, "e_network_search", index=False)
    mlp = SEARCH[table[table["kind"] == "MLP"]["cv_auc_all_sessions"].idxmax()]
    rnn = SEARCH[table[table["kind"] != "MLP"]["cv_auc_common_sessions"].idxmax()]
    return {"search": table, "mlp": mlp, "rnn": rnn, "oof": {"MLP": oof[mlp], rnn.kind: oof[rnn]},
            "specs": {"MLP": asdict(mlp), rnn.kind: asdict(rnn)}}
