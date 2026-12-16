"""Chronological splits. Nothing in this project is ever shuffled across time.

Development period: warm-up end to the session before ``test_start``.
Test period: ``test_start`` to the end of the window, scored once after the specification is frozen.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config


@dataclass(frozen=True)
class Fold:
    name: str
    train: np.ndarray  # positional row numbers into the dataset
    valid: np.ndarray
    train_end: pd.Timestamp
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp


def development(cfg: Config, ds: pd.DataFrame) -> pd.DataFrame:
    """Rows whose OUTCOME is known before the test period opens (a one-session purge)."""
    return ds[(ds["fwd_date"] < cfg.test_start) & ds["target"].notna()].reset_index(drop=True)


def test(cfg: Config, ds: pd.DataFrame) -> pd.DataFrame:
    return ds[(ds["Date"] >= cfg.test_start) & ds["target"].notna()].reset_index(drop=True)


def walk_forward(cfg: Config, dev: pd.DataFrame) -> list[Fold]:
    """Expanding-window folds by DATE, so all ten stocks of one session stay on the same side."""
    dates = pd.DatetimeIndex(np.sort(dev["Date"].unique()))
    blocks = np.array_split(dates[dates >= cfg.first_validation], cfg["splits"]["validation_folds"])
    folds = []
    for i, b in enumerate(blocks, 1):
        train = np.flatnonzero((dev["fwd_date"] < b[0]).to_numpy())  # purged: outcome already known
        valid = np.flatnonzero(dev["Date"].isin(b).to_numpy())
        folds.append(Fold(f"fold {i}", train, valid, dev["Date"].iloc[train].max(), b[0], b[-1]))
    return folds


def as_cv(folds: list[Fold]) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(f.train, f.valid) for f in folds]


def describe(cfg: Config, ds: pd.DataFrame) -> pd.DataFrame:
    dev, tst = development(cfg, ds), test(cfg, ds)
    rows = []
    for f in walk_forward(cfg, dev):
        rows.append({"split": f.name, "train_start": dev["Date"].min().date(), "train_end": f.train_end.date(),
                     "score_start": f.valid_start.date(), "score_end": f.valid_end.date(),
                     "train_rows": len(f.train), "score_rows": len(f.valid),
                     "up_share": dev["target"].iloc[f.valid].mean()})
    rows.append({"split": "final test", "train_start": dev["Date"].min().date(), "train_end": dev["Date"].max().date(),
                 "score_start": tst["Date"].min().date(), "score_end": tst["Date"].max().date(),
                 "train_rows": len(dev), "score_rows": len(tst), "up_share": tst["target"].mean()})
    return pd.DataFrame(rows)
