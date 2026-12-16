"""Loads config.yaml and owns every path in the project."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Config:
    raw: dict
    root: Path = ROOT
    data_raw: Path = field(init=False)
    data_processed: Path = field(init=False)
    tables: Path = field(init=False)
    figures: Path = field(init=False)
    models: Path = field(init=False)
    reports: Path = field(init=False)

    def __post_init__(self) -> None:
        # CAPSTONE_OUT redirects the results, so a trial run cannot overwrite the recorded one.
        default = "outputs"
        name = self.raw.get("output_dir", default)
        out = Path(os.environ.get("CAPSTONE_OUT", self.root / name))
        self.data_raw = self.root / "data" / "raw"
        self.data_processed = self.root / "data" / "processed" if name == default else out / "processed"
        self.tables = out / "tables"
        self.figures = out / "figures"
        self.models = out / "models"
        self.reports = self.root / "reports"
        for p in (self.data_raw, self.data_processed, self.tables, self.figures, self.models, self.reports):
            p.mkdir(parents=True, exist_ok=True)

    def __getitem__(self, key: str):
        return self.raw[key]

    @property
    def tickers(self) -> list[str]:
        return list(self.raw["universe"]["tickers"])

    @property
    def start(self) -> pd.Timestamp:
        return pd.Timestamp(self.raw["window"]["start"])

    @property
    def end(self) -> pd.Timestamp:
        return pd.Timestamp(self.raw["window"]["end"])

    @property
    def first_validation(self) -> pd.Timestamp:
        return pd.Timestamp(self.raw["splits"]["first_validation"])

    @property
    def test_start(self) -> pd.Timestamp:
        return pd.Timestamp(self.raw["splits"]["test_start"])

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def cost_per_side(self) -> float:
        c = self.raw["costs"]
        return (c["statutory_bps"] + c["slippage_bps"]) / 1e4

    def label(self, ticker: str) -> str:
        return ticker.replace(".NS", "")

    # -- small persistence helpers so every phase writes results the same way -------------
    def save_table(self, df: pd.DataFrame, name: str, index: bool = True) -> pd.DataFrame:
        df.to_csv(self.tables / f"{name}.csv", index=index, float_format="%.6g", lineterminator="\n")
        return df

    def load_table(self, name: str, **kw) -> pd.DataFrame:
        return pd.read_csv(self.tables / f"{name}.csv", **kw)

    def save_json(self, obj, name: str) -> None:
        (self.tables / f"{name}.json").write_text(json.dumps(obj, indent=2, default=_plain), encoding="utf-8", newline="\n")

    def load_json(self, name: str):
        return json.loads((self.tables / f"{name}.json").read_text(encoding="utf-8"))


def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp, pd.Timedelta)):
        return str(o.date()) if isinstance(o, pd.Timestamp) else str(o)
    return str(o)


def load_config(path: Path | None = None) -> Config:
    """Read a settings file. One that says ``extends`` only lists what differs from its parent."""
    path = path or ROOT / "config.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "extends" in raw:
        base = yaml.safe_load((path.parent / raw.pop("extends")).read_text(encoding="utf-8"))
        for key, value in raw.items():
            base[key] = {**base.get(key, {}), **value} if isinstance(value, dict) else value
        raw = base
    return Config(raw)
