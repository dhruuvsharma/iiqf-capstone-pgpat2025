import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from capstone import data, indicators  # noqa: E402
from capstone.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def frames(cfg):
    return data.download(cfg)


@pytest.fixture(scope="session")
def cleaned(cfg, frames):
    stocks, removed = data.clean(cfg, frames)
    bench = data.clean_benchmarks(cfg, frames, stocks[cfg.tickers[0]].index)
    return stocks, removed, bench


@pytest.fixture(scope="session")
def dataset(cfg, cleaned):
    stocks, _, bench = cleaned
    return indicators.build_dataset(cfg, stocks, bench)
