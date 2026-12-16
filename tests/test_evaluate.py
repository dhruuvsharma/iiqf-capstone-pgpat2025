import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from capstone.evaluate import auc, block_bootstrap_days, classification_metrics, signal_backtest


def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    y, p = rng.integers(0, 2, 500), rng.random(500).round(1)
    assert auc(y, p) == pytest.approx(roc_auc_score(y, p))
    assert auc(y, np.full(500, 0.3)) == pytest.approx(0.5)


def test_metrics_by_hand():
    m = classification_metrics([1, 1, 1, 0, 0], [0.9, 0.8, 0.2, 0.7, 0.1])
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 1)
    assert m["f1_up"] == pytest.approx(2 / 3) and m["recall_down"] == 0.5


def test_bootstrap_keeps_days_whole():
    dates = np.repeat(pd.date_range("2024-01-01", periods=30), 10)
    for idx in block_bootstrap_days(dates, 20, 5, 0):
        assert len(idx) == 300
        assert (np.unique(np.asarray(dates)[idx], return_counts=True)[1] % 10 == 0).all()


def test_signal_costs_are_charged_on_every_switch():
    days = pd.date_range("2024-01-01", periods=4)
    df = pd.DataFrame({"Date": days, "Ticker": "X", "fwd_return": 0.0})
    _, net = signal_backtest(df, np.array([0.9, 0.1, 0.9, 0.9]), 0.01)
    np.testing.assert_allclose(net, [-0.01, -0.01, -0.01, 0.0])
