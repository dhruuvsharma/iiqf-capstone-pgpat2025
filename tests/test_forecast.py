import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from capstone import forecast


def test_cumulative_forecast_matches_statsmodels(cleaned):
    r = (cleaned[0]["LT.NS"]["log_return"].dropna() * 100).to_numpy()[:700]
    for order in ((2, 0, 1), (0, 0, 0), (0, 0, 2)):
        fit = SARIMAX(r[:600], order=order, trend="c").fit(disp=False)
        full = SARIMAX(r, order=order, trend="c").filter(fit.params)
        ours = forecast.cumulative_forecast(full, 600, 605, 21)
        theirs = [SARIMAX(r[:k], order=order, trend="c").filter(fit.params).forecast(21).sum() for k in range(600, 605)]
        np.testing.assert_allclose(ours, theirs, rtol=1e-6)


def test_future_volatility_is_dated_at_its_origin():
    r = pd.Series(np.arange(1.0, 41.0))
    v = forecast.future_realised_vol(r, 21)
    assert np.isclose(v.iloc[3], np.sqrt((r.iloc[4:25] ** 2).sum() * 252 / 21))
    assert v.iloc[-21:].isna().all()


def test_one_step_forecast_ignores_the_future(cleaned):
    """Same parameters, later data changed: earlier one-step forecasts must not move."""
    r = (cleaned[0]["INFY.NS"]["log_return"].dropna() * 100).to_numpy()[:700]
    fit = SARIMAX(r[:600], order=(1, 0, 1), trend="c").fit(disp=False)
    a = SARIMAX(r, order=(1, 0, 1), trend="c").filter(fit.params).get_prediction(600, 650).predicted_mean
    shocked = r.copy()
    shocked[651:] = 25.0
    b = SARIMAX(shocked, order=(1, 0, 1), trend="c").filter(fit.params).get_prediction(600, 650).predicted_mean
    np.testing.assert_allclose(a, b)


def test_diebold_mariano_sign():
    rng = np.random.default_rng(0)
    good, bad = pd.Series(rng.random(500)), pd.Series(rng.random(500) + 0.5)
    stat, p = forecast.diebold_mariano(good, bad, 5)
    assert stat < -5 and p < 0.01
