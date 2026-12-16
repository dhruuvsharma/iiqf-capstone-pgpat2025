# Recommendation: conservative investor

Horizon 12 months, maximum acceptable drawdown 15%, universe of 10 stocks.  
Data as of 2026-11-30. Model: XGBoost (compact), recipe 85eb10b90581d560, trained through 2026-11-27.

| Rank | Stock | Decision | Weight | Score | P(UP) next session | Forecast volatility | One-year drawdown |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | Larsen & Toubro | Include | 9.0% | 81 | 51.3% | 22.1% | -24.3% |
| 2 | Bharti Airtel | Include | 8.5% | 71 | 50.0% | 24.9% | -18.8% |
| 3 | Sun Pharmaceutical | Include | 7.3% | 62 | 51.0% | 25.3% | -13.2% |
| 4 | NTPC | Include | 7.2% | 59 | 53.2% | 24.8% | -26.6% |
| 5 | Reliance Industries | Include | 6.8% | 56 | 53.5% | 25.0% | -26.9% |
| 6 | Hindustan Unilever | Include | 6.2% | 51 | 46.7% | 24.7% | -26.0% |
| 7 | Tata Steel | Watchlist | 0.0% | 46 | 60.1% | 28.0% | -26.5% |
| 8 | HDFC Bank | Excluded | 0.0% | 34 | 48.1% | 25.6% | -31.5% |
| 9 | Maruti Suzuki | Excluded | 0.0% | 23 | 48.6% | 25.7% | -34.8% |
| 10 | Infosys | Excluded | 0.0% | 17 | 50.1% | 28.9% | -40.4% |

Cash: 55.0%

## Risk summary

- Forecast portfolio volatility, cash included: 6.9% a year
- Simulated worst fall over the horizon: 7.2% on a typical path, 13.8% on a bad one (95th percentile), against a limit of 15%

## Why

- **Larsen & Toubro**: Score 81/100. Helped by lower forecast volatility and a smaller one-year fall than most of the universe. Flag: on its own it fell 24.3% from its one-year peak, more than the 15% set for the portfolio. Next-session model drivers: px_to_sma50 (down), open_to_close (down), vix (up).
- **Bharti Airtel**: Score 71/100. Helped by a smaller one-year fall and lower forecast volatility than most of the universe. Held back by a lower P(UP). Flag: on its own it fell 18.8% from its one-year peak, more than the 15% set for the portfolio. Next-session model drivers: px_to_sma50 (down), open_to_close (down), vix (up).
- **Sun Pharmaceutical**: Score 62/100. Helped by a smaller one-year fall and stronger momentum than most of the universe. Held back by lower traded value. Next-session model drivers: px_to_sma50 (down), open_to_close (down), vix (up).
- **NTPC**: Score 59/100. Helped by lower forecast volatility and a higher P(UP) than most of the universe. Held back by lower traded value. Flag: on its own it fell 26.6% from its one-year peak, more than the 15% set for the portfolio. Next-session model drivers: open_to_close (down), vix (up), nifty_ret1 (up).
- **Reliance Industries**: Score 56/100. Helped by higher traded value and a higher P(UP) than most of the universe. Held back by a deeper one-year fall and a lower forecast return. Flag: on its own it fell 26.9% from its one-year peak, more than the 15% set for the portfolio. Next-session model drivers: px_to_sma50 (down), vix (up), open_to_close (up).
- **Hindustan Unilever**: Score 51/100. Helped by lower forecast volatility and a smaller one-year fall than most of the universe. Held back by lower traded value and a lower P(UP). Flag: on its own it fell 26.0% from its one-year peak, more than the 15% set for the portfolio; the classifier leans DOWN for the next session (P(UP) 46.7%). Next-session model drivers: px_to_sma50 (down), open_to_close (down), roc10 (down).
- **Tata Steel**: Score 46/100. Helped by stronger momentum and a higher P(UP) than most of the universe. Held back by higher forecast volatility and lower traded value. Passed every filter but ranked outside the top 6. Flag: on its own it fell 26.5% from its one-year peak, more than the 15% set for the portfolio. Next-session model drivers: roc10 (up), vix (up), nifty_ret5 (up).
- **HDFC Bank**: Excluded: fell 31.5% from its one-year peak, beyond the 30% cap for a single stock. Next-session model drivers: px_to_sma50 (down), open_to_close (down), roc10 (down).
- **Maruti Suzuki**: Excluded: fell 34.8% from its one-year peak, beyond the 30% cap for a single stock. Next-session model drivers: px_to_sma50 (down), roc10 (down), vix (up).
- **Infosys**: Excluded: forecast volatility 28.9% is above the 28% cap; fell 40.4% from its one-year peak, beyond the 30% cap for a single stock. Next-session model drivers: px_to_sma50 (down), open_to_close (down), vix (up).

Score weights: low volatility 35%, shallow drawdown 25%, liquidity 15%, momentum 10%, up probability 10%, forecast return 5%.

_Research prototype, not personalised financial advice. Forecasts are uncertain and past results do not guarantee future ones. Users must independently assess whether any investment is suitable for them._
