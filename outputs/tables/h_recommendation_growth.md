# Recommendation: growth investor

Horizon 3 months, maximum acceptable drawdown 30%, universe of 10 stocks.  
Data as of 2026-11-30. Model: XGBoost (compact), recipe 85eb10b90581d560, trained through 2026-11-27.

| Rank | Stock | Decision | Weight | Score | P(UP) next session | Forecast volatility | One-year drawdown |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | Bharti Airtel | Include | 26.4% | 76 | 50.0% | 24.9% | -18.8% |
| 2 | Reliance Industries | Include | 24.8% | 71 | 53.5% | 25.0% | -26.9% |
| 3 | Larsen & Toubro | Include | 27.3% | 69 | 51.3% | 22.1% | -24.3% |
| 4 | HDFC Bank | Include | 21.5% | 63 | 48.1% | 25.6% | -31.5% |
| 5 | NTPC | Watchlist | 0.0% | 43 | 53.2% | 24.8% | -26.6% |
| 6 | Maruti Suzuki | Watchlist | 0.0% | 42 | 48.6% | 25.7% | -34.8% |
| 7 | Sun Pharmaceutical | Watchlist | 0.0% | 41 | 51.0% | 25.3% | -13.2% |
| 8 | Tata Steel | Watchlist | 0.0% | 35 | 60.1% | 28.0% | -26.5% |
| 9 | Infosys | Watchlist | 0.0% | 32 | 50.1% | 28.9% | -40.4% |
| 10 | Hindustan Unilever | Watchlist | 0.0% | 28 | 46.7% | 24.7% | -26.0% |

Cash: 0.0%

## Risk summary

- Forecast portfolio volatility, cash included: 17.4% a year
- Simulated worst fall over the horizon: 8.6% on a typical path, 16.9% on a bad one (95th percentile), against a limit of 30%

## Why

- **Bharti Airtel**: Score 76/100. Helped by stronger momentum and a higher forecast return than most of the universe. Held back by a lower P(UP). Next-session model drivers: px_to_sma50 (down), open_to_close (down), vix (up).
- **Reliance Industries**: Score 71/100. Helped by stronger momentum and a higher P(UP) than most of the universe. Held back by a lower forecast return and a deeper one-year fall. Next-session model drivers: px_to_sma50 (down), vix (up), open_to_close (up).
- **Larsen & Toubro**: Score 69/100. Helped by stronger momentum and a higher forecast return than most of the universe. Next-session model drivers: px_to_sma50 (down), open_to_close (down), vix (up).
- **HDFC Bank**: Score 63/100. Helped by stronger momentum and higher traded value than most of the universe. Held back by a lower P(UP) and a lower forecast return. Flag: on its own it fell 31.5% from its one-year peak, more than the 30% set for the portfolio. Next-session model drivers: px_to_sma50 (down), open_to_close (down), roc10 (down).
- **NTPC**: Score 43/100. Helped by a higher forecast return and a higher P(UP) than most of the universe. Held back by weaker momentum and lower traded value. Passed every filter but ranked outside the top 4. Next-session model drivers: open_to_close (down), vix (up), nifty_ret1 (up).
- **Maruti Suzuki**: Score 42/100. Held back by a lower P(UP) and a deeper one-year fall. Passed every filter but ranked outside the top 4. Flag: on its own it fell 34.8% from its one-year peak, more than the 30% set for the portfolio. Next-session model drivers: px_to_sma50 (down), roc10 (down), vix (up).
- **Sun Pharmaceutical**: Score 41/100. Helped by a higher forecast return and a smaller one-year fall than most of the universe. Held back by weaker momentum and lower traded value. Passed every filter but ranked outside the top 4. Next-session model drivers: px_to_sma50 (down), open_to_close (down), vix (up).
- **Tata Steel**: Score 35/100. Helped by a higher P(UP) than most of the universe. Held back by weaker momentum and higher forecast volatility. Passed every filter but ranked outside the top 4. Next-session model drivers: roc10 (up), vix (up), nifty_ret5 (up).
- **Infosys**: Score 32/100. Helped by higher traded value than most of the universe. Held back by weaker momentum and a lower forecast return. Passed every filter but ranked outside the top 4. Flag: on its own it fell 40.4% from its one-year peak, more than the 30% set for the portfolio. Next-session model drivers: px_to_sma50 (down), open_to_close (down), vix (up).
- **Hindustan Unilever**: Score 28/100. Helped by lower forecast volatility and a smaller one-year fall than most of the universe. Held back by a lower P(UP) and a lower forecast return. Passed every filter but ranked outside the top 4. Flag: the classifier leans DOWN for the next session (P(UP) 46.7%). Next-session model drivers: px_to_sma50 (down), open_to_close (down), roc10 (down).

Score weights: low volatility 5%, shallow drawdown 5%, liquidity 10%, momentum 45%, up probability 20%, forecast return 15%.

_Research prototype, not personalised financial advice. Forecasts are uncertain and past results do not guarantee future ones. Users must independently assess whether any investment is suitable for them._
