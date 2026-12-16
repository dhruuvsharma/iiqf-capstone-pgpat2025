# Recommendation: balanced investor

Horizon 6 months, maximum acceptable drawdown 20%, universe of 10 stocks.  
Data as of 2026-11-30. Model: XGBoost (compact), recipe 85eb10b90581d560, trained through 2026-11-27.

| Rank | Stock | Decision | Weight | Score | P(UP) next session | Forecast volatility | One-year drawdown |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | Bharti Airtel | Include | 21.9% | 77 | 50.0% | 24.9% | -18.8% |
| 2 | Larsen & Toubro | Include | 22.5% | 75 | 51.3% | 22.1% | -24.3% |
| 3 | Reliance Industries | Include | 16.8% | 59 | 53.5% | 25.0% | -26.9% |
| 4 | Sun Pharmaceutical | Include | 15.0% | 54 | 51.0% | 25.3% | -13.2% |
| 5 | HDFC Bank | Include | 13.8% | 50 | 48.1% | 25.6% | -31.5% |
| 6 | NTPC | Watchlist | 0.0% | 47 | 53.2% | 24.8% | -26.6% |
| 7 | Maruti Suzuki | Watchlist | 0.0% | 40 | 48.6% | 25.7% | -34.8% |
| 8 | Tata Steel | Watchlist | 0.0% | 38 | 60.1% | 28.0% | -26.5% |
| 9 | Hindustan Unilever | Watchlist | 0.0% | 35 | 46.7% | 24.7% | -26.0% |
| 10 | Infosys | Excluded | 0.0% | 25 | 50.1% | 28.9% | -40.4% |

Cash: 10.0%

## Risk summary

- Forecast portfolio volatility, cash included: 14.6% a year
- Simulated worst fall over the horizon: 10.4% on a typical path, 19.9% on a bad one (95th percentile), against a limit of 20%

## Why

- **Bharti Airtel**: Score 77/100. Helped by stronger momentum and a smaller one-year fall than most of the universe. Held back by a lower P(UP). Next-session model drivers: px_to_sma50 (down), open_to_close (down), vix (up).
- **Larsen & Toubro**: Score 75/100. Helped by lower forecast volatility and stronger momentum than most of the universe. Flag: on its own it fell 24.3% from its one-year peak, more than the 20% set for the portfolio. Next-session model drivers: px_to_sma50 (down), open_to_close (down), vix (up).
- **Reliance Industries**: Score 59/100. Helped by a higher P(UP) and higher traded value than most of the universe. Held back by a deeper one-year fall and a lower forecast return. Flag: on its own it fell 26.9% from its one-year peak, more than the 20% set for the portfolio. Next-session model drivers: px_to_sma50 (down), vix (up), open_to_close (up).
- **Sun Pharmaceutical**: Score 54/100. Helped by a smaller one-year fall and a higher forecast return than most of the universe. Held back by lower traded value. Next-session model drivers: px_to_sma50 (down), open_to_close (down), vix (up).
- **HDFC Bank**: Score 50/100. Helped by stronger momentum and higher traded value than most of the universe. Held back by a lower P(UP) and a deeper one-year fall. Flag: on its own it fell 31.5% from its one-year peak, more than the 20% set for the portfolio. Next-session model drivers: px_to_sma50 (down), open_to_close (down), roc10 (down).
- **NTPC**: Score 47/100. Helped by lower forecast volatility and a higher forecast return than most of the universe. Held back by weaker momentum and lower traded value. Passed every filter but ranked outside the top 5. Flag: on its own it fell 26.6% from its one-year peak, more than the 20% set for the portfolio. Next-session model drivers: open_to_close (down), vix (up), nifty_ret1 (up).
- **Maruti Suzuki**: Score 40/100. Helped by stronger momentum than most of the universe. Held back by higher forecast volatility and a deeper one-year fall. Passed every filter but ranked outside the top 5. Flag: on its own it fell 34.8% from its one-year peak, more than the 20% set for the portfolio. Next-session model drivers: px_to_sma50 (down), roc10 (down), vix (up).
- **Tata Steel**: Score 38/100. Helped by a higher P(UP) than most of the universe. Held back by weaker momentum and higher forecast volatility. Passed every filter but ranked outside the top 5. Flag: on its own it fell 26.5% from its one-year peak, more than the 20% set for the portfolio. Next-session model drivers: roc10 (up), vix (up), nifty_ret5 (up).
- **Hindustan Unilever**: Score 35/100. Helped by lower forecast volatility and a smaller one-year fall than most of the universe. Held back by a lower P(UP) and weaker momentum. Passed every filter but ranked outside the top 5. Flag: on its own it fell 26.0% from its one-year peak, more than the 20% set for the portfolio; the classifier leans DOWN for the next session (P(UP) 46.7%). Next-session model drivers: px_to_sma50 (down), open_to_close (down), roc10 (down).
- **Infosys**: Excluded: fell 40.4% from its one-year peak, beyond the 35% cap for a single stock. Next-session model drivers: px_to_sma50 (down), open_to_close (down), vix (up).

Score weights: low volatility 22%, shallow drawdown 15%, liquidity 13%, momentum 25%, up probability 15%, forecast return 10%.

_Research prototype, not personalised financial advice. Forecasts are uncertain and past results do not guarantee future ones. Users must independently assess whether any investment is suitable for them._
