# Supervisor report

**Status: DRAFT, PENDING HUMAN REVIEW**  
Prepared 2026-12-16 10:08. Data as of 2026-11-30.

## Agents

| Agent | Task | Status | Seconds | Result |
|---|---|---|---:|---|
| Data Acquisition Agent | download, check and clean | WARN | 0.3 | 10 stocks, 14800 clean rows, 2 sessions removed |
| Indicator Engineering Agent | build features and splits | OK | 0.9 | 35 features, 12810 rows after a 1990-row warm-up |
| Market Prediction Agent | compare classifiers on development data | OK | 32.9 | best of 7 models is XGBoost, walk-forward ROC-AUC 0.532 |
| Explainability Agent | rank indicators and pick the compact set | OK | 29.7 | 8 indicators kept: nifty_ret5, roc10, open_to_close, px_to_sma50, vix, gap, nifty_ret1, mdd60 |
| Market Prediction Agent | choose networks and seal the specification | WARN | 200.0 | 10 networks tried, best walk-forward ROC-AUC 0.521 |
| Market Prediction Agent | score the sealed specification on the test period | WARN | 40.3 | XGBoost (compact): test ROC-AUC 0.526 (95% interval 0.505 to 0.545) |
| Forecasting Agent | forecast returns and volatility | WARN | 162.5 | volatility model GRU; latest forecasts 22% to 29% a year |
| Portfolio Agent | allocate and back-test | OK | 28.6 | 5 strategies, 42 rebalances |
| Recommendation Agent | rank stocks for three investor profiles | WARN | 2.3 | conservative: 6 stocks, 55% cash; balanced: 5 stocks, 10% cash; growth: 4 stocks, 0% cash |

## What the reviewer should weigh

- **Data Acquisition Agent, no feed failures:** 1 session(s) where NSE traded but Yahoo had no bar
- **Market Prediction Agent, improves on the conventional model:** network 0.521 against 0.532
- **Market Prediction Agent, profitable after costs:** net -7.3% a year against 1.5% for holding
- **Forecasting Agent, return forecast beats zero:** ARIMA and SARIMAX against a forecast of zero
- **Recommendation Agent, score has ranked stocks usefully:** balanced IC +0.06, conservative IC +0.02, growth IC -0.01

## Human gates

| Gate | Decision | By | At |
|---|---|---|---|
| Accept the data | not reviewed (unattended run) | nobody | 2026-12-16 09:59 |
| Open the test period | not reviewed (unattended run) | nobody | 2026-12-16 10:04 |
| Release the recommendation | not reviewed (unattended run) | nobody | 2026-12-16 10:08 |

## Every check

| Agent | Check | Level | Detail |
|---|---|---|---|
| Data Acquisition Agent | approved tickers only | OK | RELIANCE, HDFCBANK, INFY, HINDUNILVR, LT, SUNPHARMA, BHARTIARTL, MARUTI, NTPC, TATASTEEL |
| Data Acquisition Agent | full six-year coverage | OK | most sessions missing for one stock: 0 |
| Data Acquisition Agent | no duplicates or broken bars | OK | duplicate dates, inconsistent bars, non-positive prices |
| Data Acquisition Agent | data reach the end date | OK | last session 2026-11-30 |
| Data Acquisition Agent | no feed failures | WARN | 1 session(s) where NSE traded but Yahoo had no bar |
| Indicator Engineering Agent | no blanks or infinities | OK | all features finite |
| Indicator Engineering Agent | outcome is later than the features | OK | target date after feature date on every row |
| Indicator Engineering Agent | development ends before the test | OK | 2025-05-30 < 2025-06-02 |
| Indicator Engineering Agent | every feature is documented | OK | formula, look-back and intuition recorded |
| Market Prediction Agent | beats a coin toss in validation | OK | 0.532 |
| Market Prediction Agent | not suspiciously good | OK | an AUC above 0.60 on next-day direction would point to leakage |
| Explainability Agent | one indicator per correlated group | OK | no two selected indicators share a cluster |
| Explainability Agent | ranking is stable over time | OK | mean rank correlation between folds 0.70 |
| Explainability Agent | no causal language | OK | explanations describe association only |
| Market Prediction Agent | improves on the conventional model | WARN | network 0.521 against 0.532 |
| Market Prediction Agent | sealed specification was used | OK | fingerprint 85eb10b90581d560 |
| Market Prediction Agent | probabilities are valid | OK | range 0.311 to 0.690 |
| Market Prediction Agent | skill is distinguishable from chance | OK | lower end of the interval against 0.5 |
| Market Prediction Agent | profitable after costs | WARN | net -7.3% a year against 1.5% for holding |
| Forecasting Agent | forecasts exist for the as-of date | OK | 10 stocks at 2026-11-30 |
| Forecasting Agent | volatility in a sane range | OK | between 5% and 100% a year |
| Forecasting Agent | interval coverage is honest | OK | 95% interval held 95.1% of test returns |
| Forecasting Agent | return forecast beats zero | WARN | ARIMA and SARIMAX against a forecast of zero |
| Forecasting Agent | volatility models agree | OK | largest gap to GARCH 27% (TATASTEEL) |
| Portfolio Agent | weights sum to one | OK | every strategy, every date |
| Portfolio Agent | long-only and capped | OK | between 0 and 20% |
| Portfolio Agent | trades follow decisions | OK | executed at least one session later |
| Portfolio Agent | costs were charged | OK | Rs 95,231 across all strategies |
| Portfolio Agent | model-informed portfolio beat equal weight | OK | test Sharpe 0.09 against -0.05 |
| Recommendation Agent | conservative: weights and cash add up | OK | 45% invested, largest position 9% |
| Recommendation Agent | conservative: excluded stocks get nothing | OK | 3 excluded |
| Recommendation Agent | conservative: simulated drawdown inside the limit | OK | 13.8% against 15% |
| Recommendation Agent | conservative: every stock has a reason | OK | reason and disclaimer attached |
| Recommendation Agent | balanced: weights and cash add up | OK | 90% invested, largest position 22% |
| Recommendation Agent | balanced: excluded stocks get nothing | OK | 1 excluded |
| Recommendation Agent | balanced: simulated drawdown inside the limit | OK | 19.9% against 20% |
| Recommendation Agent | balanced: every stock has a reason | OK | reason and disclaimer attached |
| Recommendation Agent | growth: weights and cash add up | OK | 100% invested, largest position 27% |
| Recommendation Agent | growth: excluded stocks get nothing | OK | 0 excluded |
| Recommendation Agent | growth: simulated drawdown inside the limit | OK | 16.9% against 30% |
| Recommendation Agent | growth: every stock has a reason | OK | reason and disclaimer attached |
| Recommendation Agent | included stocks have no double-negative signal | OK | none has both a DOWN lean and a negative return forecast |
| Recommendation Agent | score has ranked stocks usefully | WARN | balanced IC +0.06, conservative IC +0.02, growth IC -0.01 |

Recommendations: `outputs/tables/h_recommendation_*.md`.

_Research prototype, not personalised financial advice. Forecasts are uncertain and past results do not guarantee future ones. Users must independently assess whether any investment is suitable for them._
