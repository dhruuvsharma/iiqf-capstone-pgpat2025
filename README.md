# From Indicators to Allocation

**IIQF Capstone Project, PGPAT 2025 Batch II. Dhruv Sharma.**

One repeatable process that takes six years of daily data for ten NSE stocks and answers five questions: will the market rise next session, which indicators matter, what do forecasts say about return and risk, how should capital be spread, and which stocks suit which investor.

- **Guide, how it works and how to use it:** [`reports/Project_Guide.pdf`](reports/Project_Guide.pdf)
- **Report:** [`reports/Capstone_Report.pdf`](reports/Capstone_Report.pdf) ([Word](reports/Capstone_Report.docx))
- **Notebook, executed:** [`notebooks/Capstone.ipynb`](notebooks/Capstone.ipynb)
- **In the submission ZIP**, the guide and the report are in the top folder, and the separate chart files are left out to save space. `python -m capstone run` draws them again.
- **Brief:** nine phases, A to I. All are covered, including the optional agent workflow.

## What it found

Models were chosen on data up to May 2025. The 18 months from June 2025 to November 2026 were used only for scoring.

| Question | Answer |
|---|---|
| 1. Up or down next session? | Close to even. The chosen model's test ROC-AUC is 0.526 (95% interval 0.505 to 0.545), where 0.5 is chance. On six other stocks it is 0.490: no edge. |
| 2. Which indicators matter? | NIFTY moves carry over a little, single-stock moves partly reverse, and a high India VIX lowers P(UP). |
| 3. Return and risk forecasts? | Nothing beats a zero forecast for returns. Volatility can be forecast better than with a rolling average. Both results repeat on six other stocks. |
| 4. How to spread capital? | Equal weight is a sensible default. The model-informed portfolio did best in the test (Sharpe 0.09 against -0.05), but the gap is within noise and reversed on six other stocks. |
| 5. Which stocks for whom? | The engine ranks stocks for conservative, balanced and growth investors, gives a reason for each, and holds cash to respect a drawdown limit. |

Trading the daily signal would have **lost 7.3% a year after costs**, against a 1.5% gain from holding all ten stocks. That negative result is the most useful one here.

## Run it

Tested with Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
python -m capstone run          # phases A to H and all figures, about ten minutes
```

The saved Yahoo Finance snapshot and a fixed seed make the results repeatable. On the same machine, repeated runs gave identical tables.

| Command | What it does |
|---|---|
| `python -m capstone run --refresh` | Downloads the data again instead of using the snapshot |
| `python -m capstone recommend --profile balanced --horizon 6 --max-drawdown 20` | Recommendation for one investor |
| `python -m capstone recommend --profile growth --universe RELIANCE,LT,NTPC,INFY` | The same for a chosen set of stocks |
| `python -m capstone agents --interactive` | Runs the phases as agents and stops at three human gates |
| `python -m capstone other-stocks` | Repeats phases A to G on six other stocks, about six minutes |
| `python -m capstone approve --name "Your Name"` | Signs and releases the draft recommendation |
| `python -m capstone report`, `guide` | Rebuild the Word report or the guide |
| `pytest` | Runs the tests |

`recommend`, `figures`, `report` and `guide` need a completed `run` or `agents` first.

## Where things are

| Path | Content |
|---|---|
| `config.yaml` | Every assumption: universe, dates, costs, limits, score weights |
| `src/capstone/data.py` | Phase A: download, checks, cleaning |
| `src/capstone/indicators.py`, `splits.py` | Phase B: indicators, target, chronological splits |
| `src/capstone/models.py`, `evaluate.py` | Phase C: classifiers, metrics, after-cost test |
| `src/capstone/explain.py` | Phase D: permutation importance, SHAP, L1, RFE, compact set |
| `src/capstone/neural.py` | Phase E: MLP, LSTM, GRU |
| `src/capstone/final_test.py` | Seals the specification, then scores the test period |
| `src/capstone/forecast.py` | Phase F: ARIMA, SARIMAX, HAR, GARCH, GJR-GARCH, GRU |
| `src/capstone/portfolio.py` | Phase G: five strategies, back-test, sensitivity |
| `src/capstone/recommend.py` | Phase H: recommendation engine |
| `src/capstone/replication.py`, `config_other_stocks.yaml` | Robustness check on six other stocks |
| `src/capstone/agents.py` | Phase I: seven agents, supervisor, human gates |
| `outputs/tables`, `outputs/figures` | Every result. The first letter of a file is its phase; `t_` is the final test, `r_` the check on other stocks |
| `outputs/agents/supervisor_report.md` | The recorded agent run, with warnings and gate decisions |
| `data/raw` | The Yahoo Finance snapshot |
| `tests` | Look-ahead, data, indicator, forecast, portfolio, engine and agent tests |

## How look-ahead is prevented

- Features for day *t* use data up to the close of *t*. The target is the move to the close of *t*+1.
- Tests delete the future and confirm that no feature, forecast or portfolio weight changes.
- Splits are by date, with training rows dropped when their outcome falls in the next block.
- Scaling, imputation and encoding are fitted inside a scikit-learn pipeline on training rows only.
- The models, settings and indicators are written to `frozen_specification.json` with a fingerprint before the test period is scored.

## Data note

The prices in `data/raw` come from Yahoo Finance and are included only so that this coursework can be checked. They are Yahoo's data, not covered by any permission from this project. For any other use, download them yourself with `--refresh` and follow Yahoo's terms.

## Disclaimer

Research prototype, not personalised financial advice. Forecasts are uncertain and past results do not guarantee future ones. Users must independently assess whether any investment is suitable for them.
