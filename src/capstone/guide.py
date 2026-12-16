"""Builds the project guide: what this is, how it works and how to use it."""

from __future__ import annotations

from pathlib import Path

from . import plots
from . import recommend as rc
from .config import Config
from .report import REPO, Doc, _short, other_stocks, pct

NOTEBOOK = REPO.replace("https://github.com", "https://nbviewer.org/github") + "/blob/main/notebooks/Capstone.ipynb"


def build(cfg: Config, s: dict) -> Path:
    doc = Doc()
    doc.title("December 2026", "Project Guide", "What the capstone does, how it works and how to use it")
    for part in (about, results, contents, how_it_works, honesty, use_without_installing, install, commands, recommendation, agents, settings, trouble):
        part(doc, cfg, s)
    path = cfg.reports / "Project_Guide.docx"
    doc.d.save(path)
    return path


def about(doc, cfg, s):
    doc.h1("What this project is")
    doc.p("This is the final term capstone for IIQF's PGPAT 2025, Batch II. It takes six years of daily Yahoo Finance data for ten NSE stocks and answers the five questions in the brief: "
          "will the market rise in the next session, which indicators matter, what do forecasts say about return and risk, how should capital be spread, and which stocks suit which investor.")
    doc.p("It covers **all nine phases, A to I**, including the optional agent workflow. The findings are in Capstone_Report.pdf. This guide explains the project itself.")


def contents(doc, cfg, s):
    doc.h1("What is in the submission")
    rows = [
        ["Project_Guide.pdf", "This guide"],
        ["Capstone_Report.pdf", "The full report: method, results, limitations, sources"],
        ["project/notebooks/", "The executed notebook, with every chart and table inside"],
        ["project/", "The code, data snapshot, result tables and tests. The separate chart files and Word versions are only on GitHub, to keep the ZIP small"],
    ]
    doc.table(["File or folder", "What it is"], rows, [5.2, 11.4], "Contents of the ZIP file.", left=2, size=9.5)


def how_it_works(doc, cfg, s):
    doc.h1("How it works")
    doc.p("The project is one pipeline. Each phase reads what earlier phases produced and adds its own result.", keep=True)
    doc.figure(plots.workflow(cfg), "The pipeline. The top row uses data up to May 2025 only. The test period stays closed until the specification is sealed.",
               "Flow diagram: data, indicators, classifiers, explanation and networks, then seal, test, forecasts, portfolios and recommendation, with a supervisor below and three human decision points.")
    sel = s["D"]["selected"]
    rows = [
        ["A  Data", "data.py", "Downloads ten stocks, the NIFTY 50, a NIFTY ETF and India VIX. Finds and removes broken sessions. Uses Adj Close for all modelling."],
        ["B  Indicators", "indicators.py", "Calculates 35 trend, momentum, volatility, volume, risk and market features. Sets the target: UP if tomorrow's close is higher."],
        ["C  Classifiers", "models.py", "Compares eight models, from a majority-class baseline to XGBoost and LightGBM, on four expanding time folds."],
        ["D  Explanation", "explain.py", f"Ranks indicators with permutation importance, SHAP, L1 and RFE. Keeps {len(sel)} that do not repeat each other."],
        ["E  Networks", "neural.py", "Trains MLP, LSTM and GRU networks on the same indicators with early stopping."],
        ["Test", "final_test.py", "Seals the chosen models with a fingerprint, then scores June 2025 to November 2026."],
        ["F  Forecasts", "forecast.py", "Forecasts next-session return (ARIMA, SARIMAX) and one-month volatility (HAR, GARCH, GJR-GARCH, GRU)."],
        ["G  Portfolios", "portfolio.py", "Back-tests five allocation methods monthly with costs, a 20% cap per stock and no short selling."],
        ["H  Recommendation", "recommend.py", "Filters, scores and sizes stocks for an investor, and gives the reason for each decision."],
        ["I  Agents", "agents.py", "Runs the same steps as seven agents under a supervisor, with three human gates."],
    ]
    doc.table(["Phase", "Module", "What it does"], rows, [3.0, 2.6, 11.0], "The phases and where their code is (src/capstone/).", left=3)


def honesty(doc, cfg, s):
    doc.h2("How the results are kept honest")
    doc.bullets([
        "**No look-ahead.** Features for a day use data up to that day's close. Tests delete the future and confirm that nothing changes.",
        "**Splits by date.** Data are never shuffled. Scaling and encoding are learned from training rows only.",
        "**A sealed test.** Models, settings and indicators are saved with a fingerprint before the last 18 months are scored.",
        "**Real costs.** Every trade pays 17 basis points a side for taxes, charges and slippage.",
        "**Repeatable.** The data snapshot and the random seed are fixed. Repeated runs gave identical result tables.",
    ])


def use_without_installing(doc, cfg, s):
    doc.h1("How to use it")
    doc.h2("Without installing anything")
    doc.bullets([
        "Read **Capstone_Report.pdf** for the findings. Page 1 answers the five questions.",
        "Look in **project/outputs/tables** for every result as a CSV table.",
    ])
    p = doc.p("The executed notebook, with every step, table and chart, opens in a browser at ")
    doc.link(p, NOTEBOOK)
    p = doc.p("Everything is also on GitHub at ")
    doc.link(p, REPO)


def install(doc, cfg, s):
    doc.h2("Install")
    doc.p("Use **Python 3.12**, the version this was tested with. The packages need about 2 GB of disk space. Open a terminal in the project folder and run the lines for your system.", keep=True)
    doc.p("Windows (PowerShell):", keep=True)
    doc.code(["py -3.12 -m venv .venv", ".venv\\Scripts\\Activate.ps1", "pip install -r requirements.txt", "pip install -e . --no-deps"])
    doc.p("macOS or Linux:", keep=True)
    doc.code(["python3.12 -m venv .venv", "source .venv/bin/activate", "pip install -r requirements.txt", "pip install -e . --no-deps"])


def commands(doc, cfg, s):
    doc.h2("Run")
    doc.p("Start with a full run. It takes about ten minutes and needs no internet connection, because the data snapshot is included.", keep=True)
    doc.code(["python -m capstone run"])
    rows = [
        ["python -m capstone run", "All phases A to H and every figure. Run this first"],
        ["python -m capstone run --refresh", "The same with a new download from Yahoo Finance"],
        ["python -m capstone recommend ...", "A recommendation for one investor (next section)"],
        ["python -m capstone agents --interactive", "The agent workflow, stopping at each human gate"],
        ["python -m capstone other-stocks", "Repeats phases A to G on six other stocks, in about six minutes"],
        ["python -m capstone figures", "Redraws the charts from the last run"],
        ["python -m capstone report", "Rebuilds the report as a Word file"],
        ["python -m capstone guide", "Rebuilds this guide as a Word file"],
        ["pytest", "Runs the tests, in about ten seconds"],
    ]
    doc.table(["Command", "What it does"], rows, [7.6, 9.0], "Commands.", left=2, size=9.5)


def recommendation(doc, cfg, s):
    doc.h2("Ask for a recommendation")
    doc.p("Choose a profile. The other options are optional and replace the profile's defaults.", keep=True)
    doc.code(["python -m capstone recommend --profile balanced --horizon 6 --max-drawdown 20", "python -m capstone recommend --profile growth --universe RELIANCE,LT,NTPC,INFY"])
    rows = [["--profile", "conservative, balanced or growth", "Required"], ["--horizon", "Months, 1 to 36", "12, 6 or 3 by profile"],
            ["--max-drawdown", "Percent the investor can accept to lose from a peak", "15, 20 or 30 by profile"], ["--universe", "A subset of the ten stocks, separated by commas", "All ten"]]
    doc.table(["Option", "Meaning", "Default"], rows, [3.4, 8.8, 4.4], "Options for a recommendation.", left=3, size=9.5)
    rec = s["H"]["recommendations"]["balanced"]
    t = rec["table"]
    doc.p("The balanced profile with its defaults gives this result on data to 30 November 2026:", keep=True)
    rows = [[_short(cfg, i), x["decision"], pct(x["weight"]), f"{x['score']:.0f}", pct(x["p_up"]), pct(x["forecast_volatility"])] for i, x in t.iterrows()]
    doc.table(["Stock", "Decision", "Weight", "Score", "P(UP)", "Forecast volatility"], rows, [4.6, 2.8, 2.0, 1.8, 2.0, 3.0],
              f"Balanced investor. The rest, {pct(rec['risk']['cash_share'], 0)}, stays in cash.", left=2)
    doc.bullets([
        "**Include** means the stock passed every risk rule and ranked high enough to get a weight.",
        "**Watchlist** means it passed the rules but ranked too low.",
        "**Excluded** means it broke a rule. The output names the rule.",
        "**Cash** is set so that 95% of simulated paths stay inside the investor's drawdown limit.",
    ])


def agents(doc, cfg, s):
    doc.h2("Run the agents with human approval")
    doc.code(["python -m capstone agents --interactive"])
    doc.p("The run stops three times and asks a person to type **approve**: after the data checks, before the test period is opened, and before the recommendation is released. Any other answer stops the run. "
          "The supervisor's report is saved as outputs/agents/supervisor_report.md. Without --interactive the run finishes unattended, and its recommendation stays a draft until someone signs it:", keep=True)
    doc.code(["python -m capstone approve --name \"Reviewer name\""])


def settings(doc, cfg, s):
    doc.h2("Change an assumption")
    doc.p("Every assumption is in **config.yaml**. Edit the file and run the project again.", keep=True)
    rows = [
        ["universe: tickers", "Five to ten NSE stocks, with Yahoo symbols ending in .NS. New stocks are downloaded. The report's text describes the original ten"],
        ["window, splits", "The dates of the data, the validation folds and the test period"],
        ["costs", "Statutory charges and slippage, in basis points a side"],
        ["portfolio", "Starting capital, largest weight, look-back, risk-free rate"],
        ["recommendation: profiles", "Score weights and risk limits for each investor profile"],
    ]
    doc.table(["Setting", "What it controls"], rows, [5.0, 11.6], "The settings most likely to be changed.", left=2, size=9.5)
    doc.p("**Finding a result.** Files in outputs/tables and outputs/figures start with the letter of their phase: c_ for classifiers, g_ for portfolios and so on. Files that start with t_ belong to the final test, and r_ is the check on other stocks.")


def results(doc, cfg, s):
    T, perf = s["T"], s["G"]["performance"].query("segment == 'test'").set_index("strategy")
    ci, e = T["intervals"].loc[T["primary"]], T["economics"].loc[T["primary"]]
    v = s["F"]["volatility_scores"].query("segment == 'test'").set_index("model")["QLIKE"]
    ch = s["F"]["choice"]["volatility_model"]
    o = other_stocks(cfg)
    doc.h1("Main results")
    rows = [
        ["Next-session direction", f"ROC-AUC {ci['roc_auc']:.3f} (95% interval {ci['auc_low']:.3f} to {ci['auc_high']:.3f}); 0.5 is chance"],
        ["Trading that signal", f"{pct(e['net_annual_return'])} a year after costs, against {pct(e['always_long_annual_return'])} for holding all ten stocks"],
        ["Return forecasts", "No model beats a forecast of zero"],
        ["Volatility forecasts", f"{pct(1 - v[ch] / v['Rolling 21-day'], 0)} less error than a 21-day rolling average"],
        ["Portfolios", f"Best Sharpe ratio {perf.loc['Model-informed Sharpe', 'sharpe']:.2f} (model-informed) against {perf.loc['Equal weight', 'sharpe']:.2f} (equal weight); the gap is within noise"],
        ["Check on six other stocks", f"The direction edge disappears (ROC-AUC {o['roc_auc']:.3f}). The volatility result repeats"],
    ]
    doc.table(["Topic", "Test period, June 2025 to November 2026"], rows, [4.2, 12.4], "Results on data the models had not seen.", left=2, size=9.5)
    doc.p("The missing edge and the loss after costs are findings, not faults. Daily direction in large, liquid stocks is close to random, and a model that claimed much more would deserve suspicion.")


def trouble(doc, cfg, s):
    doc.h1("If something goes wrong")
    rows = [
        ["\"No saved run\"", "Run python -m capstone run first. The other commands read its result"],
        ["PowerShell will not run Activate.ps1", "Run Set-ExecutionPolicy -Scope Process RemoteSigned, then try again"],
        ["\"No module named capstone\"", "Activate the environment, then run pip install -e . --no-deps"],
        ["pip cannot find a package version", "Check that the environment uses Python 3.12"],
        ["--refresh fails or changes the numbers", "Yahoo may limit downloads, and it revises its history. Run without --refresh to use the snapshot"],
    ]
    doc.table(["Problem", "What to do"], rows, [6.0, 10.6], "Common problems.", left=2, size=9.5)
    doc.p(f"**{rc.DISCLAIMER}**")
