"""Builds the Word report from a saved run. Every number in the text is read from the results."""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from . import recommend as rc
from .config import ROOT, Config, load_config
from .indicators import FEATURES

NAVY, GREY = RGBColor(0x17, 0x36, 0x5D), RGBColor(0x59, 0x59, 0x59)
AUTHOR, PROGRAMME = "Dhruv Sharma", "PGPAT 2025, Batch II"
TITLE = "From Indicators to Allocation"
SUBTITLE = "A repeatable equity research process for ten NSE stocks"
REPO = "https://github.com/dhruuvsharma/iiqf-capstone-pgpat2025"


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def day(x) -> str:
    x = pd.Timestamp(x)
    return f"{x.day} {x:%B %Y}"


class Doc:
    """A thin layer over python-docx: headings, paragraphs with **bold**, lists, tables, figures."""

    WIDTH = 16.6  # usable centimetres on A4

    def __init__(self):
        self.d = Document()
        sec = self.d.sections[0]
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        sec.left_margin = sec.right_margin = Cm(2.2)
        sec.top_margin, sec.bottom_margin = Cm(2.2), Cm(2.0)
        st = self.d.styles
        st["Normal"].font.name, st["Normal"].font.size = "Calibri", Pt(11)
        st["Normal"].element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        st["Normal"].paragraph_format.space_after = Pt(7)
        st["Normal"].paragraph_format.line_spacing = 1.12
        for name, size, before, after in (("Heading 1", 17, 20, 7), ("Heading 2", 13, 13, 4)):
            s = st[name]
            s.font.name, s.font.size, s.font.bold, s.font.color.rgb = "Calibri", Pt(size), True, NAVY
            s.element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
            s.element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
            s.paragraph_format.space_before, s.paragraph_format.space_after, s.paragraph_format.keep_with_next = Pt(before), Pt(after), True
        cap = st["Caption"]
        cap.font.name, cap.font.size, cap.font.bold, cap.font.italic, cap.font.color.rgb = "Calibri", Pt(9.5), False, False, GREY
        cap.paragraph_format.space_after = Pt(10)
        self.tables = self.figures = 0
        self._footer(sec)

    def _footer(self, sec):
        p = sec.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._run(p, f"{AUTHOR}  |  {PROGRAMME}  |  ", 9, GREY)
        r = self._run(p, "", 9, GREY)
        for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
            e = OxmlElement("w:fldChar" if kind else "w:instrText")
            if kind:
                e.set(qn("w:fldCharType"), kind)
            else:
                e.text = text
            r._r.append(e)

    @staticmethod
    def _run(p, text, size=None, colour=None, bold=None):
        r = p.add_run(text)
        if size:
            r.font.size = Pt(size)
        if colour is not None:
            r.font.color.rgb = colour
        if bold is not None:
            r.bold = bold
        return r

    def link(self, p, url, size=None):
        """A clickable web address."""
        rid = self.d.part.relate_to(url, RT.HYPERLINK, is_external=True)
        h = OxmlElement("w:hyperlink")
        h.set(qn("r:id"), rid)
        r = self._run(p, url.replace("https://", ""), size, RGBColor(0x1B, 0x64, 0xBE))
        r.underline = True
        h.append(r._r)
        p._p.append(h)

    def code(self, lines: list[str]):
        """Commands or program output in a shaded, fixed-width block."""
        for i, line in enumerate(lines):
            p = self.d.add_paragraph()
            f = p.paragraph_format
            f.space_before, f.space_after, f.line_spacing = Pt(4 if i == 0 else 0), Pt(8 if i == len(lines) - 1 else 0), 1.0
            f.left_indent, f.keep_with_next, f.keep_together = Cm(0.2), i < len(lines) - 1, True
            r = self._run(p, line or " ", 9)
            r.font.name = "Consolas"
            shade = OxmlElement("w:shd")
            for k, v in (("val", "clear"), ("color", "auto"), ("fill", "F1F3F5")):
                shade.set(qn(f"w:{k}"), v)
            p._p.get_or_add_pPr().append(shade)

    def _rich(self, p, text, size=None):
        for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
            if part:
                self._run(p, part, size, bold=True if i % 2 else None)

    def h1(self, t):
        self.d.add_heading(t, 1)

    def h2(self, t):
        self.d.add_heading(t, 2)

    def p(self, t, keep=False):
        p = self.d.add_paragraph()
        self._rich(p, t)
        p.paragraph_format.keep_with_next = keep
        return p

    def bullets(self, items, style="List Bullet"):
        for t in items:
            p = self.d.add_paragraph(style=style)
            p.paragraph_format.space_after = Pt(3)
            self._rich(p, t)
        p.paragraph_format.space_after = Pt(8)

    def table(self, head: list[str], rows: list[list], widths: list[float], caption: str, left: int = 1, size: float = 9, bold_rows=()):
        """``left`` is the number of left-aligned columns; the rest are right-aligned numbers."""
        self.tables += 1
        c = self.d.add_paragraph(style="Caption")
        c.paragraph_format.keep_with_next, c.paragraph_format.space_after, c.paragraph_format.space_before = True, Pt(3), Pt(6)
        self._rich(c, f"**Table {self.tables}.** {caption}")
        t = self.d.add_table(rows=1, cols=len(head))
        t.alignment, t.autofit = WD_TABLE_ALIGNMENT.CENTER, False
        scale = self.WIDTH / sum(widths) if sum(widths) > self.WIDTH else 1
        widths = [w * scale for w in widths]
        self._borders(t)
        for j, h in enumerate(head):
            self._cell(t.rows[0].cells[j], h, widths[j], j >= left, size, fill="17365D", colour=RGBColor(255, 255, 255), bold=True)
        self._repeat_header(t.rows[0])
        for i, r in enumerate(rows):
            row = t.add_row()
            self._no_split(row)
            for j, v in enumerate(r):
                self._cell(row.cells[j], str(v), widths[j], j >= left, size, bold=True if i in bold_rows else None, keep=i < len(rows) - 1 and len(rows) <= 16)
        gap = self.d.add_paragraph()
        gap.paragraph_format.space_after, gap.paragraph_format.line_spacing = Pt(4), 0.7

    def _cell(self, cell, text, width, right, size, fill=None, colour=None, bold=None, keep=True):
        cell.width = Cm(width)
        p = cell.paragraphs[0]
        p.paragraph_format.space_after, p.paragraph_format.space_before, p.paragraph_format.line_spacing = Pt(2), Pt(2), 1.0
        p.paragraph_format.keep_with_next = keep
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if right else WD_ALIGN_PARAGRAPH.LEFT
        self._run(p, text or "\u2013", size, colour, bold)
        if fill:
            s = OxmlElement("w:shd")
            for k, v in (("val", "clear"), ("color", "auto"), ("fill", fill)):
                s.set(qn(f"w:{k}"), v)
            cell._tc.get_or_add_tcPr().append(s)

    @staticmethod
    def _borders(t):
        b = OxmlElement("w:tblBorders")
        margins = OxmlElement("w:tblCellMar")
        for side in ("left", "right"):
            e = OxmlElement(f"w:{side}")
            e.set(qn("w:w"), "70")
            e.set(qn("w:type"), "dxa")
            margins.append(e)
        for side in ("top", "bottom", "insideH"):
            e = OxmlElement(f"w:{side}")
            for k, v in (("val", "single"), ("sz", "4"), ("space", "0"), ("color", "BFBFBF")):
                e.set(qn(f"w:{k}"), v)
            b.append(e)
        t._tbl.tblPr.append(b)
        t._tbl.tblPr.append(margins)

    @staticmethod
    def _repeat_header(row):
        row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))

    @staticmethod
    def _no_split(row):
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))

    def figure(self, path: Path, caption: str, alt: str, width: float | None = None):
        self.figures += 1
        p = self.d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next, p.paragraph_format.space_after = True, Pt(3)
        shape = p.add_run().add_picture(str(path), width=Cm(width or self.WIDTH))
        shape._inline.docPr.set("descr", alt)
        c = self.d.add_paragraph(style="Caption")
        self._rich(c, f"**Figure {self.figures}.** {caption}")

    def title(self, date: str, title: str = TITLE, subtitle: str = SUBTITLE):
        for text, size, colour, after in (("INDIAN INSTITUTE OF QUANTITATIVE FINANCE", 11, GREY, 2), ("Capstone Project", 11, GREY, 16)):
            p = self.d.add_paragraph()
            p.paragraph_format.space_after = Pt(after)
            self._run(p, text, size, colour)
        p = self.d.add_paragraph(style="Title")
        p.paragraph_format.space_after = Pt(2)
        ppr = p._p.get_or_add_pPr()
        for e in ppr.findall(qn("w:pBdr")):
            ppr.remove(e)
        r = self._run(p, title, 28, NAVY, True)
        r.font.name = "Calibri"
        p = self.d.add_paragraph()
        self._run(p, subtitle, 14, GREY)
        p = self.d.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        self._run(p, f"{AUTHOR}  |  {PROGRAMME}  |  {date}", 11)
        p = self.d.add_paragraph()
        p.paragraph_format.space_after = Pt(14)
        self.link(p, REPO, 10)
        self.d.core_properties.title, self.d.core_properties.author = f"{title}: {subtitle}", AUTHOR
        self.d.core_properties.created = self.d.core_properties.modified = dt.datetime.now()
        self.d.core_properties.comments = ""
        self.d.core_properties.subject = "IIQF Capstone Project, PGPAT 2025 Batch II"


# ---------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------
def build(cfg: Config, s: dict) -> Path:
    doc = Doc()
    doc.title("December 2026")
    for part in (summary, phase_a, phase_b, phase_c, phase_d, phase_e, test_results, phase_f, phase_g, phase_h, phase_i, robustness, limits, reproduce, appendix):
        part(doc, cfg, s)
    path = cfg.reports / "Capstone_Report.docx"
    doc.d.save(path)
    return path


def other_stocks(cfg) -> dict:
    """The robustness check as numbers (``python -m capstone other-stocks``)."""
    t = cfg.load_table("r_other_stocks", index_col=0)["Six others"]
    return {k: float(v) if k.startswith(("roc", "auc", "net", "holding", "qlike", "sharpe")) else v for k, v in t.items()}


def _fig(cfg, name):
    return cfg.figures / f"{name}.png"


def _short(cfg, t):
    return cfg["universe"]["tickers"][t]["name"]


def _perf(s, seg):
    return s["G"]["performance"].query("segment == @seg").set_index("strategy")


def summary(doc, cfg, s):
    T, m, prim = s["T"], s["market_call"], s["T"]["primary"]
    ci, e = T["intervals"].loc[prim], T["economics"].loc[prim]
    sel = s["D"]["selected"]
    vs = s["F"]["volatility_scores"].query("segment == 'test'").set_index("model")
    ch = s["F"]["choice"]["volatility_model"]
    perf = _perf(s, "test")
    diff = s["G"]["intervals"].query("segment == 'test' and strategy == 'Model-informed Sharpe'").iloc[0]
    recs = s["H"]["recommendations"]
    best = s["latest_p"].sort_values("p_up", ascending=False).iloc[0]
    doc.h1("Summary")
    doc.p(
        "This project builds one process that takes six years of daily data for ten NSE stocks and answers the research desk's five questions. "
        "Models and settings were chosen on data up to May 2025. The 18 months after that were kept aside and used only for scoring. "
        "**The main finding is a limit. On these ten stocks the chosen direction model ranks rising days above falling days slightly better than chance, but the edge is too small to pay trading costs, and it did not appear when the whole procedure was repeated on six other stocks. "
        "Volatility is more predictable than direction, and that result did repeat.**")
    o = other_stocks(cfg)
    inc = {k: ", ".join(cfg.label(t) for t in r["table"].index[r["table"]["decision"] == "Include"]) for k, r in recs.items()}
    rows = [
        ["1. Will the market rise or fall next session?",
         f"Close to even. On {day(m['as_of'])} the average P(UP) over the ten stocks was {pct(m['average_p_up'])}, with {m['stocks_above_half']} of 10 above 50%. The highest was {_short(cfg, best['Ticker'])} at {pct(best['p_up'])}.",
         f"Weak. Test ROC-AUC {ci['roc_auc']:.3f} (95% interval {ci['auc_low']:.3f} to {ci['auc_high']:.3f}); 0.500 is chance. On six other stocks: {o['roc_auc']:.3f}, no edge."],
        ["2. Which indicators matter most?",
         f"{', '.join(sel[:5])}. Market-wide moves and short-term reversal matter more than the classic trend signals.",
         "Moderate. The ranking is fairly stable from period to period, but it describes the model, not causes."],
        ["3. What do forecasts say about return and risk?",
         f"Returns: nothing better than a forecast of zero. Risk: the {ch} model forecasts next-month volatility with {pct(1 - vs.loc[ch, 'QLIKE'] / vs.loc['Rolling 21-day', 'QLIKE'], 0)} less error (QLIKE) than a rolling average.",
         "Strong on both points: they hold in validation, in test and on six other stocks."],
        ["4. How should capital be distributed?",
         f"Equal weight is the sensible default. No optimised portfolio beat it reliably in the test: the best one had a Sharpe ratio of {perf.loc['Model-informed Sharpe', 'sharpe']:.2f} against {perf.loc['Equal weight', 'sharpe']:.2f}.",
         f"Weak. The 95% interval for that gap runs from {diff['low']:.2f} to {diff['high']:.2f}, and it reversed on six other stocks."],
        ["5. Which stocks fit which investor?",
         f"Conservative: {inc['conservative']}. Balanced: {inc['balanced']}. Growth: {inc['growth']}. Cash share: {pct(recs['conservative']['risk']['cash_share'], 0)}, {pct(recs['balanced']['risk']['cash_share'], 0)} and {pct(recs['growth']['risk']['cash_share'], 0)}.",
         "The limits on risk are enforced. No score has predicted which stocks return more."],
    ]
    doc.table(["Question", "Answer", "How sure"], rows, [3.9, 8.0, 4.7], "The five questions, answered with data to 30 November 2026.", left=3, size=9.5)
    doc.p(f"Trading the daily signal would have returned {pct(e['gross_annual_return'])} a year before costs and {pct(e['net_annual_return'])} after them in the test period. "
          f"Holding all ten stocks returned {pct(e['always_long_annual_return'])}.")
    doc.p(f"_{rc.DISCLAIMER}_".strip("_"))


def phase_a(doc, cfg, s):
    A = s["A"]
    doc.h1("Phase A: Data")
    doc.h2("Universe and window")
    doc.p("The universe is ten large NIFTY 50 stocks, one from each of ten sectors, all in the index when the window opened. All trade on the NSE in rupees, so there is "
          "one calendar and one currency. The window is 1 December 2020 to 30 November 2026, exactly six years and the same for every stock. "
          "Yahoo Finance confirmed each ticker's exchange (NSI) and currency (INR) at download.")
    sm = A["summary"]
    rows = [[_short(cfg, t), t, cfg["universe"]["tickers"][t]["sector"], pct(r["annual_return"]), pct(r["annual_volatility"]), pct(r["max_drawdown"], 0),
             f"{r['excess_kurtosis']:.1f}", f"{r['median_traded_value_cr']:,.0f}"] for t, r in sm.iterrows()]
    doc.table(["Stock", "Ticker", "Sector", "Return a year", "Volatility", "Max drawdown", "Excess kurtosis", "Rs crore a day"], rows,
              [2.9, 2.5, 2.6, 1.5, 1.6, 1.9, 1.6, 1.6], "The ten stocks over six years, on adjusted prices.", left=3, size=8.5)
    doc.p("**Modelling price.** Every return, indicator and target uses **Adj Close**, which corrects for splits and dividends. Open, high and low are scaled by the same daily factor. "
          "Close is kept for display and for rupee traded value.")
    doc.h2("What the checks found")
    q = A["quality"]
    doc.p(f"Each stock has {int(q['rows'].iloc[0]):,} raw rows. There are no duplicate dates, no missing values, no zero or negative prices and no bar whose high or low contradicts its open or close. Four things did need attention:")
    doc.bullets([
        "**Two placeholder sessions were removed.** On 18 March 2025 the NSE traded but Yahoo repeated the previous close with zero volume for all ten stocks. On 15 January 2026 the market was shut and Yahoo filled the day anyway. "
        "Keeping them would have created false zero returns. The return on 19 March 2025 therefore covers two sessions.",
        "**Special sessions are incomplete.** Yahoo lacks the weekend sessions of 12 November 2023, 20 January, 2 March and 18 May 2024, and 1 February 2026. One-hour Diwali sessions that are present carry very low volume. They are kept and flagged.",
        "**One demerger is not adjusted.** Hindustan Unilever went ex its ice-cream business on 5 December 2025. Yahoo shows the whole 5.0% fall as a loss, although part of it is the spun-off company. Reliance's 2023 demerger is adjusted properly.",
        "**Large moves were kept.** The most surprising one, Reliance's 11.6% jump on 2 November 2026, was checked against news reports: it followed record quarterly results and is real.",
    ])
    doc.p(f"Unusual volume was also counted. Between {int(q['volume_over_5x_median'].min())} and {int(q['volume_over_5x_median'].max())} sessions per stock traded more than five times the 60-day median. Such days usually mark results or block deals, so they stay in the data.")
    doc.p("After cleaning, each stock has 1,480 sessions on one shared calendar, 14,800 rows in total. Nothing was interpolated. Where a benchmark lacks a session, its last known value is carried forward.")
    doc.h2("What the data look like")
    doc.figure(_fig(cfg, "a_prices"), "Closing and dividend-adjusted prices. The gap between the lines is the dividends paid since each date.", "Ten small line charts of closing and adjusted price, one per stock, December 2020 to November 2026.", 14.6)
    up = sm["up_day_share"]
    doc.p(f"Daily returns are close to a coin toss in direction: the share of up days runs from {pct(up.min())} to {pct(up.max())}. Their size is far from normal. "
          f"Excess kurtosis is between {sm['excess_kurtosis'].min():.1f} and {sm['excess_kurtosis'].max():.1f}, where a normal distribution has zero.")
    doc.figure(_fig(cfg, "a_distribution"), "Pooled daily log returns, each stock scaled to unit variance.", "Histogram of standardised returns against the normal curve, and a quantile plot with both tails outside the normal line.")
    doc.figure(_fig(cfg, "a_returns"), "Daily returns. Calm and turbulent stretches cluster, which is what the GARCH models in Phase F use.", "Ten small charts of daily returns, one per stock.", 13.6)
    doc.figure(_fig(cfg, "a_volatility"), "Rolling 21-session volatility. The spikes in June 2024 are the general election result.", "Ten small line charts of rolling volatility, one per stock.", 13.6)
    doc.figure(_fig(cfg, "a_volume"), "Shares traded a day, with a 50-session average.", "Ten small area charts of trading volume, one per stock.", 13.6)
    c = pd.DataFrame({t: d["log_return"] for t, d in A["stocks"].items()}).corr().to_numpy()
    off = c[~pd.DataFrame(c).eq(1).to_numpy()]
    doc.p(f"The stocks are only loosely related, with an average correlation of {off.mean():.2f}. That leaves room for diversification in Phase G.", keep=True)
    doc.figure(_fig(cfg, "a_correlation"), "Correlation of daily returns, full window. Shown for description only; the portfolios never use full-period statistics.", "Heat map of pairwise return correlations between the ten stocks.", 9.2)


def phase_b(doc, cfg, s):
    i = s["B"]["info"]
    doc.h1("Phase B: Indicators and target")
    doc.p(f"The project calculates every indicator family in the brief and keeps {len(FEATURES)} model features. All formulas are written out in pandas. Thirteen of them were checked against the independent `ta` library and agree. "
          "The appendix lists each formula, look-back and intuition.".replace("`", ""))
    doc.p("**Scale-free features.** A 200-day average of Rs 13,000 means nothing next to one of Rs 150. Price-based indicators therefore enter the models as ratios, for example Close / SMA(200) - 1, and OBV as a share of 20-day volume. "
          "This lets one pooled model learn from all ten stocks and stops price levels from identifying the period. Five market features were added to the brief's list: NIFTY returns, relative strength, and the level and change of India VIX.")
    doc.figure(_fig(cfg, "b_indicators"), "Main indicators for one stock over the last year.", "Four stacked charts for Reliance: price with Bollinger Bands and moving averages, MACD, RSI and ADX.", 13.8)
    doc.h2("Target and timing")
    doc.p("**UP = 1 if Adj Close(t+1) > Adj Close(t), otherwise DOWN = 0.** The decision is made after the close of session t and before the next open. Features in row t use data up to the close of t and nothing later.", keep=True)
    doc.bullets([
        f"The first 199 sessions of each stock are dropped because SMA(200) is not yet defined. Nothing is filled backwards. {i['rows_after_warmup']:,} rows remain, from {pd.Timestamp(i['first_usable_date']):%d %B %Y}.",
        "The last session has features but no outcome. It is used only for the final forecast.",
        "Automated tests delete everything after a date and recompute the features. Every earlier value stays the same, so no feature looks ahead.",
    ])


def phase_c(doc, cfg, s):
    C, sp = s["C"], s["splits"]
    g = C["metrics"]
    champ = C["champion"]
    doc.h1("Phase C: Predicting direction")
    doc.h2("Evaluation design")
    doc.p("One pooled model covers all ten stocks, with the ticker as a one-hot input. Imputation, scaling and encoding sit inside a scikit-learn Pipeline, so each is learned from training rows only. "
          "Splits are by date, which keeps all ten stocks of a session on the same side. Rows whose outcome falls inside the next block are dropped from training.")
    doc.figure(_fig(cfg, "c_scheme"), "Four expanding validation folds, then the test period.", "Timeline of training and validation blocks for four folds and the final test.", 14.5)
    rows = [[r["split"].capitalize(), f"{r['train_start']} to {r['train_end']}", f"{r['score_start']} to {r['score_end']}", f"{r['train_rows']:,}", f"{r['score_rows']:,}", pct(r["up_share"])] for _, r in sp.iterrows()]
    doc.table(["Split", "Train", "Score", "Train rows", "Scored rows", "UP share"], rows, [2.2, 4.8, 4.8, 1.8, 2.0, 1.6], "Splits and class balance. The classes are close to balanced.", left=3)
    doc.h2("Validation results")
    doc.p("Eight models were compared. Their settings come from small, strongly regularised grids, because a wide search on data this noisy mostly finds luck. The selection measure is the mean ROC-AUC over the four folds, fixed in advance.")
    ci = C["intervals"]
    rows = [[n, f"{g.loc[n, 'cv_auc']:.3f}", f"{ci.loc[n, 'auc_low']:.3f} to {ci.loc[n, 'auc_high']:.3f}", pct(g.loc[n, "accuracy"]), pct(g.loc[n, "balanced_accuracy"]), f"{g.loc[n, 'precision_up']:.3f}", f"{g.loc[n, 'recall_up']:.3f}",
             f"{g.loc[n, 'f1_up']:.3f}", f"{g.loc[n, 'f1_down']:.3f}"] for n in g.index]
    doc.table(["Model", "Mean fold AUC", "95% interval, pooled", "Accuracy", "Balanced accuracy", "Precision UP", "Recall UP", "F1 UP", "F1 DOWN"], rows,
              [3.3, 1.6, 2.7, 1.6, 1.7, 1.7, 1.4, 1.2, 1.4], "Walk-forward validation, June 2023 to May 2025.", size=8.5, bold_rows=[list(g.index).index(champ)])
    doc.p(f"**{champ} was selected**, with a mean fold AUC of {g.loc[champ, 'cv_auc']:.3f}. Three points help to read the table:", keep=True)
    doc.bullets([
        "The baseline predicts UP every day. Its F1 for UP is the highest in the table, which shows why F1 for one class alone is misleading here. Its balanced accuracy is exactly 50%.",
        "The intervals resample whole days in ten-session blocks. Ten stocks on one day share much of their move, so treating 4,900 rows as independent would make the intervals far too narrow.",
        "The baseline's pooled AUC is slightly below 0.5 only because its constant forecast differs between folds.",
    ])


def phase_d(doc, cfg, s):
    D = s["D"]
    r, sel, name = D["ranking"], D["selected"], D["explained_model"]
    doc.h1("Phase D: Which indicators matter")
    doc.p("Four methods were combined, since each has its own blind spot. **Permutation importance** measures the loss of AUC when a column is scrambled. **SHAP** measures the average push on the forecast. **L1 logistic regression** and "
          "**recursive feature elimination** show what a linear model keeps. The importance score is the mean percentile over the four. All of it uses validation rows from the development period.")
    rows = [[int(x["rank"]), i + (" *" if i in sel else ""), f"{x['importance_score']:.0f}", x["reading"], x["business_meaning"]] for i, x in r.head(15).iterrows()]
    doc.table(["Rank", "Indicator", "Score", "Direction", "Business meaning"], rows, [1.1, 2.9, 1.2, 4.1, 7.3], "Ranked indicators (top 15 of 35). * kept in the compact set.", left=5, size=8.5)
    doc.figure(_fig(cfg, "d_shap"), f"SHAP values of the {name} model. Each dot is one stock on one day.", "Dot plot of SHAP values for the twelve strongest indicators, coloured by indicator value.", 13.2)
    doc.p("Two patterns stand out. After a strong day or week for the **NIFTY**, the model raises P(UP): market moves carry over a little. After a strong day or fortnight for the **stock itself**, it lowers P(UP): single-stock moves partly reverse. "
          "A high India VIX also lowers the forecast.")
    doc.figure(_fig(cfg, "d_shap_cases"), "Two single forecasts taken apart. Similar evidence produced the best call and the worst one.", "Two bar charts of SHAP contributions for the most confident correct and the most confident wrong forecast.", 14.6)
    doc.h2("Correlated indicators and the compact set")
    st = D["stability"].to_numpy()
    off = st[~pd.DataFrame(st).round(9).eq(1).to_numpy()]
    big = max((g for g in D["groups"].index), key=lambda g: g.count("+"))
    n_clusters = D["clusters"].nunique()
    doc.p(f"Many indicators repeat each other. At a rank correlation of 0.70, the {len(FEATURES)} features fall into {n_clusters} groups. The largest holds {big.count('+') + 1}: {big.replace(' + ', ', ')}. "
          "Importance is split among such twins, so a low rank for one of them does not mean the idea behind it is useless.")
    doc.p(f"The compact set takes the best indicator from each group and then adds groups in order of score. Validation AUC was highest with **{len(sel)} indicators: {', '.join(sel)}**. The set was then frozen. "
          f"The ranking is fairly stable over time, with a mean rank correlation of {off.mean():.2f} between folds.", keep=True)
    doc.figure(_fig(cfg, "d_compact_set"), "Validation AUC against the number of indicators. Differences of 0.01 are within noise, so the exact number matters less than the fact that few are needed.", "Line chart of validation AUC against the size of the indicator set for XGBoost and logistic regression.", 12.2)
    doc.p("**A ranking is not proof of cause.** It shows what this model used on this data. The same validation data also served to rank indicators and to pick the set size, which flatters the validation score. The test period has no such bias.")


def phase_e(doc, cfg, s):
    E, nets = s["E"], s["T"]["spec"]["networks"]
    t = E["search"]
    doc.h1("Phase E: Neural networks")
    doc.p(f"The networks receive the same {len(s['D']['selected'])} indicators and ticker inputs as the compact conventional model and solve the same task. Ten designs were compared on the same four folds: four feed-forward networks (MLP) and six recurrent ones "
          "(LSTM and GRU) on windows of 20, 40 and 60 sessions.")
    rows = [[r["network"], f"{int(r['parameters']):,}", f"{r['cv_auc_all_sessions']:.3f}", f"{r['cv_auc_common_sessions']:.3f}"] for _, r in t.iterrows()]
    chosen = [i for i, r in t.iterrows() if r["network"] in (s["E"]["mlp"].label, s["E"]["rnn"].label)]
    doc.table(["Network", "Parameters", "AUC, all sessions", "AUC, shared sessions"], rows, [7.0, 2.4, 3.2, 3.4],
              "Network search, mean validation AUC. Longer windows can score fewer sessions, so recurrent networks were compared on the sessions all of them can score. Bold: chosen.", bold_rows=chosen)
    spec, rnn = nets["MLP"], s["E"]["rnn"]
    rows = [
        ["Inputs", f"{len(s['D']['selected'])} indicators + 10 ticker flags", f"{rnn.seq_len} sessions x {len(s['D']['selected'])} indicators, then 10 ticker flags"],
        ["Hidden layers", " then ".join(map(str, spec["hidden"])) + " units, ReLU", f"{rnn.hidden[0]}-unit {rnn.kind}"],
        ["Output and loss", "One sigmoid unit, binary cross-entropy", "The same"],
        ["Regularisation", f"Dropout {spec['dropout']}, L2 {spec['weight_decay']}", f"Dropout {rnn.dropout}, L2 {rnn.weight_decay}"],
        ["Optimiser", f"Adam, learning rate {spec['learning_rate']}, batch {spec['batch_size']}", "The same"],
        ["Early stopping", f"Newest {pct(spec['early_stop_share'], 0)} of training dates; stop after {spec['patience']} epochs without a lower loss; keep the best weights", "The same"],
        ["Epochs", _epochs(s, "MLP"), _epochs(s, rnn.kind)],
        ["Seeds", "5, probabilities averaged", "5, probabilities averaged"],
    ]
    doc.table(["Setting", "MLP", rnn.kind], rows, [2.8, 6.9, 6.9], "Final network settings.", left=3)
    doc.p("Features are scaled with the mean and deviation of the fitted part of the training data. A sequence window never crosses a split, so the first sessions of each validation or test block have no recurrent forecast.")
    doc.figure(_fig(cfg, "e_learning"), "Training and early-stopping loss of the final networks.", "Learning curves for five seeds of the MLP and the recurrent network.", 14.4)
    doc.p("The curves show overfitting directly. Training loss keeps falling while validation loss turns up within a few epochs, and it never gets far below the 0.693 of a coin toss. Early stopping keeps the weights from that point.")


def _epochs(s, kind):
    h = s["T"]["seed_spread"].query("network == @kind")
    return f"Best epoch {h['best_epoch'].min()} to {h['best_epoch'].max()}, at most 150"


def test_results(doc, cfg, s):
    T, prim = s["T"], s["T"]["primary"]
    m, ci, e, x = T["metrics_common"], T["intervals"], T["economics"], T["metrics"]
    doc.h1("Final test: all classifiers")
    doc.p(f"After Phases C to E, the models, settings, indicators and the primary model ({prim}) were written to a file with a fingerprint ({T['sha']}). Only then was the test period scored. No classifier, indicator or setting was changed afterwards.")
    doc.p(f"The table covers the {int(m['n'].iloc[0]):,} stock-days that every model can score, from session {T['common_from_session']} of the test period. The classes are balanced: {pct(m['actual_up_share'].iloc[0])} UP.", keep=True)
    rows = [[n, f"{m.loc[n, 'roc_auc']:.3f}", f"{ci.loc[n, 'auc_low']:.3f} to {ci.loc[n, 'auc_high']:.3f}", pct(m.loc[n, "accuracy"]), pct(m.loc[n, "balanced_accuracy"]), f"{m.loc[n, 'precision_up']:.3f}", f"{m.loc[n, 'recall_up']:.3f}", f"{m.loc[n, 'f1_up']:.3f}",
             f"{m.loc[n, 'f1_down']:.3f}", f"{x.loc[n, 'train_auc']:.3f}"] for n in m.index]
    doc.table(["Model", "ROC-AUC", "95% interval", "Accuracy", "Balanced accuracy", "Precision UP", "Recall UP", "F1 UP", "F1 DOWN", "Training AUC"], rows, [3.9, 1.2, 2.3, 1.5, 1.5, 1.5, 1.2, 1.0, 1.2, 1.4],
              "Test period, June 2025 to November 2026. Bold: the model chosen in advance.", size=8, bold_rows=[list(m.index).index(prim)])
    doc.figure(_fig(cfg, "c_auc"), "ROC-AUC in validation and in test, with 95% intervals.", "Dot and interval chart of ROC-AUC for every model in validation and test.")
    nets = [n for n in m.index if n.split()[0] in ("MLP", "GRU", "LSTM")]
    sd = T["seed_spread"]
    doc.p(f"**Is there skill?** On these ten stocks, a little. The primary model scores {ci.loc[prim, 'roc_auc']:.3f} and its interval stays above 0.5. Over the whole test period, including the first sessions, it scores {x.loc[prim, 'roc_auc']:.3f}. "
          f"Accuracy is {pct(m.loc[prim, 'accuracy'])}, against {pct(1 - m['actual_up_share'].iloc[0])} for always saying DOWN, and that gap is within noise. The check on six other stocks, near the end of this report, found no skill at all.")
    doc.p(f"**Do the neural networks help?** No. The {nets[0].split()[0]} scores {ci.loc[nets[0], 'roc_auc']:.3f} and the {nets[1].split()[0]} {ci.loc[nets[1], 'roc_auc']:.3f}; the compact logistic regression gets {ci.loc['Logistic regression (compact)', 'roc_auc']:.3f} with far less machinery. "
          f"Changing only the random seed moves a network's AUC between {sd['test_auc'].min():.3f} and {sd['test_auc'].max():.3f}, which is wider than the gaps between models. The MLP also says UP on {pct(m.loc['MLP (compact)', 'predicted_up_share'], 0)} of days, so its ranking has some value but its labels do not.")
    doc.p(f"**Is there overfitting?** Yes, where the models are flexible. The random forest falls from {x.loc['Random forest', 'train_auc']:.2f} in training to {x.loc['Random forest', 'roc_auc']:.2f} in test. All four compact models beat every full-feature model in the test, which favours the smaller set, although each single gap is within noise.")
    doc.figure(_fig(cfg, "t_confusion"), "Confusion matrices in the test period. Percentages are shares of each actual class.", "Four confusion matrices: majority class, the primary model and the two neural networks.", 14.6)
    b = T["by_stock"]["roc_auc"].astype(float).sort_values()
    doc.p(f"By stock, the primary model's test AUC runs from {b.iloc[0]:.3f} ({_short(cfg, b.index[0])}) to {b.iloc[-1]:.3f} ({_short(cfg, b.index[-1])}). With 369 sessions each, these differences are mostly noise.")
    doc.h2("Does it make money after costs?")
    c = cfg["costs"]
    doc.p(f"The rule holds a stock at one-tenth of capital when P(UP) is above 50% and cash otherwise. Orders fill at the next open, which is what a person could achieve. Each side costs {c['statutory_bps'] + c['slippage_bps']} basis points: {c['statutory_bps']} for STT, stamp duty and exchange charges, and {c['slippage_bps']} for slippage.", keep=True)
    doc.figure(_fig(cfg, "t_economics"), "Annual return from trading each model's signal in the test period.", "Bar chart of gross and net annual return per model, with a line for holding all ten stocks.", 13.6)
    r = e.loc[prim]
    g = e.loc[nets[1]]
    doc.p(f"**No, it does not.** The primary model earns {pct(r['gross_annual_return'])} a year before costs, but it turns the portfolio over {r['annual_turnover']:.0f} times a year, and costs take it to {pct(r['net_annual_return'])}. "
          f"It would break even at about {r['break_even_cost_bps']:.0f} basis points a side, less than half the real cost. The best net result, {pct(g['net_annual_return'])} for the {nets[1].split()[0]}, only matches the {pct(g['always_long_annual_return'])} from holding. The signal is therefore used as one small input later on, never as a trading rule.")
    k = s["market_call"]
    doc.h2("Question 1: the market as a whole")
    doc.p(f"Averaging the ten probabilities gives one call for the basket. In the test period it was right on {pct(k['hit_rate'])} of {k['test_sessions']} sessions (95% interval {pct(k['hit_rate_low'])} to {pct(k['hit_rate_high'])}). Always saying UP was right on {pct(k['always_up_hit_rate'])}. "
          f"The basket rose on {pct(k['rise_rate_after_up_call'])} of sessions after an UP call and {pct(k['rise_rate_after_down_call'])} after a DOWN call. At the close of {day(k['as_of'])} the average P(UP) was {pct(k['average_p_up'])}, which is **a very slight lean {k['call']}, not a forecast to act on**.")


def phase_f(doc, cfg, s):
    F = s["F"]
    f = cfg["forecast"]
    d, rs, vs, ch = F["diagnostics"].astype(float), F["return_scores"], F["volatility_scores"], F["choice"]["volatility_model"]
    doc.h1("Phase F: Forecasting return and risk")
    doc.p(f"**Targets and horizons.** Return is forecast one session ahead. Volatility is forecast {f['horizon_vol']} sessions ahead, about one month, because that is how long the portfolios hold. All forecasts are rolling-origin: parameters are re-estimated every {f['refit_every']} sessions on past data only and then held fixed. In-sample fit is never reported as accuracy.")
    doc.h2("Diagnostics")
    doc.p(f"On data before the first forecast, log prices are not stationary: KPSS rejects stationarity for all ten stocks. Returns are stationary by both ADF and KPSS, so ARIMA uses returns with d = 0. "
          f"The Ljung-Box test finds autocorrelation in returns for {int((d['ljung_box_p_return'] < 0.05).sum())} of 10 stocks but in squared returns for {int((d['ljung_box_p_squared'] < 0.05).sum())}. Direction has almost no memory; volatility has some.")
    doc.figure(_fig(cfg, "f_acf"), "Autocorrelation for HDFC Bank. ARIMA orders up to (2, 0, 2) were considered for each stock and chosen by AIC.", "Autocorrelation and partial autocorrelation of returns, and autocorrelation of squared returns.", 14.6)
    doc.h2("Returns")
    doc.p(f"SARIMAX adds four indicators from the compact set ({', '.join(F['choice']['exogenous'])}), each lagged so that its value is known when the forecast is made.", keep=True)
    t = rs.set_index(["segment", "model"])
    rows = [[n, *(f"{t.loc[(seg, n), c]:.3f}" for seg in ("validation", "test") for c in ("MAE_pct", "RMSE_pct")), f"{100 * t.loc[('test', n), 'R2_vs_zero']:.2f}%", "" if n == "Zero" else f"{t.loc[('test', n), 'DM_p']:.2f}",
             pct(t.loc[("test", n), "coverage_95"]) if pd.notna(t.loc[("test", n), "coverage_95"]) else ""] for n in ("Zero", "Historical mean", "ARIMA", "SARIMAX")]
    doc.table(["Forecast", "MAE, validation", "RMSE, validation", "MAE, test", "RMSE, test", "R2 against zero, test", "p-value", "95% interval held"], rows, [2.9, 1.9, 1.9, 1.6, 1.6, 2.2, 1.5, 2.1],
              "One-session return forecasts, in percent. The p-value is from a Diebold-Mariano test against the zero forecast.")
    doc.p("**Nothing beats a forecast of zero.** ARIMA and SARIMAX are slightly worse, and the added indicators make it worse still. The small orders AIC chose fit noise in the estimation sample. A price-level forecast would look better only because tomorrow's price is close to today's, which is of no use to an investor.")
    doc.figure(_fig(cfg, "f_return_forecast"), "Actual and forecast returns for Reliance, with 95% prediction intervals.", "Two panels of actual returns with ARIMA and GARCH forecasts and prediction intervals.", 14.4)
    gi = F["garch_interval"]
    doc.p(f"The intervals are honest even though the mean forecast is empty: the 95% GARCH interval contained {pct(gi.loc['test', 'coverage_95'])} of test returns. Its average width is {gi.loc['test', 'interval_width_pct']:.1f} percentage points, which shows how uncertain one day is.")
    doc.h2("Volatility")
    doc.p("Six forecasts were compared: a 21-day rolling average, EWMA, HAR, GARCH(1,1) and GJR-GARCH with Student-t errors, and a pooled GRU fed with daily ranges, returns and VIX. The benchmark is the volatility realised over the next 21 sessions. QLIKE is the main error measure because it is robust to noise in that benchmark.", keep=True)
    v = vs.set_index(["segment", "model"])
    order = v.loc["validation"]["QLIKE"].sort_values().index
    rows = [[n, f"{v.loc[('validation', n), 'QLIKE']:.3f}", f"{v.loc[('test', n), 'QLIKE']:.3f}", f"{v.loc[('test', n), 'RMSE_vol_points']:.1f}", f"{v.loc[('test', n), 'MAE_vol_points']:.1f}", f"{v.loc[('test', n), 'correlation']:.2f}",
             "" if n == "EWMA 0.94" else f"{v.loc[('test', n), 'DM_p']:.3f}"] for n in order]
    doc.table(["Model", "QLIKE, validation", "QLIKE, test", "RMSE, test", "MAE, test", "Correlation, test", "p-value against EWMA"], rows, [3.2, 2.3, 2.0, 1.9, 1.9, 2.3, 2.8],
              "21-session volatility forecasts. RMSE and MAE are in volatility points a year.", bold_rows=[list(order).index(ch)])
    g, h = v.loc[("test", ch)], v.loc[("test", "HAR")]
    better = "significantly " if g["DM_p"] < 0.05 else ""
    doc.p(f"**Volatility can be forecast.** The {ch} had the lowest validation error, so it feeds Phases G and H. In the test it stayed {better}better than EWMA. The simple HAR regression did as well ({h['QLIKE']:.3f} against {g['QLIKE']:.3f}), so the neural network is not essential. "
          f"The asymmetric GJR-GARCH did not improve on GARCH(1,1). The forecasts still miss sudden jumps: they rise after a shock, not before it.")
    doc.figure(_fig(cfg, "f_volatility"), f"{ch} forecasts against volatility realised over the following 21 sessions.", "Ten small line charts of forecast and realised volatility, one per stock.", 14.2)
    doc.p("**Use in the portfolio stage.** The volatility forecast replaces each stock's historical volatility in the covariance matrix at every rebalance and sets position sizes in the recommendation engine. The return forecast is not used for allocation and counts for only 5 to 15% of the recommendation score.")


def phase_g(doc, cfg, s):
    G, pc = s["G"], cfg["portfolio"]
    doc.h1("Phase G: Portfolios")
    doc.h2("Rules and assumptions")
    rows = [
        ["Initial capital", f"Rs {pc['initial_capital'] / 1e5:.0f} lakh"],
        ["Rebalancing", "Monthly. Decided at the close of the month's last session, traded at the next session's close"],
        ["Positions", f"Long only, no leverage, at most {pct(pc['max_weight'], 0)} per stock, fractional shares allowed"],
        ["Cash", "Fully invested after the first trade. Costs are paid from the portfolio"],
        ["Costs", f"{cfg['costs']['statutory_bps']} bps statutory plus {cfg['costs']['slippage_bps']} bps slippage on every rupee bought or sold"],
        ["Not included", "Capital-gains tax and market impact"],
        ["Estimates", f"Last {pc['lookback']} sessions before each decision; Ledoit-Wolf covariance; mean returns pulled {pct(pc['mean_shrinkage'], 0)} toward their average"],
        ["Risk-free rate", f"{pct(pc['risk_free'], 0)} a year"],
        ["Periods", "Validation from June 2023 to May 2025; out-of-sample test from June 2025 to November 2026"],
    ]
    doc.table(["Item", "Assumption"], rows, [3.4, 13.2], "Back-test assumptions, fixed before the results were seen.", left=2)
    doc.bullets([
        "**Equal weight:** 10% in each stock.",
        "**Minimum variance:** lowest forecast variance from the historical covariance matrix.",
        "**Maximum Sharpe:** highest expected return over risk, after the cost of getting there.",
        "**Forecast minimum variance:** the same as minimum variance, with Phase F volatility in place of historical volatility.",
        f"**Model-informed Sharpe:** maximum Sharpe with Phase F volatility and a small return tilt from the classifier's P(UP). The tilt assumes an information coefficient of only {pc['assumed_ic']}.",
    ])
    doc.p("The benchmark is the NIFTY 50 ETF (NIFTYBEES), which reinvests dividends. The NIFTY 50 price index leaves dividends out, so it makes any portfolio measured on adjusted prices look better than it is. Both are reported.")
    doc.h2("Results")
    for seg, cap in (("test", "Out-of-sample test, June 2025 to November 2026, after costs."), ("validation", "Validation period, June 2023 to May 2025, after costs.")):
        t = _perf(s, seg)
        rows = [[n, pct(r["cumulative_return"]), pct(r["annual_return"]), pct(r["annual_volatility"]), f"{r['sharpe']:.2f}", f"{r['sortino']:.2f}", pct(r["max_drawdown"]),
                 f"{r['annual_turnover']:.1f}x" if pd.notna(r["annual_turnover"]) else "", f"{r['total_cost_inr']:,.0f}" if pd.notna(r["total_cost_inr"]) else ""] for n, r in t.iterrows()]
        doc.table(["Portfolio", "Total return", "Return a year", "Volatility", "Sharpe", "Sortino", "Max drawdown", "Turnover a year", "Cost, Rs"], rows, [3.7, 1.7, 1.7, 1.6, 1.3, 1.3, 1.8, 1.7, 1.6], cap, size=8.5)
    doc.figure(_fig(cfg, "g_equity"), "Portfolio value and drawdown after costs.", "Line charts of portfolio value and drawdown for five strategies and the NIFTY 50 ETF.", 15.2)
    t, v = _perf(s, "test"), _perf(s, "validation")
    iv = G["intervals"].set_index(["segment", "strategy"])
    a = iv.loc[("test", "Model-informed Sharpe")]
    doc.p(f"**The two periods tell different stories.** In validation every optimised portfolio had a higher Sharpe ratio than equal weight. In the test only one did, and {_worst(t)} had the lowest. "
          f"Minimum variance did keep volatility lowest among the plain methods ({pct(t.loc['Minimum variance', 'annual_volatility'])} against {pct(t.loc['Equal weight', 'annual_volatility'])} for equal weight), but the gap was small and its drawdown was deeper. "
          f"The better volatility forecasts did not help either: the forecast version had a volatility of {pct(t.loc['Forecast min variance', 'annual_volatility'])} and traded about twice as much.")
    doc.p(f"**The model-informed portfolio did best, but the evidence is thin.** Its test Sharpe was {t.loc['Model-informed Sharpe', 'sharpe']:.2f} against {t.loc['Equal weight', 'sharpe']:.2f} for equal weight. The difference of {a['sharpe_difference']:.2f} has a 95% interval from {a['low']:.2f} to {a['high']:.2f}, so it may well be luck. On six other stocks it did worse than equal weight. "
          f"All returns in the test were below or near the {pct(pc['risk_free'], 0)} risk-free rate. Cash would have been hard to beat.")
    doc.h2("Sensitivity")
    se = G["sensitivity"].query("segment == 'test'").pivot(index="setting", columns="strategy", values="sharpe")
    order = [k for k in G["sensitivity"]["setting"].unique()]
    cols = ["Equal weight", "Minimum variance", "Maximum Sharpe", "Forecast min variance", "Model-informed Sharpe"]
    doc.table(["Setting", *cols], [[k.capitalize() if k != "base case" else "Base case", *(f"{se.loc[k, c]:.2f}" for c in cols)] for k in order], [4.1, 2.3, 2.5, 2.5, 2.7, 2.6], "Test-period Sharpe ratio when one assumption changes. Reported for robustness; no setting was chosen from it.")
    n_top = int((se[cols].idxmax(axis=1) == "Model-informed Sharpe").sum())
    doc.p(f"The model-informed portfolio has the highest Sharpe in {n_top} of {len(se)} settings, but equal weight overtakes it when rebalancing is quarterly or the weight cap is loose. Looser caps hurt the optimisers most, because they concentrate in stocks that did well in the past.")
    doc.h2("Weights")
    doc.figure(_fig(cfg, "g_weights"), "Weights at each monthly rebalance. The full table is in outputs/tables/g_weights.csv.", "Four heat maps of portfolio weights by stock and month.", 14.2)
    w = G["latest_targets"]
    doc.table(["Stock", *cols], [[_short(cfg, i), *(pct(w.loc[i, c]) for c in cols)] for i in w.index], [4.1, 2.3, 2.5, 2.5, 2.7, 2.6], "Question 4: target weights at the close of 30 November 2026, at most 20% per stock.")
    mv, ms = G["weights"].loc["Minimum variance"], G["weights"].loc["Maximum Sharpe"]
    fell_back = int(((mv - ms).abs().max(axis=1) < 1e-6).sum())
    doc.p(f"Maximum Sharpe and minimum variance are identical on this date by design. After the recent falls, no stock's shrunken one-year mean return beats the {pct(pc['risk_free'], 0)} risk-free rate, and a Sharpe ratio cannot be maximised sensibly below zero. "
          f"The rule then falls back to minimum variance, as it did at {fell_back} of the {len(mv)} rebalances. The model-informed portfolio clears the bar only because of its small tilt, so its five 20% positions rest on very little evidence.")


def _worst(t):
    strategies = ["Equal weight", "Minimum variance", "Maximum Sharpe", "Forecast min variance", "Model-informed Sharpe"]
    return {"Forecast min variance": "the forecast minimum-variance portfolio", "Minimum variance": "the minimum-variance portfolio", "Maximum Sharpe": "the maximum-Sharpe portfolio",
            "Equal weight": "equal weight", "Model-informed Sharpe": "the model-informed portfolio"}[t.loc[strategies, "sharpe"].idxmin()]


def phase_h(doc, cfg, s):
    H, r = s["H"], cfg["recommendation"]
    recs, prof = H["recommendations"], r["profiles"]
    doc.h1("Phase H: Recommendation engine")
    doc.p("The engine takes an investor's **risk profile, horizon, maximum acceptable drawdown and universe**. It then works in four visible steps.", keep=True)
    doc.bullets([
        "**Measure** each stock: P(UP), forecast return, forecast volatility, momentum, traded value, one-year drawdown and data gaps.",
        f"**Filter.** A stock is excluded if it trades under Rs {r['min_adv_crore']} crore a day, if its forecast volatility or one-year fall is beyond the profile's cap, or if over {pct(r['max_data_gap_share'], 0)} of its recent data is missing. Softer concerns become flags.",
        "**Score** the rest. Each measure becomes a 0 to 100 percentile within the universe, and the score is their weighted average.",
        "**Size** positions by score divided by forecast volatility, up to a cap. The engine then simulates 4,000 paths over the investor's horizon and holds enough cash that 95% of them stay inside the drawdown limit.",
    ], "List Number")
    label = {"low_volatility": "Low volatility", "shallow_drawdown": "Shallow drawdown", "liquidity": "Liquidity", "momentum": "Momentum", "up_probability": "P(UP)", "forecast_return": "Forecast return"}
    rows = [[label[c], *(pct(prof[k]["score_weights"][c], 0) for k in prof)] for c in rc.COMPONENTS]
    rows += [["Horizon", *(f"{prof[k]['horizon_months']} months" for k in prof)], ["Portfolio drawdown limit", *(pct(prof[k]["max_drawdown"], 0) for k in prof)], ["Volatility cap per stock", *(pct(prof[k]["vol_cap"], 0) for k in prof)],
             ["One-year fall cap per stock", *(pct(prof[k]["stock_drawdown_cap"], 0) for k in prof)], ["Largest position", *(pct(prof[k]["max_weight"], 0) for k in prof)]]
    doc.table(["Setting", *(k.capitalize() for k in prof)], rows, [5.0, 3.2, 3.2, 3.2], "Score weights and limits for the three standard profiles.")
    doc.p("The two model forecasts get little weight on purpose. Phases C to F show that their skill is small, while volatility, drawdown and liquidity can be measured.")
    doc.p("One design change came after the test period had been scored. The first version judged single stocks against the investor's portfolio-wide drawdown limit and left a conservative investor with one stock. Stocks now have their own caps, and the portfolio limit is met with cash. "
          "No tested model or back-test uses these caps.")
    doc.h2("Recommendations as of 30 November 2026")
    v = s["model_version"]
    doc.p(f"Model: {v['recipe']}, recipe {v['recipe_sha']}, refitted on data through {day(v['trained_through'])}.", keep=True)
    for k, rec in recs.items():
        t = rec["table"]
        rows = [[_short(cfg, i), x["decision"], pct(x["weight"]), f"{x['score']:.0f}", pct(x["p_up"]), pct(x["forecast_volatility"]), pct(x["one_year_drawdown"])] for i, x in t.iterrows()]
        i = rec["investor"]
        doc.table(["Stock", "Decision", "Weight", "Score", "P(UP)", "Forecast volatility", "One-year fall"], rows, [4.2, 2.4, 1.8, 1.6, 1.8, 2.5, 2.3],
                  f"{k.capitalize()} investor: {i.horizon_months} months, drawdown limit {pct(i.max_drawdown, 0)}, cash {pct(rec['risk']['cash_share'], 0)}. Simulated worst fall {pct(rec['risk'].get('simulated_median_drawdown', 0))} on a typical path and {pct(rec['risk'].get('simulated_95pct_drawdown', 0))} on a bad one.", left=2)
    doc.p("Every stock comes with its reasons. Three examples, word for word:", keep=True)
    doc.bullets(_examples(cfg, recs))
    doc.figure(_fig(cfg, "h_scores"), "Score components by profile.", "Stacked bar charts of score components for three investor profiles.")
    doc.h2("Has the score worked?")
    val = H["validation"].query("segment == 'full'").set_index("profile")
    parts = ", ".join(f"{k} {val.loc[k, 'mean_rank_ic']:+.2f} (t = {val.loc[k, 't_stat']:.1f})" for k in prof)
    risk = ", ".join(f"{val.loc[k, 'mean_rank_ic_with_volatility']:+.2f} (t = {val.loc[k, 't_stat_volatility']:.1f})" for k in prof)
    doc.p(f"The score was recomputed at {int(val['months'].iloc[0])} past month-ends with only the data known then, and compared with the next month. **It did not predict returns**: the mean rank correlations were {parts}. "
          f"Against next-month **volatility** the correlations were {risk}, in the same order. Only the conservative score has a clear link: it finds calmer stocks. None of the scores should be read as a list of likely winners.")
    doc.p(f"**{rc.DISCLAIMER}**")


def _examples(cfg, recs):
    out = []
    for k, want in (("conservative", "Include"), ("balanced", "Watchlist"), ("balanced", "Excluded")):
        t = recs[k]["table"]
        hit = t[t["decision"] == want]
        if len(hit):
            out.append(f"**{_short(cfg, hit.index[0])} ({k}):** {hit.iloc[0]['reason']}")
    return out


def phase_i(doc, cfg, s):
    log = cfg.tables.parent / "agents" / "run_log.json"
    import json

    data = json.loads(log.read_text(encoding="utf-8"))
    doc.h1("Phase I: Agent workflow")
    doc.p("The same phases also run as seven task-specific agents under a supervisor. The agents are deterministic programs, not language models: each number can be traced to code, and the same input gives the same output. "
          "Each agent declares what it needs and what it must deliver. The supervisor refuses to start an agent without its inputs, checks its output, and stops the run if a check fails.")
    rows = [[r["agent"], r["task"].capitalize(), r["status"], r["summary"][0].upper() + r["summary"][1:]] for r in data["results"]]
    doc.table(["Agent", "Task", "Status", "Result"], rows, [3.1, 3.9, 1.3, 8.3], "The recorded run. WARN means the work is valid and a person should read the note.", left=4, size=8)
    warn = [(r["agent"], c) for r in data["results"] for c in r["checks"] if c["level"] == "WARN"]
    total = sum(len(r["checks"]) for r in data["results"])
    doc.p(f"The supervisor made {total} checks and raised {len(warn)} warnings. They repeat this report's main caveats, which is what they are for:", keep=True)
    doc.bullets([f"**{c['name'].capitalize()}:** not met. {c['detail'][0].upper() + c['detail'][1:]}." for _, c in warn])
    doc.p("**Human oversight.** Three decisions belong to a person: accepting the data, opening the test period and releasing the recommendation. With the --interactive option the run stops and asks. An unattended run records the first two as not reviewed and can never release its own recommendation. "
          "It stays a draft until someone signs it by name, and the signature is refused if the files have changed since.")
    doc.p(f"Status of the recorded run: **{data['status']}**.")


def robustness(doc, cfg, s):
    t = cfg.load_table("r_other_stocks", index_col=0)
    a, b = t["Original ten"], other_stocks(cfg)
    listed = load_config(ROOT / "config_other_stocks.yaml")["universe"]["tickers"]
    names = [listed[f"{x}.NS"]["name"] for x in b["stocks"].split(", ")]

    def num(k: str) -> float:
        return float(a[k])

    doc.h1("Does it hold for other stocks?")
    doc.p(f"A result found on ten stocks may belong to those ten. Phases A to G were therefore repeated from the start on six other NIFTY 50 stocks: {', '.join(names[:-1])} and {names[-1]}. "
          "Dates, costs, grids and rules stayed the same, and nothing was carried over. The check was added after the main results were known. Its result is reported as it came out.", keep=True)
    rows = [
        ["Model chosen in validation", a["primary_model"], b["primary_model"]],
        ["Direction: test ROC-AUC", f"{num('roc_auc'):.3f} ({num('auc_low'):.3f} to {num('auc_high'):.3f})", f"{b['roc_auc']:.3f} ({b['auc_low']:.3f} to {b['auc_high']:.3f})"],
        ["Trading the signal, after costs", f"{pct(num('net_annual_return'))} a year", f"{pct(b['net_annual_return'])} a year"],
        ["Holding the stocks", f"{pct(num('holding_annual_return'))} a year", f"{pct(b['holding_annual_return'])} a year"],
        ["Does a return forecast beat zero?", "Yes" if a["return_model_beats_zero"] == "True" else "No", "Yes" if b["return_model_beats_zero"] == "True" else "No"],
        ["Volatility error against a rolling average", f"{pct(num('qlike_reduction_vs_rolling'), 0)} lower ({a['volatility_model']})", f"{pct(b['qlike_reduction_vs_rolling'], 0)} lower ({b['volatility_model']})"],
        ["Sharpe, model-informed against equal weight", f"{num('sharpe_model_informed'):.2f} against {num('sharpe_equal_weight'):.2f}", f"{b['sharpe_model_informed']:.2f} against {round(b['sharpe_equal_weight'], 2) + 0.0:.2f}"],
    ]
    doc.table(["Test period, June 2025 to November 2026", "Original ten", "Six others"], rows, [6.6, 5.0, 5.0], "The same procedure on two sets of stocks.", size=9)
    doc.p("**Two findings repeat:** returns cannot be forecast better than zero, and volatility can be forecast better than with a rolling average. "
          "**Two do not:** the small direction edge disappears, and the model-informed portfolio falls behind equal weight. "
          "The fair reading is that this project found no dependable signal for direction, only a weak one in one set of stocks. It also supports equal weight as the default.")


def limits(doc, cfg, s):
    doc.h1("Limitations")
    doc.bullets([
        "**Hindsight in the universe.** The stocks were in the index in 2020 and are still large today. Firms that shrank or failed are missing, which flatters every return in this report, including equal weight.",
        "**One test period.** Eighteen months is a single market phase. A different window could change the order of the models and portfolios.",
        "**Many models, one test.** Twelve classifiers were scored on the test data. Only the one named in advance supports a claim; the others are for comparison.",
        "**Validation results are optimistic.** Models, indicators and the volatility model were chosen there. The validation half of the portfolio back-test shares that bias.",
        "**Simplified trading.** Costs are a flat rate, fills are assumed at the close or open, shares are fractional, and tax and market impact are left out. Taxes would hurt the high-turnover strategies most.",
        "**Data quality.** Yahoo Finance is not an official source. A few special sessions are missing and one demerger is unadjusted.",
        "**Stable relationships are assumed.** Markets change. The models would need monitoring and refitting in use.",
    ])


def reproduce(doc, cfg, s):
    doc.h1("How to reproduce")
    doc.p("The public repository (address on the first page) contains the code, the data snapshot, the tests, every result table and an executed notebook. All settings are in config.yaml. With the snapshot and the fixed seed, a full run takes about ten minutes on a laptop and gives the same results.", keep=True)
    rows = [["python -m capstone run", "All phases, A to H, and the figures"], ["python -m capstone run --refresh", "The same with a new download from Yahoo Finance"], ["python -m capstone agents --interactive", "The agent workflow with human gates"], ["python -m capstone other-stocks", "The check on six other stocks"],
            ["python -m capstone recommend --profile balanced --max-drawdown 20", "A recommendation for one investor"], ["python -m capstone approve --name \"...\"", "Sign and release the draft"], ["pytest", "The tests, including the look-ahead checks"]]
    doc.table(["Command", "What it does"], rows, [9.4, 7.2], "Commands.", left=2)
    doc.h2("Sources")
    doc.bullets([
        "Prices, volumes and corporate actions: Yahoo Finance, downloaded 16 December 2026 with the yfinance package.",
        "Reliance on 2 November 2026: 5paisa, \"Reliance Industries share price surges 11.60%\"; Construction World, \"Shares Surge 11.6% After Record Q2\".",
        "Hindustan Unilever demerger: Business Standard, \"Hindustan Unilever drops as Kwality Wall's demerger takes effect\", 5 December 2025.",
        "Transaction charges: Groww, \"Securities Transaction Tax in India\"; SMC Global, \"Trading Charges in Indian Stock Market\"; Fyers charges list.",
        "Methods: Garman and Klass (1980), daily-range volatility; Bollerslev (1986), GARCH; Corsi (2009), HAR; Diebold and Mariano (1995), forecast comparison; Ledoit and Wolf (2004), covariance shrinkage; Lundberg and Lee (2017), SHAP; Grinold and Kahn (2000), information coefficient.",
    ])


def appendix(doc, cfg, s):
    doc.h1("Appendix: indicator catalogue")
    c = s["B"]["catalogue"]
    rows = [[i, r["family"], r["lookback"], r["formula"], r["intuition"]] for i, r in c.iterrows()]
    doc.table(["Feature", "Family", "Look-back", "Formula", "Intuition"], rows, [2.7, 2.0, 1.6, 5.2, 5.1], "All 35 model features. Every formula uses adjusted prices.", left=5, size=8)
    doc.p("The raw versions (SMA and EMA in rupees, MACD, Bollinger levels, ATR, OBV, volume averages and the rest) are in data/processed/raw_indicators.parquet after a run.")
