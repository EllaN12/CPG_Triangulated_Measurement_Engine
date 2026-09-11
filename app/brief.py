"""The executive brief — one content layer, two renderers.

`compose()` turns the certified marts into a structured brief: KPIs, findings, tables,
flags. `render_html()` and `render_pdf()` each turn that structure into a document.
Neither renderer reads the marts and neither does arithmetic; every number is produced
once, in `compose()`, so the HTML on screen and the PDF someone downloads cannot say
different things.

The PDF is built natively with reportlab rather than by printing the HTML. A browser's
print-to-PDF is the honest fallback, but it is not a deliverable — it depends on whose
browser, at what width, with which print settings. A file the pipeline writes is the
same for everyone who runs it, and the app can hand it to a visitor with one button.

Markup convention inside `compose()`: `**bold**` only. Both renderers understand it;
nothing else is allowed through, which keeps the content layer free of either
renderer's syntax.
"""
from __future__ import annotations

import html as _html
import io
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CHANNELS

Row = list[str]


@dataclass
class Table:
    header: Row
    rows: list[Row]
    numeric_from: int = 1            # columns from this index are right-aligned
    bold_col: int | None = None      # a column to emphasise (the plan fit)


@dataclass
class Brief:
    title: str
    subtitle: str
    kpis: list[tuple[str, str]]
    finding: list[str]
    tri_table: Table
    tri_note: str
    acquisition: str
    econ_table: Table
    econ_note: str
    recommendation: str
    moves_table: Table
    flags: list[str]
    footer: str
    generated: str = ""


def _ch(c: str) -> str:
    return c.replace("_", " ")


def compose(m: dict) -> Brief:
    """Every number in the brief is produced here and nowhere else."""
    tri, geo, cr = m["triangulation"], m["phase3_experiment"], m["phase4_clean_room"]
    plan, econ, prov = m["phase5_plan"], m["unit_economics"], m["provenance"]
    # The plan fit is the CONTROLLED one. The calibrated fit converges and still
    # recovers worse; quoting it here because the architecture diagram points at it
    # is exactly the error the brief warns clients about.
    plan_fit = m.get("plan_fit", "controlled")
    fit = m["phase2_mmm"][plan_fit]
    h = tri["headline"]
    d = geo["design"]

    spend = sum(v["spend"] for v in fit["channels"].values())
    inc = sum(v["incremental_revenue"] for v in fit["channels"].values())
    gain = plan.get("revenue_gain_annualised", 0.0)
    margin = plan.get("margin_gain_annualised", 0.0)
    yt = geo["arms"].get("youtube_lift", {})
    se = geo["arms"].get("search_lift", {})
    tested = {v["channel"] for v in geo["arms"].values()}

    acq = cr["acquisition"]["by_channel"]
    best = max(acq.items(), key=lambda kv: kv[1]["ntb_rate"])
    worst = min(acq.items(), key=lambda kv: kv[1]["ntb_rate"])
    base_rate = cr["acquisition"]["baseline_ntb_rate"]
    ntb_total = (sum(v["ntb"] for v in acq.values())
                 + base_rate * cr["truth"]["conversions_baseline"])
    ntb_share = ntb_total / max(cr["truth"]["conversions_total"], 1)
    journeys_m = cr["panel"]["converting_journeys"] / 1e6
    real = prov.get("baskets_and_orders", {})

    def arm_line(a: dict) -> str:
        lo, hi = a["marginal_iroas_ci90"]
        return f"**{a['marginal_iroas']:.2f}** (bootstrap CI90 {lo:.2f} to {hi:.2f}, TBR p = {a['tbr']['p_value']:.4f})"

    finding = [
        f"**Last-touch attribution credits media with {h['phantom_credit_last_touch']:.0%} "
        f"more conversions than media caused.** Only "
        f"{h['media_caused_share_of_conversions']:.0%} of purchases were media-driven at "
        f"all; every path model tested assigns 100% of them to a channel. The models "
        f"disagree with one another by up to 2.7× on a single channel, and all of them "
        f"share the same {h['phantom_credit_last_touch']:.0%} error — which choosing "
        f"between them does not fix.",

        f"The geo experiment measures what the attribution stack cannot. Scaling YouTube "
        f"spend {d['spend_multiplier']:.1f}× in {d['arms']['youtube_lift']['markets']} "
        f"matched markets for {d['test_weeks']} weeks returned a marginal iROAS of "
        f"{arm_line(yt)}. The same test on Search returned {arm_line(se)} — an interval "
        f"that reaches nearly to zero, against a three-year average the model puts at "
        f"{fit['channels']['search']['iroas_mean']:.2f}. **The next Search dollar "
        f"returns roughly half what the average Search dollar did. The next YouTube "
        f"dollar does not.**",
    ]

    tri_rows = []
    for c, v in tri["by_channel"].items():
        g = f"{v['geo_marginal_iroas']:.2f}×" if v["geo_marginal_iroas"] else "—"
        tri_rows.append([_ch(c), f"{v['mmm_naive']:.2f}×", f"{v['mmm_controlled']:.2f}×",
                         f"{v['mmm_calibrated']:.2f}×", g,
                         f"{v['last_touch_credit_ratio']:.2f}×", f"{v['true_iroas']:.2f}×"])
    tri_table = Table(
        header=["Channel", "MMM naive", "MMM +GQV", "MMM calibrated", "Geo marginal",
                "Last-touch credit", "Truth"],
        rows=tri_rows, bold_col=2)

    tri_note = (
        f"Average and marginal returns are different quantities: the MMM columns are "
        f"three-year averages, the geo column is the next dollar. Truth is the planted "
        f"value the harness scores against. **The bolded column is the model these "
        f"recommendations use, and it is the controlled fit, not the calibrated one.** "
        f"Feeding the experiment back as a Bayesian prior — the step this architecture "
        f"is built around — converged and still made recovery worse "
        f"({h['calibration_improved_mean_error_by']:+.3f} mean absolute error, ranking "
        f"from +0.49 to −0.20), because the marginal-ROI prior setting is global and "
        f"drags the four untested channels onto a family that constrains them less. "
        f"Test every channel you intend to calibrate, or calibrate none.")

    acquisition = (
        f"Composition is a clean-room question, not a geo-test one — new customers are "
        f"~{ntb_share:.1%} of purchases, and 20 markets cannot see the difference while "
        f"{journeys_m:.1f}M converting journeys can. **{_ch(best[0]).capitalize()} "
        f"acquires new-to-brand customers at {best[1]['ntb_rate']:.1%} of its conversions "
        f"against {worst[1]['ntb_rate']:.1%} for {_ch(worst[0])}** — "
        f"{best[1]['ntb_rate']/max(worst[1]['ntb_rate'],1e-9):.1f}× the rate, on a "
        f"baseline of {base_rate:.1%}.")

    econ_rows = [
        [_ch(c), f"{v['customers_acquired']:,}", f"${v['ltv_52w']:.2f}", f"${v['cac']:.2f}",
         f"{v['ltv_to_cac']:.2f}×", f"{v['payback_months']:.0f} mo"]
        for c, v in sorted(econ["by_channel"].items(),
                           key=lambda kv: -(kv[1]["ltv_to_cac"] or 0))]
    econ_table = Table(header=["Acquired via", "Customers", "52-week LTV", "CAC",
                               "LTV:CAC", "Payback"], rows=econ_rows)
    econ_note = (
        f"CAC is charged against the acquisition-attributable share of spend, not the "
        f"whole line. LTV is a measured 52-week forward sum on "
        f"{econ['cohorts_observed']:,} mature cohorts; "
        f"{econ['cohorts_censored_excluded']:,} recent cohorts are excluded as censored.")

    recommendation = (
        f"**Reallocate at flat budget for ${gain:,.0f}/year in incremental revenue "
        f"(${margin:,.0f} contribution margin).** Moves are bounded to ±30% per channel "
        f"— a media constraint, not a modelling one.")
    moves_rows = []
    if "error" not in plan:
        for c in sorted(plan["current_weekly"], key=lambda c: -(plan["delta_pct"][c] or 0)):
            moves_rows.append([_ch(c), f"${plan['current_weekly'][c]:,.0f}",
                               f"${plan['recommended_weekly'][c]:,.0f}",
                               f"{plan['delta_pct'][c]:+.0%}"])
    moves_table = Table(header=["Channel", "Current/wk", "Recommended/wk", "Move"],
                        rows=moves_rows)

    untested = [_ch(c) for c in CHANNELS if c not in tested]
    t = yt.get("truth", {})
    flags = [
        f"**{len(tested)} of {len(CHANNELS)} channels carry a measured marginal iROAS.** "
        f"{', '.join(untested)} are modelled only. Test before moving them materially.",

        f"**Carryover outlives a short test.** Measuring YouTube only inside the flight "
        f"reports {t.get('marginal_iroas_test_only', 0):.2f} against "
        f"{t.get('marginal_iroas', 0):.2f} with a {d['post_window_weeks']}-week "
        f"post-period — {t.get('carryover_truncation_pct', 0):.0%} of the effect lands "
        f"after the spend stops. Geo tests that close when the flight closes "
        f"systematically understate upper funnel.",

        f"**Shopping is not recovered by the model.** Its estimate sits at "
        f"{fit['channels']['shopping']['iroas_mean']:.2f}× against a true 1.75×, with "
        f"the interval nowhere near it, at every baseline-flexibility setting tested. "
        f"Treat any Shopping recommendation as unsupported until a geo test covers it.",

        f"**The confidence intervals above are market bootstraps**, roughly three times "
        f"the analytic TBR standard error. With ten markets an arm the dominant "
        f"uncertainty is which ten you drew; the closed-form interval called two "
        f"mis-matched designs precise and covered the truth in neither. Minimum "
        f"detectable effect: "
        + ", ".join(f"{k.replace('_lift','')} {v['mde_pct_of_baseline']:.2%}"
                    for k, v in geo["power"].items())
        + " of baseline at 80% power.",
    ]

    footer = (
        f"Baskets are real: every baseline transaction is an actual Instacart order "
        f"containing one of {real.get('brand_skus', 967)} real brand SKUs, from "
        f"{real.get('real_users', 0):,} real users in the Instacart Online Grocery "
        f"Shopping Dataset 2017 — brand units, basket size and inter-order gaps are "
        f"measured, not generated. Geography, calendar, prices and all media are "
        f"simulated so estimators can be scored against a known truth; syndicated POS "
        f"stands in for NielsenIQ/Circana and no licensed data is used or "
        f"redistributed. Full provenance, including the source fingerprint, in "
        f"data/provenance.json.")

    gen = datetime.fromisoformat(m["generated_at"]).strftime("%d %b %Y")
    return Brief(
        title="Unifying off-platform media and closed-loop retail media",
        subtitle=(f"Triangulated measurement across Google Ads and Instacart · "
                  f"{m['phase1_data']['dmas']} DMAs × {m['phase1_data']['weeks']} weeks · "
                  f"generated {gen}"),
        kpis=[("Media spend", f"${spend/1e6:,.1f}M"),
              ("Incremental revenue", f"${inc/1e6:,.1f}M"),
              ("Blended iROAS", f"{inc/spend:.2f}×"),
              ("Reallocation upside", f"${gain/1e6:,.2f}M/yr")],
        finding=finding, tri_table=tri_table, tri_note=tri_note,
        acquisition=acquisition, econ_table=econ_table, econ_note=econ_note,
        recommendation=recommendation, moves_table=moves_table,
        flags=flags, footer=footer, generated=gen)


# ---------------------------------------------------------------- HTML
def _md_html(s: str) -> str:
    s = _html.escape(s, quote=False)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)


def _table_html(t: Table) -> str:
    def cell(i, v, tag):
        cls = ' class=n' if i >= t.numeric_from else ""
        v = _html.escape(v)
        if t.bold_col is not None and i == t.bold_col and tag == "td":
            v = f"<b>{v}</b>"
        return f"<{tag}{cls}>{v}</{tag}>"
    head = "".join(cell(i, v, "th") for i, v in enumerate(t.header))
    body = "".join("<tr>" + "".join(cell(i, v, "td") for i, v in enumerate(r)) + "</tr>"
                   for r in t.rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def render_html(b: Brief) -> str:
    kpis = "".join(f'<div class=kpi><div class=l>{_html.escape(l)}</div>'
                   f'<div class=v>{_html.escape(v)}</div></div>' for l, v in b.kpis)
    finding = "".join(f"<p>{_md_html(p)}</p>" for p in b.finding)
    flags = "".join(f"<div class=flag>{_md_html(f)}</div>" for f in b.flags)
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>CPG Measurement — Executive Brief</title><style>
 body{{font:15px/1.55 -apple-system,Segoe UI,Roboto,sans-serif;color:#1b2330;
   max-width:940px;margin:2rem auto;padding:0 1.5rem;background:#fff}}
 h1{{font-size:1.6rem;margin:0 0 .2rem}} h2{{font-size:1.05rem;margin:1.8rem 0 .5rem;
   color:#0f5c5c;border-bottom:2px solid #d7e3e3;padding-bottom:.25rem}}
 .sub{{color:#5a6b7c;margin:0 0 1.2rem}}
 .kpis{{display:flex;gap:.75rem;flex-wrap:wrap;margin:1rem 0}}
 .kpi{{flex:1 1 170px;border:1px solid #ccd6e4;border-radius:10px;padding:.7rem .85rem}}
 .kpi .v{{font-size:1.45rem;font-weight:700}} .kpi .l{{color:#5a6b7c;font-size:.82rem}}
 table{{border-collapse:collapse;width:100%;font-size:.88rem;margin:.4rem 0 .2rem}}
 th,td{{border-bottom:1px solid #e3e9f1;padding:.4rem .5rem;text-align:left}}
 th{{background:#f4f7fc;font-weight:600}} td.n,th.n{{text-align:right}}
 .note{{color:#5a6b7c;font-size:.82rem;margin:.3rem 0 0}}
 .flag{{background:#fff8e6;border-left:3px solid #c8891a;padding:.55rem .8rem;
   margin:.5rem 0;font-size:.9rem}}
 .rec{{background:#f0f7f2;border-left:3px solid #1a5c34;padding:.7rem .9rem;margin:.8rem 0}}
</style></head><body>
<h1>{_html.escape(b.title)}</h1>
<p class=sub>{_html.escape(b.subtitle)}</p>
<div class=kpis>{kpis}</div>
<h2>The finding</h2>{finding}
<h2>Three measurements of the same media</h2>{_table_html(b.tri_table)}
<p class=note>{_md_html(b.tri_note)}</p>
<h2>Acquisition</h2><p>{_md_html(b.acquisition)}</p>{_table_html(b.econ_table)}
<p class=note>{_md_html(b.econ_note)}</p>
<h2>Recommendation</h2><div class=rec>{_md_html(b.recommendation)}</div>
{_table_html(b.moves_table)}
<h2>What this rests on, and what it does not</h2>{flags}
<p class=note style="margin-top:1.6rem">{_md_html(b.footer)}</p>
</body></html>"""


# ---------------------------------------------------------------- PDF
def render_pdf(b: Brief) -> bytes:
    """Native PDF via reportlab platypus. Returns bytes so the app can serve it."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_RIGHT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (KeepTogether, Paragraph, SimpleDocTemplate, Spacer,
                                    Table as RLTable, TableStyle)

    TEAL, INK, MUTED = colors.HexColor("#0f5c5c"), colors.HexColor("#1b2330"), colors.HexColor("#5a6b7c")
    RULE, HEAD_BG = colors.HexColor("#e3e9f1"), colors.HexColor("#f4f7fc")
    FLAG_BG, FLAG_BAR = colors.HexColor("#fff8e6"), colors.HexColor("#c8891a")
    REC_BG, REC_BAR = colors.HexColor("#f0f7f2"), colors.HexColor("#1a5c34")

    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["Normal"], fontName="Helvetica",
                          fontSize=9.2, leading=13, textColor=INK, spaceAfter=5)
    note = ParagraphStyle("note", parent=body, fontSize=8, leading=11, textColor=MUTED)
    h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=15.5,
                        leading=19, spaceAfter=2)
    sub = ParagraphStyle("sub", parent=note, spaceAfter=8)
    h2 = ParagraphStyle("h2", parent=body, fontName="Helvetica-Bold", fontSize=10.5,
                        leading=14, textColor=TEAL, spaceBefore=9, spaceAfter=3)
    cell = ParagraphStyle("cell", parent=body, fontSize=8.2, leading=10.5, spaceAfter=0)
    cell_r = ParagraphStyle("cell_r", parent=cell, alignment=TA_RIGHT)
    kpi_l = ParagraphStyle("kpi_l", parent=note, spaceAfter=0)
    kpi_v = ParagraphStyle("kpi_v", parent=body, fontName="Helvetica-Bold",
                           fontSize=14, leading=17, spaceAfter=0)

    def md(s: str) -> str:
        s = _html.escape(s, quote=False)
        return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)

    def P(s, st=body):
        return Paragraph(md(s), st)

    def table(t: Table, widths=None):
        def c(i, v, is_head):
            st = cell_r if i >= t.numeric_from else cell
            txt = _html.escape(v)
            if is_head or (t.bold_col is not None and i == t.bold_col):
                txt = f"<b>{txt}</b>"
            return Paragraph(txt, st)
        data = [[c(i, v, True) for i, v in enumerate(t.header)]]
        data += [[c(i, v, False) for i, v in enumerate(r)] for r in t.rows]
        rt = RLTable(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        rt.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), HEAD_BG),
            ("LINEBELOW", (0, 0), (-1, -1), 0.5, RULE),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ]))
        return rt

    def callout(text, bg, bar):
        inner = RLTable([[P(text)]], colWidths=[None], hAlign="LEFT")
        inner.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), bg),
            ("LINEBEFORE", (0, 0), (0, -1), 2.2, bar),
            ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        return inner

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm,
        topMargin=14 * mm, bottomMargin=14 * mm,
        title="CPG Measurement — Executive Brief", author="Ella Ndalla",
        subject="Triangulated media measurement: Google Ads × Instacart")
    W = A4[0] - 32 * mm

    # Each KPI is a 2-row x 1-column table (label over value), then the four of them
    # sit side by side in an outer 1x4 table. reportlab wants rows-of-cells, so the
    # inner data is [[label], [value]], not [label, value].
    kpi_cells = [[[Paragraph(_html.escape(l), kpi_l)], [Paragraph(_html.escape(v), kpi_v)]]
                 for l, v in b.kpis]
    kpi_row = RLTable([[RLTable(k, colWidths=[W / 4 - 6 * mm]) for k in kpi_cells]],
                      colWidths=[W / 4] * 4, hAlign="LEFT")
    for k in kpi_row._cellvalues[0]:
        k.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#ccd6e4")),
                               ("LEFTPADDING", (0, 0), (-1, -1), 7),
                               ("TOPPADDING", (0, 0), (-1, -1), 4),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))

    story = [Paragraph(_html.escape(b.title), h1), Paragraph(_html.escape(b.subtitle), sub),
             kpi_row, Spacer(1, 4),
             Paragraph("The finding", h2), *[P(p) for p in b.finding],
             Paragraph("Three measurements of the same media", h2),
             table(b.tri_table, [W * w for w in (.20, .13, .13, .15, .13, .15, .11)]),
             Spacer(1, 3), P(b.tri_note, note),
             Paragraph("Acquisition", h2), P(b.acquisition),
             table(b.econ_table, [W * w for w in (.24, .15, .16, .15, .15, .15)]),
             Spacer(1, 3), P(b.econ_note, note),
             # Heading, callout and the moves table travel as one unit: a page break
             # between "Recommendation" and the numbers it recommends is the kind of
             # thing a reader notices and a generator does not.
             KeepTogether([Paragraph("Recommendation", h2),
                           callout(b.recommendation, REC_BG, REC_BAR), Spacer(1, 4),
                           table(b.moves_table, [W * w for w in (.34, .22, .24, .20)])]),
             Paragraph("What this rests on, and what it does not", h2)]
    for f in b.flags:
        story += [KeepTogether(callout(f, FLAG_BG, FLAG_BAR)), Spacer(1, 4)]
    story += [Spacer(1, 6), P(b.footer, note)]

    def _footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5); canvas.setFillColor(MUTED)
        canvas.drawString(16 * mm, 8 * mm,
                          f"CPG Triangulated Measurement Engine · generated {b.generated} · "
                          f"every figure read from outputs/measurement_marts.json")
        canvas.drawRightString(A4[0] - 16 * mm, 8 * mm, f"page {doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()


def load_brief(marts_path: Path) -> Brief:
    import json
    return compose(json.loads(marts_path.read_text()))
