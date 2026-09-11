"""Phase 5 — the interactive scenario planner, with the measurement lead on every tab.

Five tabs, one certified artefact. Every figure on this page is read from
`outputs/measurement_marts.json`; nothing here fits a model, and nothing recomputes a
number the pipeline already produced. If a figure appears here that is not in the
marts, that is a bug.

Design notes
------------
Three levels of ground, each lighter than the one behind it — page, section card, then
the white bordered panels that hold every KPI and every chart. Separation comes from
that ladder rather than from heavy rules, and the borders define the edge rather than
doing the work alone.

One section renders at a time, behind a segmented rail, rather than `st.tabs`.
Streamlit builds every tab on every rerun and hides the inactive ones with CSS, and a
`st.dataframe` built inside a hidden container measures its parent at zero width — the
tables come up as slivers until the window is resized.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import CFG, CHANNELS, OFF_PLATFORM, ON_PLATFORM
from agent import measurement_agent as MA
from app import brief as BRIEF

st.set_page_config(page_title="CPG Triangulated Measurement Engine", layout="wide")

CSS = """
<style>
  [data-testid="stAppViewContainer"] {background:#dde4ee;}
  [data-testid="stHeader"] {background:transparent;}
  section[data-testid="stSidebar"] {background:#d7dfea;}
  div[class*="st-key-card-"] {
    background:#f4f7fc; border:1px solid #c9d4e3; border-radius:12px;
    padding:1.05rem 1.15rem 1.2rem;
    box-shadow:0 1px 2px rgba(16,24,40,.06), 0 6px 14px rgba(16,24,40,.05);
  }
  div[class*="st-key-card-"] .band h3 {
    margin:-1.05rem -1.15rem 1rem; border-radius:11px 11px 0 0;
  }
  .band h3 {margin-top:0; padding:.5rem .9rem; border-radius:6px; color:#fff;
            font-size:1.05rem; font-weight:600;}
  .b-teal h3  {background:#14807a;}
  .b-green h3 {background:#1a5c34;}
  .b-slate h3 {background:#334a63;}
  .b-plum h3  {background:#5b3a72;}
  div[class*="st-key-panel-"] {
    background:#fff; border:1px solid #ccd6e4; border-radius:10px;
    padding:.9rem 1rem .75rem; margin-bottom:.55rem;
    box-shadow:0 1px 2px rgba(16,24,40,.04);
  }
  div[data-testid="stMetric"] {
    background:#fff; border:1px solid #ccd6e4; border-radius:10px;
    padding:.75rem .9rem .65rem; min-height:6rem;
  }
  div[data-testid="stMetricValue"] {font-size:1.5rem;}
  div[data-testid="stButtonGroup"] button[data-variant="segmented_control"] {
    font-size:.98rem; font-weight:600; padding:.5rem 1rem;
  }
  div[data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"],
  div[data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"] * {
    background:#0f5c5c !important; color:#fff !important;
  }
  @media (prefers-color-scheme: dark) {
    [data-testid="stAppViewContainer"] {background:#0e1117;}
    section[data-testid="stSidebar"] {background:#141a22;}
    div[class*="st-key-card-"] {background:#181e27; border-color:#2b3441; box-shadow:none;}
    div[class*="st-key-panel-"], div[data-testid="stMetric"] {
      background:#212a36; border-color:#354254; box-shadow:none;
    }
    div[data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"],
    div[data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"] * {
      background:#14807a !important; color:#fff !important;
    }
  }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def _t(text: str) -> str:
    """Escape `$` — Streamlit reads a pair of them in markdown as LaTeX."""
    return text.replace("$", r"\$")


def card(key: str):
    return st.container(key=f"card-{key}")


@contextmanager
def panel(key: str, title: str = ""):
    with st.container(key=f"panel-{key}"):
        if title:
            st.markdown(f"**{title}**")
        yield


def band(title: str, tone: str = "b-teal") -> None:
    st.markdown(f'<div class="band {tone}"><h3>{title}</h3></div>', unsafe_allow_html=True)


@st.cache_data
def load() -> dict:
    return json.loads(CFG.marts_path.read_text()) if CFG.marts_path.exists() else {}


M = load()
if not M:
    st.error("No certified marts found. Run `python run_pipeline.py` first.")
    st.stop()

TRI = M["triangulation"]
GEO = M["phase3_experiment"]
CR = M["phase4_clean_room"]
PLAN = M["phase5_plan"]
ECON = M["unit_economics"]
FITS = M["phase2_mmm"]
CAL_CHANNELS = {v["channel"] for v in GEO["arms"].values()}
# The headline figures come from the fit the pipeline nominated, which is the
# CONTROLLED one — the calibrated fit converges and still recovers worse. See
# README finding 6. Falls back for marts written before `plan_fit` existed.
PLAN_FIT = M.get("plan_fit", "controlled")
PLAN = M["phase5_plan"]

TABS = ["1 · Executive Summary", "2 · Triangulation", "3 · Clean Room",
        "4 · LTV & Acquisition", "5 · Scenario Planner"]

PROMPTS = {
    "exec": ["What's the bottom line?", "How much of this can I trust?",
             "Where do these numbers come from?"],
    "tri": ["What did the geo experiment measure for youtube?",
            "Why did calibration change the search estimate?",
            "Do the three methods agree?"],
    "cr": ["Can I trust last-touch attribution?",
           "What does the Markov model say?", "What was suppressed for privacy?"],
    "ltv": ["What is the LTV and CAC by channel?",
            "Which channel acquires the best customers?",
            "How long is payback on youtube?"],
    "plan": ["Where should we reallocate budget?",
             "Shift 60% of search into youtube",
             "What does the forecast say for next quarter?"],
}


# ---------------------------------------------------------------- header
def header() -> None:
    st.markdown(
        "<div style='background:#0f5c5c;padding:.7rem 1rem;border-radius:10px;"
        "display:flex;flex-wrap:wrap;align-items:baseline;gap:.5rem 1rem;"
        "justify-content:space-between;'>"
        "<span style='color:#fff;font-size:1.5rem;font-weight:700;'>"
        "CPG Triangulated Measurement Engine</span>"
        "<span style='color:#bfe4e0;'>Google Ads &times; Instacart · "
        f"{M['phase1_data']['dmas']} DMAs &times; {M['phase1_data']['weeks']} weeks</span></div>",
        unsafe_allow_html=True)
    st.markdown(
        "<div style='color:#5a6b7c;font-size:.9rem;padding:.25rem 0 .1rem;'>"
        "Bayesian MMM calibrated on a geo experiment, cross-checked in a clean room · "
        "independent portfolio work</div>", unsafe_allow_html=True)
    cal = FITS[PLAN_FIT]
    st.caption(_t(
        f"Certified {M['generated_at'][:10]} · Meridian {PLAN_FIT} fit, "
        f"{cal['draws']:,} posterior draws, "
        f"max r-hat {cal['diagnostics']['max_rhat']:.3f} · "
        f"iROAS recovery {cal['recovery']['mean_abs_iroas_error']:.2f} mean absolute "
        f"error against planted truth"))


# ---------------------------------------------------------------- 1 · executive
def _alerts() -> list[tuple[str, str]]:
    """Derived from the marts, never typed. Each one appears when the pipeline
    produces the condition and disappears when it does not."""
    out = []
    h = TRI["headline"]
    out.append(("warning", _t(
        f"**Last-touch attribution credits media with {h['phantom_credit_last_touch']:.0%} "
        f"more conversions than media caused.** Only "
        f"{h['media_caused_share_of_conversions']:.0%} of conversions were media-driven "
        f"at all. Every path model on tab 3 assigns 100% of them to a channel — the "
        f"disagreement between those models is smaller than their shared error.")))
    if abs(h["gqv_control_worth_on_search"]) > 0.2:
        out.append(("warning", _t(
            f"**Search is endogenous.** Adding Google Query Volume as a control moved "
            f"its estimated iROAS by {h['gqv_control_worth_on_search']:+.2f}. Paid "
            f"search spend follows category demand, so a model that cannot see demand "
            f"credits Search for it.")))
    uncal = [c for c in CHANNELS if c not in CAL_CHANNELS]
    out.append(("info", _t(
        f"**{len(CAL_CHANNELS)} of {len(CHANNELS)} channels carry a measured marginal "
        f"iROAS.** {', '.join(c.replace('_', ' ') for c in uncal)} are modelled only — "
        f"their posteriors are informed by the data and by the calibrated channels, not "
        f"by a controlled contrast. Test before you move them.")))
    for arm, v in GEO["arms"].items():
        t = v["truth"]
        if t["carryover_truncation_pct"] > 0.10:
            out.append(("info", _t(
                f"**{v['channel'].replace('_', ' ')}'s carryover outlives the test "
                f"window.** Measuring only inside the flight reports "
                f"{t['marginal_iroas_test_only']:.2f}; the "
                f"{GEO['design']['post_window_weeks']}-week post-period recovers "
                f"{t['carryover_truncation_pct']:.0%} more effect. A geo test that "
                f"closes when the flight closes understates high-adstock media.")))
    return out


def tab_exec() -> None:
    band("1 · Executive Summary")
    cal = FITS[PLAN_FIT]
    spend = sum(v["spend"] for v in cal["channels"].values())
    inc = sum(v["incremental_revenue"] for v in cal["channels"].values())

    h = st.columns(4)
    h[0].metric("Media spend", f"${spend/1e6:,.1f}M",
                help="Three years, six channels, 30 DMAs.")
    h[1].metric("Incremental revenue", f"${inc/1e6:,.1f}M",
                help="Calibrated MMM posterior mean — what media caused, on "
                     "omnichannel POS.")
    h[2].metric("Blended iROAS", f"{inc/spend:,.2f}x")
    if "error" not in PLAN:
        h[3].metric("Reallocation upside",
                    f"${PLAN['revenue_gain_annualised']/1e6:,.2f}M/yr",
                    f"${PLAN['margin_gain_annualised']/1e6:,.2f}M margin",
                    help="Flat budget, ±30% per-channel moves.")
    else:
        h[3].metric("Reallocation upside", "—")

    left, right = st.columns(2)
    with left:
        with panel("waterfall", "Incrementality waterfall — where the revenue comes from"):
            base = inc / max(cal["recovery"]["mean_abs_iroas_error"], 1e-9) * 0  # noqa
            rows = [{"component": "Baseline demand",
                     "revenue": M["forecast"].get("cumulative_baseline", 0) or 0}]
            off = sum(cal["channels"][c]["incremental_revenue"] for c in OFF_PLATFORM)
            on = sum(cal["channels"][c]["incremental_revenue"] for c in ON_PLATFORM)
            rows = [
                {"component": "Off-platform (Google Ads)", "revenue": off},
                {"component": "On-platform (Instacart RMN)", "revenue": on},
            ]
            df = pd.DataFrame(rows).set_index("component")
            st.bar_chart(df, height=210)
            st.caption(_t(
                f"Off-platform media drives ${off/1e6:,.1f}M of incremental revenue "
                f"against ${on/1e6:,.1f}M from retail media — but only "
                f"{sum(M['provenance']['planted_truth']['instacart_share'][c] for c in OFF_PLATFORM)/3:.0%} "
                f"of the off-platform effect lands on Instacart, which is why a "
                f"retailer-only view under-reads it."))
    with right:
        with panel("channels", "Modelled iROAS by channel"):
            d = pd.DataFrame([
                {"channel": c, "modelled": v["iroas_mean"], "true": v["true_iroas"]}
                for c, v in cal["channels"].items()]).set_index("channel")
            st.bar_chart(d, height=210, stack=False)
            st.caption("Posterior mean against the planted truth. The synthetic harness "
                       "is what makes 'the model is right' a measurable claim rather "
                       "than a reassuring one.")

    with panel("alerts", "Executive alerts"):
        for tone, msg in _alerts():
            (st.warning if tone == "warning" else st.info)(
                msg, icon="⚠️" if tone == "warning" else "ℹ️")


# ---------------------------------------------------------------- 2 · triangulation
def tab_tri() -> None:
    band("2 · Triangulation — three methods, one media plan", "b-green")
    rec = {k: v["recovery"] for k, v in FITS.items()}
    m = st.columns(3)
    m[0].metric("Naive MMM error", f"{rec['naive']['mean_abs_iroas_error']:.2f}",
                help="Mean absolute iROAS error, no query-volume control.")
    m[1].metric("Controlled MMM error", f"{rec['controlled']['mean_abs_iroas_error']:.2f}",
                f"{rec['controlled']['mean_abs_iroas_error'] - rec['naive']['mean_abs_iroas_error']:+.2f} vs naive")
    m[2].metric("Calibrated MMM error", f"{rec['calibrated']['mean_abs_iroas_error']:.2f}",
                f"{rec['calibrated']['mean_abs_iroas_error'] - rec['controlled']['mean_abs_iroas_error']:+.2f} vs controlled",
                help="Geo-experiment marginal iROAS as a Bayesian prior.")

    with panel("tri-table", "Every measurement of every channel"):
        rows = []
        for c, v in TRI["by_channel"].items():
            rows.append({
                "channel": c, "true iROAS": v["true_iroas"],
                "MMM naive": v["mmm_naive"], "MMM +GQV": v["mmm_controlled"],
                "MMM calibrated": v["mmm_calibrated"],
                "geo marginal": v["geo_marginal_iroas"],
                "last-touch credit": v["last_touch_credit_ratio"],
                "calibrated": c in CAL_CHANNELS,
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True,
                     column_config={
                         "true iROAS": st.column_config.NumberColumn(format="%.2fx"),
                         "MMM naive": st.column_config.NumberColumn(format="%.2fx"),
                         "MMM +GQV": st.column_config.NumberColumn(format="%.2fx"),
                         "MMM calibrated": st.column_config.NumberColumn(format="%.2fx"),
                         "geo marginal": st.column_config.NumberColumn(format="%.2fx"),
                         "last-touch credit": st.column_config.NumberColumn(format="%.2fx"),
                         "calibrated": st.column_config.CheckboxColumn("geo-tested"),
                     })
        st.caption("Average and marginal returns are different quantities. The MMM "
                   "columns are averages over three years; the geo column is the next "
                   "dollar, measured. Under saturation the second is lower, and reading "
                   "them as the same number is how a calibrated model goes wrong.")

    left, right = st.columns(2)
    with left:
        with panel("geo-design", "Geo experiment design"):
            d = GEO["design"]
            st.dataframe(pd.DataFrame([
                {"arm": k, "channels": ", ".join(v["channels"]) or "—",
                 "markets": v["markets"]} for k, v in d["arms"].items()]),
                width="stretch", hide_index=True)
            st.caption(_t(
                f"{d['test_weeks']}-week test at {d['spend_multiplier']:.1f}x spend, "
                f"{d['post_window_weeks']}-week post-period, {d['pretest_weeks']}-week "
                f"pretest. {d['assignment'].capitalize()}. Three arms rather than two: "
                f"a single arm lifting two channels identifies their combined effect "
                f"only, and splitting that into two per-channel priors would launder an "
                f"unidentified quantity into two facts."))
    with right:
        with panel("geo-read", "Geo readout"):
            rows = []
            for arm, v in GEO["arms"].items():
                rows.append({
                    "arm": arm, "channel": v["channel"],
                    "marginal iROAS": v["marginal_iroas"],
                    "CI90 low": v["marginal_iroas_ci90"][0],
                    "CI90 high": v["marginal_iroas_ci90"][1],
                    "TBR p": v["tbr"]["p_value"],
                    "DiD p": v["did"]["p_value"],
                    "true": v["truth"]["marginal_iroas"],
                    "recovered": v["recovers_truth_in_ci90"],
                })
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True,
                         column_config={"recovered": st.column_config.CheckboxColumn()})
            mde = {k: v["mde_pct_of_baseline"] for k, v in GEO["power"].items()}
            st.caption(_t(
                "TBR is the primary estimator; DiD with market-clustered errors is the "
                "cross-check, and it leans on a different assumption on purpose. "
                "Minimum detectable effect: "
                + ", ".join(f"{k} {v:.2%}" for k, v in mde.items())
                + " of baseline — reported next to the result so a null reads as "
                  "'too small to see' rather than 'not there'."))


# ---------------------------------------------------------------- 3 · clean room
def tab_cr() -> None:
    band("3 · Clean Room — path models against the truth", "b-slate")
    p, t = CR["panel"], CR["truth"]
    m = st.columns(3)
    m[0].metric("Converting journeys", f"{p['converting_journeys']:,}",
                f"{p['mean_touches_converting']:.0f} touches each")
    m[1].metric("Media-caused conversions", f"{t['media_caused_share']:.0%}",
                help="The rest are baseline demand — purchases that would have "
                     "happened anyway.")
    m[2].metric("Phantom credit, last touch",
                f"{CR['models']['last_touch']['phantom_credit_share']:.0%}",
                help="Share of assigned credit that is for conversions media did "
                     "not cause.")

    with panel("cr-models", "Attribution models, scored against the causal truth"):
        rows = []
        for name, v in CR["models"].items():
            row = {"model": name,
                   "credit assigned": v["total_credit_assigned"],
                   "phantom share": v["phantom_credit_share"],
                   "rank corr vs truth": v["rank_correlation_with_truth"]}
            row.update({c: v["credit_ratio"][c] for c in CHANNELS})
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True,
                     column_config={
                         "phantom share": st.column_config.NumberColumn(format="percent"),
                         **{c: st.column_config.NumberColumn(format="%.2fx")
                            for c in CHANNELS}})
        st.caption("Credit ratio is what a model gives a channel over what it earned. "
                   "Every model assigns 100% of conversions to media, so every ratio is "
                   "above 1 on average — the models differ in how they misallocate, not "
                   "in whether they do.")

    left, right = st.columns(2)
    with left:
        with panel("cr-privacy", "Privacy suppression audit"):
            pv = CR["privacy"]
            # Every value is a string: mixing ints and a formatted percentage in one
            # column makes Arrow fall back to object dtype and emit a conversion error
            # on serialisation. The table still renders, which is how this kind of
            # thing survives into production.
            st.dataframe(pd.DataFrame([
                {"metric": "k-anonymity floor", "value": f"{pv['k_anonymity']:,}"},
                {"metric": "min conversions per cell",
                 "value": f"{pv['min_cell_conversions']:,}"},
                {"metric": "distinct paths", "value": f"{pv['distinct_paths']:,}"},
                {"metric": "paths suppressed", "value": f"{pv['paths_suppressed']:,}"},
                {"metric": "conversions withheld",
                 "value": f"{pv['conversions_withheld_pct']:.1%}"},
            ]), width="stretch", hide_index=True)
            st.caption(_t(
                f"Paths are {pv['path_definition']} before reporting. Raw verbatim "
                f"paths at {p['mean_touches_converting']:.0f} touches are close to a "
                f"fingerprint — reporting them suppressed most of the volume under the "
                f"k floor, which is the control doing its job on a query that should "
                f"not have been written that way."))
    with right:
        with panel("cr-acq", "Acquisition composition by causing channel"):
            a = CR["acquisition"]["by_channel"]
            d = pd.DataFrame([{"channel": c, "NTB rate": v["ntb_rate"]}
                              for c, v in a.items()]).set_index("channel")
            st.bar_chart(d, height=210)
            st.caption(_t(
                f"Share of each channel's caused conversions that are New-To-Brand, "
                f"against a baseline rate of {CR['acquisition']['baseline_ntb_rate']:.1%}. "
                f"This is the composition question the geo test could not resolve — new "
                f"customers are a few percent of purchases, so 20 markets cannot see it "
                f"and 2.7 million journeys can."))


# ---------------------------------------------------------------- 4 · LTV
def tab_ltv() -> None:
    band("4 · LTV & Acquisition", "b-plum")
    rows = sorted(ECON["by_channel"].items(), key=lambda kv: -(kv[1]["ltv_to_cac"] or 0))
    best = rows[0]
    m = st.columns(3)
    m[0].metric("Cohorts measured", f"{ECON['cohorts_observed']:,}",
                f"{ECON['cohorts_censored_excluded']:,} excluded as censored",
                help="Only customers with a full 52 weeks of observable history.")
    m[1].metric("Blended 52-week LTV", f"${ECON['blended_ltv_52w']:,.2f}")
    m[2].metric("Best LTV:CAC", f"{best[1]['ltv_to_cac']:.2f}x",
                best[0].replace("_", " "))

    with panel("ltv-table", "Cohort economics by acquisition channel"):
        st.dataframe(pd.DataFrame([
            {"channel": c, "acquired": v["customers_acquired"],
             "LTV 52w": v["ltv_52w"], "LTV index": v["ltv_index_vs_blended"],
             "CAC": v["cac"], "LTV:CAC": v["ltv_to_cac"],
             "payback (mo)": v["payback_months"],
             "acq share of spend": v["acquisition_share_of_spend"]}
            for c, v in rows]), width="stretch", hide_index=True,
            column_config={
                "LTV 52w": st.column_config.NumberColumn(format="$%.2f"),
                "CAC": st.column_config.NumberColumn(format="$%.2f"),
                "LTV:CAC": st.column_config.NumberColumn(format="%.2fx"),
                "acq share of spend": st.column_config.NumberColumn(format="percent")})
        st.caption(_t(
            "CAC is charged against the acquisition-attributable share of each "
            "channel's spend, not the whole line — most media dollars drive repeat "
            "purchase, and loading all of them onto new customers makes every channel "
            "look like it destroys value. LTV is a measured 52-week forward sum on "
            "mature cohorts only."))

    if ECON.get("cac_reported_vs_true"):
        with panel("ltv-cac", "What acquisition costs, and what your attribution tool says it costs"):
            d = ECON["cac_reported_vs_true"]
            st.dataframe(pd.DataFrame([
                {"channel": c, "true CAC": v["cac_true"],
                 "CAC as attributed": v["cac_as_attributed"], "ratio": v["ratio"]}
                for c, v in d.items() if isinstance(v, dict)]),
                width="stretch", hide_index=True,
                column_config={
                    "true CAC": st.column_config.NumberColumn(format="$%.2f"),
                    "CAC as attributed": st.column_config.NumberColumn(format="$%.2f"),
                    "ratio": st.column_config.NumberColumn(format="%.2fx")})
            st.caption("The gap is what a brand would get wrong planning acquisition "
                       "spend off last-touch credit — the attribution gap, priced in "
                       "dollars per customer.")


# ---------------------------------------------------------------- 5 · planner
def tab_plan() -> None:
    band("5 · Scenario Planner & Forecast", "b-green")
    if "error" in PLAN:
        st.error(f"The optimiser did not produce a plan on this run: {PLAN['error']}")
        return

    cur = PLAN["current_weekly"]
    with panel("alloc", "Budget allocator"):
        st.caption(_t(
            f"Bounded by {PLAN['constraint']}. The bound is a media constraint, not a "
            f"modelling one: contracts, creative lead times and platform minimums mean "
            f"a larger move cannot be bought inside a quarter. Sliders travel further "
            f"than the bound on purpose — a limit you cannot reach is a limit you "
            f"cannot see."))
        c1, c2 = st.columns([3, 1])
        with c2:
            if st.button("Apply optimiser plan", width="stretch"):
                for c in cur:
                    st.session_state[f"sl_{c}"] = float(PLAN["recommended_weekly"][c])
                st.rerun()
            if st.button("Reset to current", width="stretch"):
                for c in cur:
                    st.session_state[f"sl_{c}"] = float(cur[c])
                st.rerun()
        cols = st.columns(2)
        plan = {}
        for i, c in enumerate(cur):
            st.session_state.setdefault(f"sl_{c}", float(cur[c]))
            with cols[i % 2]:
                plan[c] = st.slider(c.replace("_", " "),
                                    min_value=float(cur[c]) * 0.4,
                                    max_value=float(cur[c]) * 1.8,
                                    step=max(float(cur[c]) * 0.01, 1.0),
                                    format="$%.0f", key=f"sl_{c}")

    total_now, total_new = sum(cur.values()), sum(plan.values())
    breaches = [f"{c.replace('_',' ')} moves {plan[c]/cur[c]-1:+.0%}, beyond the ±30% cap"
                for c in cur if abs(plan[c] / cur[c] - 1) > 0.30]
    if abs(total_new / total_now - 1) > 0.10:
        breaches.append(f"total budget moves {total_new/total_now-1:+.0%}, "
                        f"beyond the ±10% validated range")

    with panel("impact", "Impact simulator"):
        for b in breaches:
            st.error(_t(b), icon="🛑")
        if breaches:
            st.info("Value figures are withheld outside the validated envelope — the "
                    "response surface would be extrapolating, so any number here would "
                    "be arithmetic rather than a measurement.")
        else:
            # Linear interpolation between the two certified points only. The response
            # surface itself lives in the Meridian posterior and is not shipped to the
            # browser; pretending to evaluate it here would be inventing a curve.
            rec = PLAN["recommended_weekly"]
            span = sum(abs(rec[c] - cur[c]) for c in cur) or 1.0
            moved = sum(min(abs(plan[c] - cur[c]),
                            abs(rec[c] - cur[c])) * np.sign(
                            (plan[c] - cur[c]) * (rec[c] - cur[c]) or 1) for c in cur)
            frac = float(np.clip(moved / span, -1, 1))
            gain = PLAN["revenue_gain_annualised"] * frac
            e = st.columns(3)
            e[0].metric("Projected annual gain", f"${gain:,.0f}",
                        f"{total_new/total_now-1:+.1%} budget")
            e[1].metric("Contribution margin", f"${gain*CFG.gross_margin:,.0f}")
            e[2].metric("Toward optimiser plan", f"{frac:.0%}",
                        help="How far this allocation has moved along the path from the "
                             "current plan to the optimiser's.")
            st.caption("Interpolated between two certified points — the current plan and "
                       "the optimiser's — not evaluated on a curve reconstructed in the "
                       "browser.")

    with panel("opt", "Optimiser plan"):
        st.dataframe(pd.DataFrame([
            {"channel": c, "current/wk": cur[c],
             "recommended/wk": PLAN["recommended_weekly"][c],
             "move": PLAN["delta_pct"][c], "your slider": plan[c]}
            for c in cur]), width="stretch", hide_index=True,
            column_config={
                "current/wk": st.column_config.NumberColumn(format="$%.0f"),
                "recommended/wk": st.column_config.NumberColumn(format="$%.0f"),
                "your slider": st.column_config.NumberColumn(format="$%.0f"),
                "move": st.column_config.NumberColumn(format="percent")})

    fc = M.get("forecast") or {}
    if fc.get("weekly_path"):
        with panel("fc", "Forecast"):
            d = pd.DataFrame(fc["weekly_path"]).set_index("week_start")
            st.line_chart(d, height=230)
            st.caption(_t(
                f"{fc['method']}. Only the baseline is forecast; the plan lines are the "
                f"fitted response surface evaluated at each budget. Labelling a model "
                f"evaluation as a forecast is how a plan's projected gain ends up "
                f"carrying a weather forecast's error bars."))


# ---------------------------------------------------------------- agent
@st.cache_resource
def get_agent():
    from agent.measurement_agent import MeasurementAgent
    return MeasurementAgent(M)


def agent_slot(tab_id: str) -> None:
    with card(f"agent-{tab_id}"):
        st.markdown('<div class="band b-slate"><h3>Ask the measurement lead</h3></div>',
                    unsafe_allow_html=True)
        bot = get_agent()
        st.session_state.setdefault("turns", [])
        def _ask(question: str) -> None:
            st.session_state.turns.append({
                "tab": tab_id, "q": question,
                "out": bot.ask(question, use_llm=use_llm, api_key=api_key, model=model)})

        cols = st.columns(len(PROMPTS[tab_id]))
        for i, q in enumerate(PROMPTS[tab_id]):
            if cols[i].button(q, width="stretch", key=f"sug_{tab_id}_{i}"):
                _ask(q)
        asked = st.chat_input("Ask about anything in this section…", key=f"chat_{tab_id}")
        if asked:
            _ask(asked)

        mine = [t for t in st.session_state.turns if t["tab"] == tab_id]
        if not mine:
            st.caption("Every figure it quotes is read from the certified marts by a "
                       "grounded tool. It never computes.")
        for t in reversed(mine):
            with st.chat_message("user"):
                st.write(t["q"])
            with st.chat_message("assistant"):
                o = t["out"]
                if o["status"] == "REFUSED":
                    st.error(_t(o["answer"]), icon="🛑")
                    st.caption(f"declined by `{o['rule']}` — enforced in "
                               f"`agent/measurement_agent.py` as Python, not prompt text")
                else:
                    st.markdown(_t(o["answer"]))
                    bits = [f"tool `{o['tool']}`",
                            "cites " + ", ".join(f"`{c}`" for c in o["citations"])]
                    bits.append("rephrased by Gemini" if o.get("llm_used")
                                else "grounded text, verbatim")
                    st.caption(" · ".join(bits))
                    # A failed rewrite is shown, not hidden. The answer above is still
                    # the grounded text, so nothing is lost — but silently ignoring the
                    # failure is what made the toggle look like it did nothing.
                    if o.get("llm_error") and use_llm:
                        st.warning(_t(f"Gemini rewrite unavailable — {o['llm_error']}"),
                                   icon=":material/error:")


# ---------------------------------------------------------------- assembly
def _secret(name: str) -> str | None:
    """Read `st.secrets` without requiring a secrets file to exist.

    Accessing `st.secrets` when no `.streamlit/secrets.toml` is present raises on some
    Streamlit versions, so this stays defensive: a missing secrets file is the normal
    case for someone who just cloned the repo, not an error worth a stack trace.
    """
    try:
        return st.secrets.get(name)                       # type: ignore[no-any-return]
    except Exception:
        return None


with st.sidebar:
    st.markdown("### Measurement lead")
    st.caption("One conversation across all five sections. Answers are composed from "
               "grounded tool reads over `outputs/measurement_marts.json`.")

    with st.container(border=True):
        st.markdown("**Gemini rewrite**")
        # Three sources, in order: what is typed here, then `st.secrets`, then the
        # environment. Typing wins so a key can be tried without editing a file or
        # restarting the server, which is the whole reason the toggle was unusable.
        typed = st.text_input(
            "Gemini API key", type="password", key="gemini_api_key",
            placeholder="AIza...",
            help="Kept in this browser session only. It is never written to disk, "
                 "never logged, and never stored in the certified marts. Leave blank "
                 "to use `.streamlit/secrets.toml` or the GOOGLE_API_KEY environment "
                 "variable instead.")
        api_key = MA.resolve_api_key(
            typed or _secret("GOOGLE_API_KEY") or _secret("GEMINI_API_KEY"))
        ready = MA.gemini_available(api_key)

        model = st.selectbox(
            "Model", ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
            index=0, disabled=not ready,
            help="Flash is the right default here — the model is rewriting three "
                 "sentences of grounded text, not doing the analysis.")
        use_llm = st.toggle(
            "Rewrite answers with Gemini", value=ready, disabled=not ready,
            help="Off, the deterministic text IS the answer. Every guardrail, "
                 "citation and number is identical either way — the model only "
                 "rephrases what the grounded tools already produced.")

        if ready:
            st.caption(":material/check_circle: Key detected. Answers will be "
                       "rephrased; refusals never are.")
        elif api_key:
            st.caption(":material/warning: Key found but `google-genai` is not "
                       "installed — run `pip install google-genai`.")
        else:
            st.caption(":material/key_off: No key found. Get one at "
                       "[aistudio.google.com](https://aistudio.google.com/apikey), "
                       "paste it above, or set `GOOGLE_API_KEY`.")

    st.divider()

    @st.cache_data(show_spinner=False)
    def _brief_pdf(generated_at: str) -> bytes:
        # Keyed on the marts' timestamp so the cached PDF can never outlive the numbers
        # on the page. Composed from the same dict the sections render from.
        return BRIEF.render_pdf(BRIEF.compose(M))

    st.download_button(
        "Download executive brief (PDF)", data=_brief_pdf(M["generated_at"]),
        file_name=f"cpg_measurement_brief_{M['generated_at'][:10]}.pdf",
        mime="application/pdf", icon=":material/download:", width="stretch",
        help="Two pages, generated from the same certified marts as every figure on "
             "this page. It cannot say something the dashboard does not.")

    st.caption(_t(f"Marts certified {M['generated_at'][:16]} · pipeline runtime "
                  f"{M['runtime_seconds']:.0f}s"))

header()
choice = st.segmented_control("Section", TABS, default=TABS[0], required=True,
                              key="nav", label_visibility="collapsed") or TABS[0]
SECTIONS = [(tab_exec, "exec"), (tab_tri, "tri"), (tab_cr, "cr"),
            (tab_ltv, "ltv"), (tab_plan, "plan")]
render, slot = SECTIONS[TABS.index(choice)]
render()
agent_slot(slot)

with card("prov"):
    with st.expander("Provenance — what is real, assumed, and planted"):
        p = M["provenance"]
        baskets = p.get("baskets_and_orders") or p.get("household_behaviour")
        st.dataframe(pd.DataFrame([
            {"layer": "Baskets & orders", "status": baskets["status"],
             "detail": baskets["detail"]},
            {"layer": "Geography & calendar", "status": p["geography_and_calendar"]["status"],
             "detail": p["geography_and_calendar"]["detail"]},
            {"layer": "Prices", "status": p["prices"]["status"],
             "detail": p["prices"]["detail"]},
            {"layer": "Calendar & media", "status": p["calendar_and_media"]["status"],
             "detail": p["calendar_and_media"]["detail"]},
            {"layer": "Syndicated POS", "status": p["syndicated_pos"]["status"],
             "detail": p["syndicated_pos"]["detail"]},
            {"layer": "DMA weights", "status": p["dma_population_weights"]["status"],
             "detail": p["dma_population_weights"]["detail"]},
        ]), width="stretch", hide_index=True)
        st.caption(_t("Rows: " + " · ".join(
            f"{k} {v:,}" for k, v in p["row_counts"].items())))
