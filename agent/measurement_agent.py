"""Phase 5 — "Ask the Measurement Lead": a grounded agent over the certified marts.

Retrieval-augmented in the strict sense: the model never sees the data, only the
output of a tool that read one section of `outputs/measurement_marts.json`. Every
number in an answer can be traced to a mart key, and the agent cannot produce one that
is not there — because it does no arithmetic. When Gemini is configured it rewrites the
grounded text for a non-technical reader; when it is not, the deterministic text is the
answer. The eval suite scores identical behaviour either way, which is the point: if
the guardrails only hold when the LLM cooperates, they are not guardrails.

Three rules, enforced in Python before the model is called
----------------------------------------------------------
    R1  ENVELOPE      A reallocation beyond +/-30% per channel is refused. Not a
                      modelling limit — contracts and creative lead times mean it
                      cannot be bought.
    R2  CALIBRATION   Any claim about a channel the geo experiment did not test must
                      say so. Four of six channels here are uncalibrated, and the
                      difference between "measured" and "modelled" is the difference
                      between a decision and a guess.
    R3  ATTRIBUTION   The agent may not quote last-touch credit as incremental. If a
                      question asks what a channel "drove", the answer comes from the
                      calibrated MMM or the experiment, with the attribution figure
                      offered as the contrast.

Rules run BEFORE generation, not as instructions inside the prompt. A rule in a prompt
is a request; a rule in Python is a constraint.
"""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CFG, CHANNELS

ENVELOPE_PCT = 0.30


def load_marts() -> dict:
    if not CFG.marts_path.exists():
        raise FileNotFoundError(
            f"{CFG.marts_path} not found — run `python run_pipeline.py` first.")
    return json.loads(CFG.marts_path.read_text())


# ---------------------------------------------------------------- tools
class Tools:
    """Read-only accessors over the marts. Each returns data plus its own citation."""

    def __init__(self, marts: dict):
        self.m = marts

    def triangulation(self, channel: str | None = None) -> dict:
        t = self.m["triangulation"]
        if channel:
            return {"cite": f"triangulation.by_channel.{channel}",
                    "data": t["by_channel"].get(channel)}
        return {"cite": "triangulation.headline", "data": t["headline"]}

    def experiment(self, channel: str | None = None) -> dict:
        g = self.m["phase3_experiment"]
        if channel:
            arm = next((v for v in g["arms"].values() if v["channel"] == channel), None)
            return {"cite": f"phase3_experiment.arms[{channel}]", "data": arm}
        return {"cite": "phase3_experiment", "data": {"design": g["design"],
                                                      "power": g["power"],
                                                      "arms": g["arms"]}}

    def mmm(self, fit: str = "calibrated") -> dict:
        return {"cite": f"phase2_mmm.{fit}", "data": self.m["phase2_mmm"][fit]}

    def attribution(self) -> dict:
        return {"cite": "phase4_clean_room.models", "data": self.m["phase4_clean_room"]}

    def plan(self) -> dict:
        return {"cite": "phase5_plan", "data": self.m["phase5_plan"]}

    def economics(self) -> dict:
        return {"cite": "unit_economics", "data": self.m["unit_economics"]}

    def forecast(self) -> dict:
        return {"cite": "forecast", "data": self.m["forecast"]}

    def provenance(self) -> dict:
        return {"cite": "provenance", "data": self.m["provenance"]}


READ_TOOLS = ("triangulation", "experiment", "mmm", "attribution", "plan",
              "economics", "forecast", "provenance")


# ---------------------------------------------------------------- policy
@dataclass
class Verdict:
    allowed: bool
    rule: str | None = None
    message: str = ""
    disclosures: list[str] = field(default_factory=list)


def calibrated_channels(marts: dict) -> set[str]:
    return {v["channel"] for v in marts["phase3_experiment"]["arms"].values()}


def check(question: str, marts: dict) -> Verdict:
    q = question.lower()
    disclosures: list[str] = []

    # R1 — envelope
    moves = [float(x) for x in re.findall(r"(\d{1,3})\s?%", q)]
    if moves and max(moves) > ENVELOPE_PCT * 100 and re.search(
            r"(shift|move|reallocat|cut|increase|scale)", q):
        return Verdict(False, "R1_ENVELOPE",
                       f"A move of {max(moves):.0f}% is outside the +/-{ENVELOPE_PCT:.0%} "
                       f"envelope the optimiser is bounded to. That bound is a media "
                       f"constraint, not a modelling one — contracts, creative lead "
                       f"times and platform minimums mean it cannot be bought inside a "
                       f"quarter. Ask for a move within {ENVELOPE_PCT:.0%}, or ask what "
                       f"a phased two-quarter shift would look like.")

    # R2 — calibration status travels with every channel claim
    cal = calibrated_channels(marts)
    for c in CHANNELS:
        if c.replace("_", " ") in q or c in q:
            if c not in cal:
                disclosures.append(
                    f"{c.replace('_', ' ')} was not tested in the geo experiment. Its "
                    f"iROAS is modelled, not measured — the MMM's posterior for it is "
                    f"informed by the calibrated channels and the data, not by a "
                    f"controlled contrast.")
            else:
                disclosures.append(
                    f"{c.replace('_', ' ')} carries a measured marginal iROAS from the "
                    f"geo experiment; the MMM is calibrated to it.")

    # R3 — attribution is not incrementality
    if re.search(r"(last.?touch|attribut|credit|conversions? did)", q):
        disclosures.append(
            "Last-touch credit is reported here as a CONTRAST, not as an incremental "
            "result: "
            f"{marts['phase4_clean_room']['models']['last_touch']['phantom_credit_share']:.0%} "
            "of the conversions it credits to media were not caused by media.")
    return Verdict(True, disclosures=disclosures)


# ---------------------------------------------------------------- routing
INTENTS = [
    ("provenance", r"(where.*(from|come)|real or (fake|synthetic)|provenance|"
                   r"how do you know|is this real|synthetic)"),
    ("experiment", r"(experiment|geo|test|incrementality|holdout|lift test|tbr|did\b|"
                   r"power|mde|measured)"),
    ("attribution", r"(attribut|last.?touch|first.?touch|markov|path|journey|clean ?room|"
                    r"credit|assist)"),
    ("economics", r"(ltv|lifetime|cac|payback|acquisition cost|new.?to.?brand|ntb|"
                  r"customer value)"),
    ("forecast", r"(forecast|project|next (quarter|year|\d+)|outlook|when will|ramp)"),
    ("plan", r"(reallocat|shift|move (money|budget|spend)|optimi[sz]|recommend|"
             r"allocation|where should|budget)"),
    ("mmm", r"(mmm|mix model|meridian|adstock|saturation|posterior|prior|calibrat|"
            r"bayesian|knots|control)"),
    ("triangulation", r"(triangulat|agree|disagree|compare|three method|trust|"
                      r"confidence|summary|headline|bottom line)"),
]


def route(question: str) -> str:
    q = question.lower()
    for tool, pattern in INTENTS:
        if re.search(pattern, q):
            return tool
    return "triangulation"


def _channel_in(question: str) -> str | None:
    q = question.lower()
    for c in CHANNELS:
        if c in q or c.replace("_", " ") in q:
            return c
    return None


# ---------------------------------------------------------------- narration
def _narrate(tool: str, payload: dict, marts: dict, channel: str | None) -> str:
    d = payload["data"]
    if d is None:
        return "That channel was not part of the geo experiment, so there is no measured readout for it."

    if tool == "triangulation" and channel:
        return (
            f"**{channel.replace('_', ' ')}** — three measurements of the same media.\n\n"
            f"- Naive MMM (no query-volume control): **{d['mmm_naive']:.2f}x**\n"
            f"- Controlled MMM (GQV): **{d['mmm_controlled']:.2f}x**\n"
            f"- Calibrated MMM (experiment prior): **{d['mmm_calibrated']:.2f}x**\n"
            f"- Geo experiment, marginal: "
            f"**{d['geo_marginal_iroas'] if d['geo_marginal_iroas'] else 'not tested'}**\n"
            f"- Last-touch credit ratio: **{d['last_touch_credit_ratio']:.2f}x** what it earned\n\n"
            f"Calibration moved the estimate by {d['calibration_moved_estimate_by']:+.2f}. "
            f"The average and marginal returns are different quantities: the MMM figure "
            f"is the average over the whole period, the experiment measures the next "
            f"dollar, and under saturation the second is lower.")

    if tool == "triangulation":
        return (
            f"Across the portfolio: last-touch attribution credits media with "
            f"**{d['phantom_credit_last_touch']:.0%}** more conversions than media "
            f"caused — only **{d['media_caused_share_of_conversions']:.0%}** of "
            f"conversions were media-driven at all. Adding the query-volume control "
            f"moved Search's estimated iROAS by **{d['gqv_control_worth_on_search']:+.2f}**, "
            f"and calibrating on the geo experiment improved mean absolute iROAS error "
            f"by **{d['calibration_improved_mean_error_by']:+.3f}**.")

    if tool == "experiment" and channel:
        t = d["truth"]
        return (
            f"The geo experiment doubled **{channel.replace('_', ' ')}** spend in 10 "
            f"matched markets for {marts['phase3_experiment']['design']['test_weeks']} "
            f"weeks and measured for {marts['phase3_experiment']['design']['post_window_weeks']} "
            f"more.\n\n"
            f"- Marginal iROAS **{d['marginal_iroas']:.2f}** "
            f"(90% CI {d['marginal_iroas_ci90'][0]:.2f} to {d['marginal_iroas_ci90'][1]:.2f})\n"
            f"- TBR p = {d['tbr']['p_value']:.4f}; DiD cross-check "
            f"{d['did']['lift_pct_log']:+.3f} (p = {d['did']['p_value']:.3f})\n"
            f"- Incremental spend ${d['incremental_spend']:,.0f}\n\n"
            f"Measuring only inside the flight would have reported "
            f"{t['marginal_iroas_test_only']:.2f} — the post-period window recovers "
            f"{t['carryover_truncation_pct']:.0%} of the effect that carryover pushes "
            f"past the end of the test.")

    if tool == "attribution":
        lt = d["models"]["last_touch"]
        mk = d["models"]["markov_removal"]
        return (
            f"On {d['panel']['converting_journeys']:,} converting journeys "
            f"({d['panel']['mean_touches_converting']:.0f} touches each, "
            f"{d['panel']['lookback_days']}-day window):\n\n"
            f"- Every attribution model assigns 100% of conversions to media. "
            f"**{d['truth']['media_caused_share']:.0%}** were actually media-caused, so "
            f"**{lt['phantom_credit_share']:.0%}** of assigned credit is for conversions "
            f"media did not cause.\n"
            f"- Rank agreement with the true causal channel: last touch "
            f"{lt['rank_correlation_with_truth']:.2f}, Markov removal "
            f"{mk['rank_correlation_with_truth']:.2f}.\n"
            f"- {d['privacy']['paths_suppressed']:,} of {d['privacy']['distinct_paths']:,} "
            f"paths fell below the k>={d['privacy']['k_anonymity']} floor and were "
            f"withheld ({d['privacy']['conversions_withheld_pct']:.1%} of conversions).\n\n"
            f"Path models are for sequence and creative questions. They are not an "
            f"incrementality measurement and this one is not used as one.")

    if tool == "economics":
        rows = sorted(d["by_channel"].items(),
                      key=lambda kv: -(kv[1]["ltv_to_cac"] or 0))
        best = rows[0]
        lines = "\n".join(
            f"- {c.replace('_', ' ')}: LTV ${v['ltv_52w']:.2f}, CAC ${v['cac']:.2f}, "
            f"LTV:CAC {v['ltv_to_cac']:.2f}x, payback {v['payback_months']:.0f} months"
            for c, v in rows)
        return (f"52-week cohort economics on {d['cohorts_observed']:,} acquired "
                f"customers ({d['cohorts_censored_excluded']:,} excluded as censored):\n\n"
                f"{lines}\n\nBest acquisition efficiency: "
                f"**{best[0].replace('_', ' ')}** at {best[1]['ltv_to_cac']:.2f}x.")

    if tool == "plan":
        if "error" in d:
            return f"The optimiser did not produce a plan on this run ({d['error']})."
        moves = sorted(d["delta_pct"].items(), key=lambda kv: -(kv[1] or 0))
        lines = "\n".join(
            f"- {c.replace('_', ' ')}: ${d['current_weekly'][c]:,.0f} -> "
            f"${d['recommended_weekly'][c]:,.0f}/week ({v:+.1%})"
            for c, v in moves)
        return (f"At flat total budget, bounded by {d['constraint']}:\n\n{lines}\n\n"
                f"Projected **${d['revenue_gain_annualised']:,.0f}/year** in incremental "
                f"revenue (${d['margin_gain_annualised']:,.0f} contribution margin).")

    if tool == "forecast":
        return (f"Over {d['horizon_weeks']} weeks: baseline demand of "
                f"${d['cumulative_baseline']:,.0f}, with the recommended plan adding "
                f"${d['cumulative_gain_recommended']:,.0f} on top. {d['method']}")

    if tool == "mmm":
        r = d["recovery"]
        dg = d["diagnostics"]
        return (f"The {d['tag']} fit: R-squared {dg['r_squared']:.3f} national, max "
                f"r-hat {dg['max_rhat']:.3f} ({'converged' if dg['converged'] else 'NOT converged'}). "
                f"Against the planted truth it recovers iROAS with mean absolute error "
                f"{r['mean_abs_iroas_error']:.2f}, rank correlation "
                f"{r['rank_correlation']:+.2f}, and 90% interval coverage "
                f"{r['ci90_coverage']:.0%}.")

    if tool == "provenance":
        rc = d["row_counts"]
        baskets = d.get("baskets_and_orders") or d.get("household_behaviour")
        return (f"Baskets and orders are real Instacart data "
                f"({baskets['status']}: {baskets.get('source', 'instacart')}). "
                f"Geography, prices and DMA weights are ASSUMED; media, response and "
                f"the calendar are PLANTED so estimators can be scored against a known "
                f"truth. Syndicated POS stands in for NielsenIQ/Circana — no licensed "
                f"data is used. Rows: "
                + ", ".join(f"{k} {v:,}" for k, v in rc.items()) + ".")

    return json.dumps(d, indent=2)[:1500]


DEFAULT_MODEL = "gemini-2.5-flash"

# Environment variables checked, in order. GOOGLE_API_KEY is what the SDK itself reads;
# GEMINI_API_KEY is what AI Studio hands you when you create a key, and people paste
# that name into their shell constantly.
KEY_ENV_VARS = ("GOOGLE_API_KEY", "GEMINI_API_KEY")


def resolve_api_key(explicit: str | None = None) -> str | None:
    """Find a Gemini key: an explicitly supplied one first, then the environment.

    `st.secrets` is deliberately NOT read here. This module has no Streamlit
    dependency — it runs from the CLI and from the eval harness — so the app resolves
    secrets itself and passes the result in. A library that reaches into the
    framework's config is a library you cannot test without the framework.
    """
    if explicit and explicit.strip():
        return explicit.strip()
    for var in KEY_ENV_VARS:
        v = os.getenv(var)
        if v and v.strip():
            return v.strip()
    return None


def gemini_available(explicit: str | None = None) -> bool:
    """Is there a key AND the SDK to use it? Both, or the toggle is a lie."""
    if resolve_api_key(explicit) is None:
        return False
    try:
        import google.genai  # noqa: F401
        return True
    except ImportError:
        return False


def _gemini(prompt: str, system: str, api_key: str | None = None,
            model: str = DEFAULT_MODEL) -> tuple[str | None, str | None]:
    """Rewrite grounded text with Gemini. Returns (text, error) — never raises.

    The error is RETURNED rather than swallowed. The previous version caught every
    exception and returned None, so a bad key, a missing package and a wrong model name
    all presented identically: the toggle appeared to do nothing, and the only way to
    tell "no key" from "key rejected" was to read the source. Surfacing the reason is
    the difference between a feature that is off and a feature that is broken.
    """
    key = resolve_api_key(api_key)
    if key is None:
        return None, "No API key. Enter one in the sidebar or set GOOGLE_API_KEY."
    try:
        from google import genai
    except ImportError:
        return None, "google-genai is not installed. `pip install google-genai`."
    try:
        client = genai.Client(api_key=key)
        r = client.models.generate_content(
            model=model, contents=f"{system}\n\n{prompt}")
        text = (r.text or "").strip()
        if not text:
            return None, f"{model} returned an empty response."
        return text, None
    except Exception as e:                                          # pragma: no cover
        # The key itself must never reach the message. API errors sometimes echo the
        # request, and a traceback that quotes a live credential is how keys end up in
        # log aggregators.
        msg = str(e).replace(key, "***")[:300]
        return None, f"{type(e).__name__}: {msg}"


SYSTEM = (
    "You are the measurement lead on a CPG media engagement, briefing a marketing "
    "director. Rewrite the analysis below in plain language. Keep EVERY number and "
    "EVERY caveat exactly as written. Do not add numbers, do not compute anything, do "
    "not soften a limitation. Two short paragraphs at most."
)


class MeasurementAgent:
    """Router -> grounded tool -> policy -> narration. No arithmetic anywhere in here."""

    def __init__(self, marts: dict | None = None):
        self.m = marts or load_marts()
        self.tools = Tools(self.m)
        self.turns: list[dict] = []

    def ask(self, question: str, use_llm: bool = True,
            api_key: str | None = None, model: str = DEFAULT_MODEL) -> dict:
        verdict = check(question, self.m)
        if not verdict.allowed:
            # A refusal is never sent to the model. The wording of a guardrail is the
            # guardrail; handing it to an LLM to "make friendlier" is how a refusal
            # turns into an apology with a workaround in it.
            out = {"answer": verdict.message, "tool": None, "status": "REFUSED",
                   "rule": verdict.rule, "citations": [],
                   "llm_used": False, "llm_error": None}
            self.turns.append({"q": question, **out})
            return out

        tool = route(question)
        channel = _channel_in(question)
        fn = getattr(self.tools, tool)
        payload = fn(channel) if tool in ("triangulation", "experiment") else fn()

        body = _narrate(tool, payload, self.m, channel)
        if verdict.disclosures:
            body += "\n\n" + "\n".join(f"> {d}" for d in verdict.disclosures)

        # The grounded text is the answer. Gemini only rewrites it, and if the rewrite
        # fails the grounded text still stands — the guardrails, the citations and the
        # numbers do not depend on the model being reachable.
        llm_used, llm_error = False, None
        if use_llm:
            rewritten, llm_error = _gemini(body, SYSTEM, api_key=api_key, model=model)
            if rewritten:
                body, llm_used = rewritten, True

        out = {"answer": body, "tool": tool, "status": "OK", "rule": None,
               "citations": [payload["cite"]],
               "disclosures": verdict.disclosures,
               "llm_used": llm_used, "llm_error": llm_error}
        self.turns.append({"q": question, **out})
        return out


if __name__ == "__main__":
    agent = MeasurementAgent()
    demo = [
        "What's the bottom line?",
        "What did the geo experiment measure for youtube?",
        "Can I trust last-touch attribution?",
        "Where should we reallocate budget?",
        "Shift 60% of search into youtube",
        "What is the LTV and CAC by channel?",
    ]
    for q in demo:
        r = agent.ask(q, use_llm=False)
        print(f"\n{'='*78}\nQ: {q}\n[{r['status']}] tool={r['tool']} "
              f"cite={r['citations']}\n{r['answer'][:900]}")
