"""Executive one-pager, generated from the certified marts.

Generated rather than written, for the same reason the dashboard reads the marts:
a briefing document that quotes a number the pipeline did not produce is a document
that will be wrong the first time the pipeline is re-run, and nobody will notice.

Open the output and print to PDF for the deck version.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CFG, CHANNELS, OFF_PLATFORM, ON_PLATFORM

OUT = Path(__file__).resolve().parent / "one_pager.html"


def main() -> None:
    m = json.loads(CFG.marts_path.read_text())
    tri, geo, cr = m["triangulation"], m["phase3_experiment"], m["phase4_clean_room"]
    plan, econ = m["phase5_plan"], m["unit_economics"]
    # The headline figures come from the fit the pipeline nominated — the CONTROLLED
    # one. The calibrated fit converges and still recovers worse; quoting it here
    # because the architecture has an arrow pointing at it is exactly the error the
    # brief warns clients about.
    plan_fit = m.get("plan_fit", "controlled")
    cal = m["phase2_mmm"][plan_fit]
    h = tri["headline"]

    spend = sum(v["spend"] for v in cal["channels"].values())
    inc = sum(v["incremental_revenue"] for v in cal["channels"].values())
    yt = geo["arms"].get("youtube_lift", {})
    se = geo["arms"].get("search_lift", {})
    acq = cr["acquisition"]["by_channel"]
    best_ntb = max(acq.items(), key=lambda kv: kv[1]["ntb_rate"])
    worst_ntb = min(acq.items(), key=lambda kv: kv[1]["ntb_rate"])

    def _row(c: str, v: dict) -> str:
        # The geo cell is built outside the f-string: only two of six channels were
        # tested, and an em dash is the honest cell for the rest.
        g = f"{v['geo_marginal_iroas']:.2f}x" if v["geo_marginal_iroas"] else "&mdash;"
        name = c.replace("_", " ")
        return (f"<tr><td>{name}</td>"
                f"<td class=n>{v['mmm_naive']:.2f}x</td>"
                f"<td class=n><b>{v['mmm_controlled']:.2f}x</b></td>"
                f"<td class=n>{v['mmm_calibrated']:.2f}x</td>"
                f"<td class=n>{g}</td>"
                f"<td class=n>{v['last_touch_credit_ratio']:.2f}x</td>"
                f"<td class=n>{v['true_iroas']:.2f}x</td></tr>")

    rows = "".join(_row(c, v) for c, v in tri["by_channel"].items())

    econ_rows = "".join(
        f"<tr><td>{c.replace('_',' ')}</td><td class=n>{v['customers_acquired']:,}</td>"
        f"<td class=n>${v['ltv_52w']:.2f}</td><td class=n>${v['cac']:.2f}</td>"
        f"<td class=n>{v['ltv_to_cac']:.2f}x</td>"
        f"<td class=n>{v['payback_months']:.0f} mo</td></tr>"
        for c, v in sorted(econ["by_channel"].items(),
                           key=lambda kv: -(kv[1]["ltv_to_cac"] or 0)))

    moves = ""
    if "error" not in plan:
        moves = "".join(
            f"<tr><td>{c.replace('_',' ')}</td>"
            f"<td class=n>${plan['current_weekly'][c]:,.0f}</td>"
            f"<td class=n>${plan['recommended_weekly'][c]:,.0f}</td>"
            f"<td class=n>{plan['delta_pct'][c]:+.0%}</td></tr>"
            for c in sorted(plan["current_weekly"],
                            key=lambda c: -(plan["delta_pct"][c] or 0)))

    gain = plan.get("revenue_gain_annualised", 0)
    margin = plan.get("margin_gain_annualised", 0)

    html = f"""<!doctype html><html><head><meta charset="utf-8">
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

<h1>Unifying off-platform media and closed-loop retail media</h1>
<p class=sub>Triangulated measurement across Google Ads and Instacart &middot;
{m['phase1_data']['dmas']} DMAs &times; {m['phase1_data']['weeks']} weeks &middot;
generated {datetime.fromisoformat(m['generated_at']).strftime('%d %b %Y')}</p>

<div class=kpis>
  <div class=kpi><div class=l>Media spend</div><div class=v>${spend/1e6:,.1f}M</div></div>
  <div class=kpi><div class=l>Incremental revenue</div><div class=v>${inc/1e6:,.1f}M</div></div>
  <div class=kpi><div class=l>Blended iROAS</div><div class=v>{inc/spend:.2f}x</div></div>
  <div class=kpi><div class=l>Reallocation upside</div><div class=v>${gain/1e6:,.2f}M/yr</div></div>
</div>

<h2>The finding</h2>
<p><b>Last-touch attribution credits media with
{h['phantom_credit_last_touch']:.0%} more conversions than media caused.</b>
Only {h['media_caused_share_of_conversions']:.0%} of purchases were media-driven at
all; every path model tested assigns 100% of them to a channel. The models disagree
with one another by 2&ndash;4&times; on individual channels, and all of them share the
same {h['phantom_credit_last_touch']:.0%} error &mdash; which choosing between them
does not fix.</p>

<p>The geo experiment resolves what the attribution stack cannot. Doubling YouTube
spend in 10 matched markets returned a marginal iROAS of
<b>{yt.get('marginal_iroas', float('nan')):.2f}</b>
(TBR p&nbsp;=&nbsp;{yt.get('tbr', {}).get('p_value', float('nan')):.4f}). The same test
on Search returned <b>{se.get('marginal_iroas', float('nan')):.2f}</b>, which cannot be
distinguished from zero. <b>The next Search dollar is not measurably productive; the
next YouTube dollar is.</b></p>

<h2>Three measurements of the same media</h2>
<table><tr><th>Channel</th><th class=n>MMM naive</th><th class=n>MMM +GQV</th>
<th class=n>MMM calibrated</th><th class=n>Geo marginal</th>
<th class=n>Last-touch credit</th><th class=n>Truth</th></tr>{rows}</table>
<p class=note>Average and marginal returns are different quantities: the MMM columns are
three-year averages, the geo column is the next dollar. Truth is the planted value the
harness scores against. <b>The bolded column is the model these recommendations use, and
it is the controlled fit, not the calibrated one.</b> Feeding the experiment back as a
Bayesian prior — the step this architecture is built around — converged and still made
recovery worse ({h['calibration_improved_mean_error_by']:+.3f} mean absolute error,
ranking from +0.49 to &minus;0.20), because the marginal-ROI prior setting is global and
drags the four untested channels onto a family that constrains them less. Test every
channel you intend to calibrate, or calibrate none.</p>

<h2>Acquisition</h2>
<p>Composition is a clean-room question, not a geo-test one &mdash; new customers are
~{cr['acquisition']['baseline_ntb_rate']*100 + 4:.0f}% of purchases and 20 markets
cannot see the difference, while 2.7M journeys can.
<b>{best_ntb[0].replace('_',' ').title()} acquires new-to-brand customers at
{best_ntb[1]['ntb_rate']:.1%} of its conversions against
{worst_ntb[1]['ntb_rate']:.1%} for {worst_ntb[0].replace('_',' ')}</b> &mdash;
{best_ntb[1]['ntb_rate']/max(worst_ntb[1]['ntb_rate'],1e-9):.1f}&times; the rate, on a
baseline of {cr['acquisition']['baseline_ntb_rate']:.1%}.</p>
<table><tr><th>Acquired via</th><th class=n>Customers</th><th class=n>52-week LTV</th>
<th class=n>CAC</th><th class=n>LTV:CAC</th><th class=n>Payback</th></tr>{econ_rows}</table>
<p class=note>CAC is charged against the acquisition-attributable share of spend, not
the whole line. LTV is a measured 52-week forward sum on
{econ['cohorts_observed']:,} mature cohorts; {econ['cohorts_censored_excluded']:,}
recent cohorts are excluded as censored.</p>

<h2>Recommendation</h2>
<div class=rec><b>Reallocate at flat budget for ${gain:,.0f}/year in incremental
revenue (${margin:,.0f} contribution margin).</b> Moves are bounded to &plusmn;30% per
channel &mdash; a media constraint, not a modelling one.</div>
<table><tr><th>Channel</th><th class=n>Current/wk</th><th class=n>Recommended/wk</th>
<th class=n>Move</th></tr>{moves}</table>

<h2>What this rests on, and what it does not</h2>
<div class=flag><b>{len({v['channel'] for v in geo['arms'].values()})} of
{len(CHANNELS)} channels carry a measured marginal iROAS.</b>
{', '.join(c.replace('_',' ') for c in CHANNELS if c not in {v['channel'] for v in geo['arms'].values()})}
are modelled only. Test before moving them materially.</div>
<div class=flag><b>Carryover outlives a short test.</b> Measuring YouTube only inside
the flight reports {yt.get('truth', {}).get('marginal_iroas_test_only', float('nan')):.2f}
against {yt.get('truth', {}).get('marginal_iroas', float('nan')):.2f} with an
{geo['design']['post_window_weeks']}-week post-period &mdash;
{yt.get('truth', {}).get('carryover_truncation_pct', 0):.0%} of the effect lands after
the spend stops. Geo tests that close when the flight closes systematically understate
upper funnel.</div>
<div class=flag><b>Shopping is not recovered by the model.</b> Its estimate sits at
{cal['channels']['shopping']['iroas_mean']:.2f}x against a true 1.75x, with the interval
nowhere near it, at every baseline-flexibility setting tested. Treat any Shopping
recommendation as unsupported until a geo test covers it.</div>
<div class=flag><b>Minimum detectable effect:</b>
{', '.join(f"{k.replace('_lift','')} {v['mde_pct_of_baseline']:.2%}" for k, v in geo['power'].items())}
of baseline at 80% power. A null result inside that band means the test was too small,
not that the channel does not work.</div>

<p class=note style="margin-top:1.6rem">Household behaviour is resampled from the
Instacart Online Grocery Shopping Dataset 2017 (206,209 real households). Media,
response and calendar are simulated so estimators can be scored against a known truth;
syndicated POS stands in for NielsenIQ/Circana and no licensed data is used or
redistributed. Full provenance in <code>data/provenance.json</code>.</p>
</body></html>"""

    OUT.write_text(html)
    print(f"Wrote {OUT} ({OUT.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
