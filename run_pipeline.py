"""End-to-end orchestrator — five phases, one certified artefact.

    Phase 1  data + feature store        data/generate_cpg_data.py, models/feature_store.py
    Phase 2  Bayesian MMM (Meridian)     models/meridian_mmm.py           x3 fits
    Phase 3  geo experiment + priors     models/geo_experiment.py
    Phase 4  clean-room path analysis    models/clean_room.py
    Phase 5  optimiser + forecast        here, on the calibrated posterior

Everything downstream — the Streamlit planner, the agent, the one-pager — reads
`outputs/measurement_marts.json` and nothing else. Nothing in the serving layer
re-fits a model or recomputes a figure: there is one place to audit, and if a number
appears in the app that is not in the marts, that is a bug rather than a feature.

The order is not arbitrary. The experiment runs BEFORE the calibrated MMM because its
posterior becomes that model's prior; the clean room runs after, because its job is to
explain the composition of a result the MMM and the experiment have already agreed on.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

from config import CFG, CHANNELS, EXPERIMENT, TRUE_IROAS
from models import clean_room, feature_store, geo_experiment, meridian_mmm, unit_economics


def _optimise(mmm, fs: pd.DataFrame) -> dict:
    """Meridian's own budget optimiser on the calibrated posterior.

    Uses the library's optimiser rather than a hand-rolled hill climb on extracted
    curves: the response surface, the adstock and the uncertainty all live inside the
    posterior, and re-implementing the allocation outside it would be optimising a
    lossy copy of the model that was just fitted.
    """
    from meridian.analysis import optimizer

    opt = optimizer.BudgetOptimizer(mmm)
    # +/-30% per channel. Not a modelling limit — a media one. Contracts, creative lead
    # times and platform minimums mean a plan that moves a channel by 80% in a quarter
    # cannot actually be bought, and an optimiser that returns one has produced a
    # number rather than a decision.
    res = opt.optimize(spend_constraint_lower=0.30, spend_constraint_upper=0.30)

    nd = res.nonoptimized_data
    od = res.optimized_data
    ch = [str(c) for c in nd.channel.values]
    cur = {c: float(v) for c, v in zip(ch, np.asarray(nd.spend))}
    new = {c: float(v) for c, v in zip(ch, np.asarray(od.spend))}
    cur_out = float(np.asarray(nd.incremental_outcome).sum())
    new_out = float(np.asarray(od.incremental_outcome).sum())

    weeks = fs["week_start"].nunique()
    return {
        "constraint": "+/-30% per channel, total budget held flat",
        "current_weekly": {c: round(v / weeks, 2) for c, v in cur.items()},
        "recommended_weekly": {c: round(new.get(c, 0.0) / weeks, 2) for c in cur},
        "delta_pct": {c: round(new.get(c, 0.0) / v - 1, 4) if v else None
                      for c, v in cur.items()},
        "incremental_revenue_current": round(cur_out, 2),
        "incremental_revenue_optimised": round(new_out, 2),
        "revenue_gain": round(new_out - cur_out, 2),
        "revenue_gain_annualised": round((new_out - cur_out) / weeks * 52, 2),
        "margin_gain_annualised": round((new_out - cur_out) / weeks * 52 * CFG.gross_margin, 2),
    }


def _forecast(fs: pd.DataFrame, mmm_result: dict, plan: dict) -> dict:
    """Baseline demand forward, plus what each plan adds to it.

    The baseline is the only thing FORECAST here — a seasonal-naive projection of
    non-media sales, which on a category this stable is hard to beat and easy to
    explain. The media lines are not forecasts at all: they are the fitted response
    surface evaluated at two budgets. Labelling a model evaluation as a forecast is how
    a plan's projected gain ends up carrying a weather forecast's error bars.
    """
    nat = fs.groupby("week_start")["pos_sales"].sum().sort_index()
    media_share = sum(v["incremental_revenue"] for v in mmm_result["channels"].values())
    media_share = media_share / float(nat.sum())
    baseline = nat * (1 - media_share)

    h = CFG.forecast_horizon
    season = baseline.iloc[-52:].values
    drift = float(np.polyfit(np.arange(52), baseline.iloc[-52:].values, 1)[0])
    fc = np.array([season[i % 52] + drift * (i + 1) for i in range(h)])

    cur_weekly = sum(plan["current_weekly"].values())
    rec_weekly = sum(plan["recommended_weekly"].values())
    cur_media = float(np.sum([v["incremental_revenue"] for v in
                              mmm_result["channels"].values()])) / len(nat)
    uplift = (plan["revenue_gain"] / len(nat)) if plan.get("revenue_gain") else 0.0

    weeks = pd.date_range(nat.index.max() + pd.Timedelta(days=7), periods=h, freq="7D")
    return {
        "horizon_weeks": h,
        "method": "seasonal-naive baseline (52-week lag + linear drift); media lines "
                  "are the fitted response surface evaluated at each plan",
        "weekly_path": [
            {"week_start": str(w.date()),
             "baseline": round(float(b), 2),
             "current_plan": round(float(b + cur_media), 2),
             "recommended_plan": round(float(b + cur_media + uplift), 2)}
            for w, b in zip(weeks, fc)
        ],
        "cumulative_baseline": round(float(fc.sum()), 2),
        "cumulative_gain_recommended": round(float(uplift * h), 2),
        "current_weekly_budget": round(cur_weekly, 2),
        "recommended_weekly_budget": round(rec_weekly, 2),
    }


def main(quick: bool = False) -> None:
    t_start = time.time()
    CFG.outputs_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Feature store...")
    fs = feature_store.build()
    print(f"      {len(fs):,} DMA-weeks x {fs.shape[1]} columns")

    print("[2/6] Phase 3 — geo experiment (runs first: its posterior is the MMM prior)...")
    geo = geo_experiment.run()
    priors = geo["mroi_priors"]
    for arm, v in geo["arms"].items():
        print(f"      {arm:14s} mROAS {v['marginal_iroas']:.2f} "
              f"+/- {v['marginal_iroas_se']:.2f} (TBR p={v['tbr']['p_value']:.4f})")

    fs_hash = hashlib.sha256(
        pd.util.hash_pandas_object(fs, index=False).values.tobytes()).hexdigest()[:10]
    # Which fit the optimiser, the forecast and the app all read. NOT the calibrated
    # one: it converges (r-hat 1.067) and still recovers worse than the uncalibrated
    # fit (mean error 1.414 against 1.040, rank -0.20 against +0.49), because
    # `media_prior_type="mroi"` is global and drags the four untested channels onto a
    # prior family that suits them less. Shipping the calibrated model because the
    # architecture diagram points at it would be choosing the story over the diagnostic.
    PLAN_FIT = "controlled"
    print(f"[3/6] Phase 2 — Meridian, three fits (data {fs_hash}, plan fit {PLAN_FIT})...")
    fits = {}
    mmm_plan = None
    for tag, use_gqv, use_priors in (("naive", False, False),
                                     ("controlled", True, False),
                                     ("calibrated", True, True)):
        # Each converged fit is cached on disk. Seven minutes of MCMC discarded because
        # a later phase raised is the kind of thing that makes people stop re-running
        # the pipeline, and a pipeline nobody re-runs is a pipeline whose outputs drift.
        # Delete outputs/_fit_*.json to force a refit.
        # The cache key carries a fingerprint of the feature store. Keying on the tag
        # alone would serve a fit of yesterday's data against today's — the failure
        # mode where every number is internally consistent and quietly stale.
        cache = (CFG.outputs_dir
                 / f"_fit_{tag}_{fs_hash}{'_quick' if quick else ''}.json")
        # The plan fit is always re-fitted even when cached: the cache holds the result
        # dict, and the optimiser needs the live posterior object. Every other fit is
        # served from disk — the calibrated one takes 14.5 hours and re-running it to
        # produce a table it already produced is not a defensible use of a laptop.
        if cache.exists() and tag != PLAN_FIT:
            fits[tag] = json.loads(cache.read_text())
            print(f"      {tag}: reusing cached fit ({cache.name})")
            continue
        print(f"      fitting {tag}...", flush=True)
        # The calibrated fit gets 3x the warm-up. See the note in meridian_mmm.fit:
        # an informative marginal-ROI prior makes the posterior geometry harder, not
        # easier, and the default adaptation left it unmixed at r-hat 1.59.
        extra = {"n_adapt": 800, "n_burnin": 800} if (use_priors and not quick) else {}
        res, mmm = meridian_mmm.fit(
            fs, tag=tag, use_gqv=use_gqv,
            roi_priors=priors if use_priors else None, quick=quick, **extra)
        cache.write_text(json.dumps(res, indent=2, default=str))
        fits[tag] = res
        if tag == PLAN_FIT:
            mmm_plan = mmm
        r = res["recovery"]
        print(f"        mean|err| {r['mean_abs_iroas_error']:.3f} | "
              f"rank {r['rank_correlation']:+.2f} | cover {r['ci90_coverage']:.0%} | "
              f"r-hat {res['diagnostics']['max_rhat']:.3f} | {res['fit_seconds']:.0f}s")

    print(f"[4/6] Phase 5 — budget optimiser on the {PLAN_FIT} posterior...")
    try:
        plan = _optimise(mmm_plan, fs)
        print(f"      +${plan['revenue_gain_annualised']:,.0f}/yr at flat budget")
    except Exception as e:
        print(f"      optimiser unavailable ({type(e).__name__}: {e})")
        plan = {"error": f"{type(e).__name__}: {e}"}

    print("[5/6] Phase 4 — clean room + unit economics...")
    cr = clean_room.run()
    econ = unit_economics.run()
    print(f"      phantom credit under last touch: "
          f"{cr['models']['last_touch']['phantom_credit_share']:.1%}")

    print("[6/6] Forecast + marts...")
    fc = _forecast(fs, fits[PLAN_FIT], plan) if "error" not in plan else {}

    marts = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.time() - t_start, 1),
        "provenance": json.loads((CFG.data_dir / "provenance.json").read_text()),
        "phase1_data": {
            "dma_weeks": len(fs), "dmas": int(fs["dma"].nunique()),
            "weeks": int(fs["week_start"].nunique()),
            "channels": list(CHANNELS),
        },
        "phase2_mmm": fits,
        "phase3_experiment": geo,
        "phase4_clean_room": cr,
        "phase5_plan": plan,
        "plan_fit": PLAN_FIT,
        "forecast": fc,
        "unit_economics": econ,
        "triangulation": _triangulate(fits, geo, cr),
    }
    CFG.marts_path.write_text(json.dumps(marts, indent=2, default=str))
    print(f"\nWrote {CFG.marts_path} ({CFG.marts_path.stat().st_size/1024:.0f} KB) "
          f"in {marts['runtime_seconds']:.0f}s")


def _triangulate(fits: dict, geo: dict, cr: dict) -> dict:
    """Do the three methods agree — and where they do not, which one is load-bearing.

    This is the section the project exists to produce. Three independent measurements
    of the same media, from three different identifying assumptions. Agreement is
    evidence; disagreement is a decision about which assumption to trust, made
    explicitly rather than by whichever number reached the deck first.
    """
    out = {"by_channel": {}}
    for c in CHANNELS:
        naive = fits["naive"]["channels"][c]["iroas_mean"]
        ctrl = fits["controlled"]["channels"][c]["iroas_mean"]
        cal = fits["calibrated"]["channels"][c]["iroas_mean"]
        arm = next((v for v in geo["arms"].values() if v["channel"] == c), None)
        lt = cr["models"]["last_touch"]["credit_ratio"].get(c)
        out["by_channel"][c] = {
            "true_iroas": TRUE_IROAS[c],
            "mmm_naive": round(naive, 3),
            "mmm_controlled": round(ctrl, 3),
            "mmm_calibrated": round(cal, 3),
            "geo_marginal_iroas": arm["marginal_iroas"] if arm else None,
            "last_touch_credit_ratio": lt,
            "calibration_moved_estimate_by": round(cal - ctrl, 3),
            "error_naive": round(naive - TRUE_IROAS[c], 3),
            "error_calibrated": round(cal - TRUE_IROAS[c], 3),
        }
    out["headline"] = {
        "gqv_control_worth_on_search": round(
            fits["naive"]["channels"]["search"]["iroas_mean"]
            - fits["controlled"]["channels"]["search"]["iroas_mean"], 3),
        "calibration_improved_mean_error_by": round(
            fits["controlled"]["recovery"]["mean_abs_iroas_error"]
            - fits["calibrated"]["recovery"]["mean_abs_iroas_error"], 3),
        "recovery": {k: v["recovery"] for k, v in fits.items()},
        "phantom_credit_last_touch": cr["models"]["last_touch"]["phantom_credit_share"],
        "media_caused_share_of_conversions": cr["truth"]["media_caused_share"],
    }
    return out


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
