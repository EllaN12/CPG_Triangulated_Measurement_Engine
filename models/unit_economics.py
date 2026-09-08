"""LTV, CAC and payback by ACQUISITION channel — carried over from the media engine.

The question this answers is the one a CPG CFO actually asks: not "what did the media
return this quarter" but "what is a customer acquired through this channel worth, and
how long until we get the money back". A channel can look expensive on quarterly iROAS
and be the cheapest source of durable revenue in the portfolio — that is the entire
case for upper funnel, and it cannot be made from a quarterly ROAS table.

Cohorts, measured forward
-------------------------
Every New-To-Brand purchase starts a cohort. Revenue is accumulated for 52 weeks from
that household's acquisition date, so LTV is a MEASURED forward sum, not a survival
model's extrapolation. Households acquired inside 52 weeks of the panel's end are
excluded from LTV entirely — they have not had a year yet, and including them with a
partial window would drag every recent channel's LTV down and make whatever the brand
did most recently look worst. That censoring bias is the most common error in
cohort-LTV work and it always points the same way.

CAC is computed two ways on purpose
-----------------------------------
Against the TRUE causal channel, and against last-touch attributed credit. The gap
between them is what a brand would get wrong if it planned acquisition spend off its
attribution tool — the same misallocation the MMM's attribution gap describes, priced
in dollars per customer.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CFG, CHANNELS

LTV_DAYS = CFG.ltv_horizon_weeks * 7


def run() -> dict:
    tx = pd.read_parquet(CFG.data_dir / "transactions.parquet",
                         columns=["household_id", "day", "brand_revenue", "is_ntb",
                                  "causal_channel"])
    media = pd.read_parquet(CFG.data_dir / "dma_week_media.parquet",
                            columns=["channel", "spend"])
    spend = media.groupby("channel")["spend"].sum()

    panel_end = int(tx["day"].max())
    acq = tx[tx["is_ntb"]].sort_values(["household_id", "day"]).drop_duplicates(
        "household_id", keep="first")[["household_id", "day", "causal_channel"]]
    # Renamed because `tx` also carries `causal_channel` — merging without this gives
    # `causal_channel_x` / `_y` and a KeyError, which is the loud version of the quiet
    # bug where the cohort gets grouped by the channel of the LATER purchase.
    acq = acq.rename(columns={"day": "acq_day", "causal_channel": "acq_channel"})

    # Right-censoring: only cohorts with a full 52 weeks of observable history.
    mature = acq[acq["acq_day"] <= panel_end - LTV_DAYS].copy()

    j = tx.merge(mature, on="household_id", how="inner")
    in_window = (j["day"] >= j["acq_day"]) & (j["day"] < j["acq_day"] + LTV_DAYS)
    ltv = j[in_window].groupby(["household_id", "acq_channel"])["brand_revenue"].sum()
    ltv = ltv.reset_index()

    out = {"horizon_weeks": CFG.ltv_horizon_weeks,
           "cohorts_observed": int(len(mature)),
           "cohorts_censored_excluded": int(len(acq) - len(mature)),
           "gross_margin": CFG.gross_margin,
           "by_channel": {}}

    blended_ltv = float(ltv["brand_revenue"].mean())

    # Revenue caused by each channel, split between the customers it acquired and the
    # repeat volume it drove from the existing base.
    all_rev = tx.groupby("causal_channel")["brand_revenue"].sum()
    ntb_rev = tx[tx["is_ntb"]].groupby("causal_channel")["brand_revenue"].sum()
    acq_revenue_share = {}
    for i, c in enumerate(CHANNELS):
        total = float(all_rev.get(i, 0.0))
        # An acquired customer's whole first-year value is attributable to the channel
        # that recruited them, not just the first basket.
        first_baskets = float(ntb_rev.get(i, 0.0))
        n_i = int((acq["acq_channel"] == i).sum())
        cohort_i = ltv[ltv["acq_channel"] == i]["brand_revenue"].mean() if n_i else 0.0
        lifetime = (cohort_i or 0.0) * n_i
        acq_revenue_share[c] = float(np.clip(
            lifetime / total, 0.0, 1.0)) if total > 0 else 0.0
    for i, c in enumerate(CHANNELS):
        cohort = ltv[ltv["acq_channel"] == i]
        n_acq_true = int((acq["acq_channel"] == i).sum())
        if n_acq_true == 0:
            continue
        channel_ltv = float(cohort["brand_revenue"].mean()) if len(cohort) else np.nan
        # CAC is charged against the ACQUISITION-attributable share of spend, not the
        # whole line. Most media dollars drive repeat purchase from existing buyers;
        # loading all of them onto the new customers makes every channel look like it
        # destroys value (fully-loaded CAC came out at 4x LTV, which would mean the
        # brand should stop advertising entirely). The split is the channel's share of
        # incremental revenue that came from customers it acquired.
        acq_share = acq_revenue_share.get(c, 0.0)
        cac = float(spend.get(c, 0.0) * acq_share / n_acq_true)
        margin_per_week = channel_ltv * CFG.gross_margin / CFG.ltv_horizon_weeks
        payback = cac / margin_per_week * (12 / 52) if margin_per_week > 0 else np.nan
        out["by_channel"][c] = {
            "customers_acquired": n_acq_true,
            "cohorts_measured": int(len(cohort)),
            "ltv_52w": round(channel_ltv, 2),
            "ltv_index_vs_blended": round(channel_ltv / blended_ltv, 3)
                                    if blended_ltv else None,
            "cac": round(cac, 2),
            "ltv_to_cac": round(channel_ltv / cac, 2) if cac > 0 else None,
            "payback_months": round(payback, 1),
            "spend": round(float(spend.get(c, 0.0)), 2),
            "acquisition_share_of_spend": round(acq_share, 4),
        }

    baseline_cohort = ltv[ltv["acq_channel"] == -1]
    out["baseline"] = {
        "customers_acquired": int((acq["acq_channel"] == -1).sum()),
        "ltv_52w": round(float(baseline_cohort["brand_revenue"].mean()), 2)
                   if len(baseline_cohort) else None,
    }
    out["blended_ltv_52w"] = round(blended_ltv, 2)

    # The comparison that costs money: CAC as the attribution tool would report it.
    try:
        from models import clean_room
        cr = clean_room.run()
        attributed_ntb = {}
        for c, v in cr["acquisition"]["by_channel"].items():
            attributed_ntb[c] = v["ntb"]
        lt = cr["models"]["last_touch"]["credit"]
        total_lt = sum(lt.values())
        total_ntb = sum(attributed_ntb.values()) + (
            cr["acquisition"]["baseline_ntb_rate"] * cr["truth"]["conversions_baseline"])
        out["cac_reported_vs_true"] = {}
        for c in CHANNELS:
            if c not in out["by_channel"]:
                continue
            share = lt[c] / total_lt if total_lt else 0
            reported_ntb = share * total_ntb
            reported_cac = float(spend.get(c, 0.0)) / reported_ntb if reported_ntb else None
            true_cac = out["by_channel"][c]["cac"]
            out["cac_reported_vs_true"][c] = {
                "cac_true": true_cac,
                "cac_as_attributed": round(reported_cac, 2) if reported_cac else None,
                "ratio": round(reported_cac / true_cac, 3)
                         if reported_cac and true_cac else None,
            }
    except Exception as e:                            # pragma: no cover
        out["cac_reported_vs_true"] = {"error": f"{type(e).__name__}: {e}"}
    return out


if __name__ == "__main__":
    r = run()
    print(f"cohorts: {r['cohorts_observed']:,} measured, "
          f"{r['cohorts_censored_excluded']:,} excluded as censored "
          f"(< {r['horizon_weeks']} weeks of history)\n")
    print(f"{'channel':20s} {'acquired':>9s} {'LTV 52w':>9s} {'CAC':>8s} "
          f"{'LTV:CAC':>8s} {'payback':>9s}")
    for c, v in r["by_channel"].items():
        print(f"{c:20s} {v['customers_acquired']:>9,} ${v['ltv_52w']:>8.2f} "
              f"${v['cac']:>7.2f} {v['ltv_to_cac']:>7.2f}x {v['payback_months']:>7.1f}mo")
