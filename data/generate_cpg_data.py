"""Phase 1 — synthetic enterprise data streams for the triangulated engine.

Four streams, generated from ONE latent world so they reconcile with each other:

    off-platform media   Google Ads: weekly spend/impressions/clicks/reach/frequency
                         by DMA for YouTube, Search and Shopping
    on-platform media    Instacart retail media: Sponsored Products, Display, Video
    1P conversions       household-level Instacart transactions with NTB flags,
                         basket size and brand units, plus an exposure log
    syndicated POS       weekly omnichannel sales by DMA — the ground-truth outcome
                         a syndicated provider (NielsenIQ/Circana) would sell you

What is REAL, what is PLANTED
-----------------------------
Household behaviour is resampled from the **Instacart Online Grocery Shopping Dataset
2017** — 206,209 real households' order cadence, basket size and reorder rate. Media,
response and the calendar are planted, because the whole point is to score estimators
against a truth no real dataset can give you. `data/provenance.json` records the split
per layer and the DATA_CARD repeats it.

Three properties are planted on purpose because they are what the estimators must
survive:

1. **Search endogeneity.** Paid search spend chases latent demand
   (`SEARCH_DEMAND_ELASTICITY`), so a naive MMM credits Search with demand it merely
   followed. Google Query Volume is emitted from the same latent demand, which is why
   Phase 2 can control for it and show the difference.
2. **Recency ordering.** Retail-media and search exposures land hours before the
   basket; YouTube lands days earlier. Last-touch therefore mis-assigns by
   construction rather than by accident — and Phase 4 can measure by how much.
3. **A per-conversion causal label.** Every transaction carries the channel that
   actually caused it (or `none` for baseline demand). Nothing downstream is allowed
   to read that column except the scoring code, and it is what turns "our Markov model
   looks sensible" into "our Markov model recovers 0.82 of the true credit".

Run:  python data/generate_cpg_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (CFG, CHANNELS, DMAS, DMA_SHARE, EXPERIMENT, GQV_DEMAND_LOADING,
                    GQV_NOISE, OFF_PLATFORM, ON_PLATFORM, SEARCH_DEMAND_ELASTICITY,
                    TRUE_ADSTOCK, TRUE_HALF_SAT_INDEX, TRUE_HILL_SHAPE, TRUE_INSTACART_SHARE,
                    TRUE_IROAS, TRUE_ACQUISITION_PROPENSITY, TRUE_ACQUISITION_QUALITY)

CH_IDX = {c: i for i, c in enumerate(CHANNELS)}
DMA_NAMES = [d for d, _ in DMAS]
DMA_IDX = {d: i for i, d in enumerate(DMA_NAMES)}

# Media cost and click assumptions. Indicative planning benchmarks, not rate-card data
# — an assumption in one place, named as one, is auditable; the same number scattered
# through five modules is folklore.
# Retail-media CPMs are LOW because the inventory is enormous: every search-results
# and category page on Instacart serves sponsored listings, so a modest budget buys a
# very large number of impressions. Getting this wrong inverts the whole Phase 4
# finding — priced at premium-display CPMs, retail media appears in too few paths to
# take the last touch, and the model reports YouTube as the credit thief. Volume is
# what makes a closed-loop channel present at the moment of purchase.
CPM = {"youtube": 11.50, "search": 38.00, "shopping": 26.00,
       "sponsored_products": 9.00, "display_banner": 6.50, "shoppable_video": 18.00}
CTR = {"youtube": 0.006, "search": 0.041, "shopping": 0.019,
       "sponsored_products": 0.034, "display_banner": 0.004, "shoppable_video": 0.011}

# Days between exposure and basket, by channel. THE mechanism that makes last-touch
# wrong: a Sponsored Product impression happens inside the shopping session, a YouTube
# view happened last week. Lower = closer to the conversion = more last-touch credit.
# Share of on-platform background impressions served inside a shopping session.
ON_PLATFORM_SESSION_SHARE = 0.70

# Hour-of-day window per channel. Ordering WITHIN a day is not a detail: a Sponsored
# Product impression and a YouTube view on the same date are the same row as far as a
# date-grained log is concerned, and whichever one happens to sort last takes the
# last-touch credit — arbitrarily. Retail media serves inside the session that
# produces the basket, so it sits last by construction; upper funnel sits earlier.
# Without this the whole last-touch bias is decided by numpy's sort stability.
HOUR_WINDOW = {"youtube": (0, 12), "search": (6, 20), "shopping": (6, 20),
               "sponsored_products": (10, 23), "display_banner": (8, 22),
               "shoppable_video": (2, 16)}
SESSION_HOURS = (18, 23)

LAG_DAYS = {"youtube": (2, 13), "search": (0, 2), "shopping": (0, 3),
            "sponsored_products": (0, 1), "display_banner": (1, 7),
            "shoppable_video": (1, 9)}



# ---------------------------------------------------------------- staleness guard
def _check_real_layer() -> dict:
    """Refuse to build a panel on a real layer that no longer matches its source.

    The dependency chain is one-directional and every hop is a file on disk:

        raw CSVs -> real_*.parquet -> panel -> feature store -> MMM fits -> marts

    Only the last hop was self-invalidating: `run_pipeline.py` keys its fit cache on a
    fingerprint of the feature store, so a changed panel forces a refit. Everything
    upstream of that was trust. Update the raw CSVs, forget to re-run the extractor,
    and this module would happily build a 2026 panel on a 2025 extract — with every
    "REAL" label in `provenance.json` still printing, and nothing anywhere disagreeing.

    Re-hashing 713MB costs about half a second, so the check runs every time rather
    than being a flag someone has to remember.
    """
    manifest_path = CFG.data_dir / "real_layer_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            "data/real_layer_manifest.json is missing — run "
            "`python data/build_real_baskets.py` first. The panel is built ON the real "
            "extract and cannot be built without knowing which source produced it.")

    manifest = json.loads(manifest_path.read_text())
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build_real_baskets as BRB

    current = BRB.source_fingerprint(CFG.instacart_raw)
    recorded = manifest["source_fingerprint"]
    if current["combined_sha256"] != recorded["combined_sha256"]:
        changed = [n for n, v in current["files"].items()
                   if recorded["files"].get(n, {}).get("sha256") != v["sha256"]]
        raise ValueError(
            f"The Instacart source has changed since the real layer was extracted.\n"
            f"  changed: {', '.join(changed)}\n"
            f"  extract: {recorded['combined_sha256'][:16]}\n"
            f"  source : {current['combined_sha256'][:16]}\n"
            f"Re-run `python data/build_real_baskets.py`, then this script. Everything "
            f"downstream — panel, feature store, MMM fits, marts, one-pager — is built "
            f"on that extract and must be rebuilt with it.")

    if manifest["brand_definition"] != BRB.brand_definition():
        raise ValueError(
            f"The brand definition changed since the extract was built.\n"
            f"  extract: {manifest['brand_definition']}\n"
            f"  current: {BRB.brand_definition()}\n"
            f"Re-run `python data/build_real_baskets.py`. Which real orders count as "
            f"the brand's is a one-line edit and invalidates the extract just as surely "
            f"as replacing the CSVs.")
    return manifest


# ---------------------------------------------------------------- latent world
def _latent_demand(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Category demand by DMA-week, and the query volume it produces.

    Demand is the confounder. It moves sales, it moves search spend (because the brand
    bids into it), and it moves query volume — so any model that omits it will hand
    Search the credit for demand it only followed. Returning GQV from the same process
    is what makes the Phase 2 control an honest instrument rather than a fitted fudge.
    """
    W, D = CFG.n_weeks, len(DMAS)
    t = np.arange(W)

    trend = 0.045 * (t / W)                                   # slow category growth
    annual = 0.085 * np.sin(2 * np.pi * (t - 6) / 52.0)       # summer/winter swing
    q4 = 0.13 * np.exp(-0.5 * (((t % 52) - 47) / 2.6) ** 2)   # holiday spike
    national = trend + annual + q4

    dma_effect = rng.normal(0.0, 0.055, size=D)               # persistent market level
    shock = np.zeros((D, W))                                  # AR(1) local demand
    eps = rng.normal(0.0, 0.038, size=(D, W))
    for w in range(1, W):
        shock[:, w] = 0.72 * shock[:, w - 1] + eps[:, w]

    demand = np.exp(national[None, :] + dma_effect[:, None] + shock)

    # Query volume loads on demand and nothing else the model can see. Indexed to 100
    # at the panel mean, which is how GQV actually arrives from Google Trends.
    gqv = demand ** GQV_DEMAND_LOADING * np.exp(rng.normal(0, GQV_NOISE, size=(D, W)))
    gqv = 100.0 * gqv / gqv.mean()
    return demand, gqv


def _flighting(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Weekly national flighting index per channel — how the plan is actually bought.

    Not every channel is always-on, and pretending otherwise removes the only variation
    an MMM has to work with. YouTube runs in bursts, Search holds, retail media leans
    into the holiday.
    """
    W = CFG.n_weeks
    t = np.arange(W)
    q4 = np.exp(-0.5 * (((t % 52) - 47) / 3.0) ** 2)
    flights = {}
    for c in CHANNELS:
        if c in ("youtube", "shoppable_video"):
            # Four-on / two-off bursts, so adstock has something to decay from.
            burst = (np.floor(t / 4) % 3 != 2).astype(float) * rng.uniform(.75, 1.3, W)
            f = burst * (1 + 0.55 * q4)
        elif c == "search":
            # Deliberately quiet flighting. Search is always-on, and keeping the
            # execution noise small is what lets the demand-following signal dominate
            # its spend series — otherwise the endogeneity is buried under jitter the
            # control cannot see.
            f = np.ones(W) * rng.uniform(.97, 1.03, W) * (1 + 0.15 * q4)
        elif c == "shopping":
            f = np.ones(W) * rng.uniform(.85, 1.15, W) * (1 + 0.85 * q4)
        elif c == "display_banner":
            f = (np.floor(t / 6) % 2 == 0).astype(float) * rng.uniform(.8, 1.25, W) + 0.15
            f = f * (1 + 0.35 * q4)
        else:  # sponsored_products — always-on, the retail media default
            f = np.ones(W) * rng.uniform(.9, 1.12, W) * (1 + 0.60 * q4)
        flights[c] = f / f.mean()
    return flights


# ---------------------------------------------------------------- media plan
def _media_plan(rng, demand: np.ndarray, arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Spend by channel-DMA-week, with the experiment overlay applied to `arm`.

    The arm assignment arrives from outside because it is matched on REALISED pretest
    sales, which do not exist until the real orders have been placed. See `_assign_arms`.
    """
    C, D, W = len(CHANNELS), len(DMAS), CFG.n_weeks
    flights = _flighting(rng)
    share = np.array([DMA_SHARE[d] for d in DMA_NAMES])

    # Persistent per-market channel weighting — the single most important line in this
    # function for whether a geo-hierarchical MMM can identify anything at all.
    #
    # A plan that allocates every channel strictly by population gives all 30 markets
    # the SAME channel mix. Meridian's cross-sectional identification then has nothing
    # to work with: six collinear national time series, all flighted into the same Q4,
    # and the posterior is free to trade one channel's contribution against another's.
    # The first version did exactly that and the model recovered iROAS with a rank
    # correlation of MINUS 0.20 while fitting at R-squared 0.97 — a perfect fit and a
    # backwards answer, which is the failure mode this whole architecture exists to
    # catch.
    #
    # Real plans vary by market: development index, retailer distribution, competitive
    # pressure, and which markets the brand decided to lean into. The weights are
    # renormalised so national channel budgets still land on plan — what changes is
    # WHERE each channel's dollars go, not how many there are.
    mix_index = rng.lognormal(0.0, 0.35, size=(C, D))
    mix_index /= (mix_index * share[None, :]).sum(axis=1, keepdims=True) / share.sum()

    spend = np.zeros((C, D, W))
    for c in CHANNELS:
        i = CH_IDX[c]
        base = (CFG.weekly_media_budget * CFG.channel_budget_share[c]
                * (share * mix_index[i])[:, None] * flights[c][None, :])
        # Market-level execution noise: plans are not delivered to four decimals.
        # Search gets less of it, for the reason in `_flighting`.
        spend[i] = base * rng.lognormal(0, 0.03 if c == "search" else 0.09, size=(D, W))

    # --- endogeneity: paid search bids into demand -------------------------------
    demand_dev = demand / demand.mean()
    spend[CH_IDX["search"]] *= demand_dev ** SEARCH_DEMAND_ELASTICITY

    pre_end = CFG.n_weeks - EXPERIMENT.test_start_from_end

    # The pre-lift plan is kept so the experiment has a TRUTH to be scored against.
    # Without it the geo analysis can only be checked for internal consistency, and
    # "our two estimators agree" is not the same claim as "our estimator is right".
    spend_counterfactual = spend.copy()

    test = slice(pre_end, pre_end + EXPERIMENT.test_weeks)
    for a, (_name, channels) in enumerate(EXPERIMENT.arms):
        for c in channels:
            spend[CH_IDX[c]][arm == a, test] *= EXPERIMENT.spend_multiplier
    return spend, spend_counterfactual


def _assign_arms(baseline_dw: np.ndarray) -> np.ndarray:
    """Match markets into arms on REALISED pretest revenue, not on a latent index.

    This is what a matched-market design actually does, and on this panel it is the
    difference between a test that works and one that does not. The baseline here is
    real Instacart orders placed on a calendar, so its market-level drift is lumpy in
    a way no latent demand index predicts — matching on the index left arms whose
    baselines diverged by a few percent between pretest and test, and a few percent of
    a $3.6M baseline is the same size as the media effect being measured. Every
    estimator then under-measured the lift by about a third, consistently, which reads
    like estimator bias and is actually an unmatched control group.

    The deal is a SNAKE draft down the ranked list (0,1,2 | 2,1,0 | ...) rather than a
    round robin: a round robin hands arm 0 the largest market in every block of three,
    so the arms match on average size but not on total.
    """
    pre_end = CFG.n_weeks - EXPERIMENT.test_start_from_end
    pre = baseline_dw[:, max(pre_end - EXPERIMENT.pretest_weeks, 0):pre_end].sum(axis=1)
    order = np.argsort(-pre)
    n_arms = len(EXPERIMENT.arms)
    arm = np.zeros(len(DMAS), dtype=np.int8)
    for rank, d in enumerate(order):
        block, pos = divmod(rank, n_arms)
        arm[d] = pos if block % 2 == 0 else n_arms - 1 - pos
    return arm


def _adstock(x: np.ndarray, decay: float) -> np.ndarray:
    """Geometric carryover along the last axis (weeks)."""
    out = np.empty_like(x)
    out[..., 0] = x[..., 0]
    for w in range(1, x.shape[-1]):
        out[..., w] = x[..., w] + decay * out[..., w - 1]
    return out


def _response(spend: np.ndarray, betas: dict | None = None) -> tuple[np.ndarray, dict]:
    """True incremental omnichannel revenue by channel-DMA-week.

    beta is SOLVED, not chosen: for each channel it is set so that total incremental
    revenue over the panel divided by total spend equals exactly `TRUE_IROAS[c]`. That
    makes the planted iROAS the quantity an estimator can be scored against, rather
    than an input that gets distorted by whatever the saturation curve happens to do.
    """
    C, D, W = spend.shape
    contrib = np.zeros_like(spend)
    solved: dict[str, float] = {}
    for c in CHANNELS:
        i = CH_IDX[c]
        ad = _adstock(spend[i], TRUE_ADSTOCK[c])
        # Half-saturation scales with each market's own median spend, so a small DMA
        # saturates at a small number. A flat national half-sat would make every
        # response curve in New York look linear and every one in Salt Lake look dead.
        if betas is None:
            half = TRUE_HALF_SAT_INDEX[c] * np.median(spend[i], axis=1, keepdims=True)
            half = np.maximum(half, 1e-6)
        else:
            # Half-saturation is part of the response FUNCTION, so it comes from the
            # observed plan too. Recomputing it from counterfactual spend would give
            # the two worlds different saturation curves — the counterfactual would
            # saturate later simply because it spent less, and the "effect" would pick
            # up that artefact. It showed up as a channel with almost no carryover
            # reporting a NEGATIVE post-period tail, which is impossible.
            half = betas[c]["half"]
        hill = ad ** TRUE_HILL_SHAPE / (ad ** TRUE_HILL_SHAPE + half ** TRUE_HILL_SHAPE)
        if betas is None:
            beta = TRUE_IROAS[c] * spend[i].sum() / max(hill.sum(), 1e-9)
            solved[c] = {"beta": beta, "half": half}
        else:
            # The counterfactual MUST reuse the betas solved on the observed plan.
            # Re-solving them against counterfactual spend would move the response
            # function itself, and the "effect" measured would be the difference
            # between two different worlds rather than between two budgets in one.
            beta = betas[c]["beta"]
        contrib[i] = beta * hill
    return contrib, solved


# ---------------------------------------------------------------- outcomes
def _experiment_truth(spend, spend_cf, contrib, contrib_cf, arm) -> dict:
    """What the geo experiment SHOULD find, computed from the two plans.

    The quantity a 50% spend lift identifies is the **marginal** iROAS over the lifted
    range, and under saturation that is strictly below the channel's average iROAS.
    Scoring the experiment against `TRUE_IROAS` would therefore mark a correct answer
    wrong — and, worse, would make the calibrated MMM look biased when it is the
    scoring that is confused. This computes the right target: incremental revenue
    caused by the extra dollars, over the extra dollars.
    """
    t0 = CFG.n_weeks - EXPERIMENT.test_start_from_end
    t1 = t0 + EXPERIMENT.test_weeks
    windows = {
        "test_only": slice(t0, t1),
        "test_plus_post": slice(t0, t1 + EXPERIMENT.post_window_weeks),
        "full_tail": slice(t0, CFG.n_weeks),
    }
    truth = {}
    for a, (name, channels) in enumerate(EXPERIMENT.arms):
        if not channels:
            continue
        mask = arm == a
        c = channels[0]
        inc_spend = float((spend[CH_IDX[c]][mask, windows["test_only"]]
                           - spend_cf[CH_IDX[c]][mask, windows["test_only"]]).sum())
        rev = {k: float((contrib[:, mask, w] - contrib_cf[:, mask, w]).sum())
               for k, w in windows.items()}
        truth[name] = {
            "channel": c,
            "incremental_spend": round(inc_spend, 2),
            "incremental_revenue_test_only": round(rev["test_only"], 2),
            "incremental_revenue": round(rev["test_plus_post"], 2),
            "incremental_revenue_full_tail": round(rev["full_tail"], 2),
            # The quantity the analysis is scored against: marginal return over the
            # window the analysis can actually observe.
            "marginal_iroas": round(rev["test_plus_post"] / inc_spend, 4) if inc_spend else None,
            "marginal_iroas_test_only": round(rev["test_only"] / inc_spend, 4) if inc_spend else None,
            "carryover_truncation_pct": round(
                1 - rev["test_only"] / max(rev["full_tail"], 1e-9), 4),
            "average_iroas_planted": TRUE_IROAS[c],
        }
    return truth


def _outcomes(rng, real: pd.DataFrame, contrib) -> dict[str, np.ndarray]:
    """Outcomes built on the REAL baseline, with planted media contribution on top.

    The baseline is no longer solved backwards from a transaction target — it is the
    revenue of the real orders that actually happened, aggregated to DMA-week. That
    inverts the previous logic and removes an entire class of self-consistency
    argument: the micro log cannot disagree with the macro panel because the macro
    panel is a `groupby` of the micro log.

    Noise is added to syndicated POS only. POS is a measurement — a panel-based
    estimate of omnichannel sales — and estimates have error. The Instacart figures
    are a census of the retailer's own transactions, so adding noise to them would be
    inventing error the retailer does not have.
    """
    D, W = len(DMAS), CFG.n_weeks
    rev = real["brand_units"].values * CFG.brand_unit_price
    inst_baseline = np.zeros((D, W))
    np.add.at(inst_baseline, (real["dma_id"].values, real["week"].values), rev)

    media_rev = contrib.sum(axis=0)
    inst_share = np.array([TRUE_INSTACART_SHARE[c] for c in CHANNELS])[:, None, None]
    inst_media = (contrib * inst_share).sum(axis=0)

    baseline = inst_baseline / CFG.instacart_penetration      # omnichannel non-media
    pos_sales = (baseline + media_rev) * np.exp(rng.normal(0, 0.022, size=(D, W)))
    inst_rev = inst_baseline + inst_media

    return {"baseline": baseline, "pos_sales": pos_sales, "media_rev": media_rev,
            "instacart_revenue": inst_rev, "instacart_media_rev": inst_media,
            "instacart_baseline": inst_baseline}


# ---------------------------------------------------------------- real households
def _households(rng, demand: np.ndarray) -> pd.DataFrame:
    """The REAL Instacart users who buy the brand — 145,343 of them.

    Nothing here is resampled or synthesised except the two things Instacart does not
    record: which market a user lives in, and where their order sequence sits on an
    absolute calendar. Cadence, basket size, brand units and reorder rate are measured
    facts about real people.

    Cohort start weeks are drawn with probability proportional to that market's demand
    index. Each user's own sequence then plays forward at its real gaps, so aggregate
    DMA-week volume follows the seasonal and market pattern while every individual
    order stays exactly where the data put it. The alternative — scaling real order
    counts by a demand multiplier — would mean the counts are no longer the counts
    that were observed.
    """
    users = pd.read_parquet(CFG.data_dir / "real_users.parquet")
    n = len(users)
    hh = users.rename(columns={"user_id": "household_id"}).copy()
    hh["household_id"] = hh["household_id"].astype(np.int32)

    hh["dma_id"] = rng.choice(len(DMAS), size=n,
                              p=[DMA_SHARE[d] for d in DMA_NAMES]).astype(np.int8)

    # Start weeks run from -21 so a user whose real span begins before the panel opens
    # still contributes its tail. Without that the first five months are a ramp-up
    # artefact of cohort entry rather than a demand pattern, and every model downstream
    # fits the artefact.
    w = np.maximum(demand, 1e-9)
    starts = np.empty(n, dtype=np.int32)
    span = np.arange(-21, CFG.n_weeks)
    for d in range(len(DMAS)):
        idx = np.flatnonzero(hh["dma_id"].values == d)
        if not len(idx):
            continue
        p = np.interp(span, np.arange(CFG.n_weeks), w[d])
        p = p / p.sum()
        starts[idx] = rng.choice(span, size=len(idx), p=p)
    hh["start_week"] = starts

    # Propensity is REAL brand-buying frequency: orders per observed day.
    rate = hh["brand_orders"] / np.maximum(hh["span_days"], 1.0)
    hh["propensity"] = (rate / rate.mean()).astype(np.float32)
    hh["reach_propensity"] = (0.55 * hh["propensity"]
                              + 0.45 * rng.gamma(2.0, 0.5, n)).astype(np.float32)
    hh["prior_brand_buyer"] = rng.random(n) < 0.55
    hh.attrs["source"] = "instacart_2017_real_users"
    return hh


def _place_real_orders(hh: pd.DataFrame) -> pd.DataFrame:
    """Put every real brand order on the calendar. This is the baseline stream.

    `elapsed_days` is the real cumulative distance from each user's first order, so the
    only thing added is where zero sits. Orders falling outside the panel are dropped
    rather than wrapped.
    """
    orders = pd.read_parquet(CFG.data_dir / "real_brand_orders.parquet")
    idx = hh.set_index("household_id")
    start_day = idx["start_week"].reindex(orders["user_id"].values).values * 7
    dma = idx["dma_id"].reindex(orders["user_id"].values).values

    day = start_day + orders["elapsed_days"].values
    keep = (day >= 0) & (day < CFG.n_weeks * 7) & ~np.isnan(dma)
    out = pd.DataFrame({
        "household_id": orders["user_id"].values[keep].astype(np.int32),
        "dma_id": dma[keep].astype(np.int8),
        "day": day[keep].astype(np.int16),
        "brand_units": orders["brand_units"].values[keep].astype(np.int16),
        "basket_items": orders["basket_items"].values[keep].astype(np.int16),
        "real_order_id": orders["order_id"].values[keep].astype(np.int32),
    })
    out["week"] = (out["day"] // 7).astype(np.int16)
    return out


def _allocate(rng, counts_dw: np.ndarray, hh: pd.DataFrame, weight_col: str,
              subset: np.ndarray | None = None):
    """Spread DMA-week event counts over households, weighted, without a Python loop.

    One `searchsorted` per DMA over that market's cumulative weights: 30 draws instead
    of 4,680 (30 DMAs x 156 weeks), which is the difference between eight seconds and
    four minutes on the exposure log.
    """
    eligible = np.ones(len(hh), dtype=bool) if subset is None else subset
    hh_by_dma = {d: hh.index.values[(hh["dma_id"].values == d) & eligible]
                 for d in range(len(DMAS))}
    w_by_dma = {d: hh[weight_col].values[(hh["dma_id"].values == d) & eligible]
                for d in range(len(DMAS))}

    out_hh, out_week = [], []
    for d in range(len(DMAS)):
        n_by_week = counts_dw[d]
        total = int(n_by_week.sum())
        if total == 0 or len(hh_by_dma[d]) == 0:
            continue
        w = w_by_dma[d].astype(np.float64)
        cum = np.cumsum(w / w.sum())
        picks = np.searchsorted(cum, rng.random(total))
        out_hh.append(hh_by_dma[d][np.minimum(picks, len(cum) - 1)])
        out_week.append(np.repeat(np.arange(CFG.n_weeks, dtype=np.int16), n_by_week))
    return np.concatenate(out_hh), np.concatenate(out_week)


def _assign_households(rng, dma_ids: np.ndarray, want_acquirable: np.ndarray,
                       tilt_id: np.ndarray, hh: pd.DataFrame) -> np.ndarray:
    """Pick a household for each purchase, from the right POOL of that market.

    Two pools, and the split is the causal mechanism behind New-To-Brand:

        acquirable  households with no prior brand history — a purchase here is a
                    new customer
        existing    the brand's current base — a purchase here is repeat volume

    Routing a channel's incremental purchases toward one pool or the other is what
    makes NTB an *effect of media* rather than a statistic about the panel. The first
    version of this generator assigned the causal channel after the household was
    already chosen, so every channel drew from the same pool and a YouTube lift
    produced more volume and no new buyers — the geo test then measured a NTB effect
    of roughly zero, correctly, because none had been planted.
    """
    n = len(dma_ids)
    out = np.empty(n, dtype=np.int64)
    acq = ~hh["prior_brand_buyer"].values
    idx_all = np.arange(len(hh))

    tilts = np.array([1.0] + [TRUE_ACQUISITION_QUALITY[c] for c in CHANNELS])
    for d in range(len(DMAS)):
        in_dma = hh["dma_id"].values == d
        for pool_flag in (False, True):
            pool = idx_all[in_dma & (acq if pool_flag else ~acq)]
            if len(pool) == 0:                       # market with an empty pool
                pool = idx_all[in_dma]
            base_w = hh["propensity"].values[pool].astype(np.float64)
            for t_id in range(len(tilts)):
                rows = np.flatnonzero((dma_ids == d) & (want_acquirable == pool_flag)
                                      & (tilt_id == t_id))
                if len(rows) == 0:
                    continue
                # The exponent reweights WITHIN the pool: same households available to
                # every channel, different odds of being the one reached.
                w = base_w ** tilts[t_id]
                cum = np.cumsum(w / w.sum())
                picks = np.searchsorted(cum, rng.random(len(rows)))
                out[rows] = pool[np.minimum(picks, len(cum) - 1)]
    return out


def _transactions(rng, hh, real, out, contrib) -> pd.DataFrame:
    """The transaction log: real orders, plus media-driven orders drawn from real ones.

    Two streams, and the distinction is the whole causal design:

        BASELINE      every real brand order, placed on the calendar. These would have
                      happened without any media, because they did.
        INCREMENTAL   orders media caused. Their OCCURRENCE is planted; their CONTENT
                      is a real basket sampled from the same log, so brand units,
                      basket size and the resulting revenue keep the real distribution
                      rather than a fitted approximation of it.

    Every row therefore carries a real basket. What is simulated is which of them
    would not have happened, and that is exactly the quantity the whole project exists
    to estimate.
    """
    D, W = len(DMAS), CFG.n_weeks
    mean_rev = float(real["brand_units"].mean() * CFG.brand_unit_price)
    counts = np.round(out["instacart_media_rev"] / mean_rev).astype(np.int64)
    n_inc = int(counts.sum())

    dma_ids = np.repeat(np.arange(D, dtype=np.int8), counts.sum(axis=1))
    week = np.concatenate([np.repeat(np.arange(W, dtype=np.int16), counts[d])
                           for d in range(D)])

    # --- which channel caused each incremental order ------------------------------
    inst_share = np.array([TRUE_INSTACART_SHARE[c] for c in CHANNELS])[:, None, None]
    ch_rev = contrib * inst_share
    p = ch_rev[:, dma_ids, week]
    p = p / np.maximum(p.sum(axis=0, keepdims=True), 1e-12)
    causal = np.minimum((p.cumsum(axis=0) < rng.random(n_inc)[None, :]).sum(axis=0),
                        len(CHANNELS) - 1).astype(np.int8)

    # --- which household, from which pool -----------------------------------------
    acq_prop = np.array([TRUE_ACQUISITION_PROPENSITY[c] for c in CHANNELS])
    want_acquirable = rng.random(n_inc) < acq_prop[causal]
    tilt_id = (causal + 1).astype(np.int8)
    hh_row = _assign_households(rng, dma_ids, want_acquirable, tilt_id, hh)

    # --- a real basket for each incremental order ---------------------------------
    pick = rng.integers(0, len(real), n_inc)
    inc = pd.DataFrame({
        "household_id": hh["household_id"].values[hh_row],
        "dma_id": dma_ids,
        "week": week,
        "day": (week.astype(np.int32) * 7 + rng.integers(0, 7, n_inc)).astype(np.int16),
        "brand_units": real["brand_units"].values[pick],
        "basket_items": real["basket_items"].values[pick],
        "real_order_id": real["real_order_id"].values[pick],
        "causal_channel": causal,
    })

    base = real.copy()
    base["causal_channel"] = np.int8(-1)
    tx = pd.concat([base, inc], ignore_index=True)
    tx = tx.sort_values(["household_id", "day"], kind="stable").reset_index(drop=True)

    tx["brand_revenue"] = (tx["brand_units"] * CFG.brand_unit_price).astype(np.float32)
    tx["basket_size"] = (tx["basket_items"] * CFG.other_item_price).astype(np.float32)

    # --- New-To-Brand on a 52-week lookback --------------------------------------
    # Observed from the combined sequence, never assigned: a household is new if it has
    # no prior brand history and this is its first order in the window, or if more than
    # 52 weeks have passed since its last one. That is the retail-media standard, and
    # it lets a lapsed buyer be reacquired — which is most of what upper funnel does
    # for a mature brand.
    prev_day = tx.groupby("household_id")["day"].shift(1)
    no_prior_history = ~hh.set_index("household_id")["prior_brand_buyer"].reindex(
        tx["household_id"].values).values
    tx["is_ntb"] = np.where(prev_day.isna(), no_prior_history,
                            (tx["day"] - prev_day.fillna(-9999)) > 364)
    return tx


def _exposures(rng, hh, spend, tx) -> tuple[pd.DataFrame, np.ndarray]:
    """Ad exposure log for the measurement panel — the clean-room join's other side.

    Two kinds of row. **Causal** exposures are placed behind every media-driven
    conversion at a channel-specific lag, because an ad that caused a purchase must
    have been seen before it. **Background** exposures are everything else the plan
    delivered, sampled by reach propensity. The ratio between them is what a real path
    looks like: mostly noise, with the cause buried in it — and recovering the cause
    from that noise is precisely what Phase 4 is scored on.
    """
    C, D, W = spend.shape
    imps = np.stack([spend[CH_IDX[c]] / CPM[c] * 1000.0 for c in CHANNELS])

    panel = rng.random(len(hh)) < CFG.exposure_panel_share
    panel_ids = set(hh["household_id"].values[panel].tolist())

    # --- causal rows, panel households only ---------------------------------------
    med = tx[(tx["causal_channel"] >= 0)
             & tx["household_id"].isin(panel_ids)]
    ch = med["causal_channel"].values
    lo = np.array([LAG_DAYS[c][0] for c in CHANNELS])[ch]
    hi = np.array([LAG_DAYS[c][1] for c in CHANNELS])[ch]
    lag = rng.integers(lo, hi + 1)
    h_lo = np.array([HOUR_WINDOW[c][0] for c in CHANNELS])[ch]
    h_hi = np.array([HOUR_WINDOW[c][1] for c in CHANNELS])[ch]
    causal = pd.DataFrame({
        "household_id": med["household_id"].values,
        "dma_id": med["dma_id"].values,
        "channel_id": ch.astype(np.int8),
        "day": np.maximum(med["day"].values - lag, 0).astype(np.int16),
        "hour": rng.integers(h_lo, h_hi + 1).astype(np.int8),
        "is_causal": True,
    })

    # Retail media only reaches you while you are shopping. A Sponsored Product
    # impression happens inside the session that produces the basket, so a share of
    # on-platform background exposures are snapped onto days the household actually
    # transacted. THIS is what makes last-touch attribution wrong in the direction it
    # is wrong in the real world: the closed-loop channels are present at the moment
    # of purchase whether or not they caused it, and they collect the credit for being
    # there. Without this the last touch is just whichever channel bought the most
    # impressions, and the phase measures nothing.
    tx_panel = tx[tx["household_id"].isin(panel_ids)].sort_values(
        ["household_id", "day"], kind="stable")
    tx_hh = tx_panel["household_id"].values
    tx_day = tx_panel["day"].values
    hh_start = np.searchsorted(tx_hh, np.arange(len(hh)), side="left")
    hh_end = np.searchsorted(tx_hh, np.arange(len(hh)), side="right")

    # --- background rows ----------------------------------------------------------
    budget = max(CFG.target_exposure_rows - len(causal), 0)
    scale = budget / imps.sum()
    frames = [causal]
    for c in CHANNELS:
        i = CH_IDX[c]
        counts = np.round(imps[i] * scale).astype(np.int64)
        if counts.sum() == 0:
            continue
        hh_i, week = _allocate(rng, counts, hh, "reach_propensity", subset=panel)
        day = (week.astype(np.int32) * 7 + rng.integers(0, 7, len(hh_i))).astype(np.int32)
        hour = rng.integers(HOUR_WINDOW[c][0], HOUR_WINDOW[c][1] + 1,
                            len(hh_i)).astype(np.int8)

        if c in ON_PLATFORM:
            n_tx = hh_end[hh_i] - hh_start[hh_i]
            snap = (rng.random(len(hh_i)) < ON_PLATFORM_SESSION_SHARE) & (n_tx > 0)
            pick = hh_start[hh_i[snap]] + (rng.random(snap.sum())
                                           * n_tx[snap]).astype(np.int64)
            # Same day as the basket, or the day before, and late in the day — an
            # impression served in the session that produced the order.
            day[snap] = tx_day[pick] - rng.integers(0, 2, snap.sum())
            hour[snap] = rng.integers(SESSION_HOURS[0], SESSION_HOURS[1] + 1,
                                      snap.sum()).astype(np.int8)

        frames.append(pd.DataFrame({
            "household_id": hh["household_id"].values[hh_i],
            "dma_id": hh["dma_id"].values[hh_i],
            "channel_id": np.full(len(hh_i), i, dtype=np.int8),
            "day": np.clip(day, 0, CFG.n_weeks * 7 - 1).astype(np.int16),
            "hour": hour,
            "is_causal": False,
        }))
    exp = pd.concat(frames, ignore_index=True)
    exp = exp.sort_values(["household_id", "day", "hour"],
                          kind="stable").reset_index(drop=True)
    return exp, panel


# ---------------------------------------------------------------- assembly
def _panel(spend, contrib, demand, gqv, out, arm) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Long-format media and outcome tables — the shape Meridian and BigQuery want."""
    C, D, W = spend.shape
    weeks = pd.date_range(CFG.start_monday, periods=W, freq="7D")
    dma_g, week_g = np.meshgrid(np.arange(D), np.arange(W), indexing="ij")

    media_rows = []
    for c in CHANNELS:
        i = CH_IDX[c]
        s = spend[i]
        im = s / CPM[c] * 1000.0
        pop = np.array([DMA_SHARE[d] for d in DMA_NAMES])[:, None] * CFG.n_households
        reach = pop * (1 - np.exp(-im / np.maximum(pop * 2.4, 1)))
        media_rows.append(pd.DataFrame({
            "dma": np.array(DMA_NAMES)[dma_g.ravel()],
            "week_start": weeks[week_g.ravel()],
            "channel": c,
            "platform": "google_ads" if c in OFF_PLATFORM else "instacart_rmn",
            "spend": s.ravel().round(2),
            "impressions": im.ravel().round(0),
            "clicks": (im * CTR[c]).ravel().round(0),
            "unique_reach": reach.ravel().round(0),
            "frequency": (im / np.maximum(reach, 1)).ravel().round(3),
            "true_incremental_revenue": contrib[i].ravel().round(2),
        }))
    media = pd.concat(media_rows, ignore_index=True)

    outcomes = pd.DataFrame({
        "dma": np.array(DMA_NAMES)[dma_g.ravel()],
        "week_start": weeks[week_g.ravel()],
        "pos_sales": out["pos_sales"].ravel().round(2),
        "instacart_brand_revenue": out["instacart_revenue"].ravel().round(2),
        "gqv_index": gqv.ravel().round(3),
        "demand_index": demand.ravel().round(4),
        "true_baseline": out["baseline"].ravel().round(2),
        "true_media_revenue": out["media_rev"].ravel().round(2),
        "arm": np.repeat([EXPERIMENT.arms[a][0] for a in arm], W),
        "is_treatment": np.repeat(arm != 0, W),
        "in_test_window": np.tile(
            (np.arange(W) >= CFG.n_weeks - EXPERIMENT.test_start_from_end)
            & (np.arange(W) < CFG.n_weeks - EXPERIMENT.test_start_from_end
               + EXPERIMENT.test_weeks), D),
        "in_post_window": np.tile(
            (np.arange(W) >= CFG.n_weeks - EXPERIMENT.test_start_from_end
             + EXPERIMENT.test_weeks)
            & (np.arange(W) < CFG.n_weeks - EXPERIMENT.test_start_from_end
               + EXPERIMENT.test_weeks + EXPERIMENT.post_window_weeks), D),
    })
    return media, outcomes


def main() -> None:
    rng = np.random.default_rng(CFG.seed)
    CFG.data_dir.mkdir(parents=True, exist_ok=True)

    print("[1/7] Verifying the real layer against its source...")
    manifest = _check_real_layer()
    print(f"      source {manifest['source_fingerprint']['combined_sha256'][:16]} · "
          f"{manifest['outputs']['real_brand_orders']:,} real brand orders")

    print("[1/7] Latent demand and query volume...")
    demand, gqv = _latent_demand(rng)

    print("[2/7] Real users and real order placement...")
    hh = _households(rng, demand)
    real = _place_real_orders(hh)
    print(f"      {len(hh):,} real users · {len(real):,} real brand orders on calendar")

    print("[3/7] Arm assignment (matched on realised pretest revenue)...")
    D, W = len(DMAS), CFG.n_weeks
    baseline_dw = np.zeros((D, W))
    np.add.at(baseline_dw, (real["dma_id"].values, real["week"].values),
              real["brand_units"].values * CFG.brand_unit_price)
    arm = _assign_arms(baseline_dw)

    print("[4/7] Media plan (endogenous search, geo-experiment overlay)...")
    spend, spend_cf = _media_plan(rng, demand, arm)
    contrib, betas = _response(spend)
    contrib_cf, _ = _response(spend_cf, betas)
    truth = _experiment_truth(spend, spend_cf, contrib, contrib_cf, arm)

    out = _outcomes(rng, real, contrib)
    tx = _transactions(rng, hh, real, out, contrib)
    exp, panel = _exposures(rng, hh, spend, tx)
    hh["in_exposure_panel"] = panel

    print("[5/7] Transactions, exposures, panel...")
    media, outcomes = _panel(spend, contrib, demand, gqv, out, arm)
    media.to_parquet(CFG.data_dir / "dma_week_media.parquet", index=False)
    outcomes.to_parquet(CFG.data_dir / "dma_week_outcomes.parquet", index=False)
    hh.drop(columns=["segment"], errors="ignore").to_parquet(
        CFG.data_dir / "households.parquet", index=False)
    tx.to_parquet(CFG.data_dir / "transactions.parquet", index=False)
    exp.to_parquet(CFG.data_dir / "exposures.parquet", index=False)

    prov = {
        "generated_with_seed": CFG.seed,
        # Which bytes this panel was built from. Without it "REAL" is a label; with it
        # the claim is checkable against the files on disk.
        "source_fingerprint": manifest["source_fingerprint"]["combined_sha256"],
        "source_files": manifest["source_fingerprint"]["files"],
        "brand_definition": manifest["brand_definition"],
        "baskets_and_orders": {
            "status": "REAL",
            "source": hh.attrs.get("source"),
            "detail": "every baseline transaction is a real Instacart order containing "
                      "at least one of 967 real brand SKUs; brand units, basket size, "
                      "reorder flags and inter-order gaps are measured, not generated. "
                      "Media-incremental orders draw a real basket from the same log, "
                      "so only their OCCURRENCE is planted.",
            "real_users": int(len(hh)),
            "real_orders_placed": int(len(real)),
            "brand_skus": 967,
            "category_aisles": ["yogurt", "packaged cheese", "milk",
                                "soy lactosefree", "cream", "butter"],
        },
        "geography_and_calendar": {
            "status": "ASSUMED",
            "detail": "Instacart records neither market nor date. DMA is assigned by "
                      "population share; cohort start weeks are drawn proportional to "
                      "the market demand index, and each user's real inter-order gaps "
                      "are then played forward unchanged.",
        },
        "prices": {
            "status": "ASSUMED",
            "detail": f"brand unit ${CFG.brand_unit_price:.2f}, other basket items "
                      f"${CFG.other_item_price:.2f} — Instacart records units only",
        },
        "calendar_and_media": {"status": "PLANTED",
                               "detail": "spend, flighting, response, adstock and "
                                         "saturation are generated so estimators can "
                                         "be scored against a known truth"},
        "syndicated_pos": {"status": "PLANTED",
                           "detail": "stands in for NielsenIQ/Circana weekly DMA sales; "
                                     "no licensed data is used or redistributed"},
        "dma_population_weights": {"status": "ASSUMED",
                                   "detail": "indicative market sizes, not licensed "
                                             "Nielsen DMA rankings"},
        "cpm_ctr_benchmarks": {"status": "ASSUMED", "cpm": CPM, "ctr": CTR},
        "row_counts": {"dma_week_media": len(media), "dma_week_outcomes": len(outcomes),
                       "households": len(hh), "transactions": len(tx), "exposures": len(exp)},
        "exposure_panel": {"households": int(panel.sum()),
                           "share_of_base": CFG.exposure_panel_share,
                           "detail": "path analysis runs on a 10% measurement panel, "
                                     "as clean-room attribution does at scale"},
        "experiment_truth": truth,
        "realised_ntb_rate_by_channel": {
            CHANNELS[i]: round(float(tx.loc[tx["causal_channel"] == i, "is_ntb"].mean()), 4)
            for i in range(len(CHANNELS))},
        "planted_truth": {"iroas": TRUE_IROAS, "adstock": TRUE_ADSTOCK,
                          "acquisition_propensity": TRUE_ACQUISITION_PROPENSITY,
                          "instacart_share": TRUE_INSTACART_SHARE,
                          "search_demand_elasticity": SEARCH_DEMAND_ELASTICITY},
    }
    (CFG.data_dir / "provenance.json").write_text(json.dumps(prov, indent=2, default=str))

    total = len(media) + len(outcomes) + len(hh) + len(tx) + len(exp)
    print(f"\nRows written: {total:,}")
    for name, df in (("dma_week_media", media), ("dma_week_outcomes", outcomes),
                     ("households", hh), ("transactions", tx), ("exposures", exp)):
        print(f"  {name:22s} {len(df):>10,}")
    print(f"\n  real orders (baseline) ...... {int((tx['causal_channel'] < 0).sum()):,}")
    print(f"  media-driven (real baskets) . {int((tx['causal_channel'] >= 0).sum()):,}")
    print(f"  NTB share of transactions .... {tx['is_ntb'].mean():.1%}")
    print(f"  media-driven transactions ... {(tx['causal_channel'] >= 0).mean():.1%}")
    print(f"  causal exposures ............ {exp['is_causal'].mean():.1%}")
    print(f"  panel households ............ {int(panel.sum()):,} "
          f"({exp.groupby('household_id').size().mean():.0f} exposures each)")
    print(f"  national spend/week ......... ${media.groupby('week_start')['spend'].sum().mean():,.0f}")
    print(f"  POS sales/week .............. ${outcomes.groupby('week_start')['pos_sales'].sum().mean():,.0f}")


if __name__ == "__main__":
    main()
