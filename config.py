"""Frozen configuration and planted ground truth for the triangulated engine.

Everything a downstream module needs to know about the world is here, and — more
importantly — everything the *generator* plants is here too, in one file, so that
"what the estimators are trying to recover" can be read in thirty seconds rather than
reverse-engineered out of a simulation.

Why the truth lives in config rather than in the generator
----------------------------------------------------------
Three independent measurement systems are built on this data: a Bayesian MMM, a geo
experiment, and a clean-room path model. The whole claim of the project is that they
*triangulate* — that they agree with each other and with the truth to a stated
tolerance. A planted parameter that lives inside the generator is a parameter the
scoring code has to be handed by the generator, and at that point the score is a
self-report. Here, `run_pipeline.py` reads truth from config and each estimator is
scored against it without ever touching the generator.

The endogeneity is deliberate
-----------------------------
`SEARCH_DEMAND_ELASTICITY` makes paid search spend respond to latent demand: when
category demand is high, the brand bids more. That is what real search programmes do,
and it is why a naive MMM reads Search as more effective than it is. Google Query
Volume is generated from the same latent demand, so Phase 2 can control for it — and
the difference between the controlled and uncontrolled fit is a finding rather than a
footnote.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# The raw Instacart CSVs live in THIS project, at data/instacart_raw/ (713MB, six
# files, git-ignored). `INSTACART_RAW` overrides it for anyone keeping the source on a
# shared volume — use an absolute path OR ~ expansion; never commit a machine-specific
# /Users/<you>/... string into source or manifests.
#
# There used to be a fallback to a sibling checkout. It is gone deliberately: with a
# fallback in place, a missing local copy is not an error, it is a silent switch to a
# different directory that may hold a different vintage of the data — and every "REAL"
# claim downstream would still print, unchanged and now unverifiable. One source, named
# out loud in `provenance.json`, or a hard failure.
_RAW_DEFAULT = ROOT / "data" / "instacart_raw"


def _portable_path(path: Path) -> str:
    """Prefer a ROOT-relative path so manifests travel across machines."""
    path = path.resolve()
    try:
        return str(path.relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def resolve_project_path(stored: str) -> Path:
    """Resolve a path stored in a manifest: relative to ROOT, else absolute/expanded."""
    p = Path(stored).expanduser()
    if not p.is_absolute():
        p = ROOT / p
    return p.resolve()


def find_instacart_raw() -> Path:
    """Resolve the Instacart CSV directory: `$INSTACART_RAW`, else the project copy."""
    env = os.environ.get("INSTACART_RAW", "").strip()
    # Treat runbook placeholders / empty as unset so a leftover export does not
    # block the portable default.
    if not env or env.startswith("/path/to/") or env == "/path/to/instacart_csvs":
        if env.startswith("/path/to/"):
            print(
                f"warning: INSTACART_RAW={env!r} looks like a placeholder — "
                f"ignoring it and using {_portable_path(_RAW_DEFAULT)}",
                file=sys.stderr,
            )
        return _RAW_DEFAULT.resolve()
    p = Path(env).expanduser()
    if not p.is_absolute():
        p = ROOT / p
    return p.resolve()


# ---------------------------------------------------------------- channels
# Two classes of media, and the distinction is the point of the project.
#
#   OFF-PLATFORM  Google Ads. Reach and frequency are measurable, conversions are not
#                 — the retailer owns the basket. This is where signal loss bites.
#   ON-PLATFORM   Instacart retail media. Closed loop: the same system that served the
#                 ad records the purchase, so conversions are observed directly and
#                 last-touch credit is nearly free. That is exactly why it over-claims.
OFF_PLATFORM = ("youtube", "search", "shopping")
ON_PLATFORM = ("sponsored_products", "display_banner", "shoppable_video")
CHANNELS = OFF_PLATFORM + ON_PLATFORM

FUNNEL = {
    "youtube": "upper",
    "search": "lower",
    "shopping": "lower",
    "sponsored_products": "lower",
    "display_banner": "mid",
    "shoppable_video": "upper",
}

# ---------------------------------------------------------------- planted truth
# True incremental ROAS against OMNICHANNEL POS revenue — the number every estimator
# is trying to recover. Deliberately arranged so the ranking a last-touch model
# produces is wrong: sponsored_products and search sit closest to the conversion and
# will hoover up credit, while youtube and shoppable_video do the work that creates
# the demand they then harvest.
#
# Levels matter as much as ranking. A blended ~1.7x on media worth ~14% of net sales
# puts media-driven revenue in the range MMMs actually find for CPG. Planting a blended
# 2.4x would have made every downstream ratio — payback, NTB cost, retail-media share
# of the retailer's revenue — quietly implausible.
TRUE_IROAS = {
    "youtube": 2.10,
    "search": 1.35,
    "shopping": 1.75,
    "sponsored_products": 1.55,
    "display_banner": 0.85,
    "shoppable_video": 1.90,
}

# Geometric adstock. Upper-funnel video carries for weeks; search is nearly same-week.
TRUE_ADSTOCK = {
    "youtube": 0.62,
    "search": 0.10,
    "shopping": 0.18,
    "sponsored_products": 0.08,
    "display_banner": 0.35,
    "shoppable_video": 0.48,
}

# Hill saturation. `half_sat_index` is a MULTIPLE of the channel's median weekly spend
# per DMA, so saturation scales with market size instead of being a flat dollar wall —
# which is what makes per-market response curves mean anything.
#
# Saturation is where the *marginal* story lives, and it is a different story from the
# average one. A channel can have a strong average iROAS and a dead next dollar. These
# are set so the brand is over-invested at the bottom of the funnel — Search and
# Sponsored Products saturate early — while YouTube still has room. That is the most
# common real finding in CPG media, and the one a last-touch view can never see,
# because the saturated channels are exactly the ones that harvest the credit.
TRUE_HALF_SAT_INDEX = {
    "youtube": 2.20,
    "search": 0.70,
    "shopping": 1.10,
    "sponsored_products": 0.75,
    "display_banner": 1.50,
    "shoppable_video": 1.80,
}
TRUE_HILL_SHAPE = 2.4

# Probability that a channel's incremental purchase is routed to an ACQUIRABLE
# household — one with no prior brand history. Upper funnel recruits; lower funnel
# harvests people who were coming anyway.
#
# This is an acquisition *propensity*, not the realised NTB rate, and the distinction
# is not pedantic: an acquirable household that already bought earlier in the panel is
# no longer new, so the realised rate comes out lower and compressed. The RANKING is
# what is planted and what the estimators must recover; the realised rates are recorded
# in `data/provenance.json` as a derived quantity.
TRUE_ACQUISITION_PROPENSITY = {
    "youtube": 0.58,
    "search": 0.24,
    "shopping": 0.31,
    "sponsored_products": 0.19,
    "display_banner": 0.35,
    "shoppable_video": 0.47,
}

# Quality of the customer a channel acquires, as an exponent on household purchase
# propensity when routing to the acquirable pool. Above 1.0 skews toward heavier
# category buyers, below 1.0 toward light ones.
#
# Broad-reach video finds people who are not yet shopping the category and skews to
# heavier households; retail media intercepts whoever is already in the aisle, which
# includes a lot of one-time triallists. Without this every channel acquires the same
# average customer and LTV comes out flat to two decimal places across the board —
# which makes the entire LTV phase decorative.
TRUE_ACQUISITION_QUALITY = {
    "youtube": 1.60,
    "search": 0.85,
    "shopping": 1.00,
    "sponsored_products": 0.65,
    "display_banner": 1.10,
    "shoppable_video": 1.35,
}

# Share of a channel's incremental revenue that shows up on Instacart rather than in
# the wider omnichannel basket. Retail media is nearly all on-platform by construction;
# YouTube mostly moves sales the retailer never sees. Without this split the halo
# question — did we grow the category or move a purchase across the street — cannot
# be asked at all, and it is the first question a CPG client asks about retail media.
TRUE_INSTACART_SHARE = {
    "youtube": 0.28,
    "search": 0.41,
    "shopping": 0.46,
    "sponsored_products": 0.93,
    "display_banner": 0.88,
    "shoppable_video": 0.90,
}

# How strongly paid search spend chases latent demand — the endogeneity GQV exists to
# control. Set it to 0.0 and the naive and controlled fits converge on the same answer.
# At 0.55 the demand signal inside search spend was smaller than the execution noise on
# top of it and the phase demonstrated nothing; at 1.6 the posterior geometry became
# pathological and fits ran for hours without mixing. 0.90 is where the control has
# something real to absorb and the sampler still works.
SEARCH_DEMAND_ELASTICITY = 0.90
GQV_DEMAND_LOADING = 0.95          # how much of latent demand shows up in query volume
GQV_NOISE = 0.06

# ---------------------------------------------------------------- markets
# 30 DMAs with population weights roughly proportional to real US market sizes. Names
# are real because a chart labelled geo_07 is a chart nobody reads; the weights are
# indicative, not licensed data, and the DATA_CARD says so.
DMAS: tuple[tuple[str, float], ...] = (
    ("New York", 6.9), ("Los Angeles", 5.3), ("Chicago", 3.1), ("Philadelphia", 2.6),
    ("Dallas-Ft Worth", 2.6), ("San Francisco-Oak-San Jose", 2.4), ("Houston", 2.4),
    ("Washington DC", 2.3), ("Boston", 2.2), ("Atlanta", 2.2), ("Phoenix", 1.9),
    ("Seattle-Tacoma", 1.7), ("Tampa-St Pete", 1.7), ("Detroit", 1.6),
    ("Minneapolis-St Paul", 1.5), ("Denver", 1.5), ("Orlando", 1.4), ("Miami-Ft Laud", 1.4),
    ("Cleveland-Akron", 1.2), ("Sacramento", 1.2), ("Charlotte", 1.1), ("Portland OR", 1.1),
    ("Raleigh-Durham", 1.0), ("St Louis", 1.0), ("Indianapolis", 1.0), ("Pittsburgh", 0.9),
    ("Baltimore", 0.9), ("San Diego", 0.9), ("Nashville", 0.9), ("Salt Lake City", 0.8),
)


# ---------------------------------------------------------------- experiment
@dataclass(frozen=True)
class GeoExperiment:
    """A matched-market test in the GeoX tradition: pretest to build the counterfactual,
    a clean test window, and a lift applied only to the treatment arms.

    THREE arms, not two, and the reason is the whole justification for the phase.
    A two-arm test that scales Search and YouTube together identifies their COMBINED
    incremental return and nothing else — the design has one contrast and two unknowns.
    Passing that single number into Meridian as a per-channel `roi_m` prior for both
    channels would launder an unidentified quantity into two facts, and it would do it
    invisibly, because the calibrated model fits beautifully either way. Ten markets
    per arm costs statistical power, and the power analysis reports exactly how much;
    an unidentified estimate costs correctness, which no amount of power buys back.

    The lift is applied to OFF-PLATFORM channels only. Scaling retail media in a
    treatment market would confound the comparison the experiment exists to make,
    because retail-media conversions are observed by the same system that reports the
    outcome — the treatment would move the metric by definition rather than by effect.
    """
    test_weeks: int = 26
    pretest_weeks: int = 52
    # The test window sits 52 weeks from the end of the panel, not at the end of it,
    # so there is a POST-PERIOD to measure into. A lift with 0.62 weekly carryover is
    # still paying out weeks after the spend stops; a window that closes when the
    # flight closes books only part of the effect and reports it as the whole thing.
    # The measured understatement is reported rather than quietly absorbed — for a
    # high-adstock channel it is the difference between "cut it" and "fund it".
    test_start_from_end: int = 52
    post_window_weeks: int = 8
    n_per_arm: int = 10
    arms: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("control", ()),
        ("search_lift", ("search",)),
        ("youtube_lift", ("youtube",)),
    )
    # 2.5x spend over 26 weeks, not a 50% nudge over 13. Every increase here was
    # forced by the power analysis: at +50% the expected effect sat inside the minimum
    # detectable effect, and a coin flip dressed as a measurement is worse than no
    # prior at all once it is fed to Meridian. Real incrementality tests use large
    # contrasts and long windows for exactly this reason, and small brands need more
    # of both.
    spend_multiplier: float = 2.50
    seed: int = 20260905


# ---------------------------------------------------------------- scale + config
@dataclass(frozen=True)
class Config:
    # --- panel shape
    n_weeks: int = 156                    # three years of weekly data, 2023-2025
    start_monday: str = "2023-01-02"
    # Not a parameter any more — the buyer base IS the 145,343 real Instacart users
    # who bought a brand SKU. Kept for modules that want a nominal panel size.
    n_households: int = 145_343           # real Instacart users who buy the brand
    seed: int = 20260905

    # Event volume. The exposure log is the row-count driver and the reason Phase 1
    # is a data-engineering exercise rather than a dataframe: at these settings the
    # raw layer is ~9M rows, which no longer fits the "just load it in pandas" habit
    # and forces the DMA-week feature store that Phases 2-3 actually consume.
    target_exposure_rows: int = 15_000_000
    # No longer a target: the baseline transaction count is whatever the real order
    # log contains once it is placed on the calendar (~1.0M), and media adds to it.
    # A generator that forces a row count onto real data is no longer using the data.

    # The exposure log covers a 10% MEASUREMENT PANEL of households, not all of them.
    # This is how clean-room path analysis is actually run at scale — the full log is
    # hundreds of billions of rows and no attribution model needs all of it — and it is
    # what buys realistic path DENSITY inside a file that fits on a laptop. Spreading
    # the same 15M exposures across all 400k households gives each one an impression
    # every ten days, and a 14-day path with 0.2 touches in it is not a path. On the
    # panel it is ~2.5 exposures a week, which is what a real CPG plan delivers.
    exposure_panel_share: float = 0.10
    attribution_lookback_days: int = 14

    # --- economics
    gross_margin: float = 0.42            # CPG contribution margin on incremental revenue
    # Instacart records units, never prices. These two are the ONLY assumptions
    # standing between the real basket log and a revenue figure, and they are declared
    # here rather than buried in the generator.
    brand_unit_price: float = 5.50        # ASSUMED — premium dairy unit
    other_item_price: float = 3.30        # ASSUMED — everything else in the basket
    instacart_penetration: float = 0.18   # Instacart share of the brand's omnichannel sales
    ltv_horizon_weeks: int = 52

    # The scale is no longer chosen — it is READ OFF the real order log. 145,343 real
    # users produced 1,004,015 real brand orders at a real 1.42 units each; at an
    # assumed $5.50 a unit that is ~$50k/week on Instacart and ~$275k/week omnichannel
    # at 18% penetration, so a brand around $14M a year. Working media follows at ~8%
    # of that. Every figure in this block is now downstream of measured behaviour
    # except the two prices, which Instacart does not record.

    # --- media plan
    # ~15% of net sales, not the 8% category benchmark, and the reason is a power
    # calculation rather than a preference. The real order log implies a ~$14M/yr
    # brand; at 8% of sales the geo test's incremental spend moves the treatment
    # markets by ~0.5% of baseline against a minimum detectable effect three times
    # that, and both arms came back non-significant. 15% is what a challenger brand
    # investing behind growth actually spends, and it is the level at which the
    # experiment can see its own effect. The MDE is reported next to every readout so
    # the reader can check that claim rather than take it.
    weekly_media_budget: float = 42_000.0      # national, all six channels
    channel_budget_share: dict = field(default_factory=lambda: {
        "youtube": 0.28, "search": 0.30, "shopping": 0.14,
        "sponsored_products": 0.16, "display_banner": 0.04, "shoppable_video": 0.08,
    })

    # --- modelling
    holdout_weeks: int = 26
    forecast_horizon: int = 26
    # Four chains, not two, and 800 warm-up steps rather than 250. Every increase was
    # forced by a diagnostic: at 2 chains / 250 the real-basket panel returned r-hat
    # 1.57 and 2.36, at 2 chains / 500 it was 1.21, and r-hat estimated from only two
    # chains is itself noisy. Four chains also makes a failure to mix visible rather
    # than borderline.
    mmm_draws: int = 400                  # posterior draws per chain
    mmm_chains: int = 4
    mmm_burnin: int = 800

    # --- clean room policy (enforced in code, not documented and ignored)
    # An ADH-style environment refuses to return a row that describes too few people.
    # Phase 4 applies these to every export, and the refusals are counted so the
    # governance surface is measurable rather than asserted.
    clean_room_k_anonymity: int = 50
    clean_room_min_cell_conversions: int = 25

    # --- paths
    data_dir: Path = field(default=ROOT / "data")
    outputs_dir: Path = field(default=ROOT / "outputs")
    sql_dir: Path = field(default=ROOT / "sql")
    # Resolved at import, so no absolute machine path ever lands in source.
    instacart_raw: Path = field(default_factory=find_instacart_raw)

    @property
    def marts_path(self) -> Path:
        return self.outputs_dir / "measurement_marts.json"

    @property
    def n_dmas(self) -> int:
        return len(DMAS)


CFG = Config()
EXPERIMENT = GeoExperiment()

# Convenience: DMA name -> population weight, normalised to sum to 1.
DMA_WEIGHTS = {name: w for name, w in DMAS}
_TOTAL_W = sum(DMA_WEIGHTS.values())
DMA_SHARE = {k: v / _TOTAL_W for k, v in DMA_WEIGHTS.items()}
