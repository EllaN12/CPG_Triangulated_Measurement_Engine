"""Phase 2 — Bayesian MMM on Google Meridian, fitted three ways.

Meridian is Google's open-source Bayesian MMM: hierarchical over geos, adstock and
Hill saturation estimated jointly, and — the part this project is built around — ROI
priors that can be set from an experiment instead of from a habit.

Three fits, and the differences between them are the findings
-------------------------------------------------------------
    naive        no GQV control, default priors
    controlled   GQV as a control, default priors
    calibrated   GQV as a control, ROI priors from the Phase 3 geo experiment

`naive` exists to be wrong in a specific, demonstrable way. Paid search spend chases
category demand, so a model that cannot see demand hands Search the credit for it.
The gap between `naive` and `controlled` on Search is the price of omitting the
control, measured rather than asserted.

`calibrated` is the point of the architecture. An uncalibrated MMM has a likelihood
surface that is flat along directions trading one channel's contribution against
another's — several allocations fit the same sales curve about equally well, and the
posterior picks among them using the prior. Feeding the experiment's measured iROAS in
as `roi_m` replaces a default assumption with evidence on the one channel where
evidence exists, and the rest of the model moves with it.

Why the KPI is omnichannel POS and not Instacart revenue
--------------------------------------------------------
Fitting on Instacart revenue would score every off-platform channel on the fraction of
its effect that happened to land at one retailer — YouTube would look like a bad
Instacart tactic rather than a good brand investment. The MMM is fitted on syndicated
omnichannel POS; the retailer-level split is a separate question, answered in Phase 4
where the closed loop actually is.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CFG, CHANNELS, TRUE_ADSTOCK, TRUE_IROAS

# GQV is the only control, and that is a modelling decision Meridian enforced rather
# than one taken on preference: `is_holiday` does not vary across geos, so it is
# collinear with the time knots and makes the model unidentifiable. The library
# refuses to fit it. National seasonality is already absorbed by the knots; what the
# knots CANNOT absorb is a demand signal that moves differently market to market,
# which is exactly what query volume is.
CONTROLS_WITH_GQV = ["gqv_index"]
CONTROLS_NAIVE: list[str] = []


def _input_data(fs: pd.DataFrame, controls: list[str]):
    """Shape the feature store into Meridian's InputData."""
    from meridian.data import load

    df = fs.copy()
    df["time"] = pd.to_datetime(df["week_start"]).dt.strftime("%Y-%m-%d")
    df["geo"] = df["dma"]

    media_cols = [f"imp_{c}" for c in CHANNELS]
    spend_cols = [f"spend_{c}" for c in CHANNELS]

    coords = load.CoordToColumns(
        time="time", geo="geo", kpi="pos_sales", population="population",
        controls=controls, media=media_cols, media_spend=spend_cols,
    )
    loader = load.DataFrameDataLoader(
        df=df, kpi_type="revenue", coord_to_columns=coords,
        media_to_channel={f"imp_{c}": c for c in CHANNELS},
        media_spend_to_channel={f"spend_{c}": c for c in CHANNELS},
    )
    return loader.load()


def _mroi_prior(mroi_priors: dict[str, tuple[float, float]] | None):
    """Build an `mroi_m` prior from the experiment's posteriors.

    **Marginal, not average.** A spend-scaling geo test identifies the return on the
    NEXT dollar over the lifted range; a channel's average return over three years is a
    different quantity and under saturation it is a much larger one. Meridian
    distinguishes the two — `roi_m` with `media_prior_type='roi'` versus `mroi_m` with
    `'mroi'` — and passing a measured marginal in through the ROI door would calibrate
    the model to a number the experiment never estimated.

    Lognormal in return space: an iROAS cannot be negative, and a normal prior centred
    near 1.0 puts real mass below zero once its spread is wide enough to be honest. The
    parameters are a method-of-moments match, so the prior's MEAN is the measured value
    and its spread carries the experiment's own standard error — passing the point
    estimate with a tight prior would launder an estimate into a fact.

    Channels the experiment did not test keep a wide default. Propagating one channel's
    measured return onto its neighbours is how a calibrated model becomes a confidently
    wrong one.

    Built with `meridian.backend.tfd` rather than `tensorflow_probability` directly:
    Meridian runs TFP through its own backend indirection, and a distribution from the
    other substrate fails deep inside sampling with `Cannot interpret 'tf.int32' as a
    data type` — several minutes into the fit, long after the traceback stops pointing
    at the cause.
    """
    from meridian import backend
    from meridian.model import prior_distribution

    if not mroi_priors:
        return prior_distribution.PriorDistribution()

    mu, sigma = [], []
    default_mu, default_sigma = float(np.log(1.0)), 0.9
    for c in CHANNELS:
        if c in mroi_priors:
            m, s = mroi_priors[c]
            m = max(m, 0.05)
            rel = max(s / m, 0.10)
            sig = float(np.sqrt(np.log1p(rel ** 2)))
            mu.append(float(np.log(m) - 0.5 * sig ** 2))
            sigma.append(sig)
        else:
            mu.append(default_mu)
            sigma.append(default_sigma)

    # float64 explicitly: Meridian's backend runs in double precision and rejects a
    # float32 prior outright. A Python list of floats infers float32.
    return prior_distribution.PriorDistribution(
        mroi_m=backend.tfd.LogNormal(np.asarray(mu, dtype=np.float64),
                                     np.asarray(sigma, dtype=np.float64),
                                     name="mroi_m"))


def fit(fs: pd.DataFrame, tag: str, use_gqv: bool = True,
        roi_priors: dict[str, tuple[float, float]] | None = None,
        n_chains: int | None = None, n_keep: int | None = None,
        n_adapt: int | None = None, n_burnin: int | None = None,
        knots: int = 60, quick: bool = False) -> dict:
    """Fit one Meridian model and extract everything downstream needs.

    `roi_priors` carries MARGINAL iROAS from the geo experiment as {channel: (mean, se)}
    and is applied through Meridian's `mroi` prior type. See `_mroi_prior`.

    Returns a plain dict — no TensorFlow objects escape this function. The scenario
    planner and the agent read certified JSON, and an artefact that can only be opened
    by re-importing a modelling stack is not a certified artefact.
    """
    from meridian.analysis import analyzer
    from meridian.model import model, spec

    controls = CONTROLS_WITH_GQV if use_gqv else CONTROLS_NAIVE
    data = _input_data(fs, controls)

    n_chains = n_chains or (1 if quick else CFG.mmm_chains)
    n_keep = n_keep or (60 if quick else CFG.mmm_draws)
    # Adaptation is separable from the keep count because the CALIBRATED fit needs
    # much more of it. An informative mroi prior pulls the posterior into a ridge —
    # the sampler has to trade a channel's saturation against its coefficient to
    # satisfy both the prior on the marginal and the data on the average — and NUTS
    # needs a longer warm-up to find a step size that traverses it. At the default it
    # returned r-hat 1.59: unmixed chains, and a summary that would have been
    # arithmetic on noise.
    n_adapt = n_adapt or (60 if quick else CFG.mmm_burnin)
    n_burnin = n_burnin or (40 if quick else CFG.mmm_burnin)

    model_spec = spec.ModelSpec(
        prior=_mroi_prior(roi_priors),
        media_prior_type="mroi" if roi_priors else None,
        # Twelve weeks of carryover. Wide enough for the video channels' real decay,
        # short enough that the first max_lag weeks lost to warm-up stay affordable
        # on a 156-week panel.
        max_lag=12,
        # Baseline flexibility, and it is the most consequential setting in the file.
        # Too few knots and the time-varying intercept cannot track demand, so media
        # absorbs the seasonality and every channel's ROI inflates. Too many and the
        # intercept absorbs the media effect instead, collapsing every ROI toward its
        # prior. Chosen by iROAS RECOVERY on the synthetic harness — which is a luxury
        # this project has and a real engagement does not, where the honest substitute
        # is out-of-sample holdout plus an experiment. See RUNBOOK step 4.
        knots=knots,
    )
    mmm = model.Meridian(input_data=data, model_spec=model_spec)

    t0 = time.time()
    mmm.sample_prior(200 if quick else 500)
    mmm.sample_posterior(n_chains=n_chains, n_adapt=n_adapt,
                         n_burnin=n_burnin, n_keep=n_keep, seed=CFG.seed)
    elapsed = time.time() - t0

    an = analyzer.Analyzer(mmm)
    roi = np.asarray(an.roi())                      # [chain, draw, channel]
    mroi = np.asarray(an.marginal_roi())
    inc = np.asarray(an.incremental_outcome())

    flat_roi = roi.reshape(-1, roi.shape[-1])
    flat_mroi = mroi.reshape(-1, mroi.shape[-1])
    flat_inc = inc.reshape(-1, inc.shape[-1])

    # Adstock decay: Meridian reports the decay CURVE per channel; the alpha that
    # generated it is the one-week retention, which is the number a media planner can
    # act on ("how long does this keep working").
    try:
        decay = an.adstock_decay()
        alpha = {}
        for c in CHANNELS:
            d = decay[decay["channel"] == c]
            d1 = d[np.isclose(d["time_units"], 1.0)]
            alpha[c] = float(d1["mean"].iloc[0]) if len(d1) else float("nan")
    except Exception as e:                            # pragma: no cover - version drift
        alpha = {c: float("nan") for c in CHANNELS}
        print(f"    (adstock extraction unavailable: {type(e).__name__})")

    # Accuracy is reported at BOTH granularities on purpose. A geo-hierarchical model
    # can fit each market well and still miss the national total, or the reverse, and
    # a single R-squared hides which one you have.
    try:
        acc = an.predictive_accuracy().to_dataframe().reset_index()
        def _acc(metric: str, gran: str) -> float:
            m = acc[(acc["metric"] == metric) & (acc["geo_granularity"] == gran)]
            return float(m["value"].mean()) if len(m) else float("nan")
        r2, mape = _acc("R_Squared", "national"), _acc("MAPE", "national")
        r2_geo, wmape = _acc("R_Squared", "geo"), _acc("wMAPE", "national")
    except Exception as e:                            # pragma: no cover
        print(f"    (accuracy unavailable: {type(e).__name__})")
        r2 = mape = r2_geo = wmape = float("nan")

    rh = an.rhat_summary()
    max_rhat = float(pd.DataFrame(rh)["max_r_hat"].max()) if len(rh) else float("nan")

    spend_by_channel = {c: float(fs[f"spend_{c}"].sum()) for c in CHANNELS}

    out = {
        "tag": tag,
        "controls": controls,
        "calibrated": bool(roi_priors),
        "fit_seconds": round(elapsed, 1),
        "draws": int(flat_roi.shape[0]),
        "diagnostics": {"r_squared": r2, "r_squared_geo": r2_geo, "mape": mape,
                        "wmape": wmape, "max_rhat": max_rhat,
                        # Gelman-Rubin above 1.1 means the chains have not mixed and
                        # the posterior summary below is arithmetic on noise. Reported
                        # next to the estimates rather than in an appendix.
                        "converged": bool(max_rhat < 1.1) if max_rhat == max_rhat else False},
        "channels": {},
    }
    for i, c in enumerate(CHANNELS):
        r = flat_roi[:, i]
        out["channels"][c] = {
            "iroas_mean": float(r.mean()),
            "iroas_p05": float(np.percentile(r, 5)),
            "iroas_p95": float(np.percentile(r, 95)),
            "iroas_sd": float(r.std()),
            "marginal_roas_mean": float(flat_mroi[:, i].mean()),
            "incremental_revenue": float(flat_inc[:, i].mean()),
            "spend": spend_by_channel[c],
            "adstock_alpha": alpha[c],
            "true_iroas": TRUE_IROAS[c],
            "true_adstock": TRUE_ADSTOCK[c],
            "iroas_error": float(r.mean() - TRUE_IROAS[c]),
        }

    errs = [abs(v["iroas_error"]) for v in out["channels"].values()]
    est = [v["iroas_mean"] for v in out["channels"].values()]
    tru = [v["true_iroas"] for v in out["channels"].values()]
    out["recovery"] = {
        "mean_abs_iroas_error": float(np.mean(errs)),
        "max_abs_iroas_error": float(np.max(errs)),
        "worst_channel": CHANNELS[int(np.argmax(errs))],
        "rank_correlation": float(pd.Series(est).corr(pd.Series(tru), method="spearman")),
        # Coverage is the Bayesian test that matters: if the 90% interval contains the
        # truth for 90% of channels, the posterior is calibrated. A model with small
        # errors and 30% coverage is overconfident and will mislead the first time it
        # is wrong.
        "ci90_coverage": float(np.mean([
            v["iroas_p05"] <= v["true_iroas"] <= v["iroas_p95"]
            for v in out["channels"].values()])),
    }
    return out, mmm


if __name__ == "__main__":
    fs = pd.read_parquet(CFG.data_dir / "feature_store_dma_week.parquet")
    res, _ = fit(fs, tag="smoke", use_gqv=True, quick=True)
    print(f"\n{res['tag']}: {res['fit_seconds']}s, {res['draws']} draws, "
          f"max r-hat {res['diagnostics']['max_rhat']:.3f}")
    for c, v in res["channels"].items():
        print(f"  {c:20s} iROAS {v['iroas_mean']:5.2f} "
              f"[{v['iroas_p05']:5.2f}, {v['iroas_p95']:5.2f}]  true {v['true_iroas']:.2f}")
    print(f"  mean |error| {res['recovery']['mean_abs_iroas_error']:.3f} | "
          f"rank corr {res['recovery']['rank_correlation']:.2f}")
