"""Phase 3 — matched-market geo experiment: TBR, DiD, power, and the calibration prior.

The experiment is the only place in this architecture where a number is *measured*
rather than modelled. Everything else — the MMM's decomposition, the clean room's path
credit — is an inference from observational data with an identifying assumption
attached. A geo test has a randomised (here: matched and assigned) contrast and a
counterfactual built from markets that did not get the treatment.

That is why its output becomes the MMM's prior and not the other way round.

Two estimators, deliberately
----------------------------
**TBR** (Time-Based Regression, the GeoX method) builds the counterfactual by
regressing the treatment arm's sales on the control arm's during the pretest and
projecting that relationship through the test. It is the right estimator when arms are
matched and few.

**DiD** with two-way fixed effects and DMA-clustered standard errors is the
cross-check. It leans on parallel trends where TBR leans on a stable pretest
relationship, so when they agree the result does not depend on which assumption you
prefer — and when they disagree, that disagreement is the finding.

What is being estimated, precisely
----------------------------------
A 50% spend scaling identifies the **marginal** return over the lifted range — not the
channel's average return over its whole history. Under saturation those differ by a
lot, and conflating them is how a calibrated MMM ends up confidently wrong. The
estimate is therefore passed to Meridian as an `mroi` prior, not an `roi` prior.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CFG, EXPERIMENT

Z_95 = 1.959963985
Z_80_POWER = 0.8416212336


def arm_panel() -> pd.DataFrame:
    """Weekly totals by arm — the unit both estimators work on."""
    # The feature store already carries `arm` and the window flags — it is built from
    # the outcomes table. Re-merging them here produced `in_test_window_x/_y` and a
    # KeyError, which is the cheap version of the expensive bug: two copies of one
    # column, silently disagreeing.
    p = pd.read_parquet(CFG.data_dir / "feature_store_dma_week.parquet")
    p = p.sort_values(["dma", "week_start"])
    p["week_idx"] = p.groupby("dma").cumcount()
    return p


def _windows(p: pd.DataFrame) -> dict[str, np.ndarray]:
    t0 = int(p.loc[p["in_test_window"], "week_idx"].min())
    t1 = int(p.loc[p["in_test_window"], "week_idx"].max()) + 1
    post_end = t1 + EXPERIMENT.post_window_weeks
    return {"pretest": np.arange(t0 - EXPERIMENT.pretest_weeks, t0),
            "test": np.arange(t0, t1),
            "measure": np.arange(t0, post_end)}


def _series(p: pd.DataFrame, arm: str, col: str) -> pd.Series:
    return p[p["arm"] == arm].groupby("week_idx")[col].sum()


def matched_market_quality(p: pd.DataFrame) -> dict:
    """Did the matching work? Asked BEFORE the effect is estimated, not after.

    Two checks. Pretest correlation says the control arm tracks the treatment arm at
    all. The pretest placebo runs the identical TBR on a window where, by construction,
    no treatment existed — if it finds an effect there, the design is broken and the
    real estimate is not worth reading.
    """
    w = _windows(p)
    out = {}
    ctrl = _series(p, "control", "pos_sales")
    for arm_name, _ in EXPERIMENT.arms:
        if arm_name == "control":
            continue
        y = _series(p, arm_name, "pos_sales")
        pre = w["pretest"]
        out[arm_name] = {
            "pretest_correlation": float(np.corrcoef(y.loc[pre], ctrl.loc[pre])[0, 1]),
            "pretest_sales_ratio": float(y.loc[pre].sum() / ctrl.loc[pre].sum()),
        }
        # Placebo: pretend the treatment started halfway through the pretest.
        half = pre[len(pre) // 2:]
        train = pre[: len(pre) // 2]
        placebo = _tbr_core(y, ctrl, train, half)
        out[arm_name]["placebo_lift_pct"] = round(placebo["lift_pct"], 4)
        out[arm_name]["placebo_p_value"] = round(placebo["p_value"], 4)
        out[arm_name]["placebo_clean"] = bool(placebo["p_value"] > 0.10)
    return out


def _tbr_core(y: pd.Series, x: pd.Series, train: np.ndarray, evaluate: np.ndarray) -> dict:
    """Time-Based Regression: fit the arm relationship on `train`, project over `evaluate`.

    The variance is the full prediction variance of a SUM, not n copies of a one-week
    interval. Both terms matter and dropping either is a way to be wrong in a
    comfortable direction:

        n^2 Var(a) + S^2 Var(b) + 2 n S Cov(a,b)   uncertainty in the fitted relationship
        + n sigma^2                                 the outcome's own week-to-week noise

    Reporting only the second (residual bootstrap on its own) understates the interval
    and is the most common way a geo readout gets called significant when it is not.
    """
    xt, yt = x.loc[train].values, y.loc[train].values
    n_train = len(xt)
    X = np.column_stack([np.ones(n_train), xt])
    coef, *_ = np.linalg.lstsq(X, yt, rcond=None)
    resid = yt - X @ coef
    dof = max(n_train - 2, 1)
    sigma2 = float(resid @ resid / dof)
    cov = sigma2 * np.linalg.inv(X.T @ X)

    xe, ye = x.loc[evaluate].values, y.loc[evaluate].values
    n, S = len(xe), float(xe.sum())
    counterfactual = coef[0] * n + coef[1] * S
    observed = float(ye.sum())
    effect = observed - counterfactual

    var = (n ** 2 * cov[0, 0] + S ** 2 * cov[1, 1] + 2 * n * S * cov[0, 1] + n * sigma2)
    se = float(np.sqrt(max(var, 0.0)))
    z = effect / se if se > 0 else 0.0
    from math import erfc, sqrt
    p = float(erfc(abs(z) / sqrt(2)))
    return {"observed": observed, "counterfactual": float(counterfactual),
            "effect": float(effect), "se": se, "z": float(z), "p_value": p,
            "lift_pct": float(effect / counterfactual) if counterfactual else 0.0,
            "pretest_r2": float(1 - sigma2 * dof / max(((yt - yt.mean()) ** 2).sum(), 1e-9))}


def _market_bootstrap(p: pd.DataFrame, arm_name: str, col: str = "pos_sales",
                      n_boot: int = 400, seed: int = 20260906) -> dict:
    """Resample MARKETS, not weeks, and re-run the estimator on each draw.

    With ten markets an arm, the dominant uncertainty is not the week-to-week residual
    the TBR formula prices — it is which ten markets you happened to draw. A single
    unlucky assignment shifts the arm's baseline by a few percent, and on a brand this
    size a few percent of baseline is the whole media effect.

    The analytic interval on this panel was +/-0.29 and did not cover the truth from
    either direction: matched on a latent demand index the estimate came in a third
    low, matched on realised pretest revenue it came in high, and both times the
    interval said the answer was precise. A market-level bootstrap prices the risk that
    is actually there, and it is the difference between a readout you can act on and
    one that is confident for the wrong reason.
    """
    rng = np.random.default_rng(seed)
    w = _windows(p)
    wide = p.pivot_table(index="dma", columns="week_idx", values=col, aggfunc="sum")
    arms = p.drop_duplicates("dma").set_index("dma")["arm"]
    treat = wide.loc[arms[arms == arm_name].index]
    ctrl = wide.loc[arms[arms == "control"].index]

    effects = []
    for _ in range(n_boot):
        ti = rng.integers(0, len(treat), len(treat))
        ci = rng.integers(0, len(ctrl), len(ctrl))
        y = pd.Series(treat.values[ti].sum(axis=0), index=wide.columns)
        x = pd.Series(ctrl.values[ci].sum(axis=0), index=wide.columns)
        try:
            effects.append(_tbr_core(y, x, w["pretest"], w["measure"])["effect"])
        except Exception:                              # pragma: no cover
            continue
    e = np.asarray(effects)
    return {"n_boot": int(len(e)), "effect_mean": float(e.mean()),
            "effect_se": float(e.std(ddof=1)),
            "effect_p05": float(np.percentile(e, 5)),
            "effect_p95": float(np.percentile(e, 95))}


def power_analysis(p: pd.DataFrame) -> dict:
    """Minimum detectable effect, computed from the design that was actually run.

    Reported alongside the result, not before it and then forgotten. A null finding
    from a test whose MDE is 40% says nothing about the channel; it says the test was
    too small, and the reader deserves to know which of the two they are holding.
    """
    w = _windows(p)
    ctrl = _series(p, "control", "pos_sales")
    out = {}
    for arm_name, channels in EXPERIMENT.arms:
        if not channels:
            continue
        y = _series(p, arm_name, "pos_sales")
        core = _tbr_core(y, ctrl, w["pretest"], w["measure"])
        mde_abs = (Z_95 + Z_80_POWER) * core["se"]
        out[arm_name] = {
            "mde_revenue": round(float(mde_abs), 2),
            "mde_pct_of_baseline": round(float(mde_abs / core["counterfactual"]), 4),
            "power_target": 0.80, "alpha": 0.05,
            "markets_per_arm": EXPERIMENT.n_per_arm,
            "weeks_measured": int(len(w["measure"])),
        }
    return out


def did(p: pd.DataFrame, arm_name: str) -> dict:
    """Two-way fixed effects DiD with DMA-clustered standard errors.

    Clustered because weeks within a market are correlated: a market that runs hot runs
    hot for a quarter, and treating 65 market-weeks as 65 independent observations
    shrinks the standard error by roughly the square root of the number of weeks. It is
    the single most common reason a geo readout is reported as significant.
    """
    import statsmodels.formula.api as smf

    w = _windows(p)
    sub = p[p["arm"].isin(["control", arm_name])].copy()
    sub = sub[sub["week_idx"].isin(np.concatenate([w["pretest"], w["measure"]]))]
    sub["treated"] = (sub["arm"] == arm_name).astype(int)
    sub["post"] = sub["week_idx"].isin(w["measure"]).astype(int)
    sub["log_sales"] = np.log(sub["pos_sales"].clip(lower=1))

    # Only the INTERACTION is specified. `treated` is absorbed by the market fixed
    # effects and `post` by the week fixed effects, so including their main effects
    # makes the design matrix rank-deficient — statsmodels returns NaN standard errors
    # and a p-value of exactly 1.0000, which reads like a null result rather than
    # like the collinearity it is.
    m = smf.ols("log_sales ~ treated:post + C(dma) + C(week_idx)", data=sub).fit(
        cov_type="cluster", cov_kwds={"groups": sub["dma"]})
    key = "treated:post"
    return {"lift_pct_log": float(m.params[key]), "se": float(m.bse[key]),
            "p_value": float(m.pvalues[key]),
            "ci90": [float(m.params[key] - 1.645 * m.bse[key]),
                     float(m.params[key] + 1.645 * m.bse[key])],
            "n_obs": int(m.nobs), "clusters": int(sub["dma"].nunique())}


def run() -> dict:
    """The full Phase 3 readout, scored against the planted experimental truth."""
    p = arm_panel()
    w = _windows(p)
    truth = json.loads((CFG.data_dir / "provenance.json").read_text())["experiment_truth"]

    ctrl = _series(p, "control", "pos_sales")
    results = {
        "design": {
            "arms": {name: {"channels": list(ch), "markets": int(
                p[p["arm"] == name]["dma"].nunique())} for name, ch in EXPERIMENT.arms},
            "test_weeks": EXPERIMENT.test_weeks,
            "post_window_weeks": EXPERIMENT.post_window_weeks,
            "pretest_weeks": EXPERIMENT.pretest_weeks,
            "spend_multiplier": EXPERIMENT.spend_multiplier,
            "assignment": "matched on pretest sales, snake-dealt down the ranked list",
        },
        "matched_market_quality": matched_market_quality(p),
        "power": power_analysis(p),
        "arms": {},
    }

    for arm_name, channels in EXPERIMENT.arms:
        if not channels:
            continue
        channel = channels[0]
        y = _series(p, arm_name, "pos_sales")

        # Incremental spend is KNOWN — it is the media plan, not an estimate — so it
        # carries no uncertainty into the iROAS interval. Only the numerator does.
        spend_col = f"spend_{channel}"
        s_treat = _series(p, arm_name, spend_col)
        s_ctrl = _series(p, "control", spend_col)
        scale = (s_treat.loc[w["pretest"]].sum() / s_ctrl.loc[w["pretest"]].sum())
        inc_spend = float(s_treat.loc[w["test"]].sum()
                          - s_ctrl.loc[w["test"]].sum() * scale)

        tbr = _tbr_core(y, ctrl, w["pretest"], w["measure"])
        boot = _market_bootstrap(p, arm_name)
        iroas = tbr["effect"] / inc_spend
        # The reported interval is the MARKET bootstrap, not the analytic residual SE.
        # The analytic figure is kept alongside it so the gap between the two is
        # visible — it is usually a factor of two or more, and it is the reason geo
        # readouts get over-trusted.
        iroas_se = boot["effect_se"] / inc_spend
        iroas_se_analytic = tbr["se"] / inc_spend

        orders = _tbr_core(_series(p, arm_name, "instacart_orders"),
                           _series(p, "control", "instacart_orders"),
                           w["pretest"], w["measure"])
        ntb = _tbr_core(_series(p, arm_name, "ntb_customers"),
                        _series(p, "control", "ntb_customers"),
                        w["pretest"], w["measure"])

        t = truth[arm_name]
        results["arms"][arm_name] = {
            "channel": channel,
            "incremental_spend": round(inc_spend, 2),
            "tbr": {k: round(v, 4) for k, v in tbr.items()},
            "did": {k: (round(v, 4) if isinstance(v, float) else v)
                    for k, v in did(p, arm_name).items()},
            "marginal_iroas": round(float(iroas), 4),
            "marginal_iroas_se": round(float(iroas_se), 4),
            "marginal_iroas_se_analytic": round(float(iroas_se_analytic), 4),
            "marginal_iroas_ci90": [round(float(boot["effect_p05"] / inc_spend), 4),
                                    round(float(boot["effect_p95"] / inc_spend), 4)],
            "market_bootstrap": {k: round(v, 2) if isinstance(v, float) else v
                                 for k, v in boot.items()},
            "icpa_orders": round(float(inc_spend / orders["effect"]), 2)
                           if orders["effect"] > 0 else None,
            "icpa_ntb": round(float(inc_spend / ntb["effect"]), 2)
                        if ntb["effect"] > 0 else None,
            "incremental_orders": round(orders["effect"], 1),
            "incremental_ntb": round(ntb["effect"], 1),
            # NTB is reported with its own significance, not folded into the revenue
            # readout. New customers are ~5% of purchases, so the geo test is far less
            # powered on acquisition than on revenue — and an iCPA computed from an
            # effect that cannot be distinguished from zero is a number with a dollar
            # sign in front of noise. Phase 4 measures acquisition composition in the
            # clean room, where the sample is millions of rows rather than 20 markets.
            "ntb_significant": bool(ntb["p_value"] < 0.10 and ntb["effect"] > 0),
            "ntb_p_value": round(ntb["p_value"], 4),
            "ntb_underpowered_note": (
                "NTB effect not separable from zero in this design; use the clean-room "
                "acquisition split (Phase 4) for composition."
                if not (ntb["p_value"] < 0.10 and ntb["effect"] > 0) else None),
            "truth": {
                "marginal_iroas": t["marginal_iroas"],
                "marginal_iroas_test_only": t["marginal_iroas_test_only"],
                "average_iroas_planted": t["average_iroas_planted"],
                "carryover_truncation_pct": t["carryover_truncation_pct"],
            },
            "recovers_truth_in_ci90": bool(
                boot["effect_p05"] / inc_spend <= t["marginal_iroas"]
                <= boot["effect_p95"] / inc_spend),
            "iroas_error": round(float(iroas - t["marginal_iroas"]), 4),
        }

    # The priors handed to Phase 2. Marginal, because that is what a spend-scaling
    # test identifies; carrying the standard error because a prior without a spread is
    # an assertion.
    results["mroi_priors"] = {
        v["channel"]: (v["marginal_iroas"], max(v["marginal_iroas_se"], 0.05))
        for v in results["arms"].values()
    }
    return results


if __name__ == "__main__":
    r = run()
    print("Matched-market quality")
    for a, q in r["matched_market_quality"].items():
        print(f"  {a:14s} pretest r={q['pretest_correlation']:.3f} | "
              f"placebo lift {q['placebo_lift_pct']:+.2%} (p={q['placebo_p_value']:.2f}) "
              f"{'clean' if q['placebo_clean'] else 'CONTAMINATED'}")
    print("\nPower")
    for a, q in r["power"].items():
        print(f"  {a:14s} MDE {q['mde_pct_of_baseline']:.2%} of baseline "
              f"({q['markets_per_arm']} markets, {q['weeks_measured']} weeks)")
    print("\nReadout")
    for a, v in r["arms"].items():
        t = v["truth"]
        print(f"  {a:14s} mROAS {v['marginal_iroas']:.2f} "
              f"[{v['marginal_iroas_ci90'][0]:.2f}, {v['marginal_iroas_ci90'][1]:.2f}] "
              f"| true {t['marginal_iroas']:.2f} "
              f"| {'RECOVERED' if v['recovers_truth_in_ci90'] else 'MISSED'}")
        print(f"                 TBR p={v['tbr']['p_value']:.4f} · "
              f"DiD lift {v['did']['lift_pct_log']:+.3f} (p={v['did']['p_value']:.4f}) · "
              f"NTB {'iCPA $%.2f' % v['icpa_ntb'] if v['ntb_significant'] else 'n.s. (underpowered)'}")
