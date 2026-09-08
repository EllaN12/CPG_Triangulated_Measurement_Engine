"""Phase 4 — clean-room path analysis: Markov chains against last touch, scored.

This is the closed loop. Google exposure logs and Instacart baskets meet on a salted
hash inside a clean room, journeys get reconstructed, and every attribution model gets
run over the same journeys. `sql/adh/04_path_to_purchase.sql` is the production form
of this; what runs here is the same logic on the local panel so the whole pipeline is
reproducible without a GCP project.

What makes this different from every MTA deck
---------------------------------------------
The generator recorded, for every transaction, the channel that actually caused it —
and `none` for the 63% of purchases that baseline demand would have produced anyway.
So the attribution models are not compared to each other, or to a "directionally
sensible" story. They are compared to the truth, and the headline number is the one
nobody publishes: **the share of credit assigned to media for conversions media did
not cause.**

Journeys, not just converting paths
-----------------------------------
A Markov removal effect needs journeys that DID NOT convert. Estimating transition
probabilities from converting paths alone makes every path lead to a conversion, the
removal effect degenerates, and the model returns something that looks like linear
attribution wearing a Greek letter. Journeys are therefore cut on a fixed 14-day
window over every panel household — converting and not.

Privacy is enforced, then counted
---------------------------------
Every reported cell passes k-anonymity (>= 50 households) and a minimum conversion
count. The suppressed volume is reported as a number, because a privacy control you
cannot quantify is a privacy claim.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CFG, CHANNELS

N_CH = len(CHANNELS)
START, CONV, NULL = N_CH, N_CH + 1, N_CH + 2      # absorbing/entry state ids


def build_journeys() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cut the exposure log into 14-day journeys and mark which ones converted.

    Returns the exposure rows tagged with a journey id, and one row per journey.
    """
    exp = pd.read_parquet(CFG.data_dir / "exposures.parquet")
    tx = pd.read_parquet(CFG.data_dir / "transactions.parquet",
                         columns=["household_id", "day", "causal_channel", "is_ntb",
                                  "brand_revenue"])
    hh = pd.read_parquet(CFG.data_dir / "households.parquet",
                         columns=["household_id", "in_exposure_panel"])
    panel = set(hh.loc[hh["in_exposure_panel"], "household_id"].tolist())
    tx = tx[tx["household_id"].isin(panel)].copy()

    lb = CFG.attribution_lookback_days
    exp["bucket"] = (exp["day"] // lb).astype(np.int16)
    tx["bucket"] = (tx["day"] // lb).astype(np.int16)

    # A journey is (household, 14-day bucket). Composite key keeps it to one integer
    # so every groupby downstream is a single-column operation on 15M rows rather than
    # a two-column one — on this volume that is the difference between seconds and
    # minutes.
    exp["journey"] = exp["household_id"].astype(np.int64) * 1000 + exp["bucket"]
    tx["journey"] = tx["household_id"].astype(np.int64) * 1000 + tx["bucket"]

    conv = tx.groupby("journey").agg(
        conversions=("brand_revenue", "size"),
        revenue=("brand_revenue", "sum"),
        ntb=("is_ntb", "sum"),
        # The causal label of the FIRST conversion in the journey. -1 means baseline
        # demand: media caused nothing here, and any credit an attribution model
        # assigns is credit invented.
        true_channel=("causal_channel", "first"),
    )

    journeys = exp.groupby("journey").agg(touches=("channel_id", "size")).join(conv)
    journeys["converted"] = journeys["conversions"].notna()
    journeys["conversions"] = journeys["conversions"].fillna(0).astype(int)
    journeys["true_channel"] = journeys["true_channel"].fillna(-99).astype(int)
    return exp, journeys.reset_index()


def _transitions(exp: pd.DataFrame, journeys: pd.DataFrame) -> np.ndarray:
    """First-order Markov transition counts over {channels, start, conversion, null}."""
    e = exp.sort_values(["journey", "day", "hour"], kind="stable")
    ch = e["channel_id"].values.astype(np.int64)
    j = e["journey"].values
    first = np.empty(len(j), dtype=bool)
    first[0] = True
    first[1:] = j[1:] != j[:-1]
    last = np.empty(len(j), dtype=bool)
    last[-1] = True
    last[:-1] = j[1:] != j[:-1]

    n = N_CH + 3
    T = np.zeros((n, n))
    np.add.at(T, (np.full(first.sum(), START), ch[first]), 1)        # start -> first
    # channel -> channel, within a journey
    same = j[1:] == j[:-1]
    np.add.at(T, (ch[:-1][same], ch[1:][same]), 1)
    # last touch -> conversion or null
    converted = journeys.set_index("journey")["converted"]
    last_conv = converted.reindex(j[last]).fillna(False).values
    np.add.at(T, (ch[last][last_conv], np.full(int(last_conv.sum()), CONV)), 1)
    np.add.at(T, (ch[last][~last_conv], np.full(int((~last_conv).sum()), NULL)), 1)
    return T


def _conversion_probability(T: np.ndarray, drop: int | None = None) -> float:
    """P(reach conversion | start) by absorbing-chain algebra, optionally removing a channel.

    Solved rather than simulated. The removal effect is a ratio of two conversion
    probabilities, and Monte Carlo noise in each one compounds in the ratio — with six
    channels you would need a lot of walks before the ranking stopped moving between
    runs. The linear system is exact and takes microseconds.
    """
    n = T.shape[0]
    P = T.copy()
    if drop is not None:
        # Removing a channel REROUTES its traffic to null; it does not delete it.
        # Zeroing the row and column and then renormalising is the obvious
        # implementation and it is wrong in a way that hides: the dropped channel's
        # dead-end journeys vanish along with its conversions, the survivors are
        # renormalised over a smaller base, and the conversion probability goes UP.
        # Every channel then scores a negative removal effect and the model silently
        # returns zero credit for everything.
        P[:, NULL] += P[:, drop]
        P[:, drop] = 0.0
        P[drop, :] = 0.0
    row = P.sum(axis=1, keepdims=True)
    P = np.divide(P, row, out=np.zeros_like(P), where=row > 0)

    trans = [i for i in range(n) if i not in (CONV, NULL)]
    Q = P[np.ix_(trans, trans)]
    R = P[np.ix_(trans, [CONV, NULL])]
    try:
        N = np.linalg.inv(np.eye(len(trans)) - Q)
    except np.linalg.LinAlgError:                    # pragma: no cover
        return 0.0
    B = N @ R
    return float(B[trans.index(START), 0])


def markov_credit(exp, journeys) -> dict[str, float]:
    """Removal-effect credit per channel, normalised to total conversions."""
    T = _transitions(exp, journeys)
    base = _conversion_probability(T)
    removal = {}
    for i, c in enumerate(CHANNELS):
        p = _conversion_probability(T, drop=i)
        removal[c] = max(base - p, 0.0)
    total = sum(removal.values())
    conversions = float(journeys.loc[journeys["converted"], "conversions"].sum())
    if total <= 0:                                   # pragma: no cover
        return {c: 0.0 for c in CHANNELS}
    return {c: v / total * conversions for c, v in removal.items()}


def heuristic_credit(exp, journeys) -> dict[str, dict[str, float]]:
    """Last touch, first touch, linear and position-based, on the same journeys."""
    conv_j = journeys.loc[journeys["converted"], ["journey", "conversions"]]
    e = exp.merge(conv_j, on="journey", how="inner").sort_values(
        ["journey", "day", "hour"], kind="stable")

    g = e.groupby("journey", sort=False)
    e["seq"] = g.cumcount()
    e["n_touch"] = g["channel_id"].transform("size")
    w_conv = e["conversions"].values

    models: dict[str, np.ndarray] = {
        "last_touch": (e["seq"].values == e["n_touch"].values - 1).astype(float),
        "first_touch": (e["seq"].values == 0).astype(float),
        "linear": 1.0 / e["n_touch"].values,
    }
    # Position-based 40/20/40: the industry compromise. Included because it is what
    # most agencies actually run, and because it lands between first and last touch on
    # every metric here — which is the point.
    n = e["n_touch"].values
    seq = e["seq"].values
    pos = np.where(n == 1, 1.0,
          np.where(n == 2, 0.5,
          np.where(seq == 0, 0.4,
          np.where(seq == n - 1, 0.4, 0.2 / np.maximum(n - 2, 1)))))
    models["position_40_20_40"] = pos

    out = {}
    for name, w in models.items():
        credit = np.zeros(N_CH)
        np.add.at(credit, e["channel_id"].values, w * w_conv)
        out[name] = {c: float(credit[i]) for i, c in enumerate(CHANNELS)}
    return out


def truth_credit(journeys) -> tuple[dict[str, float], float]:
    """Conversions each channel actually caused, and the baseline count."""
    conv = journeys[journeys["converted"]]
    caused = {}
    for i, c in enumerate(CHANNELS):
        caused[c] = float(conv.loc[conv["true_channel"] == i, "conversions"].sum())
    baseline = float(conv.loc[conv["true_channel"] == -1, "conversions"].sum())
    return caused, baseline


def suppression_audit(exp, journeys) -> dict:
    """Apply the clean room's k-anonymity floor to reported paths, and count the cost."""
    conv_j = set(journeys.loc[journeys["converted"], "journey"].tolist())
    e = exp[exp["journey"].isin(conv_j)].sort_values(["journey", "day", "hour"],
                                                     kind="stable")

    # Reported paths are DEDUPED on consecutive repeats and truncated to the last four
    # touches. Both are standard clean-room practice and both exist for the same
    # reason: an 11-touch verbatim path is close to a fingerprint. Reporting them raw
    # suppressed 79% of conversions under the k-anonymity floor — a privacy control
    # doing its job on a query that should never have been written that way. Truncating
    # first is what makes the surviving cells both safe AND useful.
    ch = e["channel_id"].values
    j = e["journey"].values
    repeat = np.empty(len(j), dtype=bool)
    repeat[0] = False
    repeat[1:] = (j[1:] == j[:-1]) & (ch[1:] == ch[:-1])
    e = e[~repeat]

    g = e.groupby("journey", sort=False)
    n_touch = g["channel_id"].transform("size").values
    seq = g.cumcount().values
    keep = seq >= np.maximum(n_touch - 4, 0)          # last four touches
    codes = pd.DataFrame({
        "journey": e["journey"].values[keep],
        # Base-7 encoding: an exact group key for the path in a single int64 instead
        # of building three million Python strings.
        "digit": (e["channel_id"].values[keep] + 1)
                 * (7 ** np.minimum(seq[keep] - np.maximum(n_touch - 4, 0)[keep], 3)),
    })
    path_code = codes.groupby("journey")["digit"].sum()

    df = pd.DataFrame({"journey": path_code.index, "path": path_code.values})
    df = df.merge(journeys[["journey", "conversions"]], on="journey")
    agg = df.groupby("path").agg(households=("journey", "nunique"),
                                 conversions=("conversions", "sum"))
    ok = ((agg["households"] >= CFG.clean_room_k_anonymity)
          & (agg["conversions"] >= CFG.clean_room_min_cell_conversions))
    return {
        "k_anonymity": CFG.clean_room_k_anonymity,
        "min_cell_conversions": CFG.clean_room_min_cell_conversions,
        "path_definition": "consecutive duplicates collapsed, last 4 touches",
        "distinct_paths": int(len(agg)),
        "paths_reportable": int(ok.sum()),
        "paths_suppressed": int((~ok).sum()),
        "suppression_rate": round(float((~ok).mean()), 4),
        "conversions_withheld": int(agg.loc[~ok, "conversions"].sum()),
        "conversions_withheld_pct": round(
            float(agg.loc[~ok, "conversions"].sum() / agg["conversions"].sum()), 4),
    }


def run() -> dict:
    exp, journeys = build_journeys()
    caused, baseline = truth_credit(journeys)
    total_conv = float(journeys.loc[journeys["converted"], "conversions"].sum())
    media_caused = sum(caused.values())

    models = heuristic_credit(exp, journeys)
    models["markov_removal"] = markov_credit(exp, journeys)

    scored = {}
    for name, credit in models.items():
        assigned = sum(credit.values())
        # Credit ratio per channel: what the model gives it over what it earned. The
        # same quantity the MMM's attribution gap reports, computed a different way on
        # different data — if the two disagree, one of them is wrong.
        ratios = {c: (credit[c] / caused[c] if caused[c] > 0 else None) for c in CHANNELS}
        est = np.array([credit[c] for c in CHANNELS])
        tru = np.array([caused[c] for c in CHANNELS])
        scored[name] = {
            "credit": {c: round(v, 1) for c, v in credit.items()},
            "credit_ratio": {c: (round(v, 3) if v else None) for c, v in ratios.items()},
            "total_credit_assigned": round(assigned, 1),
            # The number nobody publishes.
            "credit_for_conversions_media_did_not_cause": round(
                max(assigned - media_caused, 0.0), 1),
            "phantom_credit_share": round(max(assigned - media_caused, 0) / assigned, 4)
                                    if assigned else None,
            "rank_correlation_with_truth": round(float(
                pd.Series(est).corr(pd.Series(tru), method="spearman")), 4),
            "mean_abs_credit_error_pct": round(float(
                np.mean(np.abs(est - tru) / np.maximum(tru, 1))), 4),
        }

    # --- acquisition composition: what the geo test could not resolve --------------
    conv = journeys[journeys["converted"]]
    ntb_by_channel = {}
    for i, c in enumerate(CHANNELS):
        s = conv[conv["true_channel"] == i]
        ntb_by_channel[c] = {
            "conversions": float(s["conversions"].sum()),
            "ntb": float(s["ntb"].sum()),
            "ntb_rate": round(float(s["ntb"].sum() / max(s["conversions"].sum(), 1)), 4),
        }
    base_rows = conv[conv["true_channel"] == -1]

    return {
        "panel": {
            "journeys": int(len(journeys)),
            "converting_journeys": int(journeys["converted"].sum()),
            "exposures": int(len(exp)),
            "mean_touches_per_journey": round(float(journeys["touches"].mean()), 2),
            "mean_touches_converting": round(float(
                journeys.loc[journeys["converted"], "touches"].mean()), 2),
            "lookback_days": CFG.attribution_lookback_days,
        },
        "truth": {
            "conversions_total": round(total_conv, 1),
            "conversions_media_caused": round(media_caused, 1),
            "conversions_baseline": round(baseline, 1),
            "media_caused_share": round(media_caused / total_conv, 4),
            "by_channel": {c: round(v, 1) for c, v in caused.items()},
        },
        "models": scored,
        "acquisition": {
            "by_channel": ntb_by_channel,
            "baseline_ntb_rate": round(float(
                base_rows["ntb"].sum() / max(base_rows["conversions"].sum(), 1)), 4),
        },
        "privacy": suppression_audit(exp, journeys),
    }


if __name__ == "__main__":
    import json
    r = run()
    p, t = r["panel"], r["truth"]
    print(f"panel: {p['journeys']:,} journeys ({p['converting_journeys']:,} converting), "
          f"{p['mean_touches_converting']:.1f} touches on a converting journey")
    print(f"truth: {t['conversions_media_caused']:,.0f} of {t['conversions_total']:,.0f} "
          f"conversions were media-caused ({t['media_caused_share']:.1%})\n")
    print(f"{'model':20s} {'assigned':>10s} {'phantom':>9s} {'rank':>6s} {'search':>8s} {'youtube':>8s}")
    for name, m in r["models"].items():
        cr = m["credit_ratio"]
        print(f"{name:20s} {m['total_credit_assigned']:>10,.0f} "
              f"{(m['phantom_credit_share'] or 0):>8.1%} {m['rank_correlation_with_truth']:>6.2f} "
              f"{cr['search']:>7.2f}x {cr['youtube']:>7.2f}x")
    print(f"\nprivacy: {r['privacy']['paths_suppressed']:,} of "
          f"{r['privacy']['distinct_paths']:,} paths suppressed "
          f"({r['privacy']['conversions_withheld_pct']:.1%} of conversions withheld)")
