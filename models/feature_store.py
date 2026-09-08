"""The DMA-week feature store — local mirror of `sql/03_feature_store.sql`.

Two implementations of one definition is exactly the drift this project is about, so
the rule is: **the SQL is the specification, this file is the local executor.** The
column names, the join keys and the derived fields are identical by inspection, and
`test_feature_store_matches_sql()` checks the column contract rather than trusting it.

Why a local mirror exists at all: a reviewer should be able to `git clone` and run the
whole pipeline in a minute without a GCP project, a billing account, or a service
account key. A portfolio repository that only works inside someone else's cloud is a
repository nobody reads.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CFG, CHANNELS

SQL_PATH = CFG.sql_dir / "03_feature_store.sql"


def build(write: bool = True) -> pd.DataFrame:
    """One row per DMA-week, media pivoted to columns, controls attached."""
    media = pd.read_parquet(CFG.data_dir / "dma_week_media.parquet")
    outcomes = pd.read_parquet(CFG.data_dir / "dma_week_outcomes.parquet")
    tx = pd.read_parquet(CFG.data_dir / "transactions.parquet",
                         columns=["dma_id", "week", "brand_revenue", "brand_units",
                                  "is_ntb", "basket_size", "causal_channel"])

    imps = media.pivot_table(index=["dma", "week_start"], columns="channel",
                             values="impressions", aggfunc="sum")
    spend = media.pivot_table(index=["dma", "week_start"], columns="channel",
                              values="spend", aggfunc="sum")
    imps.columns = [f"imp_{c}" for c in imps.columns]
    spend.columns = [f"spend_{c}" for c in spend.columns]

    fs = outcomes.set_index(["dma", "week_start"]).join([imps, spend]).reset_index()

    # Conversions aggregated from the 1P log — the same GROUP BY the SQL runs, and the
    # reason the micro and macro layers have to reconcile: this is where they meet.
    from config import DMAS
    names = [d for d, _ in DMAS]
    tx = tx.assign(dma=[names[i] for i in tx["dma_id"].values])
    week_start = pd.to_datetime(CFG.start_monday) + pd.to_timedelta(tx["week"] * 7, unit="D")
    tx = tx.assign(week_start=week_start)
    conv = tx.groupby(["dma", "week_start"]).agg(
        instacart_orders=("brand_revenue", "size"),
        instacart_brand_revenue_1p=("brand_revenue", "sum"),
        ntb_customers=("is_ntb", "sum"),
        instacart_brand_units=("brand_units", "sum"),
        avg_basket_size=("basket_size", "mean"),
    ).reset_index()
    conv["ntb_rate"] = conv["ntb_customers"] / conv["instacart_orders"]

    fs = fs.merge(conv, on=["dma", "week_start"], how="left")
    fs["spend_total"] = fs[[f"spend_{c}" for c in CHANNELS]].sum(axis=1)
    # Reach is carried for YouTube only and never summed across channels — the same
    # household sees more than one, so a "total reach" column is an invitation to
    # double-count. The SQL omits it for the same reason.
    reach = media[media["channel"] == "youtube"].set_index(["dma", "week_start"])["unique_reach"]
    fs["reach_youtube"] = fs.set_index(["dma", "week_start"]).index.map(reach)
    fs["week_of_year"] = fs["week_start"].dt.isocalendar().week.astype(int)
    fs["is_holiday"] = fs["week_start"].dt.month.isin([11, 12]).astype(int)
    fs["population"] = 0.0

    from config import DMA_SHARE
    fs["population"] = fs["dma"].map(DMA_SHARE) * CFG.n_households

    # Rectangularity is a build gate here for the same reason it is in the SQL:
    # Meridian reads a missing DMA-week as a structural zero and under-fits that
    # market silently.
    expected = fs["dma"].nunique() * fs["week_start"].nunique()
    if len(fs) != expected:
        raise ValueError(f"Feature store is not rectangular: {len(fs)} rows, "
                         f"expected {expected}.")

    fs = fs.sort_values(["dma", "week_start"]).reset_index(drop=True)
    if write:
        CFG.data_dir.mkdir(parents=True, exist_ok=True)
        fs.to_parquet(CFG.data_dir / "feature_store_dma_week.parquet", index=False)
    return fs


def sql_column_contract() -> set[str]:
    """Columns the SQL promises. Parsed from the file so it cannot silently diverge."""
    sql = SQL_PATH.read_text()
    cols = set(re.findall(r"AS\s+(\w+)\s*[,\n]", sql))
    return {c for c in cols if not c.startswith(("all_", "pivoted", "conversions"))}


if __name__ == "__main__":
    fs = build()
    print(f"feature store: {len(fs):,} rows x {fs.shape[1]} cols "
          f"({fs['dma'].nunique()} DMAs x {fs['week_start'].nunique()} weeks)")
    missing = {c for c in sql_column_contract() if c not in fs.columns}
    print(f"SQL columns not present locally: {sorted(missing) or 'none'}")
    print(fs[["dma", "week_start", "pos_sales", "instacart_brand_revenue",
              "gqv_index", "spend_total", "ntb_rate"]].head(3).to_string(index=False))
