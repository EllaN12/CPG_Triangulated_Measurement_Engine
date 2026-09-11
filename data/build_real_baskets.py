"""Phase 0 — the REAL basket layer, extracted once from the Instacart source.


What the brand is
-----------------
A real portfolio of **2,764 real SKUs** across six real dairy aisles — yogurt, packaged
cheese, milk, soy/lactose-free, cream, butter — of which a deterministic 35% subset is
"the brand". Real product ids, anonymised label. The dataset's product names carry real
manufacturer brands, and attaching simulated media performance to a named company would
be a claim about that company; the SKU set is real, the brand identity is not asserted.

What Instacart does not provide, and is therefore added later
-----------------------------------------------------------
    geography     the dataset has no market, region or postcode
    dates         only `days_since_prior_order` — gaps are real, the calendar is not provided
    prices        no prices at all
    media         no spend, no impressions, no exposure

Geography, calendar and media are generated in `generate_cpg_data.py`; the two prices
are declared in `config.py` and applied there. All four are labelled in
`provenance.json`, so no layer can be mistaken for measured.

What this module writes
-----------------------
    real_brand_orders.parquet     1,004,015 real orders containing a brand SKU
    real_users.parquet              145,343 real users who buy the brand
    real_brand_skus.parquet             967 real brand product ids
    real_layer_manifest.json      the source fingerprint and brand definition

The manifest is the second job, and it is what keeps the first one honest. It records a
SHA-256 of each of the four source CSVs this module reads, plus the brand definition
applied to them. `generate_cpg_data.py` re-checks both before building a panel and
refuses to proceed if either has moved — otherwise updating the CSVs and forgetting to
re-run this script would build a new panel on an old extract, with every REAL label
downstream still printing and nothing anywhere disagreeing.

Run once:  python data/build_real_baskets.py   (~3 min over 32.4M line items)

"""
#%%
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CFG, _portable_path




# Six real aisles that a single dairy CPG manufacturer plausibly competes across.
CATEGORY_AISLES = ("yogurt", "packaged cheese", "milk", "soy lactosefree",
                   "cream", "butter")
BRAND_SKU_SHARE = 0.35
BRAND_SEED = 7

OUT_ORDERS = CFG.data_dir / "real_brand_orders.parquet"
OUT_USERS = CFG.data_dir / "real_users.parquet"
OUT_SKUS = CFG.data_dir / "real_brand_skus.parquet"
MANIFEST = CFG.data_dir / "real_layer_manifest.json"

# Files whose contents define the extract. `order_products__train.csv` is deliberately
# absent: this pipeline never reads it, so a change to it is not a reason to invalidate
# anything downstream.
SOURCE_FILES = ("products.csv", "aisles.csv", "orders.csv", "order_products__prior.csv")


def source_fingerprint(raw: Path) -> dict:
    """SHA-256 every source file the extract actually reads.

    713MB hashes in about half a second, which is cheap enough to do on every run of
    both the extractor and the generator — so "did the raw data change under us?" stops
    being a question anyone has to remember to ask.

    Size alone would not do. A regenerated or re-downloaded CSV can be byte-different at
    identical length, and mtime changes on a copy that has not changed at all. Content
    is the only thing that answers the question being asked.
    """
    files = {}
    combined = hashlib.sha256()
    for name in SOURCE_FILES:
        p = raw / name
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(8 << 20), b""):
                h.update(chunk)
        digest = h.hexdigest()
        files[name] = {"bytes": p.stat().st_size, "sha256": digest}
        combined.update(f"{name}:{digest}".encode())
    return {"files": files, "combined_sha256": combined.hexdigest()}


def brand_definition() -> dict:
    """The knobs that decide WHICH real orders count as the brand's.

    Changing any of these invalidates the extract just as surely as changing the CSVs,
    and it is the easier mistake to make because it is a one-line edit rather than a
    713MB download.
    """
    return {"category_aisles": list(CATEGORY_AISLES),
            "brand_sku_share": BRAND_SKU_SHARE,
            "brand_seed": BRAND_SEED}


def main() -> None:
    raw = CFG.instacart_raw
    print(f"      source: {_portable_path(raw)}")
    needed = ["products.csv", "aisles.csv", "orders.csv", "order_products__prior.csv"]
    missing = [f for f in needed if not (raw / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Instacart source incomplete at {raw} — missing {', '.join(missing)}.\n"
            f"Download the Instacart Online Grocery Shopping Dataset 2017 into "
            f"data/instacart_raw/, or set INSTACART_RAW to wherever you keep it.\n"
            f"This step raises rather than substituting another directory: a silent "
            f"fallback would leave every REAL provenance claim downstream in place "
            f"while it quietly stopped being true.")
    CFG.data_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = source_fingerprint(raw)
    print(f"      fingerprint: {fingerprint['combined_sha256'][:16]}")

    print("[1/5] Products and the brand SKU set...")
    products = pd.read_csv(raw / "products.csv")
    aisles = pd.read_csv(raw / "aisles.csv")
    products = products.merge(aisles, on="aisle_id")
    category = products[products["aisle"].isin(CATEGORY_AISLES)].copy()
    brand = category.sample(frac=BRAND_SKU_SHARE, random_state=BRAND_SEED)
    brand_ids = set(brand["product_id"].tolist())
    print(f"      category {len(category):,} SKUs -> brand {len(brand_ids):,} SKUs "
          f"across {category['aisle'].nunique()} aisles")

    print("[2/5] Line items (32.4M rows — this is the slow read)...")
    lines = pd.read_csv(raw / "order_products__prior.csv",
                        usecols=["order_id", "product_id", "reordered"])

    print("[3/5] Basket aggregates per order...")
    basket_size = lines.groupby("order_id").size().rename("basket_items")
    is_brand = lines["product_id"].isin(brand_ids)
    brand_lines = lines[is_brand]
    per_order = brand_lines.groupby("order_id").agg(
        brand_units=("product_id", "size"),
        brand_reordered=("reordered", "sum"),
        brand_skus=("product_id", "nunique"),
    )
    per_order = per_order.join(basket_size, how="left")
    print(f"      {len(per_order):,} real orders contain at least one brand SKU")

    print("[4/5] Order sequences...")
    orders = pd.read_csv(raw / "orders.csv",
                         usecols=["order_id", "user_id", "order_number",
                                  "days_since_prior_order", "order_dow"])
    ob = orders.merge(per_order, on="order_id", how="inner")

    # Real elapsed days per user: the cumulative sum of real inter-order gaps. The
    # FIRST order of each user has a null gap by construction (there is no prior), so
    # it anchors at zero and every later order is a measured distance from it.
    orders = orders.sort_values(["user_id", "order_number"])
    orders["gap"] = orders["days_since_prior_order"].fillna(0.0)
    orders["elapsed_days"] = orders.groupby("user_id")["gap"].cumsum()
    ob = ob.merge(orders[["order_id", "elapsed_days"]], on="order_id", how="left")

    ob = ob.sort_values(["user_id", "elapsed_days"]).reset_index(drop=True)
    ob["brand_order_seq"] = ob.groupby("user_id").cumcount()
    ob["days_since_prior_brand_order"] = ob.groupby("user_id")["elapsed_days"].diff()

    print("[5/5] User panel...")
    users = ob.groupby("user_id").agg(
        brand_orders=("order_id", "size"),
        brand_units_total=("brand_units", "sum"),
        mean_basket_items=("basket_items", "mean"),
        mean_brand_units=("brand_units", "mean"),
        brand_reorder_rate=("brand_reordered", "mean"),
        span_days=("elapsed_days", "max"),
        mean_gap_days=("days_since_prior_brand_order", "mean"),
    ).reset_index()
    users["mean_gap_days"] = users["mean_gap_days"].fillna(users["span_days"])

    ob[["user_id", "order_id", "elapsed_days", "brand_order_seq", "brand_units",
        "brand_skus", "brand_reordered", "basket_items", "order_dow"]].to_parquet(
        OUT_ORDERS, index=False)
    users.to_parquet(OUT_USERS, index=False)
    brand[["product_id", "aisle", "department_id"]].to_parquet(OUT_SKUS, index=False)

    # The manifest is what makes the whole chain auditable: it pins the exact bytes
    # this extract was built from and the brand definition applied to them. The
    # generator re-checks it before touching the parquet, so a changed source cannot
    # quietly produce a panel that mixes two vintages.
    MANIFEST.write_text(json.dumps({
        # ROOT-relative when possible so the manifest is portable across machines.
        "source_dir": _portable_path(raw),
        "source_fingerprint": fingerprint,
        "brand_definition": brand_definition(),
        "outputs": {"real_brand_orders": int(len(ob)),
                    "real_users": int(len(users)),
                    "real_brand_skus": int(len(brand))},
    }, indent=2))

    print(f"\nWrote:")
    print(f"  {OUT_ORDERS.name:26s} {len(ob):>10,} real brand orders")
    print(f"  {OUT_USERS.name:26s} {len(users):>10,} real users who buy the brand")
    print(f"  {OUT_SKUS.name:26s} {len(brand):>10,} real brand SKUs")
    print(f"  {MANIFEST.name:26s} {'':>10s} source fingerprint + brand definition")
    print(f"\n  brand orders per user ..... {users['brand_orders'].mean():.1f} "
          f"(median {users['brand_orders'].median():.0f})")
    print(f"  brand units per order ..... {ob['brand_units'].mean():.2f}")
    print(f"  basket items per order .... {ob['basket_items'].mean():.1f}")
    print(f"  real span per user ........ {users['span_days'].mean():.0f} days")
    print(f"  gap between brand orders .. {ob['days_since_prior_brand_order'].mean():.1f} days")


if __name__ == "__main__":
    main()

# %%
