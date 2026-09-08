# Data card — CPG Triangulated Measurement Engine

## What this dataset is

**Real Instacart baskets with simulated media.** 16.7M rows across four enterprise data
streams for a mid-size CPG dairy brand (~$16M/yr omnichannel), spanning 30 US DMAs ×
156 weeks. It exists to make three measurement systems — a Bayesian MMM, a geo
experiment, and a clean-room path model — **scoreable against a known answer**.

| Table | Rows | Grain |
|---|---|---|
| `dma_week_media` | 28,080 | DMA × week × channel |
| `dma_week_outcomes` | 4,680 | DMA × week |
| `households` | 145,343 | real Instacart user |
| `transactions` | 1,594,171 | basket (862,576 real + 731,595 media-driven) |
| `exposures` | 15,000,000 | ad impression (10% measurement panel) |

## The real layer

Built once by `data/build_real_baskets.py` from the Instacart Online Grocery Shopping
Dataset 2017 (3.42M orders, 32.4M line items, 206,209 users, publicly released for
research), read from **`data/instacart_raw/`** inside this repository. The 713MB source
is git-ignored, never vendored, and the resolved path is echoed on every extraction run
so the provenance claim is auditable rather than assumed.

| Element | Value | Status |
|---|---|---|
| Category | 6 real dairy aisles — yogurt, packaged cheese, milk, soy/lactose-free, cream, butter | REAL |
| Category SKUs | 2,764 | REAL |
| Brand SKUs | 967 (deterministic 35% subset, seed 7) | REAL ids, anonymised label |
| Orders containing a brand SKU | 1,004,015 | REAL |
| Users who buy the brand | 145,343 | REAL |
| Brand units per order | 1.42 | REAL |
| Basket items per order | 14.3 | REAL |
| Gap between brand orders | 19.1 days | REAL |
| Observed span per user | 143 days | REAL |

**The brand is real SKUs under an anonymous label.** The source's product names carry
real manufacturers, and attaching simulated media performance to a named company would
be a claim about that company. The SKU set is real; the brand identity is not asserted.

**862,576 of the 1,004,015 real orders** land inside the 156-week panel window once
placed on a calendar and become the baseline transaction stream — purchases that would
have happened without any media, because they did.

## What is simulated, and why it has to be

| Layer | Status | Why |
|---|---|---|
| Geography | ASSUMED | The dataset has no market, region or postcode field. DMA assigned by population share |
| Calendar | ASSUMED | Only `days_since_prior_order` exists. Gaps are real; where zero sits is assigned, with cohort starts drawn proportional to the market demand index |
| Prices | ASSUMED | No prices at all in the source. Two declared constants: $5.50 a brand unit, $3.30 for other basket items |
| Media spend, delivery, exposure | PLANTED | Instacart records no advertising |
| Media response | PLANTED | The quantity every estimator is scored against |
| Media-incremental orders | REAL basket, PLANTED occurrence | Draws a real basket from the same log — brand units, basket size and revenue keep the real distribution. Only whether the order would have happened is simulated |
| Syndicated omnichannel POS | PLANTED | Stands in for NielsenIQ/Circana. **No licensed syndicated data is used, referenced, or redistributed** |

`data/provenance.json` records all of this on every build, including the realised NTB
rate per channel and the exact row counts.

## What is deliberately planted, and why

| Property | Mechanism | What it tests |
|---|---|---|
| Search endogeneity | Search spend scales with latent demand (`SEARCH_DEMAND_ELASTICITY = 0.55`); GQV is emitted from the same latent process | Whether a control variable can separate demand-following from demand-creating |
| Saturation asymmetry | Search and Sponsored Products saturate early; YouTube has headroom | Whether average iROAS and marginal iROAS are distinguished |
| Recency ordering | Retail-media impressions serve inside the shopping session (70% snapped to a basket day, late-evening hour) | Whether last-touch attribution is systematically biased, and by how much |
| Acquisition propensity | Upper funnel routes incremental purchases to households with no brand history | Whether NTB composition can be measured, and by which method |
| Acquisition quality | Channels reach different points of the purchase-propensity distribution | Whether LTV varies by acquiring channel |
| Carryover beyond the flight | YouTube adstock 0.62 with a 16-week test and 8-week post-period | Whether a short geo test understates high-adstock media |

## Known limitations

- **One brand, one category, one retailer.** No competitive dynamics, no pricing or
  promotion elasticity, no distribution changes. A real MMM would carry all four.
- **The calendar is assigned.** The source has no dates, only inter-order gaps.
  Cadence is measured; seasonality is planted.
- **Each user is observed for ~143 days**, not three years. The panel is filled by
  staggering cohort starts across the window, so no single user spans it.
- **Exposures cover a 10% panel** (14,4xx households). Path density is realistic within
  the panel; totals are panel totals and are not grossed up.
- **The buyer base is closed.** 145,343 users, no entry or exit, so the acquirable pool
  depletes rather than being replenished by new market entrants.
- **No frequency capping, no cross-device identity loss.** The clean-room match rate is
  effectively 100% within the panel; a real ADH join loses 30–60%.
- **Planted response is parametric** — geometric adstock and Hill saturation, the same
  functional forms Meridian fits. The estimators are tested on parameter recovery, not
  on structural misspecification, which is a genuinely harder test this harness does
  not run.
- **Media sits at ~14% of net sales, not the 8% category benchmark.** Forced by the
  power analysis: at 8% the geo test's effect fell inside its own minimum detectable
  effect and both arms returned non-significant. Realistic for a challenger brand,
  high for an established one.
- **Shopping is not recovered by the MMM.** Its estimate sits well above truth at every
  knots setting tested. Reported as a limitation rather than tuned away.

## Intended and unintended use

**Intended:** methodology demonstration, estimator benchmarking, and interview
discussion of measurement design.

**Not intended:** any inference about real CPG brands, real Instacart performance, real
Google Ads returns, or real media benchmarks. Every planted parameter was chosen to
exercise a method, not to represent an observed market.

## Reproducibility

Deterministic under `CFG.seed = 20260905`. `python data/build_real_baskets.py` extracts
the real layer once (~3 min over 32.4M line items); `python data/generate_cpg_data.py`
rebuilds all five tables in ~25 seconds. The extraction step raises rather than falling
back if the Instacart source is missing — a silent fallback would make the provenance
claim false while everything downstream kept working.
