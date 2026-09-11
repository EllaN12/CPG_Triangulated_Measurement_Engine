# RUNBOOK — CPG Triangulated Measurement Engine

Step by step, in order, with the output each step should produce. Every figure quoted
below came from an actual run on this machine; where a number depends on MCMC sampling
it is marked **±** and your run will differ slightly.

Total wall time from a clean clone: **~30 minutes of setup, real-data extraction and
generation, plus 15+ hours of MCMC** — of which 14.5 hours is the calibrated fit alone
(step 6 explains why). Everything except that fit runs in well under an hour, and
`run_pipeline.py --quick` gets you a complete end-to-end artefact in about four minutes
for wiring up anything downstream.

---

## Step 0 — Environment (5 min)

Python **3.11**. Not 3.12, not 3.13: Meridian requires ≥3.11, and TensorFlow does not
publish wheels for 3.13 on macOS arm64. This is the single most common way to lose an
hour on this repo.

```bash
cd CPG_Triangulated_Measurement_Engine
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

`google-meridian` pulls TensorFlow, TensorFlow Probability, JAX and Keras — roughly
600 MB. Run it in the background and come back.

**Verify:**

```bash
.venv/bin/python -c "import meridian, tensorflow as tf; print('meridian', meridian.__version__, '| tf', tf.__version__)"
```

Expected: `meridian 2.0.0 | tf 2.21.0`

---

## Step 1 — Build the real basket layer (3 min, once)

The basket layer is **real Instacart data**, not simulated. This step extracts it once
and caches three parquet files; step 2 reads them.

**The source is `data/instacart_raw/` in this repo** — six CSVs, 713MB, git-ignored.
Download it from the [Instacart Online Grocery Shopping Dataset
2017](https://www.kaggle.com/c/instacart-market-basket-analysis/data) and unzip it
there. Paths are always resolved from the project root (or `$INSTACART_RAW`); nothing
in the runbook or the manifest embeds a machine-specific `/Users/...` path.

There is deliberately **no fallback to another directory.** An earlier version searched
sibling checkouts, which meant a missing local copy was not an error — it was a silent
switch to a different directory that might hold a different vintage of the data, while
every "REAL" claim downstream kept printing unchanged and now unverifiable. One source,
echoed on every run, or a hard failure naming the missing files.

```bash
# Default — portable: resolves to <repo>/data/instacart_raw (no env var needed).
.venv/bin/python data/build_real_baskets.py

# Optional override when the CSVs live elsewhere (use $HOME, not /Users/<you>/...):
# export INSTACART_RAW="$HOME/datasets/instacart_2017"
# .venv/bin/python data/build_real_baskets.py
#
# If you previously set a fake placeholder, clear it first:
# unset INSTACART_RAW
```

Expected:

```
      source: data/instacart_raw
[1/5] Products and the brand SKU set...
      category 2,764 SKUs -> brand 967 SKUs across 6 aisles
[2/5] Line items (32.4M rows — this is the slow read)...
[3/5] Basket aggregates per order...
      1,004,015 real orders contain at least one brand SKU
[4/5] Order sequences...
[5/5] User panel...

Wrote:
  real_brand_orders.parquet    1,004,015 real brand orders
  real_users.parquet             145,343 real users who buy the brand
  real_brand_skus.parquet            967 real brand SKUs
  real_layer_manifest.json               source fingerprint + brand definition

  brand orders per user ..... 6.9 (median 4)
  brand units per order ..... 1.42
  basket items per order .... 14.3
  real span per user ........ 143 days
  gap between brand orders .. 19.1 days
```

Console and `real_layer_manifest.json` both use the portable form
`"source_dir": "data/instacart_raw"` (resolved from the project root at runtime). If
`$INSTACART_RAW` points outside the repo, the print shows that absolute path instead.

Every figure in that block is measured. If the CSVs are missing the step raises rather
than falling back — a silent fallback here would make the entire provenance claim
false while everything downstream kept working.

---

## When the raw data changes, everything downstream is stale

The chain is one-directional, and every hop is a file on disk:

```
  data/instacart_raw/*.csv
        │  build_real_baskets.py
        ▼
  real_brand_orders / real_users / real_brand_skus.parquet  + real_layer_manifest.json
        │  generate_cpg_data.py          ← verifies the manifest against the source
        ▼
  households / transactions / exposures / dma_week_*.parquet + provenance.json
        │  models/feature_store.py
        ▼
  feature_store_dma_week.parquet
        │  run_pipeline.py               ← fit cache keyed on a feature-store hash
        ▼
  MMM fits → measurement_marts.json → app, agent, one-pager
```

**Update the CSVs and every box below them is stale.** Re-run steps 1, 2, 3 and 6 in
order. Nothing is salvageable halfway: the panel is built on the extract, the feature
store on the panel, the fits on the feature store.

Two guards enforce this, and they were added because only one of the four hops used to
detect it:

- **`generate_cpg_data.py` re-hashes the source on every run** (713MB in ~0.5s) and
  compares it to `real_layer_manifest.json`. A changed CSV, or a changed brand
  definition — the aisle list, SKU share or seed in `build_real_baskets.py` — raises
  and names what moved. Without it, updating the CSVs and forgetting the extractor
  would build a new panel on an old extract, with every `REAL` label in
  `provenance.json` still printing and nothing anywhere disagreeing.
- **`run_pipeline.py` keys its fit cache on a fingerprint of the feature store**, so a
  changed panel forces a refit rather than serving a 14.5-hour fit of different data.

`provenance.json` records the source fingerprint and the brand definition the panel was
built from, so the "REAL" claim is checkable against the bytes on disk rather than
taken on trust.

To check staleness without rebuilding anything:

```bash
.venv/bin/python -c "
import sys; sys.path.insert(0,'.'); sys.path.insert(0,'data')
import json, build_real_baskets as B
from config import CFG
m = json.load(open('data/real_layer_manifest.json'))
cur = B.source_fingerprint(CFG.instacart_raw)['combined_sha256']
rec = m['source_fingerprint']['combined_sha256']
print('UP TO DATE' if cur == rec else f'STALE — extract {rec[:16]} vs source {cur[:16]}')"
```

---

## Step 2 — Generate the panel (25 s)

```bash
.venv/bin/python data/generate_cpg_data.py
```

Expected:

```
[1/7] Verifying the real layer against its source...
      source 65bced653b6fec51 · 1,004,015 real brand orders
[1/7] Latent demand and query volume...
[2/7] Real users and real order placement...
      145,343 real users · 862,576 real brand orders on calendar
[3/7] Arm assignment (matched on realised pretest revenue)...
[4/7] Media plan (endogenous search, geo-experiment overlay)...
[5/7] Transactions, exposures, panel...

Rows written: 16,743,174
  dma_week_media             28,080
  dma_week_outcomes           4,680
  households                145,343
  transactions            1,594,171
  exposures              15,000,000

  real orders (baseline) ...... 862,576
  media-driven (real baskets) . 731,595
  NTB share of transactions .... 6.5%
  media-driven transactions ... 45.9%
  panel households ............ 14,4xx (1040 exposures each)
  national spend/week ......... $44,172
  POS sales/week .............. $313,682
```

**What to check, and why each one matters:**

| Check | Expected | If it is wrong |
|---|---|---|
| real orders (baseline) | 862,576 | The real layer is not reaching the panel |
| POS sales/week | ~$314k | ≈$16M/yr brand — the scale everything else assumes |
| national spend/week | ~$44k | ≈14% of net sales; see the note in `config.py` on why not 8% |
| media-driven transactions | 45–47% | Media is driving too much or too little of the brand |

**The order of operations matters and the print order shows it.** Real orders are
placed *before* the media plan, because arms are matched on realised pretest revenue
and that does not exist until the orders are on the calendar. See step 4.

---

## Step 3 — Feature store (2 s)

```bash
.venv/bin/python models/feature_store.py
```

Expected:

```
feature store: 4,680 rows x 35 cols (30 DMAs x 156 weeks)
SQL columns not present locally: none
```

Both lines matter. The second one parses `sql/03_feature_store.sql` and checks that
every column the SQL promises exists locally — the SQL is the specification and this
file is the local executor, so a divergence is a bug in one of them.

The build fails rather than proceeding if the panel is not rectangular: Meridian reads
a missing DMA-week as a structural zero, not as missing data, and under-fits that
market silently.

**Running the SQL for real** (optional, needs a GCP project):

```bash
bq query --use_legacy_sql=false < sql/01_raw_schema.sql
bq query --use_legacy_sql=false < sql/02_identity_join.sql   # asserts match rate > 35%
bq query --use_legacy_sql=false < sql/03_feature_store.sql   # asserts rectangularity
```

---

## Step 4 — Geo experiment (25 s)

Run this **before** the MMM. Its posterior becomes the model's prior, which is the
whole architecture in one sentence.

```bash
.venv/bin/python models/geo_experiment.py
```

Expected:

```
Matched-market quality
  search_lift    pretest r=0.9xx | placebo lift ... clean
  youtube_lift   pretest r=0.905 | placebo lift -1.25% (p=0.19) clean

Power
  search_lift    MDE 2.07% of baseline (10 markets, 34 weeks)
  youtube_lift   MDE 2.08% of baseline (10 markets, 34 weeks)

Readout
  search_lift    mROAS 0.87 [0.07, 1.47] | true 0.30 | RECOVERED
                 TBR p=0.0000 · DiD lift +0.020 (p=0.4300) · NTB iCPA $319.87
  youtube_lift   mROAS 1.49 [0.57, 2.16] | true 1.12 | RECOVERED
                 TBR p=0.0000 · DiD lift +0.056 (p=0.0219) · NTB iCPA $363.47
```

**Read the checks before the result.** Both placebos must come back `clean` — the
placebo runs the identical estimator on a pretest window where no treatment existed,
so an effect there means the design is broken and the readout below it is not worth
reading. Pretest correlation should be > 0.9.

**The interval is a market bootstrap, not the analytic TBR standard error**, and the
difference is roughly a factor of three. With ten markets an arm, the dominant
uncertainty is which ten markets you drew, not the week-to-week residual the closed
form prices. Both are reported (`marginal_iroas_se` vs `marginal_iroas_se_analytic`)
so the gap is visible.

This was not a theoretical concern. Matched on a latent demand index the estimate came
in a third below truth; matched on realised pretest revenue it came in above; and the
analytic interval called both of them precise. Only the bootstrap covers the truth.

**Read the MDE next to the estimate.** A null result from a test whose minimum
detectable effect is larger than the effect says nothing about the channel. NTB is
reported with its own significance for the same reason — new customers are ~6.5% of
purchases, and where the geo test cannot separate them from zero it says so and defers
to the clean room, which has 1.1M journeys instead of 20 markets.

---

---

## Step 5 — The MMM

This is the long pole. Before committing to a full run:

```bash
.venv/bin/python models/meridian_mmm.py          # ~40 s, 1 chain, 60 draws
```

That smoke test proves the plumbing and prints recovery against the planted truth. It
is **not** a result — a single chain cannot produce an r-hat, and the posterior has not
mixed.

**The `knots` setting is the most consequential line in the file**, and it was chosen
by recovery — then **re-chosen when the data changed**. These are the numbers from the
real-basket panel:

| knots | mean abs iROAS error | rank corr | CI90 coverage | national R² |
|---|---|---|---|---|
| 20 | 2.678 | −0.09 | 0.33 | 0.982 |
| 40 | 1.152 | −0.09 | 0.83 | 0.984 |
| **60** | **1.142** | **+0.43** | **0.83** | 0.986 |
| 104 | 1.283 | −0.31 | 0.83 | 0.990 |
| 156 | 1.521 | −0.31 | 0.67 | 0.993 |

**60 is the only setting that recovers a positive ranking.** Too few knots and the
time-varying baseline cannot track demand, so media absorbs the seasonality and every
iROAS inflates. Too many and the baseline absorbs the media effect instead.

Two things in that table are worth more than the choice itself:

**R² rises as recovery gets worse.** It reaches 0.993 at the setting with the worst
ranking. Fit quality is not just uninformative here — it points the wrong way. This is
the sharpest available argument for why an MMM needs a harness with a known answer, or
an experiment, or both.

**The optimum moved when the data did.** 104 was correct against the smooth generated
baseline this project started with. Once the baseline became real Instacart orders —
lumpy, with genuine week-to-week variance — the same setting ranked channels backwards
at rank −0.31. A hyperparameter tuned on one dataset is not a constant.

To reproduce the sweep:

To reproduce the sweep:

```bash
.venv/bin/python -c "
import sys, warnings; sys.path.insert(0,'.'); warnings.filterwarnings('ignore')
import pandas as pd; from config import CFG; import models.meridian_mmm as MM
fs = pd.read_parquet(CFG.data_dir/'feature_store_dma_week.parquet')
for k in (20, 40, 60, 104, 156):
    r,_ = MM.fit(fs, tag=f'k{k}', use_gqv=True, knots=k, quick=True)
    rec = r['recovery']
    print(k, round(rec['mean_abs_iroas_error'],3), rec['rank_correlation'],
          rec['ci90_coverage'])"
```

Roughly 50 seconds a fit in `quick` mode, so about four minutes for the sweep.

### Sampling, and how it was set

Every increase below was forced by a diagnostic rather than chosen up front:

| Configuration | max r-hat | Verdict |
|---|---|---|
| 2 chains, 250 warm-up, knots 104 | 1.51 / 1.50 | Unmixed. Summaries would be arithmetic on noise |
| 2 chains, 500 warm-up, knots 60 | 1.214 | Better, still above the 1.1 gate |
| 4 chains, 800 warm-up, knots 60 | see step 6 | Current setting |

Four chains rather than two is not only about mixing: r-hat estimated from two chains
is itself noisy, and four makes a failure to converge unambiguous instead of
borderline.

---

---

## Step 6 — Full pipeline

```bash
.venv/bin/python run_pipeline.py
```

**Budget 15+ hours of wall clock.** Not a typo, and step 4's readout explains most of
it: the naive and controlled fits take ~18 minutes each, and the calibrated fit takes
**14.5 hours**. An informative marginal-ROI prior pulls the posterior into a ridge — the
sampler trades a channel's saturation against its coefficient to satisfy both the prior
on the marginal and the data on the average — and NUTS walks that ridge in very small
steps. Converged fits are cached in `outputs/_fit_<tag>_<datahash>.json`, keyed on a
fingerprint of the feature store, so a re-run after an unrelated failure does not repeat
them.

While iterating on anything downstream of the model:

```bash
.venv/bin/python run_pipeline.py --quick     # ~4 min, NOT a result
```

One chain, 60 draws. It exists so the app, the agent and the one-pager can be tested
without waiting overnight. Every number it produces is unconverged, and the marts record
the r-hat so nothing can quote it as a result.

Expected output of a full run:

```
[1/6] Feature store...
      4,680 DMA-weeks x 35 columns
[2/6] Phase 3 — geo experiment (runs first: its posterior is the MMM prior)...
      search_lift    mROAS 0.87 +/- 0.44 (TBR p=0.0000)
      youtube_lift   mROAS 1.49 +/- 0.48 (TBR p=0.0000)
[3/6] Phase 2 — Meridian, three fits (data e296ace1d9)...
      fitting naive...
        mean|err| 1.051 | rank +0.49 | cover 83% | r-hat 1.034 | 1050s
      fitting controlled...
        mean|err| 1.040 | rank +0.49 | cover 83% | r-hat 1.038 | 1090s
      fitting calibrated...
        mean|err| 1.414 | rank -0.20 | cover 83% | r-hat 1.067 | 52150s
[4/6] Phase 5 — budget optimiser on the calibrated posterior...
      +$917,964/yr at flat budget
[5/6] Phase 4 — clean room + unit economics...
      phantom credit under last touch: 54.8%
[6/6] Forecast + marts...

Wrote outputs/measurement_marts.json (37 KB) in 54661s
```

### Acceptance checks

```bash
.venv/bin/python -c "
import json; m=json.load(open('outputs/measurement_marts.json'))
h=m['triangulation']['headline']
for k,v in h['recovery'].items():
    d=m['phase2_mmm'][k]['diagnostics']
    print(f\"{k:12s} err {v['mean_abs_iroas_error']:.3f} rank {v['rank_correlation']:+.2f} \"
          f\"cov {v['ci90_coverage']:.2f} r-hat {d['max_rhat']:.3f}\")
print('GQV worth on search:', h['gqv_control_worth_on_search'])
print('calibration changed error by:', h['calibration_improved_mean_error_by'])"
```

| Check | Expected | Meaning if it fails |
|---|---|---|
| `max_rhat` < 1.1, all three fits | 1.034 / 1.038 / 1.067 | Chains have not mixed; every posterior summary is arithmetic on noise |
| `ci90_coverage` | 0.83 (5 of 6 channels) | Intervals are overconfident — small errors with bad coverage will mislead |
| `rank_correlation`, naive and controlled | +0.49 | The model is ordering channels backwards; re-run the knots sweep in step 5 |
| `gqv_control_worth_on_search` | +0.098 | Small and correctly signed. See README finding 2 |
| `calibration_improved_mean_error_by` | **−0.374** | Negative. Calibration made recovery worse — this is expected, see README finding 6 |

**Two of these are supposed to look bad, and that is the point.** The calibrated fit
converges and still recovers worse than the uncalibrated one, because
`media_prior_type="mroi"` is global: putting two experimentally-measured channels on a
marginal-ROI prior forces the other four onto the same family, where they are less
constrained than under Meridian's default. The damage lands entirely on the untested
channels — display banner goes from 1.58 to 3.25 against a true 0.85.

**The scenario planner reads the `controlled` fit**, not the calibrated one. If you
change that, change it because a diagnostic told you to.

---

## Step 7 — Clean room and unit economics (30 s each)

Both run inside the pipeline; run them standalone while iterating.

```bash
.venv/bin/python models/clean_room.py
.venv/bin/python models/unit_economics.py
```

Expected (clean room):

```
panel: 1,101,090 journeys (118,897 converting), 27.7 touches on a converting journey
truth: 71,113 of 157,254 conversions were media-caused (45.2%)

model                  assigned   phantom   rank   search  youtube
last_touch              157,254    54.8%   0.77    1.73x    2.01x
first_touch             157,254    54.8%   0.89    1.54x    4.69x
linear                  157,254    54.8%   0.77    1.70x    3.33x
position_40_20_40       157,254    54.8%   0.77    1.65x    3.34x
markov_removal          157,254    54.8%   0.77    1.86x    2.23x

privacy: 448 of 931 paths suppressed (8.0% of conversions withheld)
```

**The column that matters is `phantom`.** Every model assigns all 157,254 conversions
to media; 45.2% of them were media-caused. The models disagree with each other by up
to 2.7x on individual channels (YouTube reads 2.01x under last touch and 4.69x under
first touch) while sharing an identical 54.8% error that choosing between them cannot
fix.

If `privacy` reports suppression above ~50% of conversions, the path definition has
regressed — reported paths must be deduped on consecutive repeats and truncated to the
last four touches before the k>=50 floor is applied.

Expected (unit economics):

```
cohorts: 62,426 measured, 24,856 excluded as censored (< 52 weeks of history)

channel               acquired   LTV 52w      CAC  LTV:CAC   payback
youtube                  5,330 $   66.11 $ 111.90    0.59x    48.4mo
search                  10,284 $   37.68 $  68.29    0.55x    51.8mo
shopping                 5,808 $   40.55 $  50.52    0.80x    35.6mo
sponsored_products      15,425 $   33.91 $  23.49    1.44x    19.8mo
display_banner           1,579 $   47.50 $  63.95    0.74x    38.5mo
shoppable_video          5,497 $   53.72 $  31.38    1.71x    16.7mo
```

Note the spread that matters strategically: YouTube acquires customers worth **$66.11**
over 52 weeks against **$33.91** for Sponsored Products — nearly double — while
Sponsored Products acquires them at a fifth of the cost. Neither channel is simply
better; they do different jobs, and a single blended CAC would hide both facts.

The censored exclusion is not optional. Including cohorts with a partial window drags
every recent channel's LTV down and makes whatever the brand did most recently look
worst.

---

## Step 8 — The agent (2 s)

```bash
.venv/bin/python agent/measurement_agent.py
```

Runs six demo questions, including one that must be refused:

```
Q: Shift 60% of search into youtube
[REFUSED] tool=None
A move of 60% is outside the ±30% envelope the optimiser is bounded to. …
```

The refusal is enforced in Python before the model is called. Set `GOOGLE_API_KEY` to
have Gemini rewrite the grounded text; the guardrails do not change either way, which
is the point — a rule that only holds when the model cooperates is not a rule.

---

## Step 9 — The app

```bash
.venv/bin/streamlit run app/streamlit_app.py
```

Five sections behind a segmented rail, with the measurement lead at the foot of each
one. Everything is read from `outputs/measurement_marts.json`; nothing in the app fits
a model or recomputes a figure.

**Acceptance:** move a slider past ±30% on any channel and the value figures are
withheld with an explanation rather than extrapolated. Move back inside and they
return.

---

## Step 10 — The executive brief (HTML + PDF)

```bash
.venv/bin/python docs/build_one_pager.py
```

Expected:

```
Wrote docs/one_pager.html (9 KB)
Wrote docs/one_pager.pdf (9 KB)
```

Both files come from one `compose()` pass over the marts in `app/brief.py`, so they
cannot disagree with each other or with the dashboard. The PDF is built natively with
reportlab — two pages, A4, with a page footer naming the artefact it was generated
from — rather than by printing the HTML, which would depend on whose browser and which
print settings.

**The app serves the same PDF from a sidebar button**, generated on the fly from the
marts it has loaded and cached on their timestamp, so a visitor downloads a brief that
matches the page they are looking at.

**Acceptance:** open `docs/one_pager.pdf`. The KPI row, the bolded MMM +GQV column, the
recommendation callout with its moves table on the same page, and four flag boxes.

---

## Step 11 — Deploy to Cloud Run

Project **`media-investment-507417`**, region `us-central1`, service
`cpg-measurement-engine`.

### What ships, and what does not

The container serves a certified result; it does not compute one. It carries `config.py`,
`app/`, `agent/` and the **38KB** `outputs/measurement_marts.json` — nothing else. The
build context is **~120KB across 8 files**:

| Excluded | Size | Why |
|---|---|---|
| `data/` | 778 MB | The source and the panel are build-time inputs with no runtime role |
| `.venv/` | 2.4 GB | — |
| `models/`, `run_pipeline.py`, `sql/` | — | The modelling layer cannot run in this image and is not asked to |
| `outputs/_fit_*.json` | — | Cached MCMC, one of it 14.5 hours, none of it needed to serve a finished result |
| `requirements.txt` | — | Superseded by `requirements-app.txt`, which omits Meridian and TensorFlow (~600MB) |

If the image ever fails at startup with an import error pointing into `models/`, that is
the signal that a serving module has grown a dependency on the modelling layer. Fix the
import; do not add the package.

### One-time project setup

```bash
gcloud auth login
```

```bash
gcloud config set project media-investment-507417
```

```bash
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
```

### Refresh the artefact before you build

The marts are baked into the image, so a stale `outputs/measurement_marts.json` produces
a stale deployment that looks perfectly healthy. Confirm what you are about to ship:

```bash
.venv/bin/python -c "import json; m=json.load(open('outputs/measurement_marts.json')); print('certified', m['generated_at'][:16], '| plan fit', m.get('plan_fit'), '| r-hat', {k: round(v['diagnostics']['max_rhat'],3) for k,v in m['phase2_mmm'].items()})"
```

Re-run `run_pipeline.py` first if that date is older than your last data or model change.

### Deploy

```bash
gcloud run deploy cpg-measurement-engine --source . --region us-central1 --allow-unauthenticated --min-instances=0 --memory=1Gi --cpu=1 --port=8080
```

Or, for a build and deploy pinned in one reproducible config:

```bash
gcloud builds submit --config cloudbuild.yaml --substitutions=_PROJECT=media-investment-507417
```

### Verify

```bash
SERVICE_URL=$(gcloud run services describe cpg-measurement-engine --region us-central1 --format='value(status.url)') && curl -s -o /dev/null -w "health -> HTTP %{http_code}\n" "$SERVICE_URL/_stcore/health" && echo "$SERVICE_URL"
```

Expected `HTTP 200`. Then open the URL and check all five sections render and the
sidebar shows `key_off` — see the next section for why that is the correct state.

### The Gemini key: leave it unset

**Do not set `GOOGLE_API_KEY` on a public deployment.** Every visitor would spend your
quota, and a portfolio link travels further than you expect. The app is complete without
one: every figure, citation, interval and guardrail is identical, and the sidebar invites
a visitor to paste their own key, which stays in their browser session.

If you do want a key on a private deployment, put it in Secret Manager rather than an
environment variable on the revision — `--set-env-vars` values are visible to anyone with
`run.services.get`:

```bash
echo -n "YOUR_KEY" | gcloud secrets create gemini-api-key --data-file=- --project media-investment-507417
```

```bash
gcloud run services update cpg-measurement-engine --region us-central1 --update-secrets=GOOGLE_API_KEY=gemini-api-key:latest
```

Then drop `--allow-unauthenticated` and gate access with IAM.

### Cost

Scales to zero between visits. `--min-instances=0` is what makes an idle portfolio demo
free; setting it to 1 to avoid a cold start is the one change that turns this into a
standing monthly charge.

### Two failure modes already handled in the image

- **`$PORT`** — Cloud Run injects it and expects the container to listen there.
  Hardcoding 8501 is the top cause of an unhealthy revision.
- **CORS/XSRF** — Streamlit's defaults reject their own websocket upgrade behind Cloud
  Run's TLS proxy, which presents as a blank page rather than an error.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `No module named 'tensorflow'` on 3.13 | No arm64 wheels for 3.13 | Rebuild the venv on 3.11 |
| Meridian: *"controls do not vary across geos"* | A national-only control (e.g. `is_holiday`) is collinear with the time knots | Drop it; the knots already absorb national seasonality |
| `max_rhat` is `nan` | Single chain — r-hat needs ≥2 | You ran `--quick`; that is expected |
| All iROAS estimates inflated ~2× | Baseline too rigid, media absorbing seasonality | Raise `knots` (see step 4) |
| Geo placebo not `clean` | Arms are not matched | Check the snake-draft assignment in `_media_plan` |
| Path suppression > 50% | Verbatim paths being reported | Dedupe consecutive repeats, truncate to last 4 |
| App tables render as thin slivers | `st.dataframe` built inside a hidden `st.tabs` container | Already fixed — the app renders one section at a time behind a segmented control |
| Cloud Run revision unhealthy | Container not listening on `$PORT` | The Dockerfile already uses it; check nothing overrode `--server.port` |
| Deployed page loads blank | Streamlit's CORS/XSRF rejecting its own websocket behind the TLS proxy | Both are disabled in the Dockerfile's CMD; check it survived an edit |
| Deployed app shows old numbers | `outputs/measurement_marts.json` was stale at build time | Re-run `run_pipeline.py`, confirm `generated_at`, redeploy — the marts are baked into the image |
| `ImportError` for scipy/meridian at startup | A serving module grew a dependency on `models/` | Fix the import. Do not add the package to `requirements-app.txt` |
