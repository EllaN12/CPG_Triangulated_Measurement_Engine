# RUNBOOK

## Operational Execution Pipeline & Acceptance Gates

Every step names its purpose, the exact command, and the gate that must pass before
the next step is worth running. Every figure quoted came from an actual run on this
machine; values that depend on MCMC sampling are marked **±** and will differ slightly.

```
  data/instacart_raw/*.csv
        │  Step 1   build_real_baskets.py
        ▼
  real_*.parquet + real_layer_manifest.json
        │  Step 2   generate_cpg_data.py        ← verifies the manifest against the source
        ▼
  panel parquet + provenance.json
        │  Step 3   models/feature_store.py
        ▼
  feature_store_dma_week.parquet
        │  Step 4   models/geo_experiment.py     (also runs inside Step 5)
        │  Step 5   run_pipeline.py              ← fit cache keyed on a feature-store hash
        ▼
  outputs/measurement_marts.json  →  Steps 6–9: clean room, agent, app, brief, deploy
```

**Update the raw CSVs and every box below them is stale.** Re-run Steps 1, 2, 3 and 5
in order. Two guards enforce this: Step 2 re-hashes the 713MB source (~0.5s) and refuses
to build on an extract that no longer matches it; Step 5 keys its fit cache on a
fingerprint of the feature store.

Total wall time from a clean clone: ~30 minutes of setup, extraction and generation,
plus **15+ hours of MCMC** — of which 14.5 hours is the calibrated fit alone (Step 5
explains why). `run_pipeline.py --quick` produces a complete end-to-end artefact in
about four minutes for wiring up anything downstream; it is not a result.

---

### Step 0: Environment
* **Purpose**: Python **3.11** with Google Meridian. Not 3.12, not 3.13 — Meridian requires ≥3.11 and TensorFlow publishes no 3.13 wheels for macOS arm64. This is the single most common way to lose an hour on this repo.
* **Execution**:
  ```bash
  python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
  ```
  `google-meridian` pulls TensorFlow, TensorFlow Probability, JAX and Keras (~600MB). Run it in the background.
* **Validation Gate**:
  ```bash
  .venv/bin/python -c "import meridian, tensorflow as tf; print('meridian', meridian.__version__, '| tf', tf.__version__)"
  ```
  Expected `meridian 2.0.0 | tf 2.21.0`.

---

### Step 1: Real Basket Extraction
* **Purpose**: Ingests the real Instacart transaction log to form the baseline purchase layer — **1,004,015 real orders** containing one of **967 real brand SKUs**, from **145,343 real users**. Brand units, basket size, reorder flags and inter-order gaps are measured, not generated. Writes a manifest pinning the SHA-256 of every source file read and the brand definition applied.
* **Execution**:
  ```bash
  .venv/bin/python data/build_real_baskets.py
  ```
  The source is `data/instacart_raw/` (six CSVs, 713MB, git-ignored — download from the Instacart Online Grocery Shopping Dataset 2017 on Kaggle). `$INSTACART_RAW` overrides the location. **There is deliberately no fallback to another directory**: a silent switch to a different copy would leave every `REAL` claim downstream printing while it quietly stopped being true.
* **Validation Gate**:
  ```
        source: …/data/instacart_raw
        fingerprint: 65bced653b6fec51
  [1/5] Products and the brand SKU set...
        category 2,764 SKUs -> brand 967 SKUs across 6 aisles
  [3/5] Basket aggregates per order...
        1,004,015 real orders contain at least one brand SKU

    real_brand_orders.parquet   1,004,015 real brand orders
    real_users.parquet            145,343 real users who buy the brand
    real_brand_skus.parquet           967 real brand SKUs
    real_layer_manifest.json          source fingerprint + brand definition

    brand units per order ..... 1.42
    gap between brand orders .. 19.1 days
  ```
  Confirm `real_brand_orders.parquet` holds **exactly 1,004,015** rows and the manifest was written. A missing source file raises by name rather than substituting.

---

### Step 2: Panel Generation
* **Purpose**: Places the real orders on a calendar, assigns markets, matches geo-test arms on realised pretest revenue, and adds what Instacart cannot provide — media, response, syndicated POS. Media-incremental orders draw a real basket from the same log, so only their *occurrence* is planted. Verifies the real layer against its source first.
* **Execution**:
  ```bash
  .venv/bin/python data/generate_cpg_data.py
  ```
* **Validation Gate**:
  ```
  [1/7] Verifying the real layer against its source...
        source 65bced653b6fec51 · 1,004,015 real brand orders
  [2/7] Real users and real order placement...
        145,343 real users · 862,576 real brand orders on calendar
  [3/7] Arm assignment (matched on realised pretest revenue)...

  Rows written: 16,743,174
    transactions            1,594,171
    exposures              15,000,000

    real orders (baseline) ...... 862,576
    media-driven (real baskets) . 731,595
    NTB share of transactions .... 6.5%
    media-driven transactions ... 45.9%
    national spend/week ......... $44,172
    POS sales/week .............. $313,682
  ```
  | Check | Expected | If it fails |
  |---|---|---|
  | real orders (baseline) | 862,576 | The real layer is not reaching the panel |
  | POS sales/week | ~$314k | ≈$16M/yr brand — the scale everything downstream assumes |
  | national spend/week | ~$44k | ≈14% of net sales, set by the power analysis (see `config.py`) |
  | media-driven transactions | 45–47% | Media is driving too much or too little of the brand |

  If the source has changed since Step 1, this step **raises and names the file that moved**. Re-run Step 1. The same happens if the brand definition in `build_real_baskets.py` has been edited.

---

### Step 3: Feature Store & Rectangularity Verification
* **Purpose**: Generates the **4,680-row** DMA-week feature matrix (30 DMAs × 156 weeks) Meridian consumes — media pivoted to columns, GQV as the control, conversions aggregated from the 1P log. The SQL in `sql/03_feature_store.sql` is the specification; this file is the local executor, and it parses the SQL to check the column contract.
* **Execution**:
  ```bash
  .venv/bin/python models/feature_store.py
  ```
* **Validation Gate**:
  ```
  feature store: 4,680 rows x 35 cols (30 DMAs x 156 weeks)
  SQL columns not present locally: none
  ```
  Both lines matter. Confirm **zero missing DMA-weeks**: Meridian interprets a non-rectangular panel as structural zeros rather than missing data and under-fits that market silently. The build fails rather than proceeding if the panel is not rectangular.

---

### Step 4: Geo-Experiment Readout
* **Purpose**: Runs a **three-arm matched-market test** — 10 control DMAs, 10 with Search scaled 2.5×, 10 with YouTube scaled 2.5× — for 26 weeks with an 8-week post-period. Time-Based Regression is the primary estimator, DiD with market-clustered errors the cross-check, and the reported interval is a **market-level bootstrap**. Its marginal iROAS posteriors become the calibrated MMM's priors.

  Three arms, not two: a single arm lifting both channels identifies their *combined* effect only, and splitting that into two per-channel priors would launder an unidentified quantity into two facts.
* **Execution**:
  ```bash
  .venv/bin/python models/geo_experiment.py
  ```
* **Validation Gate**:
  ```
  Matched-market quality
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
  **Read the checks before the result.** Both placebos must be `clean` ($p > 0.10$) — the placebo runs the identical estimator on a pretest window where no treatment existed, and an effect there means the design is broken. Pretest correlation should exceed 0.9. Then confirm both arms show `RECOVERED`.

  The interval is roughly **3× the analytic TBR standard error** (`marginal_iroas_se` vs `marginal_iroas_se_analytic`, both in the output). With ten markets an arm the dominant uncertainty is which ten you drew, not the weekly residual the closed form prices. Matched on a latent index the estimate came in a third low; matched on realised pretest revenue it came in high; the analytic interval called both precise. Only the bootstrap covers the truth.

  Read the MDE next to the estimate: a null result inside that band says the test was too small, not that the channel does not work.

---

### Step 5: Model Fitting & Acceptance Benchmarks
* **Purpose**: Fits Google Meridian three ways — naive (no control), controlled (GQV), calibrated (GQV + experiment prior) — on the geo-hierarchical panel, scores each against the planted truth, runs Meridian's budget optimiser on the nominated fit, then executes the clean room, unit economics and forecast, and writes the single certified artefact.
* **Execution**:
  ```bash
  .venv/bin/python run_pipeline.py
  ```
  **Budget 15+ hours.** The naive and controlled fits take ~18 minutes each; the calibrated fit takes **14.5 hours**, because an informative marginal-ROI prior pulls the posterior into a ridge NUTS can only walk in very small steps. Converged fits are cached in `outputs/_fit_<tag>_<datahash>.json`, so a re-run after an unrelated failure does not repeat them.

  ```bash
  .venv/bin/python run_pipeline.py --quick     # ~4 min, NOT a result
  ```
  One chain, 60 draws, for testing anything downstream. The marts record the unconverged $\hat{r}$ so nothing can quote it as a result.

* **Validation Gate**:
  ```
  [3/6] Phase 2 — Meridian, three fits (data e296ace1d9, plan fit controlled)...
        fitting naive...
          mean|err| 1.051 | rank +0.49 | cover 83% | r-hat 1.034 | 1050s
        fitting controlled...
          mean|err| 1.040 | rank +0.49 | cover 83% | r-hat 1.038 | 1544s
        fitting calibrated...
          mean|err| 1.414 | rank -0.20 | cover 83% | r-hat 1.067 | 52150s
  [4/6] Phase 5 — budget optimiser on the controlled posterior...
        +$993,835/yr at flat budget
  [5/6] Phase 4 — clean room + unit economics...
        phantom credit under last touch: 54.8%

  Wrote outputs/measurement_marts.json
  ```

#### Executive Audit Benchmarks (`outputs/measurement_marts.json`)

```bash
.venv/bin/python -c "
import json; m=json.load(open('outputs/measurement_marts.json'))
h=m['triangulation']['headline']
for k,v in h['recovery'].items():
    d=m['phase2_mmm'][k]['diagnostics']
    print(f\"{k:12s} err {v['mean_abs_iroas_error']:.3f} rank {v['rank_correlation']:+.2f} cov {v['ci90_coverage']:.2f} r-hat {d['max_rhat']:.3f}\")
print('plan fit:', m['plan_fit'], '| GQV worth on search:', h['gqv_control_worth_on_search'],
      '| calibration changed error by:', h['calibration_improved_mean_error_by'],
      '| phantom credit:', h['phantom_credit_last_touch'])"
```

| Metric / Check | Required Threshold | Operational / Technical Significance |
| :--- | :---: | :--- |
| **Max Gelman-Rubin ($\hat{r}$), all three fits** | **< 1.10** | Chains have mixed. At or above 1.10 every posterior summary is arithmetic on noise. Actual: 1.034 / 1.038 / 1.067. |
| **Baseline knot density** | **60** | Optimal trade-off: enough flexibility to absorb baseline demand, not so much that the intercept cannibalises media variance. Re-chosen by recovery when the baseline became real data — see the sweep below. |
| **Rank correlation, naive and controlled** | **+0.49** | The model orders channel productivity correctly. Negative means backwards; re-run the knots sweep. |
| **CI90 coverage** | **0.83** (5 of 6) | Intervals contain the truth for five channels. Small errors with poor coverage would be overconfident and mislead the first time they are wrong. |
| **GQV control worth on Search** | **+0.098** | Small and correctly signed. Most of what looked like endogeneity bias in earlier versions was baseline misspecification — see README finding 2. |
| **Calibration changed mean error by** | **−0.374** | **Negative, and expected.** `media_prior_type="mroi"` is global, so calibrating two geo-tested channels drags the four untested ones onto a weaker prior family. Display banner goes 1.58 → 3.25 against a true 0.85. See README finding 6. |
| **Plan fit** | **`controlled`** | The optimiser, forecast, app and brief all read this fit, not the calibrated one. If you change it, change it because a diagnostic told you to. |
| **Phantom credit share, last touch** | **54.8%** | The share of credit every attribution model assigns to media for conversions media did **not** cause. It is a measure of how wrong attribution is, not how accurate the clean room is; 45.2% of conversions were media-caused and every model assigns 100%. |

**Two of these are supposed to look bad, and that is the point.** The calibrated fit converges and still recovers worse than the uncalibrated one; the attribution models are all wrong by the same 55%. Both are findings, not failures.

#### How the knot density was set

Chosen by iROAS recovery on the real-basket panel, `quick` mode, ~50s a fit:

| knots | mean abs error | rank corr | coverage | R² |
|---|---|---|---|---|
| 20 | 2.678 | −0.09 | 0.33 | 0.982 |
| 40 | 1.152 | −0.09 | 0.83 | 0.984 |
| **60** | **1.142** | **+0.43** | **0.83** | 0.986 |
| 104 | 1.283 | −0.31 | 0.83 | 0.990 |
| 156 | 1.521 | −0.31 | 0.67 | 0.993 |

**R² rises as recovery gets worse.** Fit quality is not just uninformative here — it points the wrong way. 104 was correct against the smooth generated baseline this project started with; once the baseline became real Instacart orders, the same setting ranked channels backwards. A hyperparameter tuned on one dataset is not a constant.

#### How the sampling was set

| Configuration | max $\hat{r}$ | Verdict |
|---|---|---|
| 2 chains, 250 warm-up, knots 104 | 1.51 / 1.50 | Unmixed |
| 2 chains, 500 warm-up, knots 60 | 1.21 | Better, still above the gate |
| **4 chains, 800 warm-up, knots 60** | **1.034 / 1.038 / 1.067** | Current setting |

Four chains rather than two is not only about mixing: $\hat{r}$ estimated from two chains is itself noisy, and four makes a failure to converge unambiguous instead of borderline.

---

### Step 6: Clean Room & Unit Economics
* **Purpose**: Reconstructs 14-day journeys from 15M exposures on the measurement panel, runs five attribution models over them, and scores every one against the per-conversion causal label the generator recorded. Then measures 52-week LTV and CAC by acquisition channel on mature cohorts. Both run inside Step 5; run standalone while iterating.
* **Execution**:
  ```bash
  .venv/bin/python models/clean_room.py
  ```
  ```bash
  .venv/bin/python models/unit_economics.py
  ```
* **Validation Gate**:
  ```
  panel: 1,101,090 journeys (118,897 converting), 27.7 touches on a converting journey
  truth: 71,113 of 157,254 conversions were media-caused (45.2%)

  model                  assigned   phantom   rank   search  youtube
  last_touch              157,254    54.8%   0.77    1.73x    2.01x
  first_touch             157,254    54.8%   0.89    1.54x    4.69x
  markov_removal          157,254    54.8%   0.77    1.86x    2.23x

  privacy: 448 of 931 paths suppressed (8.0% of conversions withheld)
  ```
  Every model assigns all 157,254 conversions to media; 45.2% were media-caused. Privacy suppression above ~50% of conversions means the path definition has regressed — paths must be deduped on consecutive repeats and truncated to the last four touches before the k≥50 floor applies.

  ```
  cohorts: 62,426 measured, 24,856 excluded as censored (< 52 weeks of history)

  channel               acquired   LTV 52w      CAC  LTV:CAC   payback
  youtube                  5,330 $   66.11 $ 111.90    0.59x    48.4mo
  sponsored_products      15,425 $   33.91 $  23.49    1.44x    19.8mo
  shoppable_video          5,497 $   53.72 $  31.38    1.71x    16.7mo
  ```
  The censored exclusion is not optional: partial windows drag down whatever the brand did most recently.

---

### Step 7: Measurement Agent
* **Purpose**: A grounded RAG agent over the marts with three policy rules enforced in Python before any model is called — the reallocation envelope, calibration disclosure, and attribution-is-not-incrementality. Gemini rephrases when a key is present; the guardrails do not depend on it.
* **Execution**:
  ```bash
  .venv/bin/python agent/evaluate.py
  ```
* **Validation Gate**: `13/13 passed · refusal rate 15%`. Thirteen cases across five axes — routing, grounding, refusal, disclosure, numeric grounding. Every number in an answer must trace to a mart key at some formatting. One case must be **refused**: `Shift 60% of search into youtube` → `R1_ENVELOPE`.

---

### Step 8: Scenario Planner
* **Purpose**: Five sections behind a segmented rail, the agent at the foot of each, every figure read from the marts. Nothing in the app fits a model or recomputes a number.
* **Execution**:
  ```bash
  .venv/bin/streamlit run app/streamlit_app.py
  ```
* **Validation Gate**: Header reads `Meridian controlled fit`. Move a slider past ±30% on any channel — value figures are withheld with an explanation rather than extrapolated, and return when you move back. The sidebar shows `key_off` with no Gemini key; the app is complete without one.

---

### Step 9: Executive Brief (HTML + PDF)
* **Purpose**: A two-page brief from one `compose()` pass over the marts, rendered as HTML and as a native PDF. The app serves the same PDF from a sidebar button, so a visitor downloads a document that matches the page.
* **Execution**:
  ```bash
  .venv/bin/python docs/build_one_pager.py
  ```
* **Validation Gate**: `Wrote docs/one_pager.html (9 KB)` and `Wrote docs/one_pager.pdf (9 KB)`. Open the PDF: KPI row, the bolded **MMM +GQV** column, the recommendation callout with its moves table on the same page, four flag boxes.

---

### Step 10: Cloud Run Deployment
* **Purpose**: Ships `config.py`, `app/`, `agent/` and the 38KB certified marts — nothing else. The container serves a certified result; it does not compute one. `requirements-app.txt` omits Meridian and TensorFlow (~600MB) because nothing in the image can use them. Build context is ~120KB across 8 files.
* **Execution** (project `media-investment-507417`):
  ```bash
  gcloud config set project media-investment-507417
  ```
  ```bash
  gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
  ```
  Confirm the marts you are about to bake in are current — a stale artefact deploys as a perfectly healthy-looking stale app:
  ```bash
  .venv/bin/python -c "import json; m=json.load(open('outputs/measurement_marts.json')); print('certified', m['generated_at'][:16], '| plan fit', m.get('plan_fit'), '| r-hat', {k: round(v['diagnostics']['max_rhat'],3) for k,v in m['phase2_mmm'].items()})"
  ```
  ```bash
  gcloud run deploy cpg-measurement-engine --source . --region us-central1 --allow-unauthenticated --min-instances=0 --memory=1Gi --cpu=1 --port=8080
  ```
* **Validation Gate**:
  ```bash
  SERVICE_URL=$(gcloud run services describe cpg-measurement-engine --region us-central1 --format='value(status.url)') && curl -s -o /dev/null -w "health -> HTTP %{http_code}\n" "$SERVICE_URL/_stcore/health" && echo "$SERVICE_URL"
  ```
  Expected `HTTP 200`. All five sections render; the sidebar shows `key_off`.

  **Leave `GOOGLE_API_KEY` unset on a public deployment.** Every visitor would spend your quota, and the app is complete without one — the sidebar invites visitors to paste their own. For a private deployment use Secret Manager, not `--set-env-vars` (readable by anyone with `run.services.get`), and drop `--allow-unauthenticated`. `--min-instances=0` is what keeps an idle demo free.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `No module named 'tensorflow'` on 3.13 | No arm64 wheels for 3.13 | Rebuild the venv on 3.11 |
| Step 2 raises *"source has changed since the real layer was extracted"* | The CSVs or the brand definition moved after Step 1 | Re-run Step 1, then 2, 3, 5 |
| Meridian: *"controls do not vary across geos"* | A national-only control is collinear with the time knots | Drop it; the knots already absorb national seasonality |
| $\hat{r}$ is `nan` | Single chain — $\hat{r}$ needs ≥2 | You ran `--quick`; expected |
| $\hat{r}$ > 1.10 on naive or controlled | Chains not mixing | Raise `mmm_burnin` in `config.py`; 800 on 4 chains is the tested setting |
| Rank correlation negative | Baseline absorbing media variance, or the reverse | Re-run the knots sweep in Step 5 |
| Geo placebo not `clean` | Arms are not matched | Check `_assign_arms` matches on realised pretest revenue |
| Path suppression > 50% | Verbatim paths being reported | Dedupe consecutive repeats, truncate to last 4 |
| App tables render as thin slivers | `st.dataframe` inside a hidden `st.tabs` container | Already fixed — one section renders at a time behind a segmented control |
| Cloud Run revision unhealthy | Container not listening on `$PORT` | The Dockerfile uses it; check nothing overrode `--server.port` |
| Deployed page loads blank | CORS/XSRF rejecting the websocket behind the TLS proxy | Both disabled in the Dockerfile CMD |
| Deployed app shows old numbers | Marts were stale at build time | Re-run Step 5, confirm `generated_at`, redeploy |
| `ImportError` for scipy/meridian at startup | A serving module grew a dependency on `models/` | Fix the import; do not add the package to `requirements-app.txt` |
