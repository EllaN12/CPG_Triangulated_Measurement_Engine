# CPG Triangulated Measurement Engine

**Unifying off-platform media and closed-loop retail media: a triangulated measurement
architecture (Google Ads × Instacart)**

Author: **Ella Ndalla** · Python · Google Meridian · BigQuery/ADH-ready · Streamlit

A Bayesian marketing mix model, a matched-market geo experiment, and clean-room path
analysis over the same media — built on **1,004,015 real Instacart orders** across 967
real brand SKUs, with media simulated and every estimator scored against a planted
ground truth.

The experiment's posterior is fed back as a Bayesian prior, as the architecture
intends. **It made recovery worse, for a reason worth knowing** — see finding 6.

> **Reading this as an interviewer?** [RUNBOOK.md](RUNBOOK.md) walks the whole thing
> step by step with the expected output of each command. The architecture is in
> [docs/architecture.md](docs/architecture.md). What is real and what is simulated is
> set out below and enforced in `data/provenance.json`.

---

## The problem

Modern measurement frameworks face structural failures across all single-method
approaches:

* **Multi-Touch Attribution (MTA) Identity Collapse**: Third-party cookie deprecation
  and privacy changes have dismantled the identity spine required for user-level
  pathing [1].
* **Marketing Mix Modeling (MMM) Granularity Limits**: While resilient to signal loss,
  traditional MMM cannot resolve weekly tactical decisions and struggles to unmix
  collinear channels that move together [1].
* **Retail Media Network (RMN) Over-attribution**: Closed-loop environments (e.g.,
  Instacart) serve ads and record baskets in the same system, making reported returns
  precise but structurally inflated—while leaving upper-funnel drivers (YouTube,
  Search) completely uncredited [1].

Because each methodology exhibits distinct, non-overlapping failure modes, true
incrementality cannot be solved by picking a single "best" model—it requires empirical
**triangulation** [2].

---

## What this repository does

| Phase | Question it answers | Method |
|---|---|---|
| **1** | What would the data actually look like? | 16.4M rows across four enterprise streams on a real Instacart basket backbone, BigQuery schema + ADH clean-room SQL |
| **2** | What is each channel worth on average? | Google Meridian — hierarchical geo Bayesian MMM, fitted three ways |
| **3** | What is the next dollar worth? | 3-arm matched-market geo test, TBR + DiD, market-bootstrap intervals, power analysis |
| **4** | Who was reached, and in what order? | Markov removal vs last/first/linear/position, k-anonymity enforced |
| **5** | What should we do about it? | Meridian's budget optimiser, 52-week LTV/CAC cohorts, forecast, planner + grounded agent, downloadable PDF brief |

---

## The findings

**1 · Every attribution model is wrong by the same 55%, and choosing between them does
not help.**

On 1.1M clean-room journeys, only **45.2%** of purchases were caused by media. Every
path model — last touch, first touch, linear, position-based, Markov removal — assigns
**100%** of conversions to a channel.

| Model | Credit assigned | Phantom share | Rank corr. vs truth | YouTube credit ratio |
|---|---|---|---|---|
| Last touch | 157,254 | 54.8% | 0.77 | 2.01x |
| First touch | 157,254 | 54.8% | 0.89 | 4.69x |
| Linear | 157,254 | 54.8% | 0.77 | 3.33x |
| Position 40/20/40 | 157,254 | 54.8% | 0.77 | 3.34x |
| Markov removal | 157,254 | 54.8% | 0.77 | 2.23x |

They disagree with each other by up to **2.7×** on a single channel while sharing an
identical 54.8% error. Picking the "best" one is choosing which way to be wrong.

**2 · Most of what looked like endogeneity bias was baseline misspecification.**

Paid search spend chases category demand, so the textbook worry is that a model which
cannot see demand will credit Search for it. Google Query Volume travels through the
feature store as the control for exactly that.

It is worth **−0.10 of iROAS on Search** — correctly signed, moving the estimate toward
truth, and small:

| Channel | MMM naive | MMM + GQV | Truth |
|---|---|---|---|
| Search | 1.68 [0.99, 2.63] | **1.58** [0.89, 2.52] | 1.35 |
| YouTube | 2.26 [1.87, 2.67] | 2.26 [1.88, 2.67] | 2.10 |
| Shoppable video | 2.72 [1.28, 4.34] | 2.76 [1.31, 4.34] | 1.90 |
| Sponsored products | 2.96 [1.14, 5.23] | 2.81 [0.96, 5.06] | 1.55 |
| Display banner | 1.56 [0.24, 5.13] | 1.58 [0.21, 5.18] | 0.85 |
| Shopping | 4.62 [2.78, 6.90] | 4.75 [2.87, 7.02] | 1.75 |

**That is the finding, and it is not the one this project set out to demonstrate.**
Earlier versions of the same specification — fitted against a smooth generated baseline
with a more flexible time-varying intercept — put Search at **5–6×** its true iROAS, and
the obvious story was endogeneity. Once the baseline became real Instacart orders and
the knot count was re-tuned, Search came in at 1.68 *before* any control was added. The
bias that looked like demand-following was mostly the baseline absorbing the wrong
variance.

The useful version of this for a client: **check your baseline specification before you
go hunting for instruments.** A control variable cannot rescue a misspecified baseline,
and it will appear to work if you only ever compare it against one.

Both fits converge cleanly — max r-hat 1.034 and 1.038, R² 0.986, rank correlation
+0.49, 90% intervals covering the truth for 5 of 6 channels.

**Shopping is the exception and is not recovered**: 4.6–4.8× against a true 1.75, with
the interval nowhere near it, at every knot setting tested. It is reported as a
limitation rather than tuned away.

**3 · The geo experiment recovers both channels — but only once the interval prices
the right uncertainty.**

2.5× spend in 10 matched markets over 26 weeks, measured over 34:

| Arm | Marginal iROAS | Bootstrap CI90 | TBR p | DiD cross-check | Truth | Recovered |
|---|---|---|---|---|---|---|
| YouTube | **1.49** | [0.57, 2.16] | 0.0000 | +5.6% (p=0.022) | 1.12 | yes |
| Search | **0.87** | [0.07, 1.47] | 0.0000 | +2.0% (p=0.430) | 0.30 | yes |

**The reported interval is a market bootstrap, and it is about three times the analytic
TBR standard error.** With ten markets an arm the dominant uncertainty is which ten you
drew, not the weekly residual the closed form prices. That is not a theoretical point:
matched on a latent demand index the estimate came in a third *below* truth, matched on
realised pretest revenue it came in *above* it, and the analytic interval called both
precise. Only the bootstrap covers the truth, and both standard errors are reported so
the gap is visible.

Average and marginal returns remain different quantities. Search's three-year average
is above 1; the next Search dollar, measured, is not.

**4 · A geo test that closes when the flight closes understates upper funnel.**

YouTube's carryover keeps paying after the spend stops. Measuring only inside the test
window returns a marginal iROAS of **1.01**; the 8-week post-period recovers **1.12** —
**9.8%** of the effect lands after the flight ends. Search, with almost no adstock,
moves 1.1%. The pipeline measures both windows and reports the gap rather than
absorbing it, because for a high-adstock channel that gap is the difference between
"cut it" and "fund it".

**5 · Acquisition composition is a clean-room question, not a geo-test one.**

New customers are ~6.5% of purchases, so 20 markets cannot separate the NTB effect from
zero where the effect is small — the geo readout says so rather than quoting a number.
1.1M journeys can. And the customers differ in value, not just in count:

| Acquired via | Customers | 52-week LTV | CAC | LTV:CAC | Payback |
|---|---|---|---|---|---|
| Shoppable video | 5,497 | $53.72 | $31.38 | **1.71x** | 16.7 mo |
| Sponsored products | 15,425 | $33.91 | $23.49 | 1.44x | 19.8 mo |
| Shopping | 5,808 | $40.55 | $50.52 | 0.80x | 35.6 mo |
| Display banner | 1,579 | $47.50 | $63.95 | 0.74x | 38.5 mo |
| YouTube | 5,330 | **$66.11** | $111.90 | 0.59x | 48.4 mo |
| Search | 10,284 | $37.68 | $68.29 | 0.55x | 51.8 mo |

YouTube acquires customers worth **nearly double** a Sponsored Products customer;
Sponsored Products acquires them at **a fifth of the cost**. Neither channel is simply
better — a single blended CAC hides both facts, and a quarterly ROAS table hides the
whole table.

LTV is a measured 52-week forward sum on 62,426 mature cohorts; 24,856 recent cohorts
are excluded as censored, because including partial windows drags down whatever the
brand did most recently.

**6 · Calibrating the MMM on the experiment made it worse — and the reason is
specific.**

This is the step the whole architecture is built around, so the result matters:

| Fit | mean abs error | rank corr | coverage | max r-hat | wall time |
|---|---|---|---|---|---|
| naive | 1.051 | +0.49 | 83% | 1.034 | 18 min |
| controlled | **1.040** | **+0.49** | 83% | 1.038 | 18 min |
| calibrated | 1.414 | −0.20 | 83% | 1.067 | **14.5 hours** |

All three converge. Calibration cost **0.374 of mean absolute error** and flipped the
ranking from +0.49 to −0.20.

Look at where the damage lands:

| Channel | Controlled | Calibrated | Truth | Geo-tested |
|---|---|---|---|---|
| YouTube | 2.26 | 2.25 | 2.10 | yes |
| Search | 1.58 | 1.63 | 1.35 | yes |
| Shoppable video | 2.76 | 2.76 | 1.90 | no |
| Sponsored products | 2.81 | 3.17 | 1.55 | no |
| Shopping | 4.75 | 4.93 | 1.75 | no |
| **Display banner** | **1.58** | **3.25** [0.42, 9.08] | **0.85** | no |

**The two calibrated channels barely moved. The four uncalibrated ones got worse**, and
display banner — the smallest channel at 4% of budget — doubled.

The mechanism is an API constraint that is easy to miss. A spend-scaling experiment
identifies a *marginal* return, so the prior belongs in Meridian's `mroi_m` slot, which
requires `media_prior_type="mroi"`. **That setting is global.** Putting two channels on
an experimentally-measured marginal prior forces the other four onto a marginal-ROI
prior family as well — and for a channel with no experiment behind it, that is a weaker
constraint than Meridian's default. The calibration did not fail on the channels it
touched; it degraded the ones it was never meant to touch.

Two practical consequences for a real engagement:

- **Test every channel you intend to calibrate, or calibrate none of them.** A partial
  calibration is not neutral for the untested channels.
- **If the goal is correcting an average iROAS, run an on/off holdout, not a spend
  scaling test.** A holdout identifies the average and keeps you in the default `roi`
  prior family, where the untested channels are unaffected.

The controlled fit is therefore the one the scenario planner reads. Shipping the
calibrated model because the architecture diagram has an arrow pointing at it would
have been the easiest mistake in this project to make.

## What is real and what is simulated

| Layer | Status | Detail |
|---|---|---|
| Baskets, orders, sequences | **REAL** | Every baseline transaction is an actual Instacart order containing at least one of 967 real brand SKUs. Brand units, basket size, reorder flags and inter-order gaps are measured |
| Brand definition | **REAL SKUs** | A deterministic 35% subset of a real six-aisle dairy portfolio (2,764 SKUs). Real product ids, anonymised label — the source's product names carry real manufacturers |
| Buyer base | **REAL** | 145,343 real Instacart users who bought a brand SKU |
| Media-incremental orders | **REAL basket, PLANTED occurrence** | Draws a real basket from the same log; only whether the order would have happened is simulated |
| Geography | **ASSUMED** | Instacart has no market field. DMA assigned by population share |
| Calendar | **ASSUMED** | The source records only `days_since_prior_order`. Gaps are real; where zero sits is assigned |
| Prices | **ASSUMED** | No prices in the source. Two constants, declared in `config.py` |
| Media, response, POS | **PLANTED** | Adstock, saturation, iROAS and acquisition propensity, so estimators can be scored. Syndicated POS stands in for NielsenIQ/Circana — no licensed data is used or redistributed |

**1,004,015 real brand orders** exist in the source; **862,576** land inside the panel
window and become the baseline stream. Media adds **731,595** more, each carrying a real
basket, for 1,594,171 transactions in total.

**The planted truth is the point.** Three independent measurement systems are built on
this data, and the claim is that they triangulate. That claim is only checkable if
there is a right answer — so `config.py` holds it, the generator reads it, and the
scoring code reads it from config rather than being handed it by the generator.

The scale is no longer chosen — it is **read off the real order log**. 145,343 real
users produced 1,004,015 real brand orders at a real 1.42 units each; at an assumed
$5.50 a unit that is ~$314k/week omnichannel at 18% Instacart penetration, so a brand
around $16M a year. Working media follows at ~14% of that — a challenger-brand level,
and set by the power calculation rather than by preference: at the 8% category
benchmark the geo test's effect sat inside its own minimum detectable effect and both
arms came back non-significant.

## Repository structure

```
CPG_Triangulated_Measurement_Engine/
├── config.py                    # frozen config + the planted ground truth, in one place
├── run_pipeline.py              # five phases -> outputs/measurement_marts.json
├── RUNBOOK.md                   # step by step, with expected output
├── data/
│   ├── instacart_raw/           # the 713MB source (git-ignored, download from Kaggle)
│   ├── build_real_baskets.py    # Phase 0 — extracts the REAL Instacart basket layer
│   └── generate_cpg_data.py     # Phase 1 — 16.4M rows across four streams
├── sql/
│   ├── 01_raw_schema.sql        # BigQuery DDL, partitioned + clustered
│   ├── 02_identity_join.sql     # salted-hash identity spine, match-rate assertion
│   ├── 03_feature_store.sql     # DMA-week feature store (the spec for models/)
│   └── adh/04_path_to_purchase.sql   # ADH path query with k-anonymity
├── models/
│   ├── feature_store.py         # local executor for 03_feature_store.sql
│   ├── meridian_mmm.py          # Phase 2 — naive / controlled / calibrated
│   ├── geo_experiment.py        # Phase 3 — TBR, DiD, power, calibration priors
│   ├── clean_room.py            # Phase 4 — Markov removal, scored against truth
│   └── unit_economics.py        # LTV / CAC / payback by acquisition channel
├── agent/
│   ├── measurement_agent.py     # grounded RAG agent, 3 policy rules in Python
│   └── evaluate.py              # 13 cases, 5 axes; refusals graded as strictly as answers
├── app/
│   ├── streamlit_app.py         # 5-section planner, agent on every section
│   └── brief.py                 # the executive brief: one content layer, HTML + PDF renderers
└── docs/
    ├── architecture.md          # the data-flow diagram
    ├── build_one_pager.py       # executive brief CLI — writes HTML and PDF
    ├── one_pager.html           # the generated brief
    └── one_pager.pdf            # the same brief as a two-page PDF
```

---

## Quickstart

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python data/build_real_baskets.py    # 3 min, once — the real basket layer
.venv/bin/python data/generate_cpg_data.py     # 25s, 16.4M rows
.venv/bin/python run_pipeline.py               # 15+ hrs — see RUNBOOK step 6
.venv/bin/streamlit run app/streamlit_app.py
```

**15+ hours is not a typo.** The naive and controlled fits take 18 minutes each; the
calibrated fit takes 14.5, because an informative marginal-ROI prior pulls the posterior
into a ridge that NUTS can only walk in very small steps. Converged fits are cached
against a fingerprint of the feature store, so nothing is repeated unnecessarily.

Iterating on anything downstream of the model? `run_pipeline.py --quick` finishes in
~4 minutes. It is not a result — one chain, 60 draws — and the marts record the
unconverged r-hat so nothing can quote it as one.

Python **3.11**: Meridian requires ≥3.11 and TensorFlow has no 3.13 wheels for macOS
arm64.

### No API key needed

The app is complete without one. Every figure, citation, interval and guardrail is
identical whether or not Gemini is configured — the agent composes its answers from
grounded reads over `outputs/measurement_marts.json`, and the model, when present, only
rephrases text those tools already produced. Clone this, run it with no key, and you see
the whole project.

The sidebar toggle enables when a key is found, in this order: pasted into the sidebar
field (session only, never written to disk) → `.streamlit/secrets.toml` → `GOOGLE_API_KEY`
or `GEMINI_API_KEY` in the environment. A free key from
[AI Studio](https://aistudio.google.com/apikey) is plenty; the model is rewriting three
sentences, not doing the analysis.

Two deliberate behaviours worth knowing:

- **Refusals are never sent to the model.** The wording of a guardrail is the guardrail;
  handing it to an LLM to soften is how a refusal becomes an apology with a workaround
  in it. Each answer's footer says which it is — *rephrased by Gemini* or *grounded
  text, verbatim*.
- **A failed rewrite is shown, not swallowed.** A rejected key surfaces the actual API
  error and the grounded answer still stands, because "the toggle does nothing" is a
  worse failure than an error message.

If you deploy this publicly, leave the key unset and let visitors paste their own —
otherwise every viewer spends your quota, and a portfolio link travels further than you
expect.

**If the raw CSVs change, everything downstream is stale** — panel, feature store, MMM
fits, marts. The generator re-hashes the 713MB source on every run (~0.5s) and refuses
to build on an extract that no longer matches it, naming the file that moved; the
pipeline keys its fit cache on a feature-store fingerprint for the same reason. See
[RUNBOOK.md](RUNBOOK.md) for the dependency chain and a staleness check.
