# System architecture

```
                        ┌──────────────────────── PHASE 1 ────────────────────────┐
  Google Ads            │                                                          │
  (YouTube, Search,  ───┼──► google_ads_media ──┐                                  │
   Shopping)            │                       │                                  │
                        │                       ├──► feature_store_dma_week ───────┼──┐
  Instacart RMN      ───┼──► instacart_rmn_media┘        30 DMAs × 156 weeks       │  │
  (SP, Display, Video)  │                                media pivoted to columns  │  │
                        │                                + GQV control             │  │
  Instacart 1P       ───┼──► instacart_transactions ─┐                             │  │
  (1.59M baskets:       │                            ├─► identity_spine            │  │
                        │    ad_exposures (15.0M) ───┘   SHA256(salt‖email)        │  │
  NielsenIQ/Circana  ───┼──► syndicated_pos                                        │  │
  (omnichannel POS)     └──────────────────────────────────────────────────────────┘  │
                                                                                      │
        ┌─────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
  ┌─── PHASE 3 ────────────────┐        ┌─── PHASE 2 ─────────────────────┐
  │ Matched-market geo test    │        │ Google Meridian, hierarchical   │
  │ 3 arms × 10 DMAs           │        │ geo-level Bayesian MMM          │
  │ TBR + DiD, power/MDE       │        │                                 │
  │                            │        │  fit 1  naive     (no GQV)      │
  │ marginal iROAS ± SE  ──────┼───────►│  fit 2  controlled (GQV)  ◄──┐  │
  │ (mroi_m prior)             │        │  fit 3  calibrated (mroi)    │  │
  └────────────────────────────┘        └──────────────┬───────────────┼──┘
                                    everything downstream reads fit 2 ─┘
                                    fit 3 converged and recovers WORSE:
                                    the mroi prior type is global, so it
                                    degrades the four untested channels
                                                       │ adstock α, Hill saturation,
                                                       │ marginal ROAS, baseline
                                                       ▼
  ┌─── PHASE 4 ────────────────┐        ┌─── PHASE 5 ─────────────────────┐
  │ ADH / clean-room paths     │        │ BudgetOptimizer (±30%/channel)  │
  │ 1.1M journeys, 14-day      │        │ 52-week LTV & CAC cohorts       │
  │ Markov removal vs          │───────►│ 26-week forecast                │
  │ last/first/linear/position │        │ Streamlit planner + RAG agent   │
  │ k≥50 suppression audit     │        └──────────────┬──────────────────┘
  └────────────────────────────┘                       │
                                                       ▼
                                        outputs/measurement_marts.json
                                        the single certified artefact —
                                        the app and the agent read it and
                                        nothing else, and neither recomputes
```

## Why the arrows run that way

**Phase 3 feeds Phase 2, not the reverse.** The experiment is the only measurement in
the system with a controlled contrast behind it. Everything else is an inference from
observational data with an identifying assumption attached, so the experiment sets the
prior and the model updates around it.

**Phase 4 runs last and does not feed the budget.** Path models answer sequence and
creative questions on millions of journeys. They are not incrementality measurements,
and this architecture never uses one as if it were — the clean room's job is
composition (who was acquired, through what sequence), not causation.

**Nothing downstream of the marts recomputes.** One place to audit.
