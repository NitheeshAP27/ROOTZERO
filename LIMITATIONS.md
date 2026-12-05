# Scientific Limitations & Planned Research

This document separates verified current system boundaries from future research extensions planned after Phase 5. None of the planned extensions below are implemented in the current release.

---

## Part I — Verified Current Limitations

1. **Synthetic Primary Evaluation Only**
   All quantitative results (`results/`, `results/v1/`) are measured on synthetic causal digital twin generators (`ordinary`, `twins`, `nonlinear`, `null_control`, `drift`). No production telemetry streams, hardware-in-the-loop staging clusters, or live canary deployments were evaluated.

2. **Restricted Control-to-Outcome Graph Scope (Not Full DAG Discovery)**
   ROOTZERO estimates posterior support over subsets of the 4 permitted control levers (`cache`, `database`, `workers`, `logging`) acting on SLO latency/failure. It does not infer latent intermediate causal DAG edges among subsystem metrics or hidden unmeasured confounders beyond detecting empty/no-effect or model-mismatch states.

3. **Zero Observed Incorrect Recommendations Is Not a Formal Guarantee**
   Observed `0.0%` incorrect recommendations across `100` fresh held-out environments (`rootzero_active`) reflects conservative one-sided 95% locked validation bounds and finite sampling, not an impossibility guarantee against Type I / finite-sample validation errors under adversarial or heavy-tailed noise.

4. **Random Selection Exceeds ROOTZERO on Some Final Fixed-Horizon Metrics**
   Across the 100 fresh environments (`results/benchmark_summary.csv`), `random_selection` reached `100.0%` final subset accuracy and `57.0%` validated mitigation (`62.0%` total coverage) at mean cost `18.65`, whereas `rootzero_active` reached `98.0%` final accuracy and `54.0%` mitigation (`59.0%` coverage) at mean cost `18.06`. ROOTZERO's active EIG advantage appears primarily in early discovery efficiency (Step 4: `95.0%` accuracy at cost `4.80` vs. `80.0%` at cost `5.70` for random).

5. **Empirical Prediction Interval Undercoverage at Untested Doses**
   Across `104` active-control `7%` dose predictions evaluated against `200` fresh replicas (`results/dose_prediction_results.csv`), empirical 95% stratified bootstrap coverage is **`85.6%`** (`9.4 pp` below nominal `95.0%`), with `5.96 pp` overall MAE. Small `n = 24` probe batches and piecewise-linear PAVA step interpolation understate extrapolation variability.

6. **Statistical Power Ceiling of Locked `n = 48` Prevention Validation**
   Certifying one-sided 95% Clopper-Pearson exact binomial `UB <= 0.15` over `48` replicas permits at most `2 / 48` (`4.17%`) failures. Environments whose true minimum achievable failure risk falls cleanly in `[0.05, 0.14]` (feasible under oracle `0.15` threshold) frequently cannot clear `4.17%` on 48 replicas and consequently certify as `MITIGATE` (`54%`) or `ABSTAIN` (`41%`).

7. **Single-Control Optimization Only**
   Both candidate selection and locked validation act on one control knob at a time within `[0, 0.30]`. Multi-active environments whose SLO target (`<= 15%`) requires simultaneous tuning of two controls cannot certify `PREVENT` under single-control bounds (though many certify partial relief via `MITIGATE`).

8. **Post-Benchmark Guard & Drift Seed Separation**
   - A 4-line guard in `rootzero/optimizer.py` (requiring `paired_risk_reduction_lcb_95 >= 0.10` before stepping down during pre-lock mitigation refinement) was added after `results/` CSVs were generated and verified by automated unit tests (`tests/test_phase25_mitigation.py`).
   - Archived Phase 2 drift (`results/v1/drift_results.csv`, `seeds 5000..5019`) and Phase 2.5 drift (`results/drift_results.csv`, `seeds 6000..6019`) use separate seed sets and updated mitigation validation settings.

---

## Part II — Planned Advanced Research (Phase 6+ Roadmap)

The following six extensions were deferred from Phase 1–5 by design (`MASTER_SPEC.md`) and remain planned future work:

1. **Joint Multi-Control Intervention Optimization**
   Extend `MinimumInterventionOptimizer` and `DoseResponseModel` beyond single-control curves to constrained cost-optimal combinations $(k_1, d_1; k_2, d_2)$ when single levers saturate before reaching the `15%` SLO target.

2. **Persistent Causal Knowledge & Cross-Episode Experiment Reuse**
   Persist calibrated hierarchical priors and historical dose-response curves across incidents with similarity gating and stale-evidence decay, avoiding cold-start rediscovery when workload hardware remains invariant.

3. **Real-World System Validation**
   Connect `Environment.observe()` and `Environment.do()` adapters to an isolated containerized microservice / canary testbed (beyond the synthetic `causal_arena`) to validate non-Gaussian latency tails, queued network jitter, and rollout lag.

4. **Adaptive Experimental Design & Replica Allocation**
   Jointly optimize both **which dose** (`5%–30%`) and **how many replicas** ($n_t$) to allocate at each sequential step (e.g., adaptive group-sequential validation bounds instead of fixed `24`-replica probes and fixed `48`-replica confirmation).

5. **Nonlinear & Interaction-Aware Causal Inference**
   Replace linear Gaussian additive subset likelihoods inside `BayesianInvestigator` with piecewise/threshold and multi-knob interaction likelihoods calibrated against held-out saturation regimes.

6. **Expanded Structural Causal Graph Discovery**
   Augment active intervention targeting with longitudinal causal structure discovery across intermediate subsystem pressure proxies to reconstruct mediation pathways alongside direct total effects.
