# Scientific Limitations & Remaining Research Roadmap

This document discloses verified current limitations across the **Stable v1.0** core (`master`) and the **Phase 8.1 / Phase 8.2** extensions implemented on **`advanced-research`** (`v1.2-memory`), and clearly separates implemented capabilities from remaining future work (Phase 8.3+).

---

## Part I — Verified Current Limitations

1. **Synthetic Primary Evaluation Only**
   All quantitative results across [`results/`](results/), [`results/v1/`](results/v1/), [`results/advanced/joint_intervention/`](results/advanced/joint_intervention/), and [`results/advanced/causal_memory/`](results/advanced/causal_memory/) come exclusively from synthetic digital twin generators (`ordinary`, `twins`, `nonlinear`, `null_control`, `drift`). No live production telemetry, staging microservice clusters, or real hardware experiments have been evaluated.

2. **No Global Optimality Proof or Guarantee Against Rare Errors**
   - Every certified action claims **`smallest_validated_among_evaluated`** (single) or **`smallest_weighted_joint_validated_among_evaluated`** (joint) across a discrete candidate grid, not a mathematical global optimum.
   - Observed **`0.0%`** incorrect recommendations (`0/100` stable V2, `0/28` joint, `0/72` memory evaluation runs) reflects conservative one-sided 95% confidence certification bounds on finite samples, not an impossibility theorem under adversarial or heavy-tailed noise.

3. **Restricted Control-to-Outcome Graph Scope (Not Full DAG Discovery)**
   ROOTZERO models causal subset posterior weights from the 4 permitted operational levers (`cache`, `database`, `workers`, `logging`) to SLO latency/failure. It does not reconstruct full latent internal mediation DAGs among subsystem telemetry variables.

4. **Random Selection Exceeds ROOTZERO on Some Fixed-Horizon Final Metrics**
   In the 100-environment stable benchmark (`results/benchmark_summary.csv`), `random_selection` reached `100.0%` final subset accuracy and `57.0%` validated mitigation (`62.0%` total coverage, mean cost `18.65`), compared to `98.0%` accuracy and `54.0%` mitigation (`59.0%` coverage, mean cost `18.06`) for `rootzero_active`. Active EIG's primary advantage is earlier sample efficiency (Step 4: `95.0%` vs. `80.0%` accuracy).

5. **Empirical Prediction Interval Undercoverage at Untested `7%` Doses**
   Across `n = 104` active-control `7%` dose predictions evaluated against 200 fresh replicas (`results/dose_prediction_results.csv`), empirical 95% bootstrap interval coverage is **`85.6%`** (`9.4 pp` below nominal `95.0%`), with `5.96 pp` overall MAE due to small `n = 24` probe batches and piecewise-linear PAVA step interpolation.

6. **Statistical Power Ceiling of Single-Pass Locked `n = 48` Prevention Validation**
   Certifying one-sided 95% Clopper-Pearson `UB <= 0.15` over `48` replicas permits at most `2 / 48` (`4.17%`) failures, leaving oracle-feasible environments with residual risk in `[0.05, 0.14]` likely to certify as `MITIGATE` (`54%` in stable V2) or `ABSTAIN` (`41%`).

7. **Phase 8.1 Joint Multi-Control Tradeoffs & Search Scope**
   - **Pairwise Grid Only:** `MinimumInterventionOptimizer(enable_joint=True)` searches discrete 2-control combinations over supported active knobs within `[0.05, 0.30]` per knob; 3- or 4-control combinations and continuous off-grid joint optima are not searched.
   - **Higher Operational Cost, Higher Experimental Cost & Slightly Higher Abstention:** Across the 28 multi-cause environments (`results/advanced/joint_intervention/`), `joint_multi_control` nearly doubled mean conditional risk reduction (`52.3 pp` vs. `28.1 pp`; `39.2 pp` vs. `22.1 pp` unconditional), **at higher weighted operational cost (`50.38` vs. `22.02`), higher experimental cost (`23.91` vs. `20.18`), higher abstention (`25.0%` vs. `21.4%`), and `0.0%` certified joint `PREVENT` (`0/28` vs. `3.6%` single)**. Tight `25.0` total budget after single + joint probing left less slack before locked `48`-replica checks, and single-pass locking refuses post-validation candidate re-selection.

8. **Phase 8.2 Persistent Causal Memory Negative Transfer & Conservativeness Ceilings**
   - **Negative-Transfer Coverage Abstentions:** Across 24 evaluation environments (`results/advanced/causal_memory/`), `with_memory` produced **`2` negative-transfer abstentions (`8.3%`, `mem_rep_8102` and `mem_twin_8201_A`)** where narrowed dose probes shifted `MITIGATE` to `ABSTAIN` (while preserving `100.0%` subset accuracy and `0` incorrect recommendations).
   - **Modest Overall Experiment Savings Under Conservative Caps:** Enforcing `max_prior_probability = 0.76 < 0.90` and `0.20x` sufficient-statistic scaling ensures mandatory fresh experiments and prevents runaway false confidence, yielding `12.6%` cost savings (`1.67` experiments saved) on repeated compatible runs (`3.1%` overall across heterogeneous twin/changed/unseen/drift slices).
   - **Single-Episode Observation Noise:** `Sandbox.observe()` adds episode-level `N(0, 13 ms)` baseline intercept noise on `180` ticks, adding telemetry similarity scatter unless runs share a consistent workload regime or public `system_profile`.

9. **Post-Benchmark Optimizer Guard (Stable Suite)**
   A 4-line guard in `rootzero/optimizer.py` (requiring `paired_risk_reduction_lcb_95 >= 0.10` during pre-lock mitigation refinement step-down) was added after `results/` CSVs were generated and is regression-tested by `tests/test_phase25_mitigation.py`.

---

## Part II — Implemented Milestones vs. Remaining Planned Research

### Completed on `advanced-research` (Do Not Extend Further Without Explicit Authorization)
- **Phase 8.1 (`v1.1-joint`):** Joint Multi-Control Intervention Optimization (`do_joint`, `JointResponseModel`, constrained weighted-cost Stage-1 selection + Stage-2 locked 48-replica validation).
- **Phase 8.2 (`v1.2-memory`):** Persistent Causal Knowledge & Experiment Reuse (SQLite store, telemetry/unit compatibility gating, anti-double-counting capped prior initialization, fresh contradiction reversion, CUSUM stale-marking, and matched-baseline accounting).

### Remaining Unimplemented Future Work (Phase 8.3+)
1. **Real-World Canary / Containerized System Validation**
   Connect `Environment.observe()`, `do()`, and `do_joint()` adapters to an isolated microservice testbed to test heavy-tailed queuing latency, deployment rollout lag, and non-stationary background traffic.
2. **Adaptive Sequential Experimental Design & Replica Allocation**
   Jointly optimize dose levels and dynamic replica allocation ($n_t$) using valid group-sequential or always-valid bounds rather than fixed `24`-replica probes and `48`-replica locked batches.
3. **Nonlinear & Interaction-Aware Bayesian Discovery Likelihoods**
   Extend `BayesianInvestigator` beyond linear additive Gaussian subset likelihoods to piecewise-threshold and pairwise interaction structural posteriors.
4. **Expanded Mediation & Structural DAG Discovery**
   Combine active control interventions with longitudinal mediation analysis across internal subsystem pressures to reconstruct fuller operational causal structure.
