# ROOTZERO Scientific Benchmark & Evaluation Report

All metrics, confidence intervals, and runtime figures in this document are verified directly from unmodified benchmark artifacts under [`results/`](results/) (Stable Phase 2.5 suite), [`results/v1/`](results/v1/) (Archived Phase 2 suite), [`results/advanced/joint_intervention/`](results/advanced/joint_intervention/) (Phase 8.1 suite), and [`results/advanced/causal_memory/`](results/advanced/causal_memory/) (Phase 8.2 suite). **All three benchmarks use disjoint held-out seed allocations and are kept strictly separate.** All evaluations use synthetic digital twin generators (`causal_arena`); no production benchmarks exist.

---

## Summary Index of Disjoint Benchmark Suites

| Suite | Artifact Location | Environments / Clusters | Seed Range | Primary Comparison |
| :--- | :--- | :---: | :--- | :--- |
| **Suite I: Stable Core** | `results/` (`fresh`) & `results/v1/` (`full`) | `100` envs / `80` clusters (`+20` drift) | `1100–4109` (`6000–6019` drift); archive `1000–4009` | 10 baselines/ablations (`rootzero_v1` vs `rootzero_active`) |
| **Suite II: Phase 8.1 Joint** | `results/advanced/joint_intervention/` | `28` multi-cause envs / `24` clusters | `7100–7307` | `single_frozen` vs `joint_multi_control` |
| **Suite III: Phase 8.2 Memory** | `results/advanced/causal_memory/` | `24` eval envs / `21` clusters (`3` modes = `72` runs) | Eval `8101–8504`; separate warmup `8021–8054` | `no_memory` vs `with_memory` vs `stale_or_incompatible_memory` |

---

# SUITE I — Stable Held-Out Benchmark (`100` Synthetic Environments, `results/`)

## 1. Protocol, Budgets & Seed Separation
- **Environments (`100` fresh, `80` clusters):** `30` `ordinary` (`1100–1129`), `40` `twins` in `20` paired clusters (`2100–2119`), `20` held-out `nonlinear` threshold (`3100–3119`), `10` `null_control` (`4100–4109`). Development tuning used only `seeds 0..8, 15..18` (`nonlinear` held out).
- **Cluster Bootstrap:** Paired twins share `cluster_id`; means and 95% CIs resample independent clusters (`n_boot = 1000`).
- **Budgets & Validation:** `max_experiments = 8`, `discovery_budget = 12.0`, `total_cost_budget = 25.0` (`65.0` exhaustive reference), `posterior_threshold = 0.90`, `target_risk = 0.15`, `min_mitigation_reduction = 0.10`, locked `final_validation_batches = 2` (`48` replicas), unexposed oracle evaluation `eval_ground_truth_replicas = 200`. Total runtime: `1746.17s`.

## 2. Main Method & Ablation Comparison (`100` Fresh Environments)

| Method | Subset Acc. [95% CI] | F1 | PREVENT | MITIGATE | Forced / Uncert. | Incorrect | ABSTAIN | Validated Coverage | Cond. Risk Red. | Mean Cost [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Observational OLS** | 58.0% [47.6, 69.9] | 0.661 | 9.0% | 32.0% | 0.0% | 0.0% | 59.0% | 41.0% | 29.8 pp | 9.45 [8.43, 10.65] |
| **Random Forest** | 45.0% [34.7, 56.3] | 0.564 | 10.0% | 33.0% | 0.0% | 0.0% | 57.0% | 43.0% | 30.9 pp | 10.18 [9.31, 11.24] |
| **Random Selection** | **100.0%** [100.0, 100.0] | 1.000 | 5.0% | **57.0%** | 0.0% | 0.0% | 38.0% | **62.0%** | 29.4 pp | 18.65 [17.73, 19.48] |
| **Greedy Selection** | 69.0% [58.7, 80.6] | 0.841 | 4.0% | 44.0% | 0.0% | 0.0% | 52.0% | 48.0% | 27.1 pp | 16.69 [15.62, 17.72] |
| **ROOTZERO V1 (Frozen)** | 98.0% [94.7, 100.0] | 0.995 | 5.0% | 0.0% | 0.0% | 0.0% | 95.0% | 5.0% | 36.5 pp | 17.18 [16.25, 18.00] |
| **ROOTZERO V2 (Active)** | **98.0%** [94.7, 100.0] | **0.995** | **5.0%** | **54.0%** | **0.0%** | **0.0%** | **41.0%** | **59.0%** | **29.2 pp** (`17.2` all) | **18.06** [17.11, 18.94] |
| **Exhaustive V1** | 100.0% [100.0, 100.0] | 1.000 | 9.0% | 0.0% | 0.0% | 0.0% | 91.0% | 9.0% | 34.3 pp | 25.35 [23.87, 26.69] |
| **Exhaustive V2 (Ref)** | 100.0% [100.0, 100.0] | 1.000 | 8.0% | 58.0% | 0.0% | 0.0% | 34.0% | 66.0% | 28.6 pp | 26.25 [24.60, 27.83] |
| **No Obs. Prior Abl.** | 98.0% [94.7, 100.0] | 0.995 | 5.0% | 53.0% | 0.0% | 0.0% | 42.0% | 58.0% | 29.2 pp | 18.11 [17.17, 18.99] |
| **No Abstention Abl.** | 98.0% [94.7, 100.0] | 0.995 | 5.0% | 54.0% | 28.0% | 13.0% | 0.0% | 59.0% (100% issued) | 27.5 pp | 19.05 [18.37, 19.74] |

### Headline Stable Findings & Outcome Accounting
- **40 Exact Twins (`twins`):** `rootzero_active` achieves **`100.0%`** identification accuracy and **`77.5%`** validated mitigation (`0.0%` incorrect) vs. **`10.0%`** identification accuracy for both Observational OLS and Random Forest and **`35.0%`** for Greedy Selection.
- **V1 vs. V2 Coverage & Conditional Risk Reduction:** Validated coverage rose from **`5.0%`** (`rootzero_v1`) to **`59.0%`** (`rootzero_active`: `5.0%` PREVENT + `54.0%` MITIGATE) with conditional mean absolute risk reduction **`29.2 pp`** (`0.2917`, 95% CI `[0.2684, 0.3156]`; `17.2 pp` unconditional) and **`0.0%`** incorrect recommendations.
- **Early Budget Efficiency (`results/budget_curves.csv`):** At Step `4`, `ROOTZERO V2` achieves **`95.0%`** accuracy (`cost 4.80`) vs. **`80.0%`** for Random Selection (`cost 5.70`).
- **Untested 7% Prediction (`results/dose_prediction_results.csv`, `n = 104`):** `MAE = 5.96 pp`, empirical 95% bootstrap CI coverage **`85.6%`** (`9.4 pp` undercoverage vs. nominal `95%`).
- **Continuous Drift (`results/drift_results.csv`, `20` envs `6000–6019`):** `95.0%` detection (`19/20`), `0.0%` false alarms, `1.37`-step delay, `90.0%` post-drift exact subset recovery (`80.0%` post-drift MITIGATE).
- *(Archived Phase 2 V1 `results/v1/`, seeds `1000–4009`, runtime `464.38s`: `100.0%` subset accuracy, `8.0%` PREVENT, `92.0%` ABSTAIN, `0.0%` incorrect, mean cost `16.68`.)*

---

# SUITE II — Phase 8.1 Joint Multi-Control Benchmark (`28` Multi-Cause Envs, `results/advanced/joint_intervention/`)

Evaluated `28` fresh held-out multi-cause environments (`24` clusters; runtime `289.29s`): `12` ordinary (`7100–7111`), `8` paired multi-cause twins (`4` clusters: `7200, 7202, 7204, 7206`), and `8` nonlinear (`7300–7307`), under matched `discovery_budget = 12.0`, `total_cost_budget = 25.0`, `target_risk = 0.15`, `min_mitigation_reduction = 0.10`, and `eval_ground_truth_replicas = 200`.

| Mode (`ALL`, 28 envs) | Joint Rec Share | PREVENT | MITIGATE | ABSTAIN | Incorrect | Cond. Risk Red. [95% CI] | Uncond. Risk Red. [95% CI] | Weighted Op. Cost | Exp. Cost | Replicas | Runtime |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `single_frozen` | 0.0% | **3.6%** | 75.0% | **21.4%** | **0.0%** | **28.1 pp** `[0.244, 0.317]` | **22.1 pp** `[0.168, 0.273]` | **22.02** | **20.18** | 434.57 | 5.54s |
| `joint_multi_control` | **71.4%** | **0.0%** | 75.0% | **25.0%** | **0.0%** | **52.3 pp** `[0.453, 0.597]` | **39.2 pp** `[0.296, 0.491]` | **50.38** | **23.91** | 443.14 | 4.47s |

### Family Breakdown & Required Tradeoff Disclosures
- **Per-Family Outcomes (`joint_multi_control` vs. `single_frozen`):**
  - `ordinary` (`12`): `75.0%` MITIGATE / `25.0%` ABSTAIN, **`49.9 pp`** cond. reduction (vs. `83.3%` / `16.7%`, `25.5 pp`).
  - `twins` (`8`, 4 clusters): **`100.0%`** joint recs, **`100.0%` MITIGATE / `0.0%` ABSTAIN**, **`57.6 pp`** cond. reduction (vs. `62.5%` MITIGATE / `37.5%` ABSTAIN, `30.5 pp`).
  - `nonlinear` (`8`): `0.0%` PREVENT / `50.0%` MITIGATE / `50.0%` ABSTAIN, **`46.9 pp`** cond. reduction (vs. `12.5%` PREVENT / `75.0%` MITIGATE / `12.5%` ABSTAIN, `30.2 pp`).
- **Wins vs. Honest Limitations (`joint_outperform_count = 20`, `joint_failure_count = 5`):**
  - `4` abstaining single-control environments converted cleanly to validated `MITIGATE` (`mc_ord_7102`, `mc_twin_7202_A`, `mc_twin_7206_A`, `mc_twin_7206_B`), alongside `16` substantial risk-reduction gains (up to `+37.5 pp` on `mc_ord_7111`).
  - **Higher Weighted Operational Cost & Higher Experimental Cost:** Selecting two simultaneous controls increased weighted operational cost from **`22.02` to `50.38`** and experimental cost from **`20.18` to `23.91`**.
  - **Higher Abstention & Zero Joint Prevention:** Overall abstention rose from **`21.4%` to `25.0%`** (`5` failures on `mc_ord_7101`, `mc_ord_7105`, `mc_nonlin_7302`, `mc_nonlin_7304`, `mc_nonlin_7307` due to locked Stage-2 rejection with zero post-lock re-selection or budget consumption across two controls), and **`0.0%` certified joint `PREVENT`** was achieved (`0/28`, vs. `3.6%` single-control prevention on `mc_nonlin_7302`).

---

# SUITE III — Phase 8.2 Persistent Causal Memory Benchmark (`24` Envs × `3` Modes, `results/advanced/causal_memory/`)

Evaluated `24` fresh evaluation environments (`21` clusters, seeds `8101–8504`, runtime `59.93s`) across **three evaluation modes (`72` runs)** against separate historical warmup runs (`8021–8054` plus distinct historical Twin A replicas): `6` `repeated_compatible`, `6` `twins` (3 clusters), `4` `changed_mechanism`, `4` `unseen`, and `4` `drift`, under `discovery_budget = 12.0`, `total_cost_budget = 25.0`, and locked 48-replica validation retained on every run.

| Mode (`ALL`, 24 envs) | Subset Acc. | Fresh Disc. Exp. | Fresh Total Exp. | Exp. Cost | Exp. Saved (vs. `no_memory`) | Cost Saved | Coverage (PREV / MIT) | Incorrect Rec | Conflicts | Neg. Transfer | Drift Det. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `no_memory` | **100.0%** | 8.000 | 18.458 | 21.775 | `0.000` | `0.000` | 50.0% (8.3% / 41.7%) | **0.0%** | 0 | 0.0% (0/24) | 100.0% (4/4) |
| `with_memory` | **100.0%** | 7.875 | 17.875 | 21.100 | **+0.583** | **+0.675 (`3.1%`)** | 50.0% (8.3% / 41.7%) | **0.0%** | 11 | **8.3% (2/24)** | 100.0% (4/4) |
| `stale_or_incompatible_memory` | **100.0%** | 8.000 | 18.458 | 21.725 | `+0.000` | `+0.050` | 50.0% (8.3% / 41.7%) | **0.0%** | 24 | 0.0% (0/24) | 100.0% (4/4) |

### Scenario Breakdown (`with_memory` vs. `no_memory`) & Safeguard Audit
- **`repeated_compatible` (`6` envs, `8101–8106`):** `100.0%` subset accuracy, `0` conflicts, **`+1.667` experiments saved per run** (`14.667` vs. `16.333`), **`+2.433` cost saved per run** (`16.867` vs. `19.300` = **`12.6%` experimental cost savings**; peak single-run saving `6` experiments / `10.0` cost on `mem_rep_8106`).
- **`twins` (`6` envs, 3 clusters):** `100.0%` subset accuracy, `3/3` opposite-cause Twin B contradictions caught & reverted (`context_dependent`), `+0.667` experiments saved on Twin A repeats.
- **`changed_mechanism` (`4` envs, `8301–8304`):** `4/4` mechanism shifts caught on first fresh check and reverted cleanly (`100.0%` subset accuracy, `0.0%` incorrect, `0` negative transfer).
- **`unseen` (`4` envs, `8401–8404`):** `0.0%` prior application rate (rejected all `289` incompatible records), exact cost & decision parity with `no_memory`.
- **`drift` (`4` envs, `8501–8504`):** `100.0%` CUSUM detection (delay `1.0` step, `0` false alarms), `100.0%` post-drift exact subset recovery, `4/4` pre-drift memory records marked `stale`, `+0.350` cost saved.
- **`stale_or_incompatible_memory` (`24` envs):** Out of `168` poisoned records per check (`legacy schema`, `mismatched units`, `expired 45-day`, `contradicting knob`), `160–164` were filtered at retrieval and **`24/24` plausible-looking contradictions triggered immediate conflict reversion**, achieving **`100.0%` accuracy, `0` negative transfer, and `0/24` incorrect recommendations**.
- **Disclosed Negative-Transfer Abstentions (`2/24` in `with_memory`):** `mem_rep_8102` and `mem_twin_8201_A` saved `1` experiment each (`1.4` and `1.1` cost) with `100%` subset accuracy and `0` incorrect recommendations, but narrowed probes shifted locked 48-replica `MITIGATE` certification marginally below `LCB >= 0.10`, resulting in conservative `ABSTAIN` (while `mem_rep_8106` and `mem_twin_8202_A` upgraded `ABSTAIN -> MITIGATE`).

---

## 8. Benchmark Visualizations (`results/charts/`)

![Accuracy vs Experiment Budget](results/charts/01_accuracy_vs_budget.svg)
![Prevention and Mitigation Rates by Family](results/charts/02_intervention_success_by_family.svg)
![Experimental Cost Comparison](results/charts/03_experimental_cost_comparison.svg)
![Minimum Dose Gap vs Exhaustive](results/charts/04_minimum_dose_gap.svg)
![Predicted vs Observed 7% Dose Risk](results/charts/05_predicted_vs_observed_risk_07.svg)
![Drift Detection and Recovery](results/charts/06_drift_detection_and_recovery.svg)
