# ROOTZERO Scientific Benchmark & Evaluation Report

All metrics, confidence intervals, and runtime figures in this document are verified directly from the recorded benchmark artifacts in [`results/`](results/) (Fresh Phase 2.5 suite) and [`results/v1/`](results/v1/) (Archived Phase 2 suite). All benchmark artifacts remain unmodified.

---

## 1. Experimental Protocol & Held-Out Separation

### Environment Families & Seed Allocations

| Benchmark Suite | Environment Family | Count | Clusters | Seed Allocation | Notes |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **Development (`quick`)** | Mixed development (`ordinary`, `twins`, `null_control`, multi-active) | 15 | 12 | `0..8`, `15..18` | Sanity/tuning suite; `nonlinear` excluded |
| **Archived V1 (`results/v1/`, `full`)** | `ordinary` / `twins` / `nonlinear` / `null_control` | 100 | 80 | `1000..1029`, `2000..2019` (pairs), `3000..3019`, `4000..4009` | Disjoint from dev; Phase 2 frozen V1 |
| **Fresh V2 Paired (`results/`, `fresh`)** | `ordinary` (30) / `twins` (40) / `nonlinear` (20) / `null_control` (10) | 100 | 80 | `1100..1129`, `2100..2119` (pairs), `3100..3119`, `4100..4109` | Evaluates both frozen `rootzero_v1` and revised `rootzero_active` on identical seeds |
| **Drift V1 (`results/v1/`)** | Unannounced regime shift (`drift`) | 20 | 20 | `5000..5019` | Phase 2 drift evaluation |
| **Drift V2 (`results/`)** | Unannounced regime shift (`drift`) | 20 | 20 | `6000..6019` | Phase 2.5 drift evaluation with consistent tempering |

- **Twin Clustering & Cluster Bootstrap:** Because each paired twin seed generates two correlated environments `(A, B)`, both share the same `cluster_id`. All mean confidence intervals use `cluster_bootstrap_ci` (`n_boot = 1000`, `confidence = 0.95`), resampling independent clusters with replacement.
- **Frozen Budgets & Evaluator Oracle (`results/benchmark_manifest.json`):**
  - `max_experiments = 8`, `discovery_budget = 12.0`, `total_cost_budget = 25.0` (`exhaustive_budget = 65.0` for reference).
  - `posterior_threshold = 0.90`, `target_risk = 0.15`, `min_mitigation_reduction = 0.10`, `resolution = 0.01`, `confidence = 0.95`.
  - Locked validation runs `final_validation_batches = 2` (`48` fresh replicas). Post-hoc evaluator ground truth uses an unexposed `eval_ground_truth_replicas = 200` batch.

---

## 2. Competing Baselines & Ablations

1. **`observational_regression` (Observational OLS):** Ranks pressures by baseline OLS partial $t$-stats ($t > 2.0$, zero discovery cost); symmetric uniform tie-break when pressures are identical, then runs the shared `MinimumInterventionOptimizer`.
2. **`random_forest_importance` (Pure-NumPy CART Random Forest):** 40 bootstrap regression trees on baseline `[demand, pressures] -> latency` with correlation sign filtering, followed by the shared optimizer.
3. **`random_selection`:** Same `BayesianInvestigator` updater and observational prior, selecting actions uniformly at random within budget.
4. **`greedy_selection`:** Same updater, picking the control maximizing immediate posterior expected latency reduction per unit cost.
5. **`rootzero_v1` (Frozen V1) & `rootzero_active` (Revised V2):** Active EIG/cost via 31-point Gauss-Hermite quadrature, with `enable_mitigation=False` (V1) vs. `enable_mitigation=True` (V2).
6. **`exhaustive_reference` / `exhaustive_v1`:** Unbudgeted reference (`cost_budget = 65.0`) executing `3` repeats per knob at `0.20` plus dense `0.00..0.30` dose probes.
7. **`ablation_no_obs_prior` & `ablation_no_abstention`:** V2 without the observational prior tilt (`use_observational_prior=False`), and V2 with forced non-abstaining fallback (`allow_abstention=False`).

---

## 3. Primary Fresh Benchmark Results (`results/`, 100 Environments)

Total benchmark runtime on CPU: `1746.17s` (~29.1 minutes) across all 10 methods (`1,000` runs).

| Method | Subset Acc. [95% CI] | F1 | PREVENT | MITIGATE | Forced / Uncert. | Incorrect | ABSTAIN | Coverage (Issued) | Cost [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Observational OLS** | 58.0% [47.6, 69.9] | 0.661 | 9.0% | 32.0% | 0.0% | 0.0% | 59.0% | 41.0% | 9.45 [8.43, 10.65] |
| **Random Forest** | 45.0% [34.7, 56.3] | 0.564 | 10.0% | 33.0% | 0.0% | 0.0% | 57.0% | 43.0% | 10.18 [9.31, 11.24] |
| **Random Selection** | **100.0%** [100.0, 100.0] | 1.000 | 5.0% | **57.0%** | 0.0% | 0.0% | 38.0% | **62.0%** | 18.65 [17.73, 19.48] |
| **Greedy Selection** | 69.0% [58.7, 80.6] | 0.841 | 4.0% | 44.0% | 0.0% | 0.0% | 52.0% | 48.0% | 16.69 [15.62, 17.72] |
| **ROOTZERO V1 (Frozen)** | 98.0% [94.7, 100.0] | 0.995 | 5.0% | 0.0% | 0.0% | 0.0% | 95.0% | 5.0% | 17.18 [16.25, 18.00] |
| **ROOTZERO V2 (Active)** | **98.0%** [94.7, 100.0] | **0.995** | **5.0%** | **54.0%** | **0.0%** | **0.0%** | **41.0%** | **59.0%** | **18.06** [17.11, 18.94] |
| **Exhaustive V1** | 100.0% [100.0, 100.0] | 1.000 | 9.0% | 0.0% | 0.0% | 0.0% | 91.0% | 9.0% | 25.35 [23.87, 26.69] |
| **Exhaustive V2 (Ref)** | 100.0% [100.0, 100.0] | 1.000 | 8.0% | 58.0% | 0.0% | 0.0% | 34.0% | 66.0% | 26.25 [24.60, 27.83] |
| **No Obs. Prior Abl.** | 98.0% [94.7, 100.0] | 0.995 | 5.0% | 53.0% | 0.0% | 0.0% | 42.0% | 58.0% | 18.11 [17.17, 18.99] |
| **No Abstention Abl.** | 98.0% [94.7, 100.0] | 0.995 | 5.0% | 54.0% | 28.0% | 13.0% | 0.0% | 100.0% | 19.05 [18.37, 19.74] |

### Outcome Accounting Clarification
- **Issued vs. Certified vs. Forced:** Across abstaining methods, `coverage_mean` equals `prevent_success + mitigate_success` (`59.0%` for `rootzero_active`). In `ablation_no_abstention`, coverage (`issued_recommendations`) is `100.0%`, decomposing mutually exclusively into `5.0%` validated `PREVENT` + `54.0%` validated `MITIGATE` + **`28.0%` Forced / Uncertified** (`decision_category == "FORCED"` and `incorrect_rec == 0`) + **`13.0%` Incorrect** (`incorrect_rec == 1`).

---

## 4. Per-Family Breakdown (V1 vs. V2 on Identical `fresh` Envs)

| Family (`n`) | Method | Subset Acc. | PREVENT | MITIGATE | ABSTAIN | Coverage | Incorrect | Mean Cost |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ordinary` (30) | `rootzero_v1` | 93.3% | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% | 18.41 |
| `ordinary` (30) | **`rootzero_active`** | 93.3% | 0.0% | **63.3%** | 36.7% | **63.3%** | 0.0% | 19.06 |
| `twins` (40) | `rootzero_v1` | **100.0%** | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% | 17.65 |
| `twins` (40) | **`rootzero_active`** | **100.0%** | 0.0% | **77.5%** | 22.5% | **77.5%** | 0.0% | 19.14 |
| `nonlinear` (20) | `rootzero_v1` | 100.0% | 25.0% | 0.0% | 75.0% | 25.0% | 0.0% | 18.26 |
| `nonlinear` (20) | **`rootzero_active`** | **100.0%** | **25.0%** | **20.0%** | 55.0% | **45.0%** | 0.0% | 18.69 |
| `null_control` (10) | `rootzero_v1` | 100.0% | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% | 9.46 |
| `null_control` (10) | **`rootzero_active`** | **100.0%** | 0.0% | 0.0% | **100.0%** | 0.0% | 0.0% | 9.46 |

On the **40 twin environments**, passive OLS and Random Forest both score **10.0%** subset accuracy (`25.0%` mitigate coverage via chance overlap on balanced multi-active pairs), Greedy Benefit scores **35.0%**, and `rootzero_active` achieves **100.0%** identification accuracy with **77.5%** validated mitigation (`0.0%` incorrect).

### Budget-Curve Efficiency & Archived Phase 2 V1 Summary
- **Budget Step 4 (`results/budget_curves.csv`):** `ROOTZERO V2` reaches `95.0%` exact subset accuracy (`mean cost 4.80`) vs. `80.0%` for Random Selection (`cost 5.70`) and `66.0%` for Greedy Selection (`cost 4.88`).
- **Archived Phase 2 V1 (`results/v1/`, `seeds 1000..4009`, runtime `464.38s`):** `rootzero_active` achieved `100.0%` exact subset accuracy, `8.0%` PREVENT success (`22.2%` of oracle-feasible), `92.0%` abstention, `0.0%` incorrect recommendations, and mean cost `16.68`.

---

## 5. Untested 7% Dose Prediction & Empirical Coverage Audit

From `results/dose_prediction_results.csv` (`n = 104` causal knob predictions evaluated against 200 fresh replicas for `rootzero_active`):
- **Overall 7% Error:** `MAE = 5.96 pp` (`0.0596`), `abs_dose_gap_vs_exhaustive = 2.83 pp`, `abs_dose_gap_vs_oracle = 7.85 pp`.
- **Per-Family 7% MAE & Empirical 95% Coverage:**
  - `ordinary`: MAE `6.66 pp`, RMSE `8.31 pp`, 95% PI coverage **`84.4%`**
  - `twins`: MAE `6.24 pp`, RMSE `7.75 pp`, 95% PI coverage **`87.2%`**
  - `nonlinear` (held-out threshold family): MAE `4.55 pp`, RMSE `5.83 pp`, 95% PI coverage **`84.0%`**
- **Empirical Undercoverage:** Overall empirical 95% bootstrap interval coverage for `rootzero_active` is **`85.6%`** (`0.8558`), **`9.4 pp` below the nominal `95.0%` target** due to small probe batches (`n = 24`) and step-function PAVA interpolation.

---

## 6. Continuous Drift Adaptation (`results/drift_results.csv`)

Evaluated on 20 fresh unannounced regime-shift environments (`seeds 6000..6019`):
- **Detection Rate:** `95.0%` (`19/20` shifts detected) with **`0.0%` pre-drift false alarms** and **`1.37` steps** mean detection delay.
- **Post-Drift Recovery:** **`90.0%`** exact post-drift causal subset accuracy (F1 `0.958`), **`80.0%`** validated `MITIGATE` rate (`0.0%` `PREVENT`, `20.0%` `ABSTAIN`).
- *(Archived V1 drift on seeds `5000..5019` had `100%` detection, `0%` false alarms, `1.90`-step delay, and `55.0%` exact post-drift recovery.)*

---

## 7. Benchmark Visualizations (`results/charts/`)

![Accuracy vs Experiment Budget](results/charts/01_accuracy_vs_budget.svg)
![Prevention and Mitigation Rates by Family](results/charts/02_intervention_success_by_family.svg)
![Experimental Cost Comparison](results/charts/03_experimental_cost_comparison.svg)
![Minimum Dose Gap vs Exhaustive](results/charts/04_minimum_dose_gap.svg)
![Predicted vs Observed 7% Dose Risk](results/charts/05_predicted_vs_observed_risk_07.svg)
![Drift Detection and Recovery](results/charts/06_drift_detection_and_recovery.svg)

---

## 8. Mandatory Scientific Disclosures

1. **Synthetic Primary Evaluation:** Every metric reported above comes from synthetic causal arena generators; no production incident logs or live service experiments were tested.
2. **Random Baseline Outperforms on Some Final Metrics:** On the 100 fresh held-out environments, `random_selection` attains slightly higher final exact subset accuracy (`100.0%` vs. `98.0%`) and validated mitigation (`57.0%` vs. `54.0%`, coverage `62.0%` vs. `59.0%`) while spending higher average cost (`18.65` vs. `18.06`). Active EIG outperforms primarily on early-budget efficiency (Step 4: `95.0%` vs. `80.0%`).
3. **Zero Observed Errors Is Not a Universal Safety Proof:** `0.0%` `incorrect_rec` over 100 finite synthetic runs reflects conservative locked 95% confidence bounds, not an impossibility theorem against rare finite-sample false positives.
4. **Empirical Prediction Interval Undercoverage:** Untested `7%` PAVA bootstrap 95% intervals cover the 200-replica ground truth `85.6%` of the time (`9.4 pp` undercoverage).
5. **Seed Separation Across Suite Versions:** Archived V1 (`seeds 1000..4009`) and Fresh V2 (`1100..4109`) evaluate disjoint seeds (paired `rootzero_v1` vs. `rootzero_active` in `results/` shares identical `1100..4109` seeds), and V1 vs. V2 drift suites use different seed ranges (`5000..5019` vs. `6000..6019`).
6. **Post-Benchmark Optimizer Refinement:** A 4-line step-down guard in `rootzero/optimizer.py` (requiring `paired_risk_reduction_lcb_95 >= 0.10` before pre-lock mitigation refinement steps down) was added after `results/` CSVs were generated and is regression-tested by `tests/test_phase25_mitigation.py`.
7. **MAP Identification vs. Posterior Threshold Support:** Exact subset accuracy (`98.0%`) checks whether the highest-posterior subset matches ground truth; under noisy or multi-active regimes within 8 experiments, the true subset may rank `#1` (`MAP`) while its absolute posterior probability stays below the `0.90` `hypothesis_supported` cutoff.
8. **Statistical Power Ceiling of Locked `n = 48` Validation:** Passing `PREVENT` (`exact_binomial_upper_95 <= 0.15`) at `n = 48` requires `<= 2 / 48` (`4.17%`) failures, explaining why feasible single-control environments with true residual risk near `5–14%` frequently certify as `MITIGATE` (`54%`) or `ABSTAIN` (`41%`).
