# ROOTZERO — The AI That Learns by Intervening

> **Same symptoms. Different causes. Minimum intervention.**

SpectoV National Hackathon 2026 | Problem Statement: **SNH-AI-01 — CausalTwin**  
Active Branch: `advanced-research` (`v1.2-memory` / commit `8066eff`) | Protected Stable Release: `master` (`v1.0-stable`)

---

## 1. Executive Summary

ROOTZERO is an autonomous causal digital twin and decision-validation engine for diagnosing and mitigating latency SLO violations (`> 150 ms`) across four operational controls (`cache`, `database`, `workers`, `logging`) without access to hidden simulator fault labels. Rather than stopping at passive telemetry correlation, ROOTZERO designs cost-aware active interventions (`do()` / `do_joint()`), updates exact conjugate Bayesian posteriors across all $2^4 = 16$ causal control subsets, learns nonparametric monotone single- and pairwise joint dose-response curves, persists validated public evidence safely across episodes via local SQLite memory, detects unannounced causal drift via CUSUM + power-posterior tempering, and certifies recommendations strictly after single-pass independent 48-replica statistical validation (**PREVENT / MITIGATE / ABSTAIN**).

*Scope disclosure: All reported quantitative evaluations are conducted on synthetic digital twin environments (`causal_arena`); no live production telemetry or global optimality proof is claimed.*

---

## 2. Originality & Problem Statement (`SNH-AI-01 — CausalTwin`)

### Why Passive Correlation Fails
Operational cloud telemetry exhibits severe confounding and observational equivalence:
- **Collinearity:** Workload demand drives all subsystem pressure proxies upward simultaneously, causing regression and tree feature-importance models to misallocate causal credit.
- **Exact Observational Equivalence:** Two systems can produce bit-for-bit identical baseline telemetry (`180 ticks x 7 columns`) and identical workload event streams while failing from completely different root causes (`workers` vs. `logging`). Across `40` fresh synthetic twin environments, passive OLS Regression and Random Forest both score **`10.0%`** exact subset accuracy—indistinguishable from chance guessing on twin structures.

### What Makes ROOTZERO Original
1. **Twin-Fair Experimental Inference:** A bounded OLS observational prior (`max_logit_tilt = 0.6`) strictly collapses to uniform `1/16` whenever subsystem pressures are equal, forcing active `do(knob, level)` experimentation to break observational symmetry.
2. **Paired Counterfactual Replication Inside `do()`:** Every experimental query evaluates matched control and treatment disturbances across independent 24-replica batches (`0%` = exact sham), while keeping simulator weights, seeds, and generator family labels strictly isolated from `rootzero/`.
3. **Separated Discovery vs. Safety-Gated Action (`PREVENT / MITIGATE / ABSTAIN`):** Reaching `>= 90%` discovery confidence never authorizes action automatically; every recommendation must clear an independent single-pass `48`-replica locked statistical check without post-validation candidate switching.
4. **Latency-Space Joint Multi-Control Modeling (Phase 8.1):** Combines marginal single-control models in paired latency space (`JointResponseModel`) to avoid naive additive failure probability errors, quantifies interaction calibration (`calibration_factor`, sub-/super-additive detection), and compares weighted operational cost against single-control candidates.
5. **Contradiction-Safe Persistent Causal Memory (Phase 8.2):** Reuses validated SQLite knowledge conservatively (strictly capped `< 0.90` threshold so fresh confirmation is mandatory), automatically detects twin/regime contradictions, downweights stale records for audit without erasing history, and reverts cleanly to fresh Bayesian inference.

---

## 3. Signature Observationally Identical Twin Experiment

On Development Seed `7` (`demo.py` and `Causal Arena`), Twin A and Twin B expose bitwise-identical baseline observations (`np.array_equal == True`) while masking disjoint mechanisms:

| Property (Development Seed 7 Demo) | System A (`twins`) | System B (`twins`) |
| :--- | :--- | :--- |
| Baseline Observation & Events | Identical (`180 ticks x 7 cols`) | Identical (`180 ticks x 7 cols`) |
| Revealed Truth (Post-Hoc Only) | `('workers',)` | `('logging',)` |
| Active Bayesian Discovery | `['workers']` (`p = 0.737`, 8 trials) | `['logging']` (`p = 0.731`, 8 trials) |
| Locked 48-Replica Certification | `PREVENT` via `workers @ 30%` (risk `4.2%`, 95% exact UB `12.5%`) | `PREVENT` via `logging @ 30%` (risk `4.2%`, 95% exact UB `12.5%`) |
| Total Experimental Cost | `20.00` | `16.50` |

*Note: Seed `7` is an interactive development demonstration (`demo.py` / `Causal Arena`), not independent held-out benchmark evidence.*

---

## 4. System Architecture (`v1.2-memory`)

```mermaid
flowchart LR
    ENV["Causal Arena / Public Contract<br/>observe(), do(), do_joint()"] -->|Public Telemetry & Events| PRIOR["Symmetry-Preserving<br/>Observational Prior"]
    MEM[("Local SQLite Causal Memory<br/>(rootzero/memory.py)<br/>Compatibility + Similarity Gate")] <-->|"Conservative Prior (<0.76) &<br/>Fresh Ledger Audit Persistence"| BAYES["16-Subset Conjugate Bayes<br/>31-pt GH EIG/Cost & Conflict Revert<br/>(rootzero/bayes.py)"]
    PRIOR --> BAYES
    BAYES -->|do(knob, 0.20)| ENV
    ENV -->|Paired Trial| CUSUM["CUSUM Drift Monitor<br/>Temper + Mark Memory Stale"]
    CUSUM --> BAYES
    BAYES -->|Supported Knobs & Posterior| DR["Single & Joint Dose-Response<br/>PAVA + Paired Latency Composition<br/>(dose_response.py / joint_response.py)"]
    ENV -->|Single & Optional Joint Probes| DR
    DR -->|Locked Stage-1 Candidate| VAL["Single-Pass 48-Replica<br/>Locked Validation<br/>(optimizer.py)"]
    ENV -->|Independent 2x24 Replicas| VAL
    VAL --> DEC{"PREVENT / MITIGATE /<br/>ABSTAIN"}
    DEC --> LEDGER["JSON Evidence Ledger<br/>Reconciled Budgets & Memory Accounting<br/>(rootzero/ledger.py)"]
    LEDGER --> UI["7-Page Streamlit Command Centre<br/>(app.py / dashboard/)"]
```

---

## 5. Seven-Page Interactive Command Centre (`app.py`)

| Page | Purpose & Implemented Capabilities |
| :--- | :--- |
| **1. Overview** | Displays hero positioning, 5-stage workflow (**Observe → Intervene → Discover → Validate → Adapt**), dynamic benchmark KPIs read strictly from CSV/JSON artifacts, V1 vs. V2 comparison, and quick navigation into `Causal Arena`. |
| **2. Causal Arena** | Interactive Twin Pair workspace (`seed = 7` default): verifies bitwise baseline equality, executes autonomous active EIG discovery + locked validation on System A and B (including optional joint search toggle), offers isolated manual `do()` probing, and masks ground truth until post-hoc reveal. |
| **3. Causal Investigation Lab** | Deep inspection of 16-subset horizontal posteriors vs. priors, marginal inclusions, restricted control-to-outcome evidence graphs, entropy progression, single-environment runner (`ordinary`, `twins`, `nonlinear`, `null_control`), and **Causal Memory** controls (`Enable Persistent Causal Memory`, `Persist Fresh Evidence to Store`, `Compare vs. Matched No-Memory Baseline`, and `Clear Knowledge Store`). |
| **4. Intervention Studio** | Separates **Observed Probes**, **Predicted PAVA Dose-Response Curves** (Wilson/bootstrap uncertainty bounds + live untested `7%` verification button), **Locked 48-Replica Validation**, and the **Joint Multi-Control vs. Single-Control Comparison & Interaction Diagnostics** expander (`weighted_operational_cost`, calibration factor, interaction type, downstream pressure reductions). |
| **5. Continuous Causal Drift Lab** | Executes unannounced live mid-run regime shifts (`_change_regime()` hidden from engine) using rolling standardized CUSUM monitoring, consistent power-posterior tempering, and post-shift recovery; also loads `results/drift_results.csv`. |
| **6. Scientific Benchmark** | Read-only interactive explorer of Archived V1 (`results/v1/`) and Fresh Phase 2.5 (`results/`) suites, complete 100% outcome accounting audit (`issued` vs. `validated` vs. `forced` vs. `incorrect`), empirical `7%` undercoverage disclosures, budget curves, and honest baseline comparisons. |
| **7. Evidence Ledger** | Complete machine-readable JSON audit trail covering priors/posteriors, reconciled multi-stage costs, chronological trials, separate post-investigation `7%` checks, **Causal Memory & Experiment Reuse Accounting** (retrieved/accepted/rejected records, age, similarity, trust, conflicts, SQLite inspector, benchmarked savings), and JSON download. |

---

## 6. Stable (`v1.0-stable`) vs. Advanced (`v1.2-memory`) Comparison

| Dimension | Stable Release (`master`, `v1.0-stable`) | Advanced Research (`advanced-research`, `v1.2-memory`) |
| :--- | :--- | :--- |
| **Control Action Contract** | Single-control `observe()` and `do(knob, level)` | Backward-compatible `do()` + simultaneous `do_joint({knob: dose})` |
| **Dose-Response Modeling** | Single-control PAVA isotonic curves + bootstrap UQ | Retains PAVA single models + adds paired latency-space `JointResponseModel` & interaction calibration |
| **Intervention Optimization** | Single-knob discrete search + 48-replica locked validation | Adds constrained 2-control optimization minimizing `weighted_operational_cost` (`enable_joint=False` by default) + single fallback |
| **Cross-Episode Knowledge** | Cold-start uniform / symmetric observational prior per run | Adds local SQLite `CausalMemoryStore`, compatibility gating, conservative conjugate initialization (`enable_memory=False` by default), contradiction reversion & drift stale-marking |
| **Automated Test Suite** | `68` passing tests | **`80` passing tests** (`68` stable + `6` Phase 8.1 joint + `6` Phase 8.2 memory tests) |

---

## 7. Verified Synthetic Benchmark Results

All three benchmark suites use disjoint seed allocations and are kept strictly separate below. Complete cluster-bootstrapped tables live in [`BENCHMARKS.md`](BENCHMARKS.md).

### A. Stable Benchmark — `100` Synthetic Environments (`results/`, Phase 2.5 Held-Out)
*(Seeds `1100–4109`; `80` twin-clustered units across `30` ordinary, `40` twins, `20` held-out nonlinear, `10` null control)*

- **`98.0%`** leading causal subset accuracy (`ROOTZERO V2` active EIG vs. `58.0%` OLS, `45.0%` Random Forest, `69.0%` Greedy, `100.0%` Random Selection).
- **`100.0%`** identification accuracy across all **`40` twin environments** (vs. `10.0%` OLS and Random Forest).
- Validated recommendation coverage increased from **`5.0%`** (frozen V1 prevent-only: `5.0%` PREVENT, `95.0%` ABSTAIN) to **`59.0%`** (V2: **`5.0%` PREVENT + `54.0%` MITIGATE**, `41.0%` ABSTAIN, **`0.0%`** incorrect recommendations).
- **`29.2 percentage points`** (`29.17 pp`) conditional mean absolute risk reduction among validated recommendations (`17.2 pp` unconditional across all 100 environments).
- **Continuous Drift (`results/drift_results.csv`, 20 envs `6000–6019`):** `95.0%` shift detection, `0.0%` false alarms, `1.37`-step delay, `90.0%` post-drift exact subset recovery.

### B. Phase 8.1 Joint Multi-Control Benchmark — `28` Multi-Cause Synthetic Environments (`results/advanced/joint_intervention/`)
*(Fresh held-out multi-cause seeds `7100–7307`; `24` clusters across ordinary, paired multi-cause twins, and nonlinear regimes under matched `total_cost_budget = 25.0`)*

- **Conditional risk reduction** (among validated recommendations) increased from **`28.1 pp`** (`single_frozen`) to **`52.3 pp`** (`joint_multi_control`).
- **Unconditional risk reduction** (across all 28 environments) increased from **`22.1 pp`** (`single_frozen`) to **`39.2 pp`** (`joint_multi_control`).
- **`0.0%`** observed incorrect recommendations across all 28 environments under both modes (`71.4%` joint recommendation share; `100.0%` coverage on multi-cause twin clusters vs. `62.5%` single).
- **Honest Tradeoffs Disclosed:** Joint mode incurred higher mean weighted operational cost (`50.38` vs. `22.02`), higher mean experimental cost (`23.91` vs. `20.18`), slightly higher overall abstention (`25.0%` vs. `21.4%`), and **`0.0%`** certified joint `PREVENT` (`0/28` vs. `3.6%` / `1/28` for `single_frozen`).

### C. Phase 8.2 Persistent Causal Memory Benchmark — `24` Synthetic Environments, Three Modes (`results/advanced/causal_memory/`)
*(Fresh held-out seeds `8101–8504`, `21` clusters across repeated compatible, identical twins, changed mechanism, unseen, and drift scenarios; separate historical warmup `8021–8054`; `72` total evaluated runs)*

- **`100.0%`** exact causal subset accuracy across all three evaluation modes (`no_memory`, `with_memory`, and `stale_or_incompatible_memory`).
- **`0.0%`** incorrect recommendations observed across all **`72` evaluated runs** (`0/72`), including under `168` deliberately poisoned/incompatible records per episode in the `stale_or_incompatible_memory` suite (`24/24` conflicts detected and neutralized).
- **`12.6%`** experimental cost savings across the **`6` repeated compatible environments** (`16.87` vs. `19.30` mean cost, saving `1.67` experiments per run).
- **`3.1%`** overall experimental cost savings across all **`24` evaluation environments** (`21.10` vs. `21.78` mean cost; `17.88` vs. `18.46` mean fresh experiments).
- **Retained Safety Guarantees & Disclosed Limitations:** Independent 48-replica locked validation was strictly retained (`max_prior_probability <= 0.76 < 0.90`); **two negative-transfer cases** occurred (`mem_rep_8102` and `mem_twin_8201_A`), where narrowed dose probes shifted `MITIGATE -> ABSTAIN` while keeping `100.0%` causal subset accuracy and `0` incorrect recommendations.

---

## 8. Installation, Testing & Reproduction (Python 3.12)

Run from the repository root (`Windows PowerShell` shown):

```powershell
# 1. Create & activate Python 3.12 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
pip install -r requirements.txt
# Or exact environment lockfile: pip install -r requirements-lock.txt

# 3. Verify all 80 automated tests (zero failures)
.\.venv\Scripts\python.exe -m pytest -v

# 4. Run CLI seed-7 twin demonstration
.\.venv\Scripts\python.exe demo.py

# 5. Launch interactive 7-page Streamlit dashboard
.\.venv\Scripts\streamlit.exe run app.py
```

### Benchmark Reproduction Commands

```powershell
# Quick development sanity check (~15 environments)
.\.venv\Scripts\python.exe -m evaluation.benchmark --mode quick --out-dir results_quick

# Stable 100-environment V1/V2 benchmark (~29 min CPU; writes to a separate verify dir)
.\.venv\Scripts\python.exe -m evaluation.benchmark --mode fresh --out-dir results_fresh_verify
.\.venv\Scripts\python.exe -m evaluation.drift_benchmark --out-dir results_fresh_verify

# Phase 8.1 focused multi-cause joint benchmark (~5 min CPU -> results/advanced/joint_intervention/)
.\.venv\Scripts\python.exe -m evaluation.joint_benchmark

# Phase 8.2 focused causal memory benchmark (~1 min CPU -> results/advanced/causal_memory/)
.\.venv\Scripts\python.exe -m evaluation.causal_memory_benchmark
```

---

## 9. Repository Layout

```text
ROOTZERO_STARTER/
├── app.py                                 # 7-page Streamlit Command Centre entry point
├── demo.py                                # Seed-7 CLI observationally identical twin demo
├── MASTER_SPEC.md                         # Frozen v5.0 engineering specification
├── ARCHITECTURE.md                        # System math, contracts, joint & memory design
├── BENCHMARKS.md                          # Complete stable, Phase 8.1 & Phase 8.2 reports
├── DEMO_GUIDE.md                          # Verified <= 4m 45s live judge demonstration script
├── LIMITATIONS.md                         # Synthetic scope, empirical gaps & roadmap
├── causal_arena/simulator.py              # Isolated synthetic twin/nonlinear/drift arena
├── rootzero/
│   ├── contracts.py                       # Public Observation, Trial, JointTrial & costs
│   ├── bayes.py                           # 16-subset Bayes, GH-EIG, CUSUM & conflict revert
│   ├── dose_response.py                   # Single-control PAVA, Wilson/bootstrap & mismatch
│   ├── joint_response.py                  # Phase 8.1 paired latency composition & interaction UQ
│   ├── memory.py                          # Phase 8.2 SQLite knowledge store & reuse prior
│   ├── optimizer.py                       # Single & joint Stage-1/Stage-2 locked validator
│   ├── ledger.py                          # JSON Evidence Ledger + memory reuse accounting
│   └── pipeline.py                        # End-to-end investigate -> optimize pipeline
├── dashboard/                             # Theme tokens, state/isolation, Plotly charts & 7 pages
├── evaluation/                            # Baselines, cluster bootstrap, joint & memory suites
├── results/                               # Archived v1/, fresh Phase 2.5, & results/advanced/
└── tests/                                 # 80 automated tests (pytest -v)
```

---

## 10. Key Disclosures & Limitations

- **Synthetic Evaluation Only:** All quantitative findings across all three benchmarks rely exclusively on synthetic generators (`ordinary`, `twins`, `nonlinear`, `null_control`, `drift`); real microservice validation remains future work.
- **No Global Optimality or Impossibility Proof:** Recommended doses certify `smallest_validated_among_evaluated` on finite `n = 48` locked replicas; `0.0%` observed incorrect recommendations reflects conservative 95% confidence bounds, not a formal impossibility guarantee.
- **Honest Tradeoffs & Empirical Bounds:** `Random Selection` exceeds `ROOTZERO V2` slightly on final 100-env subset accuracy (`100%` vs `98%`) at higher mean cost; untested `7%` bootstrap 95% intervals cover `85.6%` (`9.4 pp` undercoverage); Phase 8.1 increases operational cost on multi-cause mitigation; Phase 8.2 showed two negative-transfer abstentions. Full analysis lives in [`LIMITATIONS.md`](LIMITATIONS.md).
