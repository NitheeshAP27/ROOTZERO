# ROOTZERO — The AI That Learns by Intervening

> **Same symptoms. Different causes. Minimum intervention.**

SpectoV National Hackathon 2026 | Problem Statement: **SNH-AI-01 — CausalTwin**

---

## 1. Executive Summary

ROOTZERO is an autonomous causal digital twin and decision-validation engine for diagnosing and mitigating latency SLO violations (`> 150 ms`) across four operational controls (`cache`, `database`, `workers`, `logging`) without access to hidden fault labels. Instead of relying on passive telemetry correlation, ROOTZERO designs cost-aware active experiments (`do(knob, level)`), maintains an exact Bayesian posterior over all $2^4 = 16$ causal control subsets, learns nonparametric monotone dose-response curves, and issues interventions only after locked independent 48-replica statistical certification under a **PREVENT / MITIGATE / ABSTAIN** protocol.

---

## 2. Original Problem Statement & Why Correlation Fails

Complex cloud services routinely suffer recurring latency spikes whose observational telemetry looks indistinguishable across different failure modes:
- **Confounding and Collinearity:** Shared workload demand drives all subsystems upward together; regressions and tree-importance rankings split credit across correlated proxies.
- **Exact Observational Equivalence:** Two systems can emit bit-for-bit identical baseline latency, demand, pressure proxies, and event logs while failing for completely different underlying reasons (`workers` vs. `logging`). Under exact proxy symmetry, no passive model—linear OLS, Random Forest, or lagged correlation—can identify the true causal lever better than uniform guessing (`10.0%` exact subset accuracy across 40 fresh twin environments).

---

## 3. Signature Observationally Identical Twin Experiment

ROOTZERO resolves observational equivalence by querying a pair of causal twins (`System 1 / A` and `System 2 / B`, generated via `causal_arena.simulator.make_twin_pair`) whose public `observe()` telemetry arrays and workload event streams are mathematically identical (`np.array_equal == True`):

| Twin Property (Development Seed 7 Demo) | System A (Twins) | System B (Twins) |
| :--- | :--- | :--- |
| Baseline Observation & Event Stream | Identical (`180 ticks x 7 cols`) | Identical (`180 ticks x 7 cols`) |
| Hidden Active Control (Post-Hoc Reveal) | `('workers',)` | `('logging',)` |
| Active Experimental Inference (`do`) | `workers` (MAP posterior `0.737`, 8 trials) | `logging` (MAP posterior `0.731`, 8 trials) |
| Locked Certified Decision (`48` replicas) | `PREVENT` via `workers @ 30%` (risk `4.2%`, 95% exact UB `12.5%`) | `PREVENT` via `logging @ 30%` (risk `4.2%`, 95% exact UB `12.5%`) |
| Total Experimental Cost | `20.00` | `16.50` |

*Note: Seed `7` is a curated development smoke demonstration (`demo.py` / `Causal Arena`), not independent held-out benchmark evidence.*

---

## 4. Core Differentiating Capabilities

1. **Public/Evaluator Isolation Boundary:** `rootzero/` imports only typed public contracts (`observe()`, `do(knob, level)` in `rootzero/contracts.py`) and numerical libraries—never `causal_arena` or `evaluation` internals.
2. **Exact Subset Posterior + Deterministic Numerical Quadrature:** Evaluates all $16$ causal subsets via conjugate Gaussian linear regression and selects cost-normalized Expected Information Gain (EIG/cost) using 31-point Gauss-Hermite quadrature.
3. **Zero-Leakage Symmetry-Preserving Prior:** Gentle bounded observational OLS prior (`max_logit_tilt = 0.6`) collapses strictly to uniform `1/16` whenever observed pressure columns are equal.
4. **Nonparametric Dose-Response & Held-Out `7%` Prediction:** Uses Pool Adjacent Violators Algorithm (PAVA) isotonic curves with episode-level stratified bootstrap confidence intervals and lack-of-fit / non-monotonicity mismatch detection.
5. **Single-Pass Locked Certification (`PREVENT / MITIGATE / ABSTAIN`):** Never switches candidates after locking on an independent 48-replica batch; separates complete prevention (`exact 95% binomial UB <= 15%`), partial paired relief (`paired 95% LCB >= 10 pp` with remaining risk disclosed), and safe abstention (`ABSTAIN`).
6. **CUSUM Drift Adaptation & Structured Evidence Ledger:** Detects unannounced regime shifts via one-sided standardized residual CUSUM, applies consistent power-posterior tempering to sufficient statistics, replays post-shift evidence, and records every prior, trial, score, bound, and cost in JSON.

---

## 5. System Architecture

```mermaid
flowchart LR
    ENV["Causal Arena / System Interface\nobserve() and do(knob, level)"] -->|Public Telemetry & Events| PRIOR["Symmetry-Preserving\nObservational Prior"]
    PRIOR --> BAYES["16-Subset Conjugate Bayes\n(rootzero/bayes.py)"]
    BAYES -->|31-pt Gauss-Hermite EIG / Cost| SELECT["Active Experiment Selector"]
    SELECT -->|do(knob, 0.20)| ENV
    ENV -->|Paired Replica Trial| CUSUM["CUSUM Residual Monitor\n& Power-Posterior Tempering"]
    CUSUM --> BAYES
    BAYES -->|Posteriors & Inclusion| DR["PAVA Dose-Response +\nBootstrap UQ (dose_response.py)"]
    ENV -->|0%, 5%, 10%, 20% + Ext. Probes| DR
    DR -->|Locked Candidate (Pre-Lock)| VAL["Single-Pass 48-Replica\nLocked Validation (optimizer.py)"]
    ENV -->|Independent Validation Batch| VAL
    VAL --> DEC{"PREVENT / MITIGATE /\nABSTAIN"}
    DEC --> LEDGER["Structured JSON Evidence Ledger\n(rootzero/ledger.py)"]
    LEDGER --> UI["7-Page Streamlit Command Centre\n(app.py / dashboard/)"]
```

### Closed-Loop Operating Workflow

```mermaid
flowchart LR
    O["1. Observe\nBaseline telemetry &\nsuniform twin prior"] --> I["2. Intervene\nActive EIG/cost do()\nbatched replicas"]
    I --> D["3. Discover\n16-subset posterior &\nrestricted effects"]
    D --> V["4. Validate\nPAVA curve + locked 48-rep\nPREVENT / MITIGATE / ABSTAIN"]
    V --> A["5. Adapt\nCUSUM alarm -> temper\nweights & re-investigate"]
    A -.->|New regime| I
```

---

## 6. PREVENT / MITIGATE / ABSTAIN Decision Framework

| Outcome Category | Pre-Lock Criterion | Locked 48-Replica Statistical Requirement | Interpretation & Disclosure |
| :--- | :--- | :--- | :--- |
| **PREVENT** | Predicted 95% UB `<= 15%` (or near-qualifying cap prior to lock) | One-sided 95% Clopper-Pearson exact binomial upper bound `<= 0.15` (`<= 2 / 48` failures) | Smallest supported dose achieving SLO risk target among evaluated candidates. |
| **MITIGATE** | Prevention infeasible; predicted paired reduction 95% LCB `>= 10 pp` (or point `>= 15 pp` with LCB `>= 0`) | One-sided 95% adjusted paired risk-reduction LCB `>= 0.10` (`10 pp`) AND observed point reduction `>= 0.10` AND treated rate `<` control rate | Certified meaningful partial relief only; explicitly reports remaining failure risk and bounds. |
| **ABSTAIN** | No causal control supported, model mismatch, or infeasible within `<= 30%` bounds | Fails locked PREVENT and MITIGATE validation (or budget exhausted preserving validation reserve) | Refuses uncertified guesswork rather than re-rolling candidates post-validation. |

---

## 7. Actual Synthetic Benchmark Results (`results/`, Fresh Phase 2.5 Holdout)

All headline results below are computed from `100` fresh held-out synthetic environments (`80` independent twin-clustered units; `30` ordinary linear, `40` exact twins in 20 pairs, `20` held-out nonlinear threshold, `10` null control; seeds `1100–4109`, frozen before evaluation). See [`BENCHMARKS.md`](BENCHMARKS.md) for complete tables, CIs, and archived V1 comparisons.

| Method | Subset Acc. | PREVENT | MITIGATE | Forced / Uncert. | Incorrect Rec. | ABSTAIN | Validated Coverage | Mean Cost |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Observational OLS Regression** | 58.0% | 9.0% | 32.0% | 0.0% | 0.0% | 59.0% | 41.0% | 9.45 |
| **Observational Random Forest** | 45.0% | 10.0% | 33.0% | 0.0% | 0.0% | 57.0% | 43.0% | 10.18 |
| **Random Experiment Selection** | **100.0%** | 5.0% | **57.0%** | 0.0% | 0.0% | 38.0% | **62.0%** | 18.65 |
| **Greedy Benefit Selection** | 69.0% | 4.0% | 44.0% | 0.0% | 0.0% | 52.0% | 48.0% | 16.69 |
| **ROOTZERO V1 (Frozen Prevent-Only)** | 98.0% | 5.0% | 0.0% | 0.0% | 0.0% | 95.0% | 5.0% | 17.18 |
| **ROOTZERO V2 (Active EIG + Mitigate)** | **98.0%** | **5.0%** | **54.0%** | **0.0%** | **0.0%** | **41.0%** | **59.0%** | **18.06** |
| **Exhaustive Search V2 (Reference)** | 100.0% | 8.0% | 58.0% | 0.0% | 0.0% | 34.0% | 66.0% | 26.25 |
| **Ablation: No Observational Prior** | 98.0% | 5.0% | 53.0% | 0.0% | 0.0% | 42.0% | 58.0% | 18.11 |
| **Ablation: No Abstention (Forced)** | 98.0% | 5.0% | 54.0% | 28.0% | 13.0% | 0.0% | 59.0% (100% issued) | 19.05 |

Key measured highlights across synthetic evaluation suites:
- **Exact Twin Identification:** `100.0%` exact subset accuracy across all `40` fresh twin environments vs. `10.0%` for both Observational OLS and Random Forest and `35.0%` for Greedy Benefit.
- **V1 → V2 Coverage Gain:** On identical fresh environments, separating MITIGATE certification increased total validated coverage from `5.0%` (V1) to `59.0%` (V2: `5.0%` PREVENT + `54.0%` MITIGATE) with `0.0%` observed incorrect recommendations (`41.0%` safe abstention).
- **Early-Budget Efficiency:** At discovery Step `4`, `ROOTZERO V2` achieves `95.0%` exact subset accuracy (`mean cost 4.80`) vs. `80.0%` for Random Selection (`cost 5.70`) and `66.0%` for Greedy Benefit (`cost 4.88`).
- **Continuous Drift Recovery:** On `20` fresh held-out drift environments (`seeds 6000–6019`), CUSUM detected `95.0%` (`19/20`) of shifts with `0.0%` false alarms, `1.37`-step mean detection delay, and `90.0%` exact post-drift causal subset recovery (`80.0%` post-drift MITIGATE).

---

## 8. Technology Stack

- **Core Inference & Numerical Computing:** Python 3.12, `numpy`, `scipy` (Gauss-Hermite quadrature, Clopper-Pearson Beta quantiles, chi-square lack-of-fit, Student-t)
- **Simulation & Benchmarking:** Isolated `causal_arena` simulator, cluster bootstrap evaluator, pure-NumPy CART Random Forest baseline, SVG scientific plotter (`evaluation/plots.py`)
- **Interactive Dashboard:** `streamlit`, `plotly`, `pandas`
- **Automated Verification:** `pytest` (68 unit, statistical, benchmark, and `AppTest` UI integration tests)

---

## 9. Repository Directory Structure

```text
ROOTZERO_STARTER/
├── .streamlit/config.toml           # Dark navy/slate/teal Streamlit theme
├── app.py                           # Streamlit 7-page Command Centre entry point
├── demo.py                          # Quick seed-7 observationally identical twin demo
├── requirements.txt                 # Core runtime & UI dependencies
├── requirements-lock.txt            # Exact pinned environment package versions
├── MASTER_SPEC.md                   # Frozen v5.0 engineering specification
├── ARCHITECTURE.md                  # Mathematical formulation & module design
├── BENCHMARKS.md                    # Complete synthetic benchmark & ablation report
├── DEMO_GUIDE.md                    # Step-by-step live judge walkthrough
├── LIMITATIONS.md                   # Scope boundaries & planned Phase 6+ research
├── causal_arena/
│   └── simulator.py                 # Isolated causal twin, nonlinear & drift simulator
├── rootzero/
│   ├── contracts.py                 # Public Environment/Observation/Trial contracts
│   ├── bayes.py                     # 16-subset Bayes inference, GH-EIG & CUSUM drift
│   ├── dose_response.py             # PAVA monotone curve, Wilson/bootstrap & mismatch
│   ├── optimizer.py                 # Single-pass locked PREVENT/MITIGATE/ABSTAIN
│   ├── ledger.py                    # Machine-readable JSON Evidence Ledger builder
│   └── pipeline.py                  # End-to-end investigate -> optimize pipeline
├── dashboard/
│   ├── theme.py                     # Design tokens, KPI cards & status badges
│   ├── data_loader.py               # Null-safe CSV/JSON loaders & complete accounting
│   ├── state.py                     # Session state, config invalidation & truth guard
│   ├── charts.py                    # Interactive Plotly scientific visualizations
│   └── pages.py                     # Renderers for all 7 Streamlit pages
├── evaluation/
│   ├── baselines.py                 # OLS, pure-NumPy RF, random, greedy, exhaustive
│   ├── metrics.py                   # Subset F1, oracle grid & cluster bootstrap CIs
│   ├── benchmark.py                 # Quick / full / fresh benchmark runner
│   ├── drift_benchmark.py           # 20-environment continuous causal drift runner
│   └── plots.py                     # Deterministic SVG chart generator
├── results/                         # Phase 2.5 fresh V1 vs V2 artifacts & charts
│   ├── v1/                          # Frozen Phase 2 V1 benchmark archive & charts
│   └── charts/                      # 6 generated SVG scientific charts
├── docs/screenshots/                # Reserved local UI screenshot directory
└── tests/                           # 68 automated unit, benchmark & AppTest checks
```

---

## 10. Installation, Testing & Launch Commands

Run from the repository root (`Windows PowerShell` or `bash`):

```powershell
# 1. Create and activate Python 3.12 virtual environment (if not already present)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt
# Or for exact pinned versions: pip install -r requirements-lock.txt

# 3. Run all 68 automated tests (arena, Bayes, optimizer, benchmark, AppTest UI)
.\.venv\Scripts\python.exe -m pytest -v

# 4. Run the developer twin smoke demo (seed 7)
.\.venv\Scripts\python.exe demo.py

# 5. Launch the interactive 7-page Command Centre
.\.venv\Scripts\streamlit.exe run app.py
```

### Benchmark Reproduction Commands

```powershell
# Quick development sanity check (~15 environments)
.\.venv\Scripts\python.exe -m evaluation.benchmark --mode quick --out-dir results_quick

# Regenerate charts from existing benchmark CSVs
.\.venv\Scripts\python.exe -c "from evaluation.plots import generate_all_charts; generate_all_charts('results')"

# Re-run the full 100-environment fresh V1/V2 benchmark (~29 min on CPU; preserves archived results/v1/)
.\.venv\Scripts\python.exe -m evaluation.benchmark --mode fresh --out-dir results_fresh_verify
.\.venv\Scripts\python.exe -m evaluation.drift_benchmark
```

---

## 11. Live Demonstration Overview

See [`DEMO_GUIDE.md`](DEMO_GUIDE.md) for the exact 14-step judge walkthrough covering:
1. Opening `Overview` and launching `Causal Arena` (`seed = 7`) to show bit-for-bit identical telemetry (`180 x 7`) and workload events.
2. Executing autonomous active-EIG interventions on both twins without revealing ground truth, showing System A discovering `workers` and System B discovering `logging`.
3. Revealing post-hoc ground truth, inspecting 16-subset horizontal posteriors and restricted causal evidence graphs in `Causal Investigation Lab`, verifying untested `7%` dose predictions in `Intervention Studio`, triggering an unannounced mechanism shift in `Continuous Causal Drift Lab`, auditing V1 vs. V2 outcomes in `Scientific Benchmark`, and exporting the full JSON `Evidence Ledger`.

---

## 12. Scientific Limitations & Planned Research

- **Synthetic Primary Evaluation:** All 100-environment and 20-drift-environment benchmarks use controlled synthetic causal generators (`ordinary`, `twins`, held-out `nonlinear`, `null_control`, `drift`), not production telemetry.
- **Partial Structure & Conservative Validation:** Edges reflect restricted control-to-outcome intervention effects, not full internal DAG recovery; `PREVENT <= 15%` at `n = 48` requires `<= 2 / 48` (`4.17%`) observed failures.
- **Random Baseline Final Metrics & 7% Undercoverage:** `Random Selection` exceeds `ROOTZERO V2` on final subset accuracy (`100.0%` vs. `98.0%`) and validated mitigation (`57.0%` vs. `54.0%`) at slightly higher cost (`18.65` vs. `18.06`), and empirical 95% bootstrap coverage at the untested `7%` dose is `85.6%` (`9.4 pp` below nominal).

Full disclosures and the 6-item **Planned Advanced Research Roadmap** (joint multi-control optimization, persistent cross-session causal priors, live sandbox telemetry testing, adaptive replica allocation, nonlinear interaction inference, and expanded structural discovery) are documented in [`LIMITATIONS.md`](LIMITATIONS.md).
