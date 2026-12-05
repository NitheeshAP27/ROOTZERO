# ROOTZERO Live Demonstration Walkthrough (Judge Guide)

> **Important Scope Notice:** Development twin **Seed 7** (`Causal Arena` / `demo.py`) is a curated development demonstration used to illustrate ROOTZERO's closed-loop mechanics interactively. Independent quantitative evaluation rests exclusively on the held-out suites documented in [`BENCHMARKS.md`](BENCHMARKS.md).

---

## Pre-Demo Launch & Quick Health Check

From the repository root:

```powershell
# Launch the 7-page Command Centre
.\.venv\Scripts\streamlit.exe run app.py
```

Verify the sidebar shows all 7 navigation pages:
`Overview`, `Causal Arena`, `Causal Investigation Lab`, `Intervention Studio`, `Continuous Causal Drift Lab`, `Scientific Benchmark`, `Evidence Ledger`.

---

## Step-by-Step Walkthrough (Estimated Time: 5–7 Minutes)

### Step 1 — Introduce the Problem (`Overview`)
1. Point out the hero tagline on **Overview**: *"Don't just predict failures. Discover what causes them. — Same symptoms. Different causes. Minimum intervention."*
2. Briefly walk across the 5-stage strip (**Observe → Intervene → Discover → Validate → Adapt**) and the dynamic synthetic KPI cards (`98.0%` exact subset accuracy, `5.0%` validated PREVENT + `54.0%` validated MITIGATE = `59.0%` coverage vs. `5.0%` in frozen V1, `0.0%` observed incorrect recommendations).
3. Click **`Launch Causal Arena (Twin Demo)`**.

### Step 2 — Present Observationally Identical Twins (`Causal Arena`, Seed 7)
1. Confirm the sidebar **Twin Pair Seed** is set to **`7`** (defaults: `max_experiments=8`, `discovery_budget=12.0`, `total_cost_budget=25.0`, `target_risk=0.15`, `Enable MITIGATE` checked).
2. Point to the top KPI cards:
   - **Observational Equality Verification:** `EXACT MATCH` (`180 ticks x 7 features`, identical workload event stream).
   - **Evaluator Ground Truth:** `HIDDEN / MASKED` (never exposed to the intelligence engine).
3. Expand **Baseline Telemetry & Event Streams** to visually confirm overlaid baseline latencies and identical pressure proxies across System A and System B.

### Step 3 — Execute Live Autonomous Twin Discovery (`Causal Arena`)
1. Click **`Run Autonomous ROOTZERO Investigation`** above the telemetry panel.
2. Observe the live progress indicator executing System A and System B sequentially without ground-truth access.
3. Inspect the side-by-side result cards once complete:
   - **System A:** Identifies **`workers`** as the leading hypothesis (`p ≈ 0.737`, 8 discovery trials, discovery vs. complete cost `20.00`), and certifies **`PREVENT`** via **`workers @ 30%`** (validated risk `4.2%`, 95% exact UB `12.5% <= 15%`, `n = 48` replicas).
   - **System B:** Identifies **`logging`** as the leading hypothesis (`p ≈ 0.731`, 8 discovery trials, complete cost `16.50`), and certifies **`PREVENT`** via **`logging @ 30%`** (validated risk `4.2%`, 95% exact UB `12.5% <= 15%`, `n = 48` replicas).
4. Click **`Reveal Evaluator Ground Truth`** to confirm post-hoc that System A's true hidden mechanism was `('workers',)` and System B's was `('logging',)`.

*(Tip: To demonstrate `MITIGATE` or `ABSTAIN` live afterward, inspect `Single Lab Run` in Investigation Lab with `ordinary` seed `2` -> `MITIGATE` on `workers`, or `null_control` / `ordinary` seed `5` -> `ABSTAIN` with plain-language certification reasons.)*

### Step 4 — Inspect Posterior Evidence (`Causal Investigation Lab`)
1. Navigate to **`Causal Investigation Lab`** and switch between **`Arena System A`** and **`Arena System B`**.
2. Point out:
   - **Horizontal 16-Subset Posterior Bars:** Separates leading hypothesis probability from diamond observational priors (`1/16` uniform on twins) and the `90%` joint threshold.
   - **Marginal Inclusion Probabilities & Restricted Causal Evidence Graph:** Shows experimental support per control (`P(knob in S)`) vs. non-supported observational associations, clearly noting that edges reflect total control-to-outcome intervention effects, not full internal DAG discovery.
   - **Entropy Progression:** Clean hoverable curve tracking Bayes uncertainty drop across experimental steps.

### Step 5 — Explore Dose-Response & Fresh 7% Verification (`Intervention Studio`)
1. Navigate to **`Intervention Studio`**.
2. Point out the reconciled cost strip distinguishing **Discovery Cost**, **Dose-Response Cost**, **Locked Validation Cost**, and **Complete Investigation Cost**.
3. Show the failure-risk and risk-reduction curves separating:
   - **Observed Exploration Probes** (Wilson 95% CI),
   - **Predicted PAVA Curve** (bootstrap 95% CI + conservative bounds), and
   - **Locked Independent Validation** (`48` replicas, exact binomial UB).
4. Locate **Untested 7% Intervention Prediction** (`predicted risk ≈ 63.3%`, CI `[50.0%, 78.3%]`, `158.4 ms`) and click **`Run Fresh 7% Verification Batch`** to run 24 live independent replicas and verify error vs. the predicted interval (recorded separately without modifying locked validation).

### Step 6 — Trigger Continuous Drift Adaptation (`Continuous Causal Drift Lab`)
1. Navigate to **`Continuous Causal Drift Lab`** (`seed = 6000`, `CUSUM threshold = 4.5`, `temper factor = 0.05`).
2. Click **`Run Live Drift Experiment`**.
3. Show Pre-Drift belief, the **Engine CUSUM Alarm** step triggering power-posterior tempering and weighted replay, and Post-Drift recovery. Toggle **Show Evaluator-Derived Regime Annotations** to display hidden shift step, evaluator-derived detection delay, and false-alarm count.

### Step 7 — Review Independent Held-Out Evidence & Audit Ledger (`Scientific Benchmark` & `Evidence Ledger`)
1. Open **`Scientific Benchmark`**:
   - Switch between **Fresh Phase 2.5 Paired Benchmark (`results/`)** and **Archived V1 (`results/v1/`)**.
   - Expand **Complete Outcome Accounting Audit** showing all 10 methods summing to `100%` (including `28.0%` forced-uncertified vs. `13.0%` incorrect in `Ablation: No Abstention`).
   - Highlight the honest comparison disclosures (`Random Selection` final accuracy/coverage vs. ROOTZERO's Step-4 cost advantage, empirical `85.6%` 7%-dose CI coverage vs. nominal `95%`).
2. Open **`Evidence Ledger`**:
   - Inspect reconciled budgets, chronological timeline, separate `Post-Investigation 7% Verification Log`, and click **`Download JSON Evidence Ledger`**.

---

## Technical Fallback Plan (If Live Execution Encounters Issues)

1. **CLI Twin Proof Without Streamlit:** Run `.\.venv\Scripts\python.exe demo.py` to reproduce System 1 (`workers`) and System 2 (`logging`) on Seed 7 directly in the terminal and refresh `smoke_results.json`.
2. **Pre-Recorded Evidence Ledger Inside Dashboard:** On the **`Evidence Ledger`** page, select **`Archived smoke_results.json`** from **Select Ledger Source** to inspect complete Seed-7 System 1 & System 2 posteriors, trials, and locked validation records without re-running the simulator.
3. **Static Benchmark & Drift Visuals:** Open **`Scientific Benchmark`** and the **`Recorded Drift Benchmark`** tab on **`Continuous Causal Drift Lab`** (backed directly by `results/*.csv`), or view the standalone charts under `results/charts/*.svg`.
