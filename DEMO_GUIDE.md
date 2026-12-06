# ROOTZERO Live Demonstration Walkthrough (4-Minute 30-Second Judge Script)

> **Important Scope Disclosure:** Live interactive demonstrations (`Seed 7`, `Seed 7111`, `Seed 6000`) use the isolated synthetic `causal_arena` digital twin simulator to illustrate ROOTZERO's mechanics live on CPU. All headline quantitative claims rest solely on the separated synthetic benchmark suites documented in [`BENCHMARKS.md`](BENCHMARKS.md).

---

## Pre-Demo Launch (Before Timer Starts)

```powershell
# Start from clean knowledge store so Step 5 shows a fresh Episode 1 -> Episode 2 transition
if (Test-Path .rootzero_memory.sqlite) { Remove-Item .rootzero_memory.sqlite }
.\.venv\Scripts\streamlit.exe run app.py
```

Verify the 7-page sidebar renders cleanly (`Overview`, `Causal Arena`, `Causal Investigation Lab`, `Intervention Studio`, `Continuous Causal Drift Lab`, `Scientific Benchmark`, `Evidence Ledger`).

### Exact Verified Demo Configuration Summary

| Demo Segment | Page | Exact Settings & Seed | Verified Reproducible Outcome |
| :--- | :--- | :--- | :--- |
| **1–3. Identical Twins + Active Discovery + Validated What-If** | `Causal Arena` → `Causal Investigation Lab` → `Intervention Studio` | Twin Seed **`7`**, `max_experiments=8`, `discovery_budget=12.0`, `total_cost_budget=25.0`, `target_risk=0.15`, `Enable MITIGATE=True`, `Joint Search=True` | `obs_A == obs_B` exact match; System A certifies **`PREVENT` (`workers @ 30%`, `4.2%` risk, `12.5%` 95% UB, cost `20.00`)**; System B certifies **`PREVENT` (`logging @ 30%`, `4.2%` risk, `12.5%` 95% UB, cost `16.50`)**; live `7%` verification check matches predicted curve separately. |
| **4. Joint Multi-Control Optimization** | `Causal Investigation Lab` → `Intervention Studio` | Generator Family **`ordinary`**, Seed **`7111`**, Budget **`25.0`**, **`Joint Search = Checked`**, `Enable Persistent Causal Memory = Unchecked` | Hidden truth `('database', 'workers', 'logging')`. Single-control certifies `MITIGATE` (`workers @ 20%`, `22.9 pp` reduction, `66.7%` remaining risk); Joint certifies **`MITIGATE (JOINT)` via `logging @ 30% + workers @ 30%`**, doubling paired reduction to **`45.8 pp`** (`95% LCB 30.7 pp`, residual risk **`41.7%`**, `141.9 ms`, weighted op cost `63.0`). |
| **5. Persistent Causal Memory & Reuse** | `Causal Investigation Lab` → `Evidence Ledger` | Family **`ordinary`**, Seed **`7111`**, Budget **`25.0`**, **`Joint Search = Unchecked`**, **`Enable Persistent Causal Memory = Checked`**, **`Persist Fresh Evidence = Checked`** | Run 1 stores evidence; Run 2 reuses memory prior & dose hints to certify **`MITIGATE` in `18` batches / `18.90` cost**. Clicking **Compare vs. Matched No-Memory Baseline** reports **`+5` experiments saved** (`23` vs `18`) and **`+5.90` cost saved** (`24.80` vs `18.90`). |
| **6. Causal Drift Adaptation** | `Continuous Causal Drift Lab` | Drift Seed **`6000`**, `CUSUM Threshold = 4.5`, `Temper Factor = 0.05` | Triggers Engine CUSUM alarm, tempers posterior weights, replays post-shift monitoring trials, and recovers post-shift hypothesis cleanly without reading hidden regime labels. |
| **7. Scientific Benchmark Evidence** | `Scientific Benchmark` & `Evidence Ledger` | Read-only CSV/JSON (`results/`, `results/advanced/`) | Shows 100-env stable results (`98%` acc., `5% -> 59%` coverage, `29.2 pp`), Phase 8.1 joint (`52.3 pp` vs `28.1 pp`), Phase 8.2 memory (`12.6%` repeated / `3.1%` overall cost saved, `0` incorrect across `72` runs, honest `2` negative-transfer abstentions). |

---

## Timed Judge Walkthrough (**Target: 4m 30s**, Max **4m 45s**)

### `0:00 – 0:30` (30s) | Overview & Problem Statement
1. On **`Overview`**, state the problem (**SNH-AI-01 — CausalTwin**) and core thesis: *"Don't just predict failures. Discover what causes them. Same symptoms. Different causes. Minimum intervention."*
2. Point briefly to the 5-stage loop (**Observe → Intervene → Discover → Validate → Adapt**) and highlight that all KPIs come from unmodified CSV/JSON benchmark files—click **`Launch Causal Arena (Twin Demo)`**.

### `0:30 – 1:25` (55s) | Segment 1 & 2: Observationally Identical Twins + Active Discovery (`Causal Arena`, Seed `7`)
1. Confirm sidebar **Twin Pair Seed = `7`** (default settings). Point to **Observational Equality Verification: `EXACT MATCH`** (`180 ticks x 7 columns`, identical event stream) while **Evaluator Ground Truth: `HIDDEN / MASKED`**.
2. Click **`Run Autonomous ROOTZERO Investigation`**.
3. Show both side-by-side cards once finished:
   - **System A:** Identifies `workers` (`p = 0.737`), certifies **`PREVENT`** via `workers @ 30%` (risk `4.2%`, 95% exact UB `12.5% <= 15%`, cost `20.00`).
   - **System B:** Identifies `logging` (`p = 0.731`), certifies **`PREVENT`** via `logging @ 30%` (risk `4.2%`, 95% exact UB `12.5% <= 15%`, cost `16.50`).
4. Click **`Reveal Evaluator Ground Truth`** to confirm `('workers',)` vs. `('logging',)` post-hoc.

### `1:25 – 2:10` (45s) | Segment 3: Posterior Evidence & Validated What-If Recommendations (`Causal Investigation Lab` → `Intervention Studio`)
1. Open **`Causal Investigation Lab`** (`Arena System A`), pointing out uniform `1/16` diamond priors separating into active posterior mass on `workers` plus the restricted causal evidence graph.
2. Open **`Intervention Studio`**: show the reconciled stage costs, PAVA uncertainty curve (`0%–30%`), and locked `48`-replica `PREVENT` validation badge. Click **`Run Fresh 7% Verification Batch`** under *Untested 7% Intervention Prediction* to validate a fresh 24-replica what-if batch separately from locked validation.

### `2:10 – 2:55` (45s) | Segment 4: Joint Multi-Control Optimization (`Lab` → `Studio`, `ordinary`, Seed `7111`)
1. Return to **`Causal Investigation Lab`**, expand **Run Single-Environment Investigation**:
   - Select **`ordinary`**, Seed **`7111`**, Total Budget **`25.0`**, keep **`Joint Search` checked**, keep **`Enable Persistent Causal Memory` unchecked**, and click **`Run Lab Investigation`**.
2. Switch to **`Intervention Studio`** (`Single Lab Run`) and show **`MITIGATE` (`JOINT`)**: `logging @ 30% + workers @ 30%` achieves **`45.8 pp`** validated paired risk reduction (`95% LCB 30.7 pp`, lowering residual failure risk to **`41.7%`**, `141.9 ms`, downstream reductions `worker_pressure = 33.0`, `log_pressure = 28.4`, weighted operational cost `63.0`). Disclose honestly that multi-control increases operational cost and targets partial relief when prevention is infeasible.

### `2:55 – 3:40` (45s) | Segment 5: Persistent Causal Memory & Reuse (`Lab`, `ordinary`, Seed `7111`)
1. On **`Causal Investigation Lab`**, open **Run Single-Environment Investigation**:
   - Uncheck **`Joint Search`**, check **`Enable Persistent Causal Memory`** and **`Persist Fresh Evidence to Store`**.
   - Click **`Clear Knowledge Store`** (ensuring clean start), then click **`Run Lab Investigation`** **twice** on Seed **`7111`**:
     - *Run 1* executes full investigation and persists validated `MITIGATE` evidence to SQLite.
     - *Run 2* loads compatible prior evidence (`prior_applied = True`) while still enforcing fresh confirmation and 48-replica locked validation, finishing **`MITIGATE`** in **`18` batches (`18.90` cost)**.
2. Expand **Causal Memory & Experiment Reuse Accounting** and click **`Compare vs. Matched No-Memory Baseline`**: live UI executes a matched cold-start run (`23` batches, `24.80` cost) and displays **`+5` experiments saved / `+5.90` cost saved**.

### `3:40 – 4:10` (30s) | Segment 6: Causal Drift Adaptation (`Continuous Causal Drift Lab`, Seed `6000`)
1. Open **`Continuous Causal Drift Lab`** (`Drift Seed = 6000`, `CUSUM Threshold = 4.5`, `Temper Factor = 0.05`) and click **`Run Live Drift Experiment`**.
2. Point out pre-drift belief, the **Engine CUSUM Alarm**, consistent power-posterior tempering, and post-shift recovery (optionally toggle **Show Evaluator-Derived Regime Annotations**).

### `4:10 – 4:30` (20s) | Segment 7: Scientific Benchmark & Evidence Audit (`Scientific Benchmark` & `Evidence Ledger`)
1. Open **`Scientific Benchmark`**: briefly highlight the 100-env stable V1 (`5%`) vs. V2 (`59%`) coverage gain, `0.0%` observed incorrect recs, and honest `85.6%` untested `7%` CI coverage + `Random Selection` baseline comparison.
2. Open **`Evidence Ledger`**: expand **Causal Memory & Experiment Reuse Accounting → Benchmarked Savings** (`12.6%` cost saved on repeated compatible runs, `3.1%` overall, `0` incorrect across `72` runs, `2` honest negative-transfer abstentions) and point to **`Download JSON Evidence Ledger`**.

*(15-second buffer keeps total runtime safely under `4m 45s`.)*

---

## Technical Fallback Plan

1. **Terminal Twin Proof:** Run `.\.venv\Scripts\python.exe demo.py` to execute Seed `7` directly and regenerate `smoke_results.json`.
2. **Instant Replay Inside UI:** Select **`Archived smoke_results.json`** in **`Evidence Ledger`** and inspect static recorded tables on **`Scientific Benchmark`**, **`Continuous Causal Drift Lab`** (`Recorded Drift Benchmark` tab), and standalone charts under `results/charts/*.svg`.
