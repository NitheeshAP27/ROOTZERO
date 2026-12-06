# ROOTZERO Technical Architecture & Statistical Design

This document details the implemented mathematics, software boundaries, statistical guarantees, Phase 8.1 joint optimization, Phase 8.2 persistent causal memory, and UI state isolation in ROOTZERO (`v1.2-memory` / commit `8066eff` on `advanced-research`). Every symbol and equation corresponds directly to repository source code.

---

## 1. Module Separation & Trust Boundary

ROOTZERO enforces a strict trust boundary between the **public causal intelligence engine** (`rootzero/`) and the **simulator / evaluator** (`causal_arena/`, `evaluation/`), preserving `MASTER_SPEC.md`:

- **Public Contracts (`rootzero/contracts.py`):** Defines immutable `Observation`, `Trial`, and `JointTrial` dataclasses plus `Environment` Protocol methods:
  - `observe() -> Observation`: Returns `180` baseline ticks across `("tick", "demand", "cache_pressure", "db_pressure", "worker_pressure", "log_pressure", "latency_ms")`, public workload sample events, `KNOBS = ("cache", "database", "workers", "logging")`, and public costs `COSTS = (1.0, 1.8, 1.4, 0.7)`.
  - `do(knob: str, level: float) -> Trial`: Executes a paired single-control intervention on $n = 24$ fresh independent episode replicas (`ticks = 40` per episode) at fractional operational improvement $\text{level} \in [0, 0.30]$ (`MAX_DOSE = 0.30`), returning matched `control_latency` and `treated_latency` arrays and downstream metrics. `level = 0.0` is an exact sham control.
  - `do_joint(doses: Mapping[str, float]) -> JointTrial` (Phase 8.1): Backward-compatible simultaneous multi-control intervention validated via `validate_joint_doses(doses)` within `[0.0, 0.30]` per active knob, charging `sum(KNOB_COST_MAP[k] for k in nonzero)` (or minimum specified knob cost for zero-dose sham). Weighted operational objective:
    $$\text{weighted\_operational\_cost}(d) = \sum_{k} \text{cost}(k) \cdot (100 \cdot d_k)$$
- **Ground-Truth Isolation:** `rootzero/` (including `joint_response.py` and `memory.py`) imports only public contracts and scientific Python libraries (`numpy`, `scipy`, standard library `sqlite3`), verified by AST boundary inspection (`tests/test_arena.py::test_engine_import_boundary`). Hidden weights, seeds, regime shifts (`Sandbox._change_regime()`), and ground truth (`Truth.active`) never enter `rootzero/`, Evidence Ledgers, or persistent SQLite memory (`_assert_no_hidden_truth`).

---

## 2. Randomized Environments & Exact Observational Twins

In `causal_arena/simulator.py`, each episode simulates an $AR(1)$ workload demand sequence (`demand[0] ~ N(100, 13)`, `demand[j] = 0.72 * demand[j-1] + 28 + N(0, 8)`), common latency pressure `common = max(15, demand + N(0, 4))`, episode-level plus per-tick Gaussian noise, SLO threshold `SLO_MS = 150.0`, and intervention-side implementation noise proportional to $\sqrt{\sum_i a_i / 0.20}$ (zero at `0.0`).

Four environment mechanisms exist:
1. **`ordinary`:** Distinct correlated pressure proxies `common * [0.9, 1.0, 1.1, 0.95] + N(0, 15)` with linear response $\text{latency} = 46 + \text{effective} \cdot w + \epsilon$, $\text{effective} = \text{pressures} \odot (1 - a)$.
2. **`twins` (`make_twin_pair`):** Paired systems share exact `seed` and coefficient sum ($\sum w_i = 1.2$), equalized baseline $\text{latency} = 46 + 1.2 \cdot \text{common} - \text{common}(w^\top a) + \epsilon$, and identical repeated pressure columns. Consequently, `obs_A.telemetry` and `obs_B.telemetry` are bitwise identical (`np.array_equal == True`) while masking disjoint active causal subsets $A \neq B$.
3. **`nonlinear` (held out from tuning):** Threshold nonlinearity where crossing pressure `> 78` amplifies response $2.5\times$: $\text{latency} = 66 + \sum_i w_i \big(0.35\,\text{eff}_i + 0.65\max(\text{eff}_i - 78, 0)\cdot 2.5\big) + \epsilon$.
4. **`null_control` ($w = 0$) & `drift`:** Null controls have an unaddressable external bottleneck ($\text{latency} = 170 + 0.2(\text{demand} - 100) + \epsilon$). Drift environments run `Sandbox._change_regime()` mid-stream, cyclically shifting $w$ without notifying the engine.

---

## 3. Conjugate Bayesian Subset Discovery (`rootzero/bayes.py`)

### Model Space & Likelihood Assumptions
`BayesianInvestigator` maintains an exact discrete posterior over all $H = 2^4 = 16$ indicator masks $M_h \in \{0, 1\}^4$ (`MASKS`), including empty set $\emptyset$. For each paired trial on knob $k$ at dose $d > 0$, let paired batch mean benefit be $y = \overline{L_{\text{ctrl}} - L_{\text{trt}}}$:

$$x_{h,i} = \mathbb{1}\big[M_{h,i} = 1 \;\land\; i = \text{idx}(k)\big] \cdot \frac{d}{0.20}, \qquad y \mid M_h, \beta_h \sim \mathcal{N}\!\left(x_h^\top \beta_h,\; \sigma_y^2\right)$$

with diagonal prior $\beta_h \sim \mathcal{N}(0, \sigma_0^2 I_4)$, $\sigma_0 = 25.0\text{ ms}$, and dose-scaled finite-$n$ standard error $\sigma_y$:

$$\sigma_{\text{floor}}(d) = 3.0 \cdot \max\!\left(0.5,\; \sqrt{\frac{d}{0.20}}\right), \qquad \sigma_y = \max\!\left(\sigma_{\text{floor}}(d),\; \text{SE}(y)\sqrt{\frac{n-1}{n-3}}\right)$$

Conjugate updates use $\Lambda_h \leftarrow \Lambda_h + x_h x_h^\top / \sigma_y^2$, $\eta_h \leftarrow \eta_h + x_h y / \sigma_y^2$, predictive log-likelihoods $\log \mathcal{N}(y \mid x_h^\top m_h, x_h^\top V_h x_h + \sigma_y^2)$, and `scipy.special.logsumexp`. Sham batches ($d = 0$) never update posteriors.

### Symmetry-Preserving Prior & Deterministic Active EIG
- `fit_observational_prior` applies bounded OLS logit tilts (`max_logit_tilt = 0.6`); when pressure columns are identical (`np.allclose(pressures, pressures[:, :1])`), the baseline observational prior `base_prior_logw` collapses strictly to uniform $1/16$.
- Active EIG/cost evaluates 31-point Gauss-Hermite numerical quadrature over each 16-component predictive Gaussian mixture (`_GH_NODES`, `_GH_NORM_WEIGHTS`), halting at `posterior_threshold = 0.90` (with at least one fresh trial executed), `discovery_budget = 12.0`, `max_experiments = 8`, or `IG/cost < 1e-4`.

---

## 4. Nonparametric Single-Control & Latency-Space Joint Dose-Response

### Single-Control Modeling (`rootzero/dose_response.py`)
- Probes `{0.0, 0.05, 0.10, 0.20}` (reusing discovery batches at `0.20`, extending to `{0.25, 0.30}` if needed while reserving validation budget).
- Fits Pool Adjacent Violators Algorithm (PAVA) isotonic curves when monotone benefit is supported, with two-sided/one-sided 95% Wilson intervals (`wilson_upper_bound`), $+0.5$-adjusted paired risk-reduction intervals (`paired_risk_reduction_lcb`), `n_bootstrap = 400` stratified replica bands, piecewise-linear untested dose interpolation (`prediction_07`), lack-of-fit $\chi^2$ nonlinearity detection, and non-monotonicity flags.

### Phase 8.1 Joint Effect Composition (`rootzero/joint_response.py`)
`JointResponseModel` combines two fitted single-control `DoseResponseModel`s without naively summing failure probabilities:
1. **Paired Latency Composition:** Draws from marginal single-control latency benefit distributions $b_A(d_A), b_B(d_B)$ shift pooled observed baseline control latencies $L_{\text{ctrl}}$, incorporating calibration scale $\gamma$ (`_calibration_factor`, default `1.0`), empirical batch-to-batch residual dispersion (`_empirical_batch_sd`), finite-sample 48-replica SE bounds, and observed calibration Wilson bounds.
2. **Downstream Pressure Prediction:** Aggregates marginal reductions across `(cache_pressure, db_pressure, worker_pressure, log_pressure)` alongside empirical observed reductions after calibration probing.
3. **Interaction Disagreement Detection:** `evaluate_against_joint_trial()` tests whether pre-probe additive latency prediction matches `do_joint()` outcomes, classifying `untested_additive_assumption`, `consistent_with_additive`, `sub_additive_interaction_observed`, or `super_additive_interaction_observed` when $|z_{\text{int}}| > 2.5$ or (`binom_p < 0.01` and `|risk_diff| > 0.12`).

---

## 5. Single-Pass Locked Certification (`rootzero/optimizer.py`)

`MinimumInterventionOptimizer` preserves `target_risk = 0.15`, `min_mitigation_reduction = 0.10`, and `confidence = 0.95` across both single (`enable_joint=False`) and optional joint (`enable_joint=True`) modes:

1. **Stage 1 (Pre-Lock Selection):**
   - Single-control searches `0.01`-resolution grid minimizing dose within observed support (`PREVENT` first, then `MITIGATE` with one `d - 0.01` refinement probe guarded by LCB `>= 0.10`).
   - When `enable_joint=True`, builds discrete 2-control candidate pairs over supported active controls, verifies top candidate feasibility via one `n = 24` pre-lock `do_joint()` calibration probe (`_run_joint_calibration_probe`), and selects between best Stage-1 single vs. joint candidates minimizing `weighted_operational_cost` while prioritizing `PREVENT` over `MITIGATE` and reserving affordable Stage-2 budget.
2. **Stage 2 (Locked `n = 48` Validation):** Runs `2 x 24 = 48` independent replicas (via `do()` or `do_joint()`):
   - **`PREVENT` certifies iff** Clopper-Pearson one-sided 95% exact binomial UB `beta.ppf(0.95, k + 1, n - k) <= 0.15` ($\le 2/48$ failures).
   - **`MITIGATE` certifies iff** adjusted paired risk-reduction 95% LCB `>= 0.10`, observed paired reduction `>= 0.10`, and treated rate `<` control rate.
   - **Zero Post-Validation Switching:** Failure after locking returns `ABSTAIN` (`allow_abstention=True`) or `"FORCED"` (ablation only).

---

## 6. Continuous Drift Adaptation & Phase 8.2 Persistent Causal Memory

### CUSUM Drift Adaptation (`rootzero/bayes.py`)
Rolling one-sided MAP prediction residuals $z^{\text{MAP}}_t = (y_t - \mu_{\text{MAP}})/s_{\text{MAP}}$ drive CUSUM accumulators (`k_cusum = 0.5`, threshold `4.5`). On alarm, `temper(factor)` shrinks precision/information toward the clean observational baseline (`self.prior_logw = self._base_prior_logw.copy()`), recomputes posterior log-weights algebraically, marks any active reused historical evidence `'stale'`, and replays buffered post-shift batches before recovery.

### Persistent Causal Knowledge & Conflict Protection (`rootzero/memory.py`)
- **Local SQLite Persistence (`MEMORY_SCHEMA_VERSION = "8.2.0"`, `CAUSAL_MODEL_VERSION = "rootzero_bayes_conjugate_v1"`):** Stores `evidence_id` (SHA-256 deduplicated via `INSERT OR IGNORE`), telemetry summaries, knobs/costs/units signatures, experimental benefits/risks/uncertainty, conjugate sufficient statistics, validation statuses, `trust_weight`, and `status` (`active`, `stale`, `context_dependent`).
- **Strict Compatibility & Twin Gate (`RetrievalPolicy`):** Rejects mismatched schemas, models, knobs/costs, units (`slo_ms`, `max_dose`), mismatched public `system_profile`, `stale` or low-trust (`< 0.15`) records, records older than `30 days`, already-consumed IDs, and low telemetry similarity (`similarity < 0.42`). Twin pairs produce `similarity = 1.0` symmetrically without leaking family labels.
- **Conservative Conjugate Initialization & Hard Mandatory Confirmation:** Pooled historical precision per knob is capped at `max_effective_weight_per_knob = 1.15` (parameter update scaled `0.20x`), mixed with baseline priors and `0.04` empty-hypothesis safety floor, and temperature-scaled so $\max_h p_{\text{mem}}(h) \le 0.76 < 0.90$. Fresh `do()` trials remain mathematically mandatory.
- **Fresh Contradiction Detection:** On incoming fresh trials, standardized discrepancy (`|z| > 2.5`, active-turned-null, null-turned-active, or unexpected active knob) triggers `revert_memory_prior()`, restores `base_prior_logw`, replays only fresh trials from the current episode, and calls `mark_evidence_status()` (`context_dependent` on identical-pressure systems, `stale` otherwise) while preserving raw audit history.
- **Evidence Ledger (`rootzero/ledger.py`):** Records `metadata`, `priors_and_posteriors`, `discovery`, `memory_reuse` (accepted/rejected/conflicts/matched comparison note), `dose_response`, `optimization` (`joint_optimization`), and strictly reconciled `budget_accounting`.

---

## 7. Streamlit Architecture & Isolation (`app.py`, `dashboard/`)

```mermaid
flowchart TB
    APP["app.py (7-Page Sidebar Router)"] --> STATE["dashboard/state.py (Adapter, Invalidator & Truth Mask)"]
    STATE -->|"Only observe() / do() / do_joint()"| SIM["causal_arena/simulator.py"]
    STATE -->|"Public interface only"| ENG["rootzero/pipeline.py"]
    STATE <-->|"Optional SQLite read/write & Clear"| MEM[(".rootzero_memory.sqlite")]
    ENG -->|"Evidence Ledger JSON"| STATE
    STATE -->|"Session Isolation & Config Keys"| PAGES["dashboard/pages.py + charts.py"]
    LOADER["dashboard/data_loader.py"] -->|"Read-only CSV / JSON"| RESULTS["results/, results/v1/, results/advanced/"]
    LOADER --> PAGES
```

- **State Guards & Read-Only Store Safety:** Configuration changes (`arena_config_key`, `lab_config_key`, `drift_config_key`) invalidate incompatible cached state. Lab/Studio `7%` verification checks log separately to `post_investigation_verification` without modifying locked Stage-2 records. `_render_causal_memory_panel` reads SQLite without creating empty DB files on disk unless memory is enabled or an existing DB is present.
