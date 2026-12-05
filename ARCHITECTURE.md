# ROOTZERO Technical Architecture & Statistical Design

This document details the implemented mathematics, software boundaries, statistical guarantees, numerical approximations, and user-interface state isolation in ROOTZERO. Every symbol and equation below corresponds directly to the repository source code.

---

## 1. Module Separation & Trust Boundary

ROOTZERO enforces a strict distinction between the **public causal intelligence engine** (`rootzero/`) and the **simulator / evaluator** (`causal_arena/`, `evaluation/`), as frozen in `MASTER_SPEC.md`:

- **Public Contracts (`rootzero/contracts.py`):** Defines immutable `Observation` and `Trial` dataclasses plus the `Environment` Protocol exposing only:
  - `observe() -> Observation`: Returns `180` baseline ticks across `("tick", "demand", "cache_pressure", "db_pressure", "worker_pressure", "log_pressure", "latency_ms")`, public workload sample events, `KNOBS = ("cache", "database", "workers", "logging")`, and public costs `COSTS = (1.0, 1.8, 1.4, 0.7)`.
  - `do(knob: str, level: float) -> Trial`: Executes a paired intervention on $n = 24$ fresh independent episode replicas (`ticks = 40` per episode) at fractional operational improvement $\text{level} \in [0, 0.30]$ (`MAX_DOSE = 0.30`), returning matched `control_latency` and `treated_latency` arrays and downstream metrics. `level = 0.0` is an exact sham control.
- **Ground-Truth Isolation:** `rootzero/` imports only public contracts and scientific Python libraries (`numpy`, `scipy`, standard library), verified by AST import tests (`tests/test_arena.py::test_engine_import_boundary`). `causal_arena.simulator` is imported only by `evaluation/` and the thin UI adapter (`dashboard/state.py`). Hidden simulator weights, seeds, regime-shift triggers (`Sandbox._change_regime()`), and ground-truth subsets (`Truth.active`) are never passed to the engine and never stored in Evidence Ledgers.

---

## 2. Randomized Environments & Exact Observational Twins

In `causal_arena/simulator.py`, each episode simulates an $AR(1)$ workload demand sequence (`demand[0] ~ N(100, 13)`, `demand[j] = 0.72 * demand[j-1] + 28 + N(0, 8)`), common latency pressure `common = max(15, demand + N(0, 4))`, episode-level plus per-tick Gaussian noise, SLO failure threshold `SLO_MS = 150.0`, and intervention-side implementation noise proportional to $\sqrt{\sum_i a_i / 0.20}$ (zero for `level = 0`).

Four environment mechanisms exist:
1. **`ordinary`:** Distinct correlated pressure proxies `common * [0.9, 1.0, 1.1, 0.95] + N(0, 15)` with linear response $\text{latency} = 46 + \text{effective} \cdot w + \epsilon$, $\text{effective} = \text{pressures} \odot (1 - a)$.
2. **`twins` (`make_twin_pair`):** Two paired systems share the exact `seed` and coefficient sum ($\sum w_i = 1.2$), equalized baseline arithmetic $\text{latency} = 46 + 1.2 \cdot \text{common} - \text{common} (w^\top a) + \epsilon$, and identical repeated pressure columns. Consequently, `obs_A.telemetry` and `obs_B.telemetry` are bitwise identical (`np.array_equal == True`) while masking disjoint active causal subsets $A \neq B$.
3. **`nonlinear` (held out from tuning):** Threshold nonlinearity where crossing pressure `> 78` amplifies response $2.5\times$: $\text{latency} = 66 + \sum_i w_i \big(0.35\,\text{eff}_i + 0.65\max(\text{eff}_i - 78, 0)\cdot 2.5\big) + \epsilon$.
4. **`null_control` ($w = 0$) & `drift`:** Null controls have an unaddressable external bottleneck ($\text{latency} = 170 + 0.2(\text{demand} - 100) + \epsilon$). Drift environments run `Sandbox._change_regime()` mid-stream, cyclically shifting `w` across controls without notifying the engine.

---

## 3. Conjugate Bayesian Subset Discovery (`rootzero/bayes.py`)

### Model Space & Likelihood Assumptions
`BayesianInvestigator` maintains an exact discrete distribution over all $H = 2^4 = 16$ indicator masks $M_h \in \{0, 1\}^4$ (`MASKS`), including the empty set $\emptyset$ (meaning no detectable linear intervention effect among the 4 controls—not identification of a specific latent external cause).

For each paired intervention batch on knob $k$ at dose $d > 0$, let the observed response be the batch mean latency reduction $y = \overline{L_{\text{ctrl}} - L_{\text{trt}}}$. Define the hypothesis-specific design vector scaled to the standard $20\%$ dose:

$$x_{h,i} = \mathbb{1}\big[M_{h,i} = 1 \;\land\; i = \text{idx}(k)\big] \cdot \frac{d}{0.20}, \qquad y \mid M_h, \beta_h \sim \mathcal{N}\!\left(x_h^\top \beta_h,\; \sigma_y^2\right)$$

with diagonal Gaussian prior $\beta_h \sim \mathcal{N}(0, \sigma_0^2 I_4)$, $\sigma_0 = 25.0\text{ ms}$, giving prior precision $\Lambda_h^{(0)} = \sigma_0^{-2} I_4$ and initial information vector $\eta_h^{(0)} = 0$.

Observation standard error $\sigma_y$ combines a dose-scaled variance floor (`noise_floor = 3.0`) with a finite-sample $t$-variance adjustment over $n = 24$ paired replicas:

$$\sigma_{\text{floor}}(d) = 3.0 \cdot \max\!\left(0.5,\; \sqrt{\frac{d}{0.20}}\right), \qquad \sigma_y = \max\!\left(\sigma_{\text{floor}}(d),\; \text{SE}(y)\sqrt{\frac{n-1}{n-3}}\right)$$

### Closed-Form Conjugate Updates
At each experimental outcome $(x_h, y, \sigma_y)$ with current posterior parameters $V_h = \Lambda_h^{-1}$, $m_h = V_h \eta_h$:

$$\mu_h = x_h^\top m_h, \qquad s_h^2 = x_h^\top V_h x_h + \sigma_y^2$$

$$\log w_h \leftarrow \log w_h + \log \mathcal{N}\!\left(y \mid \mu_h,\; s_h^2\right), \qquad p(h) = \frac{\exp(\log w_h)}{\sum_{j=1}^{16} \exp(\log w_j)}$$

$$\Lambda_h \leftarrow \Lambda_h + \frac{x_h x_h^\top}{\sigma_y^2}, \qquad \eta_h \leftarrow \eta_h + \frac{x_h y}{\sigma_y^2}$$

Posterior normalization uses `scipy.special.logsumexp`. Sham batches ($d = 0$) are logged without altering posterior weights or precision matrices.

### Symmetry-Preserving Observational Prior
Before the first experimental trial (`fit_observational_prior`), an OLS regression of baseline latency on standardized `[1, demand, pressures]` produces partial $t$-statistics $t_i$. Prior log-weights receive a strictly bounded logit tilt (`max_logit_tilt = 0.6`):

$$\tau_i = 0.6 \cdot \tanh\!\left(\frac{\max(0, t_i - 1.5)}{2.0}\right), \qquad \log p_0(h) = M_h \cdot \tau - \operatorname{logsumexp}(M \tau)$$

Whenever observed pressure columns are equal (`np.allclose(pressures, pressures[:, :1])`), the prior collapses strictly to uniform $1/16$, preserving exact observational symmetry on causal twins.

### Deterministic Active Information-Gain Selection
Candidate knobs are scored by Expected Information Gain per unit public cost, where the intractable 1D expectation of posterior Shannon entropy $H(p)$ over the 16-component Gaussian predictive mixture is approximated deterministically via 31-point Gauss-Hermite numerical quadrature (`_GH_NODES`, `_GH_NORM_WEIGHTS` $= w_q/\sqrt{\pi}$):

$$y_{h,q} = \mu_h + \sqrt{2}\, s_h z_q, \qquad \widehat{\text{EIG}}(k, d) = \max\!\left(0,\; H(p) - \sum_{h=1}^{16} p(h) \sum_{q=1}^{31} \tilde w_q \, H\!\big(p(\cdot \mid y_{h,q})\big)\right)$$

$$\text{score}(k) = \frac{\widehat{\text{EIG}}(k, d)}{\text{cost}(k)}$$

Discovery halts upon reaching `posterior_threshold = 0.90`, budget exhaustion (`discovery_budget = 12.0`), `max_experiments = 8`, or diminishing return (`scores[k] < 1e-4` after trial 1). Predictive standardized residuals $|z_{\text{pred}}| > 4$ or $|z_{\text{MAP}}| > 4$ raise `model_mismatch_warning`.

---

## 4. Nonparametric Dose-Response & Untested Dose Prediction (`rootzero/dose_response.py`)

For each qualifying candidate knob $k$ (active MAP member or marginal inclusion $\ge 0.70$ with positive expected benefit), the engine reuses discovery batches at `0.20` and probes `{0.0, 0.05, 0.10, 0.20}` (extending to `0.25, 0.30` if needed while reserving validation budget).

- **Empirical & Paired Uncertainty:** Per-dose failure rates receive two-sided and one-sided 95% Wilson intervals (`wilson_interval`, `wilson_upper_bound`). Absolute paired risk reduction uses an Agresti-Min / Bonett-Price $+0.5$-adjusted cell formulation over rescued ($n_r = \sum \mathbb{1}[L_{\text{ctrl}} > 150 \land L_{\text{trt}} \le 150]$) and harmed ($n_h = \sum \mathbb{1}[L_{\text{ctrl}} \le 150 \land L_{\text{trt}} > 150]$) pairs with $t_{0.95, n-1}$ critical values (`paired_risk_reduction_lcb`):
  $$\hat\Delta_{\text{adj}} = \frac{n_r - n_h}{n + 2}, \qquad \text{LCB}_{95} = \hat\Delta_{\text{adj}} - t_{0.95,\,n-1} \sqrt{\frac{(n_r + n_h + 1) - (n_r - n_h)^2 / (n+2)}{(n+2)(n+1)}}$$
- **Isotonic Monotone Fit & Stratified Bootstrap:** When monotone improvement is supported relative to baseline (`max_ben > 1.5 SE` and `risk_drop >= -0.05`, or `risk_drop > 0.10` and positive benefit), Pool Adjacent Violators Algorithm (PAVA) fits non-increasing failure/latency curves and non-decreasing paired risk-reduction curves. `n_bootstrap = 400` stratified within-dose replica resamples produce 95% quantile bands and conservative upper/lower interpolation bounds (`max(boot_upper, PAVA(Wilson_UB))`). Untested intermediate doses such as `0.07` (7%) are evaluated strictly via piecewise-linear interpolation inside the observed dose support.
- **Model Mismatch Detection:** Flags `nonlinear_detected` if a weighted proportional linear model $y \approx \beta (d / 0.20)$ fails lack-of-fit $\chi^2$ ($p < 0.01$ or $|z| > 3$), and `non_monotone_risk_detected` if higher doses worsen risk by $> 2\,\text{SE}$.

---

## 5. Single-Pass Locked Intervention Validation (`rootzero/optimizer.py`)

`MinimumInterventionOptimizer` separates discovery confidence from intervention efficacy via a **two-stage locked protocol**:

1. **Stage 1 (Pre-Lock Candidate & Intended Category Selection):** Evaluates a `0.01`-step grid within observed `[min_tested, max_tested]` bounds (`<= 0.30`). First seeks the smallest dose qualifying for `PREVENT` (`failure_rate_upper_95 <= 0.15`, or near-qualifying rate cap calibrated to $n=48$). If prevention appears infeasible and `enable_mitigation=True`, seeks the smallest dose qualifying for `MITIGATE` (`paired_risk_reduction_lower_95 >= 0.10`, or point `>= 0.15` with non-negative LCB). One pre-lock refinement probe at `d_cand - 0.01` is permitted prior to locking.
2. **Stage 2 (Locked Independent Validation):** Locks `(knob, d_locked, intended_category)` and runs a fresh batch of `2 x 24 = 48` independent replicas (subject to remaining budget).
   - **`PREVENT` passes iff** one-sided 95% Clopper-Pearson exact binomial upper bound `beta.ppf(0.95, k + 1, n - k) <= 0.15` (at $n = 48$, at most $k \le 2$ failures, i.e., $4.17\%$).
   - **`MITIGATE` passes iff** `paired_risk_reduction_lcb >= 0.10`, observed paired reduction $\ge 0.10$, and treated failure rate $<$ control failure rate.
   - If locked validation fails, ROOTZERO **never re-selects another knob or dose** after observing the final validation batch (`ABSTAIN` unless `allow_abstention=False` in ablation mode, which records `"FORCED"`).

*(Note: A 4-line post-benchmark refinement guard requires `paired_risk_reduction_lcb_95 >= 0.10` before stepping down during pre-lock mitigation refinement.)*

---

## 6. Continuous Drift Adaptation & Evidence Ledger

- **CUSUM Monitoring:** After discovery step 1, standardized MAP one-sided prediction residuals $z^{\text{MAP}}_t = (y_t - \mu_{\text{MAP}})/s_{\text{MAP}}$ drive two-sided accumulators (`k_cusum = 0.5`):
  $$S^+_t = \max(0, S^+_{t-1} + z^{\text{MAP}}_t - 0.5), \qquad S^-_t = \max(0, S^-_{t-1} - z^{\text{MAP}}_t - 0.5)$$
- **Consistent Power-Posterior Tempering:** Upon `max(S+, S-) >= threshold` (`4.5`), `temper(factor)` decays precision and information statistics toward the prior ($\Lambda_h \leftarrow \Lambda_0 + \gamma(\Lambda_h - \Lambda_0)$, $\eta_h \leftarrow \gamma \eta_h$, $\gamma = 0.05$) and **recomputes hypothesis log-weights algebraically** from the tempered conjugate marginal likelihood:
  $$\log w_h = \log p_0(h) + \frac{1}{2}\Big(\log|\Lambda_0| - \log|\Lambda_h| + \eta_h^\top V_h \eta_h\Big) - Z$$
  All buffered post-shift monitoring trials are replayed before active recovery resumes.
- **Evidence Ledger (`rootzero/ledger.py`):** Produces schema v1.0 JSON auditing `metadata`, `observation_summary`, `priors_and_posteriors`, separated `discovery_confidence` vs. `intervention_effectiveness`, `dose_response`, `tested_magnitudes`, `optimization`, reconciled `budget_accounting` (`discovery + dose_response + validation == total`), and `timeline`.

---

## 7. Streamlit Session-State & Isolation Architecture (`dashboard/`)

```mermaid
flowchart TB
    APP["app.py (7-Page Sidebar Router)"] --> STATE["dashboard/state.py (Adapter & Guard)"]
    STATE -->|"Only observe() / do()"| SIM["causal_arena/simulator.py"]
    STATE -->|"No truth passed"| ENG["rootzero/pipeline.py"]
    ENG -->|"Evidence Ledger JSON"| STATE
    STATE -->|"Session Isolation & Config Keys"| PAGES["dashboard/pages.py + charts.py"]
    LOADER["dashboard/data_loader.py"] -->|"Read-only CSV / JSON"| RESULTS["results/ & results/v1/"]
    LOADER --> PAGES
```

- **State & Config Invalidation:** Changing `arena_seed` or any investigation hyperparameter invalidates incompatible `arena_ledgers`, `arena_truth_revealed`, and arena `7%` verification checks (`invalidate_incompatible_arena_state`).
- **Duplicate & Locked Evidence Guards:** Completed Arena, Lab, Drift, and Studio `7%` verification actions are idempotent unless reset or reconfigured. Live Studio `7%` batches append only to `post_investigation_verification` and never overwrite locked `optimization["independent_validation"]` or `discovery`/`validation` budgets.
- **Scientific Scope Note:** Restricted causal evidence graphs visualize control-to-outcome total effects supported within `[0, 0.30]` dose bounds and explicitly separate observational prior associations from experimentally supported causal effects (`P(inclusion) >= 0.90`). Neither the Bayesian subset engine nor the dashboard performs or claims complete internal causal DAG recovery.
