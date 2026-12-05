"""Fair baseline methods and pure-NumPy Random Forest feature importance.

Includes:
1. Observational OLS regression (`observational_regression`)
2. Pure-NumPy Random Forest feature importance (`random_forest_importance`)
3. Random experiment selection with Bayesian updater (`random_selection`)
4. Greedy expected-benefit selection with Bayesian updater (`greedy_selection`)
5. ROOTZERO active information-gain (`rootzero_active`)
6. Expensive exhaustive single-control dose search (`exhaustive_reference`)
"""
import time
import numpy as np
from rootzero.bayes import MASKS, BayesianInvestigator, entropy, summarize_observation
from rootzero.contracts import COSTS, KNOBS, MAX_DOSE, SLO_MS, Environment, Trial
from rootzero.dose_response import DoseResponseModel, exact_binomial_upper_bound
from rootzero.ledger import build_evidence_ledger
from rootzero.optimizer import MinimumInterventionOptimizer
from rootzero.pipeline import run_investigation


class _CartRegressor:
    """Lightweight CART regression tree in pure NumPy."""

    def __init__(self, *, max_depth: int = 5, min_samples_leaf: int = 5, max_features: int = 2, rng=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.rng = rng or np.random.default_rng(0)
        self.feature_importances_ = None
        self._tree = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_CartRegressor":
        n_features = X.shape[1]
        self.feature_importances_ = np.zeros(n_features, dtype=float)
        self._tree = self._build(X, y, depth=0)
        return self

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int):
        n = len(y)
        mean_y = float(np.mean(y))
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf or np.var(y) < 1e-12:
            return mean_y

        n_features = X.shape[1]
        feat_idx = self.rng.choice(n_features, size=min(self.max_features, n_features), replace=False)
        total_sse = float(np.sum((y - mean_y) ** 2))
        best_gain = 0.0
        best_feat = None
        best_thresh = None
        best_mask = None

        for f in feat_idx:
            col = X[:, f]
            qs = np.unique(np.quantile(col, np.linspace(0.1, 0.9, 9)))
            for thr in qs:
                left = col <= thr
                n_l = int(np.sum(left))
                n_r = n - n_l
                if n_l < self.min_samples_leaf or n_r < self.min_samples_leaf:
                    continue
                y_l = y[left]
                y_r = y[~left]
                sse = float(np.sum((y_l - np.mean(y_l)) ** 2) + np.sum((y_r - np.mean(y_r)) ** 2))
                gain = total_sse - sse
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(f)
                    best_thresh = float(thr)
                    best_mask = left

        if best_feat is None or best_mask is None:
            return mean_y

        self.feature_importances_[best_feat] += best_gain
        left_node = self._build(X[best_mask], y[best_mask], depth + 1)
        right_node = self._build(X[~best_mask], y[~best_mask], depth + 1)
        return (best_feat, best_thresh, left_node, right_node)


def _rf_feature_importances(X: np.ndarray, y: np.ndarray, *, n_trees: int = 25, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n, p = X.shape
    imp = np.zeros(p, dtype=float)
    for _ in range(n_trees):
        idx = rng.integers(0, n, size=n)
        tree = _CartRegressor(max_depth=4, min_samples_leaf=5, max_features=max(1, int(np.sqrt(p))), rng=rng)
        tree.fit(X[idx], y[idx])
        imp += tree.feature_importances_
    tot = float(np.sum(imp))
    if tot > 0:
        imp /= tot
    return imp


def _synthetic_discovery_from_hypothesis(
    active: list[str],
    obs_summary: dict,
    *,
    method_name: str,
    scores_by_knob: dict[str, float],
) -> dict:
    n_subsets = len(MASKS)
    active_set = set(active)
    post = np.array([1.0 if set(k for k, on in zip(KNOBS, m) if on) == active_set else 0.0 for m in MASKS])
    if post.sum() == 0:
        post = np.full(n_subsets, 1.0 / n_subsets)
    return {
        "active_hypothesis": list(active),
        "posterior_probability": float(np.max(post)),
        "inclusion": {k: (1.0 if k in active_set else 0.0) for k in KNOBS},
        "expected_effects_ms": {k: (15.0 if k in active_set else 0.0) for k in KNOBS},
        "prior_probabilities": np.full(n_subsets, 1.0 / n_subsets).tolist(),
        "prior_inclusion": {k: 0.5 for k in KNOBS},
        "posterior_probabilities": post.tolist(),
        "entropy_final": float(entropy(post)),
        "experiment_count": 0,
        "experiment_cost": 0.0,
        "steps": [],
        "stopping_reason": f"observational_{method_name}",
        "observation_summary": obs_summary,
        "observational_scores": scores_by_knob,
        "status": "hypothesis_supported" if active else "uncertain",
        "model_mismatch_warning": False,
    }


def run_observational_regression(
    env: Environment,
    *,
    total_cost_budget: float = 25.0,
    target_risk: float = 0.15,
    enable_mitigation: bool = True,
    resolution: float = 0.01,
    seed: int = 0,
) -> dict:
    """Observational OLS partial t-stat baseline followed by shared optimizer."""
    t0 = time.perf_counter()
    obs = env.observe()
    obs_summary = summarize_observation(obs)
    data = np.asarray(obs.telemetry, dtype=float)
    pressures = data[:, 2:6]
    rng = np.random.default_rng(seed)

    if np.allclose(pressures, pressures[:, :1], atol=1e-12, rtol=1e-12):
        # Identical twin proxies cannot be distinguished observationally -> symmetric random pick
        chosen = KNOBS[int(rng.integers(0, len(KNOBS)))]
        active = [chosen]
        scores = {k: 0.25 for k in KNOBS}
    else:
        demand = data[:, 1]
        latency = data[:, 6]
        p_std = (pressures - pressures.mean(axis=0)) / np.maximum(pressures.std(axis=0), 1e-6)
        d_std = (demand - demand.mean()) / max(float(demand.std()), 1e-6)
        X = np.column_stack([np.ones(len(latency)), d_std, p_std])
        beta, _, _, _ = np.linalg.lstsq(X, latency, rcond=None)
        resid = latency - X @ beta
        dof = max(len(latency) - X.shape[1], 1)
        s2 = float(np.sum(resid**2)) / dof
        cov = s2 * np.linalg.pinv(X.T @ X)
        se_p = np.sqrt(np.maximum(np.diag(cov)[2:6], 1e-12))
        t_stats = beta[2:6] / se_p
        scores = dict(zip(KNOBS, t_stats.tolist()))
        active = [k for k, t in zip(KNOBS, t_stats) if t > 2.0]
        if not active and float(np.max(t_stats)) > 1.5:
            active = [KNOBS[int(np.argmax(t_stats))]]

    disc = _synthetic_discovery_from_hypothesis(
        active, obs_summary, method_name="regression", scores_by_knob=scores
    )
    opt = MinimumInterventionOptimizer(
        target_risk=target_risk, enable_mitigation=enable_mitigation, resolution=resolution, seed=seed
    ).optimize(env, disc, cost_budget=total_cost_budget)
    ledger = build_evidence_ledger(
        disc, opt,
        total_cost_budget=total_cost_budget,
        discovery_budget=0.0,
        max_experiments=0,
        posterior_threshold=0.90,
        metadata={"method": "observational_regression", "seed": int(seed), "runtime_sec": time.perf_counter() - t0},
    )
    return ledger


def run_random_forest_baseline(
    env: Environment,
    *,
    total_cost_budget: float = 25.0,
    target_risk: float = 0.15,
    enable_mitigation: bool = True,
    resolution: float = 0.01,
    seed: int = 0,
) -> dict:
    """Pure-NumPy Random Forest predictive feature importance baseline + shared optimizer."""
    t0 = time.perf_counter()
    obs = env.observe()
    obs_summary = summarize_observation(obs)
    data = np.asarray(obs.telemetry, dtype=float)
    pressures = data[:, 2:6]
    rng = np.random.default_rng(seed)

    if np.allclose(pressures, pressures[:, :1], atol=1e-12, rtol=1e-12):
        chosen = KNOBS[int(rng.integers(0, len(KNOBS)))]
        active = [chosen]
        scores = {k: 0.25 for k in KNOBS}
    else:
        X = data[:, 1:6]  # demand + 4 pressures
        y = data[:, 6]
        imp = _rf_feature_importances(X, y, n_trees=40, seed=seed)
        p_imp = imp[1:5]
        # Partial correlation sign check so negative/spurious pressure features are excluded
        corrs = np.array([
            float(np.corrcoef(pressures[:, i], y)[0, 1]) if np.std(pressures[:, i]) > 1e-8 else 0.0
            for i in range(4)
        ])
        scores = dict(zip(KNOBS, p_imp.tolist()))
        mean_imp = float(np.mean(p_imp))
        std_imp = float(np.std(p_imp))
        active = [
            k for k, im, c in zip(KNOBS, p_imp, corrs)
            if im > max(0.14, mean_imp + 0.4 * std_imp) and c > 0.15
        ]
        if not active and float(np.max(p_imp)) > 0.16 and corrs[int(np.argmax(p_imp))] > 0.20:
            active = [KNOBS[int(np.argmax(p_imp))]]

    disc = _synthetic_discovery_from_hypothesis(
        active, obs_summary, method_name="random_forest", scores_by_knob=scores
    )
    opt = MinimumInterventionOptimizer(
        target_risk=target_risk, enable_mitigation=enable_mitigation, resolution=resolution, seed=seed
    ).optimize(env, disc, cost_budget=total_cost_budget)
    ledger = build_evidence_ledger(
        disc, opt,
        total_cost_budget=total_cost_budget,
        discovery_budget=0.0,
        max_experiments=0,
        posterior_threshold=0.90,
        metadata={"method": "random_forest_importance", "seed": int(seed), "runtime_sec": time.perf_counter() - t0},
    )
    return ledger


def run_exhaustive_reference(
    env: Environment,
    *,
    target_risk: float = 0.15,
    enable_mitigation: bool = True,
    resolution: float = 0.01,
    total_cost_budget: float = 65.0,
    seed: int = 0,
) -> dict:
    """Expensive higher-budget exhaustive reference across all knobs and full dose grid."""
    t0 = time.perf_counter()
    obs = env.observe()
    obs_summary = summarize_observation(obs)
    inv = BayesianInvestigator(seed=seed)
    spent = 0.0
    steps = []
    # Exhaustive 3 repeats per knob at 0.20 (cost = 3 * 4.9 = 14.7)
    for _ in range(3):
        for k in KNOBS:
            tr = env.do(k, 0.20)
            spent += tr.cost
            steps.append(inv.update(tr, scores={k: 1.0}))

    active, conf = inv.top()
    disc = {
        "active_hypothesis": list(active),
        "posterior_probability": conf,
        "inclusion": inv.inclusion(),
        "expected_effects_ms": inv.expected_effects(),
        "prior_probabilities": inv.prior.tolist(),
        "prior_inclusion": {k: 0.5 for k in KNOBS},
        "posterior_probabilities": inv.posterior.tolist(),
        "entropy_final": float(entropy(inv.posterior)),
        "experiment_count": len(steps),
        "experiment_cost": spent,
        "steps": steps,
        "stopping_reason": "exhaustive_3x_per_knob",
        "observation_summary": obs_summary,
        "status": "hypothesis_supported" if conf >= 0.90 else "uncertain",
        "model_mismatch_warning": False,
    }
    # Dense probe grid (0, .05, .10, .15, .20, .25, .30) + locked 48-replica validation
    opt = MinimumInterventionOptimizer(
        target_risk=target_risk,
        enable_mitigation=enable_mitigation,
        resolution=resolution,
        probe_doses=(0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
        extension_doses=(),
        min_inclusion_for_candidate=0.60,
        seed=seed,
    ).optimize(
        env,
        disc,
        cost_budget=total_cost_budget,
        discovery_trials=inv.trials,
        start_step_index=len(steps),
    )
    return build_evidence_ledger(
        disc, opt,
        total_cost_budget=total_cost_budget,
        discovery_budget=spent,
        max_experiments=len(steps),
        posterior_threshold=0.90,
        metadata={"method": "exhaustive_reference", "seed": int(seed), "runtime_sec": time.perf_counter() - t0},
    )


def run_method(
    method: str,
    env: Environment,
    *,
    max_experiments: int = 8,
    discovery_budget: float = 12.0,
    total_cost_budget: float = 25.0,
    target_risk: float = 0.15,
    enable_mitigation: bool = True,
    resolution: float = 0.01,
    seed: int = 0,
) -> dict:
    """Unified runner for all competing methods, frozen V1, and ablations."""
    t0 = time.perf_counter()
    if method == "observational_regression":
        return run_observational_regression(env, total_cost_budget=total_cost_budget, target_risk=target_risk, enable_mitigation=enable_mitigation, resolution=resolution, seed=seed)
    if method == "random_forest_importance":
        return run_random_forest_baseline(env, total_cost_budget=total_cost_budget, target_risk=target_risk, enable_mitigation=enable_mitigation, resolution=resolution, seed=seed)
    if method == "exhaustive_reference":
        return run_exhaustive_reference(env, target_risk=target_risk, enable_mitigation=enable_mitigation, resolution=resolution, total_cost_budget=max(65.0, total_cost_budget), seed=seed)
    if method == "exhaustive_v1":
        return run_exhaustive_reference(env, target_risk=target_risk, enable_mitigation=False, resolution=resolution, total_cost_budget=max(65.0, total_cost_budget), seed=seed)

    if method == "random_selection":
        ledger = run_investigation(
            env, policy="random", max_experiments=max_experiments, discovery_budget=discovery_budget,
            total_cost_budget=total_cost_budget, target_risk=target_risk, enable_mitigation=enable_mitigation,
            resolution=resolution, use_observational_prior=True, allow_abstention=True, seed=seed,
        )
    elif method == "greedy_selection":
        ledger = run_investigation(
            env, policy="greedy", max_experiments=max_experiments, discovery_budget=discovery_budget,
            total_cost_budget=total_cost_budget, target_risk=target_risk, enable_mitigation=enable_mitigation,
            resolution=resolution, use_observational_prior=True, allow_abstention=True, seed=seed,
        )
    elif method in ("rootzero_active", "rootzero_v2"):
        ledger = run_investigation(
            env, policy="active", max_experiments=max_experiments, discovery_budget=discovery_budget,
            total_cost_budget=total_cost_budget, target_risk=target_risk, enable_mitigation=True,
            resolution=resolution, use_observational_prior=True, allow_abstention=True, seed=seed,
        )
    elif method == "rootzero_v1":
        ledger = run_investigation(
            env, policy="active", max_experiments=max_experiments, discovery_budget=discovery_budget,
            total_cost_budget=total_cost_budget, target_risk=target_risk, enable_mitigation=False,
            resolution=resolution, use_observational_prior=True, allow_abstention=True, seed=seed,
        )
    elif method == "ablation_no_obs_prior":
        ledger = run_investigation(
            env, policy="active", max_experiments=max_experiments, discovery_budget=discovery_budget,
            total_cost_budget=total_cost_budget, target_risk=target_risk, enable_mitigation=enable_mitigation,
            resolution=resolution, use_observational_prior=False, allow_abstention=True, seed=seed,
        )
    elif method == "ablation_no_abstention":
        ledger = run_investigation(
            env, policy="active", max_experiments=max_experiments, discovery_budget=discovery_budget,
            total_cost_budget=total_cost_budget, target_risk=target_risk, enable_mitigation=enable_mitigation,
            resolution=resolution, use_observational_prior=True, allow_abstention=False, seed=seed,
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    ledger["metadata"]["method"] = method
    ledger["metadata"]["runtime_sec"] = time.perf_counter() - t0
    return ledger
