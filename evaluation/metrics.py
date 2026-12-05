"""Statistical metrics, evaluator ground-truth checks, and cluster bootstrap CIs."""
import numpy as np
from causal_arena.simulator import make_environment
from rootzero.bayes import MASKS
from rootzero.contracts import KNOBS, MAX_DOSE


def subset_f1(predicted: list[str] | tuple[str, ...], truth_active: tuple[str, ...]) -> float:
    """Edge-level F1 score on the restricted 4-knob causal set."""
    p_set = set(predicted)
    t_set = set(truth_active)
    if not p_set and not t_set:
        return 1.0
    if not p_set or not t_set:
        return 0.0
    tp = len(p_set & t_set)
    if tp == 0:
        return 0.0
    prec = tp / len(p_set)
    rec = tp / len(t_set)
    return float(2.0 * prec * rec / (prec + rec))


def evaluate_ground_truth_risk(
    seed: int,
    family: str,
    active: tuple[str, ...],
    knob: str,
    dose: float,
    *,
    eval_replicas: int = 200,
) -> float:
    """Evaluator-only independent check of true failure probability at (knob, dose)."""
    env, _, _ = make_environment(seed, family, active=active, replicas=eval_replicas)
    tr = env.do(knob, float(dose))
    return float(np.mean(tr.treated_failures))


def check_environment_feasibility(
    seed: int,
    family: str,
    active: tuple[str, ...],
    *,
    target_risk: float = 0.15,
    eval_replicas: int = 200,
) -> tuple[bool, float]:
    """Check whether any single permitted control at MAX_DOSE achieves true risk <= target_risk."""
    if not active:
        r_base = evaluate_ground_truth_risk(seed, family, active, KNOBS[0], 0.0, eval_replicas=eval_replicas)
        return bool(r_base <= target_risk), r_base
    best_r = 1.0
    for k in active:
        r = evaluate_ground_truth_risk(seed, family, active, k, MAX_DOSE, eval_replicas=eval_replicas)
        best_r = min(best_r, r)
    return bool(best_r <= target_risk), float(best_r)


def step_accuracy_curve(ledger: dict, truth_active: tuple[str, ...], max_steps: int = 8) -> list[dict]:
    """Extract exact subset accuracy & F1 at each discovery step budget 0..max_steps."""
    priors = ledger["priors_and_posteriors"]
    steps = ledger["discovery"]["steps"]
    truth_set = set(truth_active)
    out = []
    # Step 0 (prior before experiments)
    prior_probs = priors.get("prior_probabilities", [])
    if prior_probs:
        idx0 = int(np.argmax(prior_probs))
        h0 = {k for k, on in zip(KNOBS, MASKS[idx0]) if on}
    else:
        h0 = set()
    out.append({
        "step": 0,
        "cost": 0.0,
        "exact_accuracy": int(h0 == truth_set),
        "f1": subset_f1(tuple(h0), truth_active),
    })

    cum_cost = 0.0
    last_acc = out[0]["exact_accuracy"]
    last_f1 = out[0]["f1"]
    for s_idx in range(1, max_steps + 1):
        if s_idx <= len(steps):
            st = steps[s_idx - 1]
            cum_cost += float(st.get("cost", 0.0))
            pa = np.asarray(st["posterior_after"], dtype=float)
            idx = int(np.argmax(pa))
            h = {k for k, on in zip(KNOBS, MASKS[idx]) if on}
            last_acc = int(h == truth_set)
            last_f1 = subset_f1(tuple(h), truth_active)
        out.append({
            "step": s_idx,
            "cost": cum_cost,
            "exact_accuracy": last_acc,
            "f1": last_f1,
        })
    return out


def cluster_bootstrap_ci(
    values: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Cluster-bootstrap mean and 95% CI across independent environment clusters.

    Paired twin environments share the same `cluster_id` so they are always
    resampled together, preserving correlation structure.
    """
    valid = ~np.isnan(values)
    vals = np.asarray(values[valid], dtype=float)
    cids = np.asarray(cluster_ids[valid])
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    mean_pt = float(np.mean(vals))
    unique_clusters = np.unique(cids)
    if len(unique_clusters) <= 1:
        return mean_pt, mean_pt, mean_pt

    cluster_groups = [vals[cids == c] for c in unique_clusters]
    n_c = len(cluster_groups)
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        picks = rng.integers(0, n_c, size=n_c)
        sampled = np.concatenate([cluster_groups[i] for i in picks])
        boot_means[b] = float(np.mean(sampled))
    alpha = 1.0 - confidence
    return mean_pt, float(np.quantile(boot_means, alpha / 2.0)), float(np.quantile(boot_means, 1.0 - alpha / 2.0))
