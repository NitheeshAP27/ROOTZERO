import json
import warnings
import numpy as np
import pytest

from causal_arena.simulator import make_environment
from evaluation.benchmark import build_environment_specs
from evaluation.drift_benchmark import run_drift_benchmark
from rootzero.bayes import BayesianInvestigator
from rootzero.contracts import COSTS, KNOBS, MAX_DOSE, Observation, Trial
from rootzero.dose_response import paired_risk_reduction_lcb
from rootzero.optimizer import MinimumInterventionOptimizer
from rootzero.pipeline import run_investigation


class SyntheticMitigationEnv:
    """Controlled synthetic Environment for testing PREVENT / MITIGATE / ABSTAIN."""

    def __init__(self, *, mode: str, seed: int = 0):
        self.mode = mode
        self.rng = np.random.default_rng(seed)

    def observe(self) -> Observation:
        t = 120
        ticks = np.arange(t, dtype=float)
        demand = np.full(t, 100.0) + self.rng.normal(0, 2, t)
        p = np.column_stack([
            demand + self.rng.normal(0, 8, t),
            demand + self.rng.normal(0, 8, t),
            demand + self.rng.normal(0, 8, t),
            demand + self.rng.normal(0, 8, t),
        ])
        lat = 100.0 + 0.7 * p[:, 0] + self.rng.normal(0, 3, t)
        data = np.column_stack([ticks, demand, p, lat])
        return Observation(
            columns=("tick", "demand", "cache_pressure", "db_pressure", "worker_pressure", "log_pressure", "latency_ms"),
            telemetry=data,
            events=(),
        )

    def do(self, knob: str, level: float) -> Trial:
        n = 24
        if self.mode == "mitigate_only":
            # Baseline fails ~95% (mean 172ms); at dose>=0.15 drops to ~146-154ms (~40-60% fail, ~40-55pp reduction, never <=15%!)
            ctrl_lat = self.rng.normal(172.0, 6.0, n)
            ctrl_m = np.column_stack([np.full(n, 100.0), np.full((n, 4), 100.0), ctrl_lat])
            if knob == "workers" and level > 0.0:
                shift = 20.0 * (level / 0.20)
                trt_lat = ctrl_lat - shift + self.rng.normal(0, 3.0, n)
            else:
                trt_lat = ctrl_lat.copy()
            trt_m = ctrl_m.copy()
            trt_m[:, 5] = trt_lat
        elif self.mode == "weak_below_10pp":
            # Baseline fails ~50%, max dose drops latency by only ~1.5ms (<5pp risk reduction -> ABSTAIN)
            ctrl_lat = np.concatenate([np.full(12, 165.0), np.full(12, 140.0)])
            ctrl_m = np.column_stack([np.full(n, 100.0), np.full((n, 4), 100.0), ctrl_lat])
            if knob == "cache" and level > 0.0:
                trt_lat = ctrl_lat - 1.5 * (level / 0.20)
            else:
                trt_lat = ctrl_lat.copy()
            trt_m = ctrl_m.copy()
            trt_m[:, 5] = trt_lat
        elif self.mode == "prevent_probe_fails_locked":
            # First call at 0.20 gives 0/24 (looks like PREVENT), subsequent calls give 12/24 (~50% fail, still >10pp reduction!)
            ctrl_lat = np.full(n, 175.0)
            ctrl_m = np.column_stack([np.full(n, 100.0), np.full((n, 4), 100.0), ctrl_lat])
            if not hasattr(self, "_calls"):
                self._calls = 0
            if knob == "cache" and level > 0.0:
                self._calls += 1
                if self._calls <= 4:  # discovery + probe phase looks preventive
                    trt_lat = np.full(n, 130.0)
                else:
                    # Locked validation batch has 12/24 failures (fails PREVENT, never re-labeled as MITIGATE)
                    trt_lat = np.concatenate([np.full(12, 165.0), np.full(12, 135.0)])
            else:
                trt_lat = ctrl_lat.copy()
            trt_m = ctrl_m.copy()
            trt_m[:, 5] = trt_lat
        else:
            raise ValueError(self.mode)
        return Trial(knob, float(level), COSTS[KNOBS.index(knob)], ctrl_lat, trt_lat, ctrl_m, trt_m)


def test_paired_risk_reduction_lcb_properties():
    assert paired_risk_reduction_lcb(0, 0, 48, 0.95) < 0.0
    assert paired_risk_reduction_lcb(8, 1, 48, 0.95) < 0.10
    assert paired_risk_reduction_lcb(15, 0, 48, 0.95) >= 0.10


def test_mitigation_when_prevention_infeasible_and_v1_abstains():
    # V2 recommends MITIGATE on real simulator environment where prevention (<15%) is infeasible (workers)
    env_v2, truth, _ = make_environment(2, "ordinary", active=("workers",))
    ledger_v2 = run_investigation(env_v2, target_risk=0.15, enable_mitigation=True, total_cost_budget=25.0, seed=42)
    assert truth.active == ("workers",)
    opt_v2 = ledger_v2["optimization"]
    eff_v2 = ledger_v2["intervention_effectiveness"]

    assert opt_v2["decision_category"] == "MITIGATE"
    assert eff_v2["decision_category"] == "MITIGATE"
    assert eff_v2["prevention_achieved"] is False
    rec = opt_v2["recommended_intervention"]
    assert rec is not None
    assert rec["knob"] == "workers"
    assert rec["validated_risk_reduction"] >= 0.10
    assert rec["validated_risk_reduction_lcb_95"] >= 0.10
    assert rec["remaining_failure_risk"] > 0.15
    assert rec["final_validation_n"] == 48

    # Frozen V1 (enable_mitigation=False) must ABSTAIN on the exact same environment
    env_v1, _, _ = make_environment(2, "ordinary", active=("workers",))
    ledger_v1 = run_investigation(env_v1, target_risk=0.15, enable_mitigation=False, total_cost_budget=25.0, seed=42)
    assert ledger_v1["optimization"]["decision_category"] == "ABSTAIN"
    assert ledger_v1["optimization"]["abstained"] is True
    assert ledger_v1["optimization"]["recommended_intervention"] is None


def test_abstention_when_no_meaningful_intervention():
    env = SyntheticMitigationEnv(mode="weak_below_10pp", seed=2)
    ledger = run_investigation(env, target_risk=0.15, min_mitigation_reduction=0.10, total_cost_budget=25.0, seed=42)
    assert ledger["optimization"]["decision_category"] == "ABSTAIN"
    assert ledger["optimization"]["abstained"] is True
    assert ledger["optimization"]["recommended_intervention"] is None
    assert ledger["intervention_effectiveness"]["validated"] is False


def test_failed_prevention_not_reused_as_mitigation():
    # Even though 12/24 rescued represents a 50pp paired risk reduction, locked validation was
    # locked as PREVENT; failing PREVENT must ABSTAIN rather than switching category post-hoc.
    env = SyntheticMitigationEnv(mode="prevent_probe_fails_locked", seed=3)
    ledger = run_investigation(env, target_risk=0.15, enable_mitigation=True, total_cost_budget=25.0, seed=42)
    assert ledger["optimization"]["locked_candidate"]["intended_category"] == "PREVENT"
    assert ledger["optimization"]["decision_category"] == "ABSTAIN"
    assert ledger["optimization"]["abstained"] is True
    assert ledger["optimization"]["recommended_intervention"] is None
    assert any("locked_prevention_validation_failed" in r for r in ledger["optimization"]["abstention_reasons"])


def test_prevention_thresholds_unchanged_and_budget_accounting():
    opt = MinimumInterventionOptimizer()
    assert opt.target_risk == 0.15
    assert opt.confidence == 0.95
    assert opt.min_mitigation_reduction == 0.10

    env, _, _ = make_environment(19, active=("cache",))
    ledger = run_investigation(env, total_cost_budget=25.0, seed=42)
    bud = ledger["budget_accounting"]
    assert bud["total_cost"] <= 25.0 + 1e-9
    assert bud["total_batches"] == bud["discovery_batches"] + bud["dose_response_batches"] + bud["validation_batches"]
    assert bud["total_replicas"] == bud["discovery_replicas"] + bud["dose_response_replicas"] + bud["validation_replicas"]
    assert np.isclose(sum(ev["cost"] for ev in ledger["timeline"]), bud["total_cost"])

    # Reproducibility
    env2, _, _ = make_environment(19, active=("cache",))
    ledger2 = run_investigation(env2, total_cost_budget=25.0, seed=42)
    assert ledger == ledger2


def test_consistent_tempering_and_drift_no_runtime_warning(tmp_path):
    # Tempering at factor=1.0 must match marginal likelihood exactly
    env, _, _ = make_environment(19, active=("cache", "logging"))
    inv = BayesianInvestigator(seed=0)
    for k in KNOBS:
        inv.update(env.do(k, 0.20))
    lw_orig = inv.logw.copy()
    inv.temper(1.0)
    np.testing.assert_allclose(inv.logw, lw_orig, atol=1e-12)

    # Regression test: empty conditional slice must emit NO RuntimeWarning and return JSON null (None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        summary = run_drift_benchmark(n_envs=2, seed_start=5100, enable_mitigation=False, out_dir=tmp_path)
    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(runtime_warns) == 0
    assert summary["post_drift_conditional_success"] is None or isinstance(summary["post_drift_conditional_success"], float)
    json.dumps(summary)  # Must serialize cleanly without NaN errors for None


def test_fresh_benchmark_seeds_disjoint_from_quick_and_full():
    q_specs = build_environment_specs("quick")
    f1_specs = build_environment_specs("full")
    f2_specs = build_environment_specs("fresh")
    assert len(f2_specs) == 100
    q = {(s["family"], s["seed"]) for s in q_specs}
    f1 = {(s["family"], s["seed"]) for s in f1_specs}
    f2 = {(s["family"], s["seed"]) for s in f2_specs}
    assert len(f2) == 80  # 30 ordinary + 20 twin pairs + 20 nonlinear + 10 null_control
    assert q.isdisjoint(f2)
    assert f1.isdisjoint(f2)
