import ast
import json
from pathlib import Path
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from causal_arena.simulator import make_environment
from rootzero.contracts import (
    COSTS,
    KNOBS,
    MAX_DOSE,
    JointTrial,
    Observation,
    Trial,
    joint_experiment_cost,
    weighted_operational_cost,
)
from rootzero.dose_response import DoseResponseModel
from rootzero.joint_response import JointResponseModel
from rootzero.pipeline import run_investigation

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


class LegacySingleOnlyEnv:
    """Environment implementing only observe() and do() (no do_joint) for backward-compatibility tests."""

    def __init__(self, inner):
        self._inner = inner

    def observe(self) -> Observation:
        return self._inner.observe()

    def do(self, knob: str, level: float) -> Trial:
        return self._inner.do(knob, level)


class SyntheticJointEnv:
    """Controlled multi-cause environment testing additive vs. sub-additive interaction and locked failures."""

    def __init__(self, *, mode: str, seed: int = 0):
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self._joint_val_calls = 0

    def observe(self) -> Observation:
        t = 120
        ticks = np.arange(t, dtype=float)
        demand = np.full(t, 100.0) + self.rng.normal(0, 2, t)
        p = np.column_stack([
            demand + self.rng.normal(0, 6, t),
            demand + self.rng.normal(0, 6, t),
            demand + self.rng.normal(0, 6, t),
            demand + self.rng.normal(0, 6, t),
        ])
        lat = 175.0 + 0.1 * (p[:, 0] - 100.0) + self.rng.normal(0, 3, t)
        data = np.column_stack([ticks, demand, p, lat])
        return Observation(
            columns=("tick", "demand", "cache_pressure", "db_pressure", "worker_pressure", "log_pressure", "latency_ms"),
            telemetry=data,
            events=(),
        )

    def _simulate_batch(self, doses: dict[str, float]) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = 24
        ctrl_lat = self.rng.normal(174.0, 5.0, n)
        ctrl_m = np.column_stack([np.full(n, 100.0), np.full((n, 4), 100.0), ctrl_lat])
        d_c = float(doses.get("cache", 0.0))
        d_l = float(doses.get("logging", 0.0))

        if self.mode == "joint_prevent_wins":
            # Each single control maxes at ~160ms (~80-90% fail); together d_c>=0.10 & d_l>=0.10 hits ~132ms (0% fail)!
            shift = 14.0 * (d_c / 0.20) + 14.0 * (d_l / 0.20)
            if d_c > 0.0 and d_l > 0.0:
                shift += 18.0
            trt_lat = ctrl_lat - shift + self.rng.normal(0, 2.5, n)
        elif self.mode == "sub_additive_disagreement":
            # Individually each shifts +18ms; together they saturate sub-additively at +12ms total!
            if d_c > 0.0 and d_l > 0.0:
                shift = 12.0
            else:
                shift = 18.0 * (d_c / 0.20 + d_l / 0.20)
            trt_lat = ctrl_lat - shift + self.rng.normal(0, 2.5, n)
        elif self.mode == "joint_locked_fails":
            # Single max 30% shifts +14ms (infeasible PREVENT, weak); joint probes look great (+40ms) BEFORE locking,
            # then locked validation batch shifts only +2ms (fails certification; must abstain cleanly!).
            if d_c > 0.0 and d_l > 0.0:
                self._joint_val_calls += 1
                shift = 42.0 if self._joint_val_calls <= 1 else 2.0
            else:
                shift = 14.0 * (d_c / 0.20 + d_l / 0.20)
            trt_lat = ctrl_lat - shift + self.rng.normal(0, 2.5, n)
        elif self.mode == "infeasible":
            shift = 1.5 * (d_c / 0.20 + d_l / 0.20)
            trt_lat = ctrl_lat - shift + self.rng.normal(0, 2.5, n)
        else:
            raise ValueError(self.mode)

        trt_m = ctrl_m.copy()
        trt_m[:, 1] *= (1.0 - d_c)
        trt_m[:, 4] *= (1.0 - d_l)
        trt_m[:, 5] = trt_lat
        return shift, ctrl_lat, trt_lat, ctrl_m, trt_m

    def do(self, knob: str, level: float) -> Trial:
        _, cl, tl, cm, tm = self._simulate_batch({knob: level})
        return Trial(knob, float(level), COSTS[KNOBS.index(knob)], cl, tl, cm, tm)

    def do_joint(self, doses: dict[str, float]) -> JointTrial:
        _, cl, tl, cm, tm = self._simulate_batch(doses)
        return JointTrial(dict(doses), joint_experiment_cost(doses), cl, tl, cm, tm)


def test_joint_contract_bounds_sham_and_backward_compatibility():
    env, _, _ = make_environment(19, active=("cache", "logging"))

    # Legacy do() fields untouched
    tr_single = env.do("cache", 0.10)
    assert set(vars(tr_single)) == {"knob", "level", "cost", "control_latency", "treated_latency", "control_metrics", "treated_metrics"}

    # Joint contract works cleanly & reconciles additive trial cost
    jt = env.do_joint({"workers": 0.10, "cache": 0.05})
    assert isinstance(jt, JointTrial)
    assert jt.doses == {"cache": 0.05, "workers": 0.10}
    assert np.isclose(jt.cost, 1.0 + 1.4)
    assert np.isclose(jt.total_dose, 0.15)
    assert len(jt.treated_latency) == 24

    # Sham joint batch has exact control == treated latency
    sham = env.do_joint({"workers": 0.0, "cache": 0.0})
    np.testing.assert_array_equal(sham.control_latency, sham.treated_latency)

    # Validation errors on bad inputs & bounds
    for bad in [{}, {"bad": 0.1}, {"cache": -0.01}, {"cache": 0.31}, {"cache": float("nan")}, {"cache": 0.1, "workers": float("inf")}]:
        with pytest.raises(ValueError):
            env.do_joint(bad)

    # Weighted operational cost strictly rewards smaller combined doses over large single max doses
    assert weighted_operational_cost({"workers": 0.10, "cache": 0.05}) < weighted_operational_cost({"workers": 0.30})


def test_joint_effect_prediction_interaction_detection_and_calibration():
    # Sub-additive interaction env must trigger disagreement detection vs additive decomposition
    env = SyntheticJointEnv(mode="sub_additive_disagreement", seed=11)
    drs = {}
    for k in ("cache", "logging"):
        trials = [env.do(k, d) for d in (0.0, 0.05, 0.10, 0.20)]
        drs[k] = DoseResponseModel(seed=5).fit(trials, knob=k)

    jdr = JointResponseModel(drs, ("cache", "logging"), seed=5)
    pred_uncal = jdr.predict({"cache": 0.20, "logging": 0.20})
    assert pred_uncal["effect_basis"] == "additive_latency_decomposition_unverified"
    assert 0.0 <= pred_uncal["failure_rate"] <= 1.0
    assert pred_uncal["failure_rate_ci_95"][0] <= pred_uncal["failure_rate"] <= pred_uncal["failure_rate_upper_95"] <= 1.0
    assert "cache_pressure" in pred_uncal["downstream_effects"]
    assert "log_pressure" in pred_uncal["downstream_effects"]

    # Observe actual sub-additive joint trial (+12ms actual vs ~+36ms additive predicted)
    jt = env.do_joint({"cache": 0.20, "logging": 0.20})
    cal = jdr.observe_calibration_trial(jt)
    assert cal["disagreement_detected"] is True
    assert jdr.interaction_detected is True
    assert jdr.interaction_type == "sub_additive_interaction_observed"
    assert jdr.calibration_factor < 0.70

    pred_cal = jdr.predict({"cache": 0.20, "logging": 0.20}, apply_calibration=True)
    assert pred_cal["effect_basis"] == "experimentally_calibrated_joint_response"
    assert pred_cal["mean_benefit_ms"] < pred_uncal["mean_benefit_ms"]


def test_joint_optimization_wins_on_multicause_and_validates_independently():
    env = SyntheticJointEnv(mode="joint_prevent_wins", seed=7)
    ledger = run_investigation(
        env,
        max_experiments=8,
        discovery_budget=10.0,
        total_cost_budget=25.0,
        enable_mitigation=True,
        enable_joint=True,
        seed=42,
    )
    opt = ledger["optimization"]
    bud = ledger["budget_accounting"]
    rec = opt["recommended_intervention"]

    assert opt["decision_category"] == "PREVENT"
    assert rec is not None
    assert rec["mode"] == "joint"
    assert set(rec["doses"].keys()) == {"cache", "logging"}
    assert all(0.0 < v <= MAX_DOSE for v in rec["doses"].values())
    assert rec["validated_exact_binomial_upper_95"] <= 0.15
    assert rec["final_validation_n"] == 48
    assert bud["total_cost"] <= 25.0 + 1e-9
    assert bud["total_batches"] == bud["discovery_batches"] + bud["dose_response_batches"] + bud["validation_batches"]
    assert bud["total_replicas"] == bud["discovery_replicas"] + bud["dose_response_replicas"] + bud["validation_replicas"]
    assert np.isclose(sum(e["cost"] for e in ledger["timeline"]), bud["total_cost"])
    assert opt["joint_optimization"]["status"] == "joint_validated"


def test_joint_locked_validation_failure_does_not_reselect_and_infeasible_abstains():
    # Locked validation fails -> must ABSTAIN rather than re-selecting after seeing validation batch
    fail_env = SyntheticJointEnv(mode="joint_locked_fails", seed=3)
    fail_ledger = run_investigation(
        fail_env,
        max_experiments=8,
        discovery_budget=10.0,
        total_cost_budget=25.0,
        enable_mitigation=True,
        enable_joint=True,
        seed=42,
    )
    assert fail_ledger["optimization"]["abstained"] is True
    assert fail_ledger["optimization"]["recommended_intervention"] is None
    assert len(fail_ledger["optimization"]["independent_validation"]) == 1
    assert fail_ledger["optimization"]["independent_validation"][0]["n"] == 48

    # Totally infeasible multi-cause env -> clean ABSTAIN
    inf_env = SyntheticJointEnv(mode="infeasible", seed=9)
    inf_ledger = run_investigation(
        inf_env,
        max_experiments=8,
        discovery_budget=10.0,
        total_cost_budget=25.0,
        enable_mitigation=True,
        enable_joint=True,
        seed=42,
    )
    assert inf_ledger["optimization"]["abstained"] is True
    assert inf_ledger["optimization"]["recommended_intervention"] is None


def test_single_control_fallback_reproducibility_and_truth_isolation():
    # 1. Single-control fallback on legacy Environment without do_joint()
    raw_env, _, _ = make_environment(19, active=("cache",))
    legacy_env = LegacySingleOnlyEnv(raw_env)
    leg_ledger = run_investigation(legacy_env, total_cost_budget=25.0, enable_joint=True, seed=42)
    assert leg_ledger["optimization"]["joint_optimization"]["status"] == "skipped"
    assert leg_ledger["optimization"]["joint_optimization"]["reason"] == "joint_interface_unavailable"

    # 2. Ground-truth isolation + exact reproducibility on multi-cause simulator env
    e1, _, _ = make_environment(7100, "ordinary", active=("cache", "logging"))
    l1 = run_investigation(e1, total_cost_budget=25.0, enable_joint=True, seed=42)
    e2, _, _ = make_environment(7100, "ordinary", active=("cache", "logging"))
    l2 = run_investigation(e2, total_cost_budget=25.0, enable_joint=True, seed=42)
    assert l1 == l2

    serialized = json.dumps(l1)
    for forbidden in ("evaluation_only", "_weights", "_family"):
        assert forbidden not in serialized

    base = Path(__file__).resolve().parents[1] / "rootzero"
    for path in base.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [x.name for x in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            assert not any(n.startswith(("causal_arena", "evaluation")) for n in names), path


def test_dashboard_renders_joint_intervention_studio():
    env = SyntheticJointEnv(mode="joint_prevent_wins", seed=7)
    ldg = run_investigation(
        env,
        max_experiments=8,
        discovery_budget=10.0,
        total_cost_budget=25.0,
        enable_mitigation=True,
        enable_joint=True,
        seed=42,
    )
    assert ldg["optimization"]["recommended_intervention"]["mode"] == "joint"

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["lab_single_ledger"] = ldg
    at.session_state["active_ledger_source"] = "Single Lab Run"
    at.session_state["nav_page"] = "Intervention Studio"
    at.run()
    assert not at.exception
    assert len(at.success) >= 1
    rendered = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
    assert "JOINT" in rendered
    assert "discrete 2-control pairs" in rendered or "Search Limitations" in rendered

    at.sidebar.radio[0].set_value("Evidence Ledger").run()
    assert not at.exception
    assert len(at.get("download_button")) >= 1
