import ast
import json
from pathlib import Path
import numpy as np
import pytest
from scipy.special import logsumexp

from causal_arena.simulator import make_environment, make_twin_pair
from rootzero.bayes import MASKS, BayesianInvestigator
from rootzero.contracts import COSTS, KNOBS, MAX_DOSE, Observation, Trial
from rootzero.dose_response import DoseResponseModel, wilson_interval, wilson_upper_bound
from rootzero.ledger import build_evidence_ledger, save_ledger
from rootzero.optimizer import MinimumInterventionOptimizer
from rootzero.pipeline import run_investigation


class SpyEnvironment:
    """Forwards to a real Environment while recording all observe/do calls."""

    def __init__(self, inner):
        self._inner = inner
        self.calls: list[tuple[str, float]] = []

    def observe(self) -> Observation:
        return self._inner.observe()

    def do(self, knob: str, level: float) -> Trial:
        self.calls.append((knob, float(level)))
        return self._inner.do(knob, level)


class SyntheticStepEnvironment:
    """Deterministic/seeded synthetic Environment for nonlinear & non-monotone unit tests."""

    def __init__(self, *, mode: str, seed: int = 0):
        self.mode = mode
        self.rng = np.random.default_rng(seed)

    def observe(self) -> Observation:
        t = 120
        ticks = np.arange(t, dtype=float)
        demand = np.full(t, 100.0) + self.rng.normal(0, 2, t)
        p = np.column_stack([
            demand * 1.0 + self.rng.normal(0, 8, t),
            demand * 1.0 + self.rng.normal(0, 8, t),
            demand * 1.0 + self.rng.normal(0, 8, t),
            demand * 1.0 + self.rng.normal(0, 8, t),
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
        ctrl_lat = self.rng.normal(175.0, 6.0, n)
        ctrl_m = np.column_stack([
            np.full(n, 100.0), np.full((n, 4), 100.0), ctrl_lat
        ])
        if knob != "cache" or level == 0.0:
            trt_lat = ctrl_lat.copy()
            trt_m = ctrl_m.copy()
        elif self.mode == "nonlinear_kink":
            # Benefit is tiny up to 0.10, then jumps sharply above 0.10 (strong nonlinearity)
            benefit = 2.0 if level <= 0.10 else 55.0 * (level - 0.08) / 0.12
            trt_lat = ctrl_lat - benefit + self.rng.normal(0, 4.0, n)
            trt_m = ctrl_m.copy()
            trt_m[:, 1] *= (1.0 - level)
            trt_m[:, 5] = trt_lat
        elif self.mode == "non_monotone":
            # Risk drops at 0.05 then worsens dramatically at 0.20 (model mismatch)
            benefit = 35.0 if level <= 0.07 else -20.0
            trt_lat = ctrl_lat - benefit + self.rng.normal(0, 4.0, n)
            trt_m = ctrl_m.copy()
            trt_m[:, 5] = trt_lat
        else:
            raise ValueError(self.mode)
        return Trial(knob, float(level), COSTS[KNOBS.index(knob)], ctrl_lat, trt_lat, ctrl_m, trt_m)


def test_exact_batch_posterior_and_sham_invariance():
    env, _, _ = make_environment(19, active=("cache", "logging"))
    inv = BayesianInvestigator(prior_sd=25.0, noise_floor=3.0, seed=0)

    # Sham trial must leave posterior and precision unchanged
    p0 = inv.posterior.copy()
    prec0 = inv.precision.copy()
    inv.update(env.do("cache", 0.0))
    np.testing.assert_allclose(inv.posterior, p0, atol=1e-12)
    np.testing.assert_allclose(inv.precision, prec0, atol=1e-12)

    # Incremental predictive updates must match exact batch marginal likelihood
    inv2 = BayesianInvestigator(prior_sd=25.0, noise_floor=3.0, seed=0)
    trials = [env.do(k, d) for k in KNOBS for d in (0.10, 0.20)]
    ys, ses, xs = [], [], []
    for tr in trials:
        ev = inv2.update(tr)
        ys.append(ev["mean_benefit_ms"])
        ses.append(ev["standard_error_ms"])
        x = np.zeros(4)
        x[KNOBS.index(tr.knob)] = tr.level / 0.20
        xs.append(x)

    ys = np.asarray(ys)
    ses = np.asarray(ses)
    X = np.stack(xs)
    batch_lw = []
    for mask in MASKS:
        Xh = X * mask[None, :]
        cov = np.diag(ses**2) + (25.0**2) * (Xh @ Xh.T)
        _, logdet = np.linalg.slogdet(cov)
        ll = -0.5 * (len(ys) * np.log(2.0 * np.pi) + logdet + ys @ np.linalg.solve(cov, ys))
        batch_lw.append(ll)
    batch_lw = np.asarray(batch_lw) - np.log(len(MASKS))
    batch_p = np.exp(batch_lw - logsumexp(batch_lw))
    np.testing.assert_allclose(inv2.posterior, batch_p, atol=1e-12)


def test_valid_probability_distributions_and_twin_symmetry():
    (t1, _, _), (t2, _, _) = make_twin_pair(7)
    inv1 = BayesianInvestigator(seed=1)
    inv2 = BayesianInvestigator(seed=1)
    p1 = inv1.fit_observational_prior(t1.observe())
    p2 = inv2.fit_observational_prior(t2.observe())
    np.testing.assert_allclose(p1, np.full(16, 1.0 / 16.0), atol=1e-12)
    np.testing.assert_allclose(p2, p1, atol=1e-12)

    res = inv1.investigate(t1, max_experiments=6, cost_budget=10.0)
    assert np.isclose(sum(res["prior_probabilities"]), 1.0)
    assert np.isclose(sum(res["posterior_probabilities"]), 1.0)
    for step in res["steps"]:
        pb = np.asarray(step["posterior_before"])
        pa = np.asarray(step["posterior_after"])
        assert np.all(pb >= 0.0) and np.all(pb <= 1.0) and np.isclose(pb.sum(), 1.0)
        assert np.all(pa >= 0.0) and np.all(pa <= 1.0) and np.isclose(pa.sum(), 1.0)
    for v in res["inclusion"].values():
        assert 0.0 <= v <= 1.0


def test_information_gain_symmetry_and_determinism():
    inv = BayesianInvestigator(seed=7)
    igs = [inv.information_gain(k, 0.20) for k in KNOBS]
    assert all(ig > 0.0 for ig in igs)
    # Uniform prior across knobs -> identical exact EIG at equal dose
    np.testing.assert_allclose(igs, [igs[0]] * 4, atol=1e-12)
    # Deterministic across repeated calls without RNG drift
    igs_repeat = [inv.information_gain(k, 0.20) for k in KNOBS]
    np.testing.assert_allclose(igs, igs_repeat, atol=1e-14)

    # After strongly observing cache, cache EIG drops below untested knobs
    env, _, _ = make_environment(19, active=("cache",))
    inv.update(env.do("cache", 0.20))
    assert inv.information_gain("cache", 0.20) < inv.information_gain("workers", 0.20)


def test_dose_response_prediction_at_07_and_observed_vs_predicted():
    env, _, _ = make_environment(19, active=("cache",))
    trials = [env.do("cache", d) for d in (0.0, 0.05, 0.10, 0.20)]
    dr = DoseResponseModel(seed=11).fit(trials, knob="cache")

    assert dr.monotone_supported is True
    assert dr.observed_doses == [0.0, 0.05, 0.10, 0.20]
    for obs in dr.observed_outcomes:
        assert obs["source"] == "observed"
        assert 0.0 <= obs["failure_rate"] <= 1.0
        assert obs["failure_rate_ci_95"][0] <= obs["failure_rate"] <= obs["failure_rate_ci_95"][1]
        assert obs["failure_rate"] <= obs["failure_rate_upper_95"] <= 1.0
        assert "cache_pressure" in obs["downstream_effects"]

    pred_07 = dr.predict(0.07)
    assert pred_07["source"] == "predicted"
    assert pred_07["is_observed_dose"] is False
    assert pred_07["extrapolated_beyond_tested_range"] is False
    assert 0.0 <= pred_07["failure_rate"] <= 1.0
    assert pred_07["failure_rate_ci_95"][0] <= pred_07["failure_rate"] <= pred_07["failure_rate_ci_95"][1]
    assert pred_07["failure_rate"] <= pred_07["failure_rate_upper_95"] <= 1.0
    assert pred_07["downstream_effects"]["cache_pressure"]["predicted_reduction"] > 0.0

    # Compare prediction at 0.07 against fresh independent replicas
    fresh_07 = env.do("cache", 0.07)
    ev = dr.evaluate_against_trial(fresh_07)
    assert ev["risk_abs_error"] < 0.35
    assert ev["latency_abs_error_ms"] < 15.0


def test_minimum_effective_intervention_and_independent_validation():
    # 1. Real simulator environment: locked single-pass 48-replica validation & accounting
    raw_env, truth, _ = make_environment(19, active=("cache",))
    spy = SpyEnvironment(raw_env)
    ledger = run_investigation(
        spy,
        target_risk=0.20,
        resolution=0.01,
        discovery_budget=12.0,
        total_cost_budget=25.0,
        seed=42,
    )
    opt = ledger["optimization"]
    bud = ledger["budget_accounting"]

    assert truth.active == ("cache",)
    assert bud["total_cost"] <= 25.0 + 1e-9
    assert bud["validation_cost"] > 0.0
    assert bud["total_replicas"] == bud["discovery_replicas"] + bud["dose_response_replicas"] + bud["validation_replicas"]
    assert len(opt["independent_validation"]) == 1  # Locked single-pass validation (no re-selection)

    val_rec = opt["independent_validation"][0]
    assert val_rec["locked"] is True
    assert val_rec["n"] == 48
    assert val_rec["batches"] == 2
    assert ledger["discovery_confidence"]["status"] in ("hypothesis_supported", "uncertain")
    assert ledger["intervention_effectiveness"]["final_validation_n"] == 48

    if opt["recommended_intervention"] is not None:
        rec = opt["recommended_intervention"]
        assert opt["abstained"] is False
        assert rec["knob"] == "cache"
        assert 0.0 < rec["dose"] <= MAX_DOSE
        assert rec["optimality_claim"] == "smallest_validated_among_evaluated"
        assert rec["validated_exact_binomial_upper_95"] <= 0.20
        assert ledger["intervention_effectiveness"]["validated"] is True
    else:
        assert opt["abstained"] is True
        assert val_rec["exact_binomial_upper_95"] > 0.20
        assert ledger["intervention_effectiveness"]["validated"] is False

    # Verify locked validation issued 2 fresh do() calls at the locked dose
    locked_dose = val_rec["dose"]
    assert sum(1 for k, d in spy.calls if k == val_rec["knob"] and abs(d - locked_dose) <= 1e-9) >= 2

    # 2. Strict target_risk=0.15 on feasible SyntheticStepEnvironment (drops cleanly below 1% risk)
    synth = SyntheticStepEnvironment(mode="nonlinear_kink", seed=12)
    synth_ledger = run_investigation(
        synth,
        target_risk=0.15,
        resolution=0.01,
        discovery_budget=12.0,
        total_cost_budget=25.0,
        seed=42,
    )
    assert synth_ledger["intervention_effectiveness"]["validated"] is True
    s_rec = synth_ledger["optimization"]["recommended_intervention"]
    assert s_rec is not None
    assert s_rec["knob"] == "cache"
    assert s_rec["validated_exact_binomial_upper_95"] <= 0.15
    assert len(synth_ledger["optimization"]["independent_validation"]) == 1


def test_nonlinear_and_non_monotone_model_mismatch():
    # Nonlinear threshold kink detection
    nl_env = SyntheticStepEnvironment(mode="nonlinear_kink", seed=5)
    nl_trials = [nl_env.do("cache", d) for d in (0.0, 0.05, 0.10, 0.20)]
    nl_dr = DoseResponseModel(seed=5).fit(nl_trials, knob="cache")
    assert nl_dr.nonlinear_detected is True
    assert nl_dr.mismatch_warning is True

    # Non-monotone worsening response detection & optimizer abstention
    nm_env = SyntheticStepEnvironment(mode="non_monotone", seed=5)
    nm_trials = [nm_env.do("cache", d) for d in (0.0, 0.05, 0.10, 0.20)]
    nm_dr = DoseResponseModel(seed=5).fit(nm_trials, knob="cache")
    assert nm_dr.non_monotone_risk_detected is True
    assert nm_dr.mismatch_warning is True
    assert nm_dr.monotone_supported is False

    # Also check held-out nonlinear family environment mismatch / prediction evaluation
    nl_real, _, _ = make_environment(3, family="nonlinear", active=("cache",))
    real_trials = [nl_real.do("cache", d) for d in (0.0, 0.05, 0.10, 0.20)]
    real_dr = DoseResponseModel(seed=3).fit(real_trials, knob="cache")
    p07 = real_dr.predict(0.07)
    assert 0.0 <= p07["failure_rate"] <= 1.0


def test_abstention_on_insufficient_evidence_and_empty_truth():
    # Empty control case: no permitted knob has causal effect -> abstain
    empty_env, _, _ = make_environment(5, active=())
    empty_ledger = run_investigation(empty_env, total_cost_budget=25.0, seed=42)
    assert empty_ledger["optimization"]["abstained"] is True
    assert empty_ledger["optimization"]["recommended_intervention"] is None
    assert len(empty_ledger["optimization"]["abstention_reasons"]) >= 1

    # Insufficient budget / evidence (require_supported_discovery=True with tiny budget)
    env, _, _ = make_environment(19, active=("cache",))
    tight_ledger = run_investigation(
        env,
        max_experiments=2,
        discovery_budget=2.5,
        total_cost_budget=3.0,
        require_supported_discovery=True,
        seed=42,
    )
    assert tight_ledger["optimization"]["abstained"] is True
    assert tight_ledger["optimization"]["recommended_intervention"] is None
    assert tight_ledger["budget_accounting"]["total_cost"] <= 3.0 + 1e-9


def test_abstention_on_infeasible_interventions():
    env, _, _ = make_environment(19, active=("cache",))
    # Cap dose_bounds at 0.05 where failure rate remains high -> infeasible for target_risk=0.05
    ledger = run_investigation(
        env,
        target_risk=0.05,
        dose_bounds=(0.0, 0.05),
        discovery_budget=12.0,
        total_cost_budget=25.0,
        seed=42,
    )
    assert ledger["optimization"]["abstained"] is True
    assert ledger["optimization"]["recommended_intervention"] is None
    assert any("infeasible" in r or "failed" in r for r in ledger["optimization"]["abstention_reasons"])


def test_reproducibility_and_ledger_serialization(tmp_path):
    def _run():
        env, _, _ = make_environment(19, active=("cache",))
        return run_investigation(env, seed=77)

    l1 = _run()
    l2 = _run()
    assert l1 == l2

    out = save_ledger(l1, tmp_path / "ledger.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded == l1
    for key in (
        "schema_version",
        "metadata",
        "priors_and_posteriors",
        "discovery",
        "dose_response",
        "tested_magnitudes",
        "optimization",
        "budget_accounting",
        "timeline",
    ):
        assert key in loaded


def test_ground_truth_isolation():
    env, _, _ = make_environment(19, active=("cache",))
    ledger = run_investigation(env, seed=1)
    serialized = json.dumps(ledger)
    for forbidden in ("evaluation_only", "Truth", "_weights", "_family"):
        assert forbidden not in serialized

    base = Path(__file__).resolve().parents[1] / "rootzero"
    for path in base.glob("*.py"):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [x.name for x in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            assert not any(n.startswith(("causal_arena", "evaluation")) for n in names), path
