"""Streamlit session_state orchestration and strict engine/evaluator UI adapter.

`causal_arena.simulator` is imported ONLY here as the UI environment adapter,
matching MASTER_SPEC.md. Ground truth is never passed to the intelligence engine
and is only read by the UI after investigation to display post-hoc evaluation.
"""
import numpy as np
import streamlit as st

from causal_arena.simulator import make_environment, make_twin_pair
from rootzero.bayes import BayesianInvestigator
from rootzero.contracts import KNOBS, MAX_DOSE
from rootzero.dose_response import DoseResponseModel
from rootzero.optimizer import MinimumInterventionOptimizer
from rootzero.pipeline import run_investigation


def init_session_defaults() -> None:
    defaults = {
        "nav_page": "Overview",
        "arena_seed": 7,
        "arena_max_experiments": 8,
        "arena_discovery_budget": 12.0,
        "arena_total_budget": 25.0,
        "arena_target_risk": 0.15,
        "arena_enable_mitigation": True,
        "arena_pair_key": None,
        "arena_envs": None,
        "arena_observations": None,
        "arena_eval_truth": None,
        "arena_ledgers": None,
        "arena_truth_revealed": False,
        "arena_manual": None,
        "active_ledger_source": "Arena System A",
        "lab_single_ledger": None,
        "lab_single_env": None,
        "lab_single_truth": None,
        "studio_07_checks": {},
        "drift_live_result": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def ensure_twin_pair(seed: int, *, force_reset: bool = False) -> None:
    """Create or reset the twin pair if seed changed or reset requested."""
    if not force_reset and st.session_state["arena_pair_key"] == int(seed) and st.session_state["arena_envs"] is not None:
        return
    (env_a, truth_a, _), (env_b, truth_b, _) = make_twin_pair(int(seed))
    obs_a = env_a.observe()
    obs_b = env_b.observe()
    st.session_state["arena_pair_key"] = int(seed)
    st.session_state["arena_envs"] = {"A": env_a, "B": env_b}
    st.session_state["arena_observations"] = {"A": obs_a, "B": obs_b}
    st.session_state["arena_eval_truth"] = {"A": truth_a, "B": truth_b}
    st.session_state["arena_ledgers"] = None
    st.session_state["arena_truth_revealed"] = False
    st.session_state["studio_07_checks"] = {}

    # Also prepare fresh manual twin pair so manual actions don't perturb autonomous pair RNG
    (m_env_a, _, _), (m_env_b, _, _) = make_twin_pair(int(seed))
    inv_a = BayesianInvestigator(seed=42)
    inv_b = BayesianInvestigator(seed=42)
    inv_a.fit_observational_prior(obs_a)
    inv_b.fit_observational_prior(obs_b)
    st.session_state["arena_manual"] = {
        "envs": {"A": m_env_a, "B": m_env_b},
        "investigators": {"A": inv_a, "B": inv_b},
        "spent": {"A": 0.0, "B": 0.0},
    }


def run_autonomous_arena_investigation(
    seed: int,
    *,
    max_experiments: int,
    discovery_budget: float,
    total_cost_budget: float,
    target_risk: float,
    enable_mitigation: bool,
) -> None:
    """Run fresh autonomous ROOTZERO investigations on both twins (never seeing truth)."""
    # Reconstruct fresh twin pair for deterministic reproducibility from exact seed + config
    (env_a, truth_a, _), (env_b, truth_b, _) = make_twin_pair(int(seed))
    obs_a = env_a.observe()
    obs_b = env_b.observe()
    st.session_state["arena_pair_key"] = int(seed)
    st.session_state["arena_envs"] = {"A": env_a, "B": env_b}
    st.session_state["arena_observations"] = {"A": obs_a, "B": obs_b}
    st.session_state["arena_eval_truth"] = {"A": truth_a, "B": truth_b}
    st.session_state["arena_truth_revealed"] = False
    st.session_state["studio_07_checks"] = {}

    ledger_a = run_investigation(
        env_a,
        max_experiments=int(max_experiments),
        discovery_budget=float(discovery_budget),
        total_cost_budget=float(total_cost_budget),
        target_risk=float(target_risk),
        enable_mitigation=bool(enable_mitigation),
        seed=42,
    )
    ledger_b = run_investigation(
        env_b,
        max_experiments=int(max_experiments),
        discovery_budget=float(discovery_budget),
        total_cost_budget=float(total_cost_budget),
        target_risk=float(target_risk),
        enable_mitigation=bool(enable_mitigation),
        seed=42,
    )
    st.session_state["arena_ledgers"] = {"A": ledger_a, "B": ledger_b}


def execute_manual_arena_trial(system_key: str, knob: str, dose: float, budget_limit: float) -> tuple[bool, str]:
    """Execute one manual do(knob, dose) intervention on the public twin Environment."""
    manual = st.session_state.get("arena_manual")
    if manual is None:
        return False, "Manual arena is not initialized."
    env = manual["envs"][system_key]
    inv: BayesianInvestigator = manual["investigators"][system_key]
    spent = float(manual["spent"][system_key])
    from rootzero.contracts import COSTS
    cost = COSTS[KNOBS.index(knob)]
    if spent + cost > budget_limit + 1e-9:
        return False, f"Insufficient manual budget remaining ({budget_limit - spent:.2f} < {cost:.2f})."
    trial = env.do(knob, float(dose))
    scores = {k: inv.information_gain(k, float(dose)) / c for k, c in zip(KNOBS, COSTS)} if dose > 0 else {}
    inv.update(trial, scores=scores, stage="manual")
    manual["spent"][system_key] = spent + float(trial.cost)
    return True, f"Executed do({knob}, {dose:.0%}) on System {system_key}: benefit={trial.benefit.mean():.2f} ms, cost={trial.cost:.2f}"


def run_single_lab_environment(
    seed: int,
    family: str,
    *,
    max_experiments: int = 8,
    discovery_budget: float = 12.0,
    total_cost_budget: float = 25.0,
    target_risk: float = 0.15,
    enable_mitigation: bool = True,
) -> dict:
    """Run ROOTZERO on an arbitrary environment family for Investigation Lab / Studio exploration."""
    active = () if family == "null_control" else None
    sim_fam = "ordinary" if family == "null_control" else family
    env, truth, _ = make_environment(int(seed), sim_fam, active=active)
    ledger = run_investigation(
        env,
        max_experiments=int(max_experiments),
        discovery_budget=float(discovery_budget),
        total_cost_budget=float(total_cost_budget),
        target_risk=float(target_risk),
        enable_mitigation=bool(enable_mitigation),
        seed=42,
    )
    st.session_state["lab_single_ledger"] = ledger
    st.session_state["lab_single_env"] = env
    st.session_state["lab_single_truth"] = truth
    st.session_state["active_ledger_source"] = "Single Lab Run"
    return ledger


def verify_dose_07_live(source_key: str, knob: str) -> dict | None:
    """Run a fresh 0.07 batch on the live public Environment and compare against prediction."""
    if source_key == "Arena System A" and st.session_state.get("arena_envs"):
        env = st.session_state["arena_envs"]["A"]
        ledger = (st.session_state.get("arena_ledgers") or {}).get("A")
    elif source_key == "Arena System B" and st.session_state.get("arena_envs"):
        env = st.session_state["arena_envs"]["B"]
        ledger = (st.session_state.get("arena_ledgers") or {}).get("B")
    elif source_key == "Single Lab Run" and st.session_state.get("lab_single_env"):
        env = st.session_state["lab_single_env"]
        ledger = st.session_state.get("lab_single_ledger")
    else:
        return None

    if ledger is None or knob not in ledger.get("dose_response", {}):
        return None
    dr_report = ledger["dose_response"][knob]
    p07 = dr_report.get("prediction_07")
    if not p07:
        return None

    fresh = env.do(knob, 0.07)
    n = int(len(fresh.treated_latency))
    k_fail = int(np.sum(fresh.treated_failures))
    obs_rate = float(k_fail / n)
    obs_lat = float(np.mean(fresh.treated_latency))
    obs_ben = float(np.mean(fresh.benefit))
    ci = p07["failure_rate_ci_95"]
    res = {
        "knob": knob,
        "dose": 0.07,
        "n": n,
        "cost": float(fresh.cost),
        "predicted_risk": float(p07["failure_rate"]),
        "predicted_ci_95": [float(ci[0]), float(ci[1])],
        "observed_risk": obs_rate,
        "abs_error_risk": float(abs(obs_rate - p07["failure_rate"])),
        "within_ci": bool(ci[0] - 1.0 / n <= obs_rate <= ci[1] + 1.0 / n),
        "predicted_latency_ms": float(p07["mean_latency_ms"]),
        "observed_latency_ms": obs_lat,
        "observed_benefit_ms": obs_ben,
    }
    st.session_state["studio_07_checks"][f"{source_key}:{knob}"] = res
    return res


def run_live_drift_experiment(
    seed: int,
    *,
    cusum_threshold: float = 4.5,
    temper_factor: float = 0.05,
    pre_monitor_steps: int = 5,
    recovery_steps: int = 8,
) -> dict:
    """Execute a live unannounced causal drift experiment without revealing regime labels to engine."""
    rng_act = np.random.default_rng(np.random.SeedSequence([int(seed), 88]))
    n_act = int(rng_act.choice([1, 2], p=[0.7, 0.3]))
    init_active = tuple(KNOBS[i] for i in sorted(rng_act.choice(4, size=n_act, replace=False)))
    env, truth, sandbox = make_environment(int(seed), "drift", active=init_active)

    inv = BayesianInvestigator(seed=42)
    disc_pre = inv.investigate(env, max_experiments=8, cost_budget=12.0, threshold=0.90)
    pre_map = tuple(disc_pre["active_hypothesis"])

    timeline = []
    step_idx = 0
    for st_ev in disc_pre["steps"]:
        step_idx += 1
        timeline.append({
            "step": step_idx,
            "phase": "Pre-Drift Discovery",
            "knob": st_ev["knob"],
            "benefit_ms": st_ev["mean_benefit_ms"],
            "cusum": inv.cusum_statistic,
            "top_hypothesis": " & ".join(inv.top()[0]) or "None",
            "top_prob": inv.top()[1],
            "inclusion": inv.inclusion(),
            "alarm": False,
        })

    monitor_knobs = list(pre_map) if pre_map else [max(inv.inclusion(), key=inv.inclusion().get)]
    false_alarms = 0
    for m_i in range(int(pre_monitor_steps)):
        k_mon = monitor_knobs[m_i % len(monitor_knobs)]
        tr = env.do(k_mon, 0.20)
        ev = inv.update(tr, scores={k_mon: 1.0}, stage="monitor_pre")
        step_idx += 1
        alarm = inv.check_drift(cusum_threshold)
        if alarm:
            false_alarms += 1
            inv.temper(factor=temper_factor)
        timeline.append({
            "step": step_idx,
            "phase": "Pre-Drift Monitoring",
            "knob": k_mon,
            "benefit_ms": ev["mean_benefit_ms"],
            "cusum": inv.cusum_statistic,
            "top_hypothesis": " & ".join(inv.top()[0]) or "None",
            "top_prob": inv.top()[1],
            "inclusion": inv.inclusion(),
            "alarm": alarm,
        })

    # Evaluator-side unannounced regime change (never exposed to engine)
    regime_shift_step = step_idx + 1
    sandbox._change_regime()
    post_truth_active = tuple(sandbox._active)

    alarm_trials = []
    alarm_step = None
    for d_i in range(1, 11):
        k_mon = monitor_knobs[(d_i - 1) % len(monitor_knobs)]
        tr = env.do(k_mon, 0.20)
        ev = inv.update(tr, scores={k_mon: 1.0}, stage="monitor_post")
        alarm_trials.append(tr)
        step_idx += 1
        alarm = inv.check_drift(cusum_threshold)
        timeline.append({
            "step": step_idx,
            "phase": "Post-Shift Monitoring",
            "knob": k_mon,
            "benefit_ms": ev["mean_benefit_ms"],
            "cusum": inv.cusum_statistic,
            "top_hypothesis": " & ".join(inv.top()[0]) or "None",
            "top_prob": inv.top()[1],
            "inclusion": inv.inclusion(),
            "alarm": alarm,
        })
        if alarm:
            alarm_step = step_idx
            break

    tempered_prob = None
    if alarm_step is not None:
        inv.temper(factor=temper_factor)
        tempered_prob = inv.top()[1]
        for atr in alarm_trials:
            inv.update(atr, scores={atr.knob: 1.0}, stage="replay_post_alarm")
        for r_i in range(int(recovery_steps)):
            if inv.top()[1] >= 0.90 and r_i >= 2:
                break
            k_next, scores = inv.choose(policy="active", level=0.20, budget_remaining=25.0)
            if k_next is None:
                break
            tr = env.do(k_next, 0.20)
            ev = inv.update(tr, scores=scores, stage="recovery")
            step_idx += 1
            timeline.append({
                "step": step_idx,
                "phase": "Post-Alarm Recovery",
                "knob": k_next,
                "benefit_ms": ev["mean_benefit_ms"],
                "cusum": inv.cusum_statistic,
                "top_hypothesis": " & ".join(inv.top()[0]) or "None",
                "top_prob": inv.top()[1],
                "inclusion": inv.inclusion(),
                "alarm": False,
            })

    post_map, post_conf = inv.top()
    disc_post = {
        "active_hypothesis": list(post_map),
        "posterior_probability": post_conf,
        "inclusion": inv.inclusion(),
        "expected_effects_ms": inv.expected_effects(),
        "experiment_cost": 0.0,
        "status": "hypothesis_supported" if post_conf >= 0.90 else "uncertain",
        "model_mismatch_warning": False,
    }
    opt_post = MinimumInterventionOptimizer(target_risk=0.15, enable_mitigation=True, seed=42).optimize(
        env, disc_post, cost_budget=18.0
    )

    result = {
        "seed": int(seed),
        "cusum_threshold": float(cusum_threshold),
        "temper_factor": float(temper_factor),
        "pre_hypothesis": list(pre_map),
        "post_hypothesis": list(post_map),
        "post_posterior_prob": float(post_conf),
        "post_inclusion": inv.inclusion(),
        "tempered_top_prob": tempered_prob,
        "false_alarms": false_alarms,
        "alarm_detected": alarm_step is not None,
        "alarm_step": alarm_step,
        "detection_delay": (alarm_step - regime_shift_step + 1) if alarm_step is not None else None,
        "timeline": timeline,
        "post_optimization": opt_post,
        # Evaluator-only annotations (kept clearly labeled in UI)
        "evaluator_only": {
            "pre_truth": list(init_active),
            "post_truth": list(post_truth_active),
            "regime_shift_step": regime_shift_step,
        },
    }
    st.session_state["drift_live_result"] = result
    return result
