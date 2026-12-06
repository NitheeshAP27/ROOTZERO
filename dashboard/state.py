"""Streamlit session_state orchestration and strict engine/evaluator UI adapter.

`causal_arena.simulator` is imported ONLY here as the UI environment adapter,
matching MASTER_SPEC.md. Ground truth is never passed to the intelligence engine
and is only read by the UI after investigation to display post-hoc evaluation.
"""
from typing import Callable
import time
import numpy as np
import streamlit as st

from causal_arena.simulator import make_environment, make_twin_pair
from rootzero.bayes import BayesianInvestigator
from rootzero.contracts import COSTS, KNOBS, MAX_DOSE
from rootzero.memory import DEFAULT_MEMORY_DB_PATH, CausalMemoryStore
from rootzero.pipeline import run_investigation


def make_arena_config_key(
    seed: int,
    max_experiments: int,
    discovery_budget: float,
    total_cost_budget: float,
    target_risk: float,
    enable_mitigation: bool,
    enable_joint: bool = False,
) -> tuple:
    return (
        int(seed),
        int(max_experiments),
        round(float(discovery_budget), 4),
        round(float(total_cost_budget), 4),
        round(float(target_risk), 4),
        bool(enable_mitigation),
        bool(enable_joint),
    )


def init_session_defaults() -> None:
    defaults = {
        "nav_page": "Overview",
        "arena_seed": 7,
        "arena_max_experiments": 8,
        "arena_discovery_budget": 12.0,
        "arena_total_budget": 25.0,
        "arena_target_risk": 0.15,
        "arena_enable_mitigation": True,
        "arena_enable_joint": True,
        "arena_pair_key": None,
        "arena_config_key": None,
        "arena_stale_notice": None,
        "arena_envs": None,
        "arena_observations": None,
        "arena_eval_truth": None,
        "arena_ledgers": None,
        "arena_truth_revealed": False,
        "arena_manual": None,
        "arena_manual_budget": 12.0,
        "arena_last_error": None,
        "active_ledger_source": "Arena System A",
        "lab_single_ledger": None,
        "lab_single_env": None,
        "lab_single_truth": None,
        "lab_truth_revealed": False,
        "lab_config_key": None,
        "lab_last_error": None,
        "studio_07_checks": {},
        "studio_last_error": None,
        "drift_live_result": None,
        "drift_config_key": None,
        "drift_last_error": None,
        "memory_enabled": False,
        "memory_store_to_db": True,
        "memory_db_path": str(DEFAULT_MEMORY_DB_PATH),
        "memory_last_notice": None,
        "lab_nomem_comparison": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def ensure_twin_pair(seed: int, *, force_reset: bool = False) -> None:
    """Create or reset the twin pair if seed changed or reset requested."""
    if not force_reset and st.session_state["arena_pair_key"] == int(seed) and st.session_state["arena_envs"] is not None:
        return
    try:
        (env_a, truth_a, _), (env_b, truth_b, _) = make_twin_pair(int(seed))
        obs_a = env_a.observe()
        obs_b = env_b.observe()
        st.session_state["arena_pair_key"] = int(seed)
        st.session_state["arena_config_key"] = None
        st.session_state["arena_stale_notice"] = None
        st.session_state["arena_envs"] = {"A": env_a, "B": env_b}
        st.session_state["arena_observations"] = {"A": obs_a, "B": obs_b}
        st.session_state["arena_eval_truth"] = {"A": truth_a, "B": truth_b}
        st.session_state["arena_ledgers"] = None
        st.session_state["arena_truth_revealed"] = False
        st.session_state["arena_last_error"] = None
        st.session_state["studio_07_checks"] = {
            k: v for k, v in st.session_state.get("studio_07_checks", {}).items()
            if not (k.startswith("Arena System A:") or k.startswith("Arena System B:"))
        }

        # Fresh isolated manual twin pair so manual exploration never perturbs autonomous RNG/budgets
        (m_env_a, _, _), (m_env_b, _, _) = make_twin_pair(int(seed))
        inv_a = BayesianInvestigator(seed=42)
        inv_b = BayesianInvestigator(seed=42)
        inv_a.fit_observational_prior(obs_a)
        inv_b.fit_observational_prior(obs_b)
        st.session_state["arena_manual"] = {
            "seed": int(seed),
            "envs": {"A": m_env_a, "B": m_env_b},
            "investigators": {"A": inv_a, "B": inv_b},
            "spent": {"A": 0.0, "B": 0.0},
        }
    except Exception as exc:
        st.session_state["arena_last_error"] = f"Failed to initialize twin pair for seed {seed}: {exc}"


def invalidate_incompatible_arena_state(cur_cfg: tuple) -> None:
    """Clear stale autonomous ledgers if configuration changed after an investigation."""
    prev_cfg = st.session_state.get("arena_config_key")
    if prev_cfg is None or prev_cfg == cur_cfg:
        return
    if st.session_state.get("arena_ledgers") is not None:
        seed = cur_cfg[0]
        (env_a, truth_a, _), (env_b, truth_b, _) = make_twin_pair(int(seed))
        obs_a = env_a.observe()
        obs_b = env_b.observe()
        st.session_state["arena_envs"] = {"A": env_a, "B": env_b}
        st.session_state["arena_observations"] = {"A": obs_a, "B": obs_b}
        st.session_state["arena_eval_truth"] = {"A": truth_a, "B": truth_b}
        st.session_state["arena_ledgers"] = None
        st.session_state["arena_truth_revealed"] = False
        st.session_state["arena_config_key"] = None
        st.session_state["arena_stale_notice"] = (
            "Arena configuration changed since the last investigation. "
            "Previous results were cleared; run the investigation again to apply the updated settings."
        )
        st.session_state["studio_07_checks"] = {
            k: v for k, v in st.session_state.get("studio_07_checks", {}).items()
            if not (k.startswith("Arena System A:") or k.startswith("Arena System B:"))
        }


def run_autonomous_arena_investigation(
    seed: int,
    *,
    max_experiments: int,
    discovery_budget: float,
    total_cost_budget: float,
    target_risk: float,
    enable_mitigation: bool,
    enable_joint: bool = True,
    force_rerun: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> bool:
    """Run fresh autonomous ROOTZERO investigations on both twins (never seeing truth)."""
    cur_cfg = make_arena_config_key(
        seed, max_experiments, discovery_budget, total_cost_budget, target_risk, enable_mitigation, enable_joint
    )
    if (
        not force_rerun
        and st.session_state.get("arena_ledgers") is not None
        and st.session_state.get("arena_config_key") == cur_cfg
    ):
        return False

    st.session_state["arena_last_error"] = None
    st.session_state["arena_stale_notice"] = None
    try:
        if progress_cb:
            progress_cb(0, 3, "Constructing observationally identical Twin A & Twin B...")
        (env_a, truth_a, _), (env_b, truth_b, _) = make_twin_pair(int(seed))
        obs_a = env_a.observe()
        obs_b = env_b.observe()
        st.session_state["arena_pair_key"] = int(seed)
        st.session_state["arena_envs"] = {"A": env_a, "B": env_b}
        st.session_state["arena_observations"] = {"A": obs_a, "B": obs_b}
        st.session_state["arena_eval_truth"] = {"A": truth_a, "B": truth_b}
        st.session_state["arena_truth_revealed"] = False
        st.session_state["studio_07_checks"] = {
            k: v for k, v in st.session_state.get("studio_07_checks", {}).items()
            if not (k.startswith("Arena System A:") or k.startswith("Arena System B:"))
        }

        if progress_cb:
            progress_cb(1, 3, "Executing active EIG discovery & locked validation on System A...")
        ledger_a = run_investigation(
            env_a,
            max_experiments=int(max_experiments),
            discovery_budget=float(discovery_budget),
            total_cost_budget=float(total_cost_budget),
            target_risk=float(target_risk),
            enable_mitigation=bool(enable_mitigation),
            enable_joint=bool(enable_joint),
            seed=42,
        )
        if progress_cb:
            progress_cb(2, 3, "Executing active EIG discovery & locked validation on System B...")
        ledger_b = run_investigation(
            env_b,
            max_experiments=int(max_experiments),
            discovery_budget=float(discovery_budget),
            total_cost_budget=float(total_cost_budget),
            target_risk=float(target_risk),
            enable_mitigation=bool(enable_mitigation),
            enable_joint=bool(enable_joint),
            seed=42,
        )
        ledger_a.setdefault("post_investigation_verification", [])
        ledger_b.setdefault("post_investigation_verification", [])
        st.session_state["arena_ledgers"] = {"A": ledger_a, "B": ledger_b}
        st.session_state["arena_config_key"] = cur_cfg
        if progress_cb:
            progress_cb(3, 3, "Twin investigations complete.")
        return True
    except Exception as exc:
        st.session_state["arena_last_error"] = f"Autonomous investigation failed: {exc}"
        return False


def execute_manual_arena_trial(system_key: str, knob: str, dose: float, budget_limit: float) -> tuple[bool, str]:
    """Execute one manual do(knob, dose) intervention on the isolated manual twin sandbox."""
    manual = st.session_state.get("arena_manual")
    if manual is None:
        return False, "Manual arena is not initialized."
    try:
        env = manual["envs"][system_key]
        inv: BayesianInvestigator = manual["investigators"][system_key]
        spent = float(manual["spent"][system_key])
        cost = COSTS[KNOBS.index(knob)]
        if spent + cost > budget_limit + 1e-9:
            return False, f"Insufficient manual sandbox budget remaining ({budget_limit - spent:.2f} < {cost:.2f})."
        trial = env.do(knob, float(dose))
        scores = {k: inv.information_gain(k, float(dose)) / c for k, c in zip(KNOBS, COSTS)} if dose > 0 else {}
        inv.update(trial, scores=scores, stage="manual")
        manual["spent"][system_key] = spent + float(trial.cost)
        return True, f"Executed do({knob}, {dose:.0%}) on Manual System {system_key}: benefit={trial.benefit.mean():.2f} ms, cost={trial.cost:.2f}"
    except Exception as exc:
        return False, f"Manual intervention failed: {exc}"


def run_single_lab_environment(
    seed: int,
    family: str,
    *,
    max_experiments: int = 8,
    discovery_budget: float = 12.0,
    total_cost_budget: float = 25.0,
    target_risk: float = 0.15,
    enable_mitigation: bool = True,
    enable_joint: bool = True,
    enable_memory: bool = False,
    store_results_to_memory: bool = True,
    force_rerun: bool = False,
) -> dict | None:
    """Run ROOTZERO on an arbitrary environment family for Investigation Lab / Studio exploration."""
    cfg_key = (
        int(seed),
        str(family),
        int(max_experiments),
        round(float(discovery_budget), 4),
        round(float(total_cost_budget), 4),
        bool(enable_joint),
        bool(enable_memory),
    )
    if (
        not force_rerun
        and st.session_state.get("lab_single_ledger") is not None
        and st.session_state.get("lab_config_key") == cfg_key
    ):
        st.session_state["active_ledger_source"] = "Single Lab Run"
        return st.session_state["lab_single_ledger"]

    st.session_state["lab_last_error"] = None
    st.session_state["lab_nomem_comparison"] = None
    try:
        active = () if family == "null_control" else None
        sim_fam = "ordinary" if family == "null_control" else family
        env, truth, _ = make_environment(int(seed), sim_fam, active=active)
        mem_store = (
            CausalMemoryStore(st.session_state.get("memory_db_path", str(DEFAULT_MEMORY_DB_PATH)))
            if enable_memory
            else None
        )
        ep_id = f"lab_{family}_{int(seed)}_{int(time.time() * 1000)}"
        ledger = run_investigation(
            env,
            max_experiments=int(max_experiments),
            discovery_budget=float(discovery_budget),
            total_cost_budget=float(total_cost_budget),
            target_risk=float(target_risk),
            enable_mitigation=bool(enable_mitigation),
            enable_joint=bool(enable_joint),
            memory_store=mem_store,
            enable_memory=bool(enable_memory),
            store_results_to_memory=bool(enable_memory and store_results_to_memory),
            episode_id=ep_id,
            seed=42,
        )
        ledger.setdefault("post_investigation_verification", [])
        st.session_state["lab_single_ledger"] = ledger
        st.session_state["lab_single_env"] = env
        st.session_state["lab_single_truth"] = truth
        st.session_state["lab_truth_revealed"] = False
        st.session_state["lab_config_key"] = cfg_key
        st.session_state["active_ledger_source"] = "Single Lab Run"
        st.session_state["studio_07_checks"] = {
            k: v for k, v in st.session_state.get("studio_07_checks", {}).items()
            if not k.startswith("Single Lab Run:")
        }
        return ledger
    except Exception as exc:
        st.session_state["lab_last_error"] = f"Lab investigation failed: {exc}"
        return None


def compare_lab_against_nomem_baseline(
    seed: int,
    family: str,
    *,
    max_experiments: int = 8,
    discovery_budget: float = 12.0,
    total_cost_budget: float = 25.0,
    target_risk: float = 0.15,
    enable_mitigation: bool = True,
    enable_joint: bool = True,
) -> dict | None:
    """Execute a fresh matched no-memory run on the same Lab environment to measure real savings."""
    cur_ledger = st.session_state.get("lab_single_ledger")
    if cur_ledger is None:
        return None
    try:
        active = () if family == "null_control" else None
        sim_fam = "ordinary" if family == "null_control" else family
        env_base, _, _ = make_environment(int(seed), sim_fam, active=active)
        base_ledger = run_investigation(
            env_base,
            max_experiments=int(max_experiments),
            discovery_budget=float(discovery_budget),
            total_cost_budget=float(total_cost_budget),
            target_risk=float(target_risk),
            enable_mitigation=bool(enable_mitigation),
            enable_joint=bool(enable_joint),
            enable_memory=False,
            seed=42,
        )
        b_bud = base_ledger["budget_accounting"]
        m_bud = cur_ledger["budget_accounting"]
        b_disc = base_ledger["discovery"]
        m_disc = cur_ledger["discovery"]
        comp = {
            "baseline_total_experiments": int(b_bud["total_batches"]),
            "memory_total_experiments": int(m_bud["total_batches"]),
            "experiments_saved": int(b_bud["total_batches"] - m_bud["total_batches"]),
            "baseline_discovery_experiments": int(b_disc["experiment_count"]),
            "memory_discovery_experiments": int(m_disc["experiment_count"]),
            "discovery_experiments_saved": int(b_disc["experiment_count"] - m_disc["experiment_count"]),
            "baseline_cost": float(b_bud["total_cost"]),
            "memory_cost": float(m_bud["total_cost"]),
            "cost_saved": round(float(b_bud["total_cost"] - m_bud["total_cost"]), 4),
            "baseline_posterior_prob": float(base_ledger["priors_and_posteriors"]["posterior_probability"]),
            "memory_posterior_prob": float(cur_ledger["priors_and_posteriors"]["posterior_probability"]),
            "baseline_hypothesis": list(base_ledger["priors_and_posteriors"]["active_hypothesis"]),
            "memory_hypothesis": list(cur_ledger["priors_and_posteriors"]["active_hypothesis"]),
            "baseline_decision": str(base_ledger["intervention_effectiveness"]["decision_category"]),
            "memory_decision": str(cur_ledger["intervention_effectiveness"]["decision_category"]),
        }
        cur_ledger.setdefault("memory_reuse", {})["matched_baseline_comparison"] = comp
        st.session_state["lab_nomem_comparison"] = comp
        return comp
    except Exception as exc:
        st.session_state["lab_last_error"] = f"Matched baseline comparison failed: {exc}"
        return None


def clear_causal_memory_store() -> int:
    """Clear all records from the local SQLite causal memory store."""
    ms = CausalMemoryStore(st.session_state.get("memory_db_path", str(DEFAULT_MEMORY_DB_PATH)))
    removed = ms.clear()
    st.session_state["memory_last_notice"] = f"Cleared {removed} stored evidence records from the local SQLite knowledge store."
    return removed


def verify_dose_07_live(source_key: str, knob: str) -> dict | None:
    """Run one fresh 0.07 batch on the live public Environment and log separately from locked validation.

    Guarded against duplicate execution on the same (source_key, knob) for an unchanged ledger,
    and never mutates `optimization['independent_validation']` or discovery/validation budgets.
    """
    st.session_state["studio_last_error"] = None
    check_key = f"{source_key}:{knob}"
    existing = st.session_state.get("studio_07_checks", {}).get(check_key)
    if existing is not None:
        return existing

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
        st.session_state["studio_last_error"] = "Live environment handle is unavailable for this ledger source."
        return None

    if ledger is None or knob not in ledger.get("dose_response", {}):
        st.session_state["studio_last_error"] = f"No fitted dose-response model available for '{knob}'."
        return None
    dr_report = ledger["dose_response"][knob]
    p07 = dr_report.get("prediction_07")
    if not p07:
        st.session_state["studio_last_error"] = f"Untested 7% prediction is not available for '{knob}'."
        return None

    try:
        fresh = env.do(knob, 0.07)
        n = int(len(fresh.treated_latency))
        k_fail = int(np.sum(fresh.treated_failures))
        obs_rate = float(k_fail / n)
        obs_lat = float(np.mean(fresh.treated_latency))
        obs_ben = float(np.mean(fresh.benefit))
        ci = p07["failure_rate_ci_95"]
        res = {
            "stage": "post_investigation_verification",
            "role": "fresh_untested_07_check",
            "source_ledger": source_key,
            "knob": knob,
            "dose": 0.07,
            "dose_percent": 7.0,
            "batches": 1,
            "n": n,
            "failures": k_fail,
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
        st.session_state["studio_07_checks"][check_key] = res

        # Record cleanly in separate post-investigation ledger field without overwriting locked validation
        ver_log = ledger.setdefault("post_investigation_verification", [])
        if not any(v.get("knob") == knob and abs(float(v.get("dose", 0.0)) - 0.07) < 1e-9 for v in ver_log):
            ver_log.append(res)
            bud = ledger.get("budget_accounting", {})
            bud["post_hoc_verification_cost"] = round(float(sum(v["cost"] for v in ver_log)), 6)
            bud["post_hoc_verification_batches"] = int(sum(v["batches"] for v in ver_log))
            bud["post_hoc_verification_replicas"] = int(sum(v["n"] for v in ver_log))
        return res
    except Exception as exc:
        st.session_state["studio_last_error"] = f"Fresh 7% verification failed: {exc}"
        return None


def reconcile_ledger_accounting(ledger: dict) -> dict:
    """Compute and verify reconciled cost, batch, and replica accounting across stages."""
    bud = ledger.get("budget_accounting", {})
    disc_cost = float(bud.get("discovery_cost", 0.0))
    dr_cost = float(bud.get("dose_response_cost", 0.0))
    val_cost = float(bud.get("validation_cost", 0.0))
    inv_total_cost = float(bud.get("total_cost", disc_cost + dr_cost + val_cost))

    disc_b = int(bud.get("discovery_batches", 0))
    dr_b = int(bud.get("dose_response_batches", 0))
    val_b = int(bud.get("validation_batches", 0))
    inv_total_b = int(bud.get("total_batches", disc_b + dr_b + val_b))

    disc_r = int(bud.get("discovery_replicas", 0))
    dr_r = int(bud.get("dose_response_replicas", 0))
    val_r = int(bud.get("validation_replicas", 0))
    inv_total_r = int(bud.get("total_replicas", disc_r + dr_r + val_r))

    post_log = ledger.get("post_investigation_verification", []) or []
    post_cost = float(sum(float(v.get("cost", 0.0)) for v in post_log))
    post_b = int(sum(int(v.get("batches", 0)) for v in post_log))
    post_r = int(sum(int(v.get("n", 0)) for v in post_log))

    cost_match = abs((disc_cost + dr_cost + val_cost) - inv_total_cost) <= 1e-6
    batch_match = (disc_b + dr_b + val_b) == inv_total_b
    rep_match = (disc_r + dr_r + val_r) == inv_total_r

    return {
        "discovery_cost": disc_cost,
        "discovery_batches": disc_b,
        "discovery_replicas": disc_r,
        "dose_response_cost": dr_cost,
        "dose_response_batches": dr_b,
        "dose_response_replicas": dr_r,
        "validation_cost": val_cost,
        "validation_batches": val_b,
        "validation_replicas": val_r,
        "investigation_total_cost": inv_total_cost,
        "investigation_total_batches": inv_total_b,
        "investigation_total_replicas": inv_total_r,
        "post_hoc_cost": post_cost,
        "post_hoc_batches": post_b,
        "post_hoc_replicas": post_r,
        "grand_total_cost": inv_total_cost + post_cost,
        "grand_total_batches": inv_total_b + post_b,
        "grand_total_replicas": inv_total_r + post_r,
        "reconciled": bool(cost_match and batch_match and rep_match),
    }


def run_live_drift_experiment(
    seed: int,
    *,
    cusum_threshold: float = 4.5,
    temper_factor: float = 0.05,
    pre_monitor_steps: int = 5,
    recovery_steps: int = 8,
    force_rerun: bool = False,
) -> dict | None:
    """Execute a live unannounced causal drift experiment without revealing regime labels to engine."""
    cfg_key = (int(seed), round(float(cusum_threshold), 4), round(float(temper_factor), 4))
    if (
        not force_rerun
        and st.session_state.get("drift_live_result") is not None
        and st.session_state.get("drift_config_key") == cfg_key
    ):
        return st.session_state["drift_live_result"]

    st.session_state["drift_last_error"] = None
    try:
        rng_act = np.random.default_rng(np.random.SeedSequence([int(seed), 88]))
        n_act = int(rng_act.choice([1, 2], p=[0.7, 0.3]))
        init_active = tuple(KNOBS[i] for i in sorted(rng_act.choice(4, size=n_act, replace=False)))
        env, truth, sandbox = make_environment(int(seed), "drift", active=init_active)

        inv = BayesianInvestigator(seed=42)
        disc_pre = inv.investigate(env, max_experiments=8, cost_budget=12.0, threshold=0.90)
        pre_map = tuple(disc_pre["active_hypothesis"])
        pre_conf = float(disc_pre["posterior_probability"])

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
        total_engine_alarms = 0
        for m_i in range(int(pre_monitor_steps)):
            k_mon = monitor_knobs[m_i % len(monitor_knobs)]
            tr = env.do(k_mon, 0.20)
            ev = inv.update(tr, scores={k_mon: 1.0}, stage="monitor_pre")
            step_idx += 1
            alarm = inv.check_drift(cusum_threshold)
            if alarm:
                false_alarms += 1
                total_engine_alarms += 1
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
            if alarm:
                total_engine_alarms += 1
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
        post_status = "hypothesis_supported" if post_conf >= 0.90 else "uncertain"
        disc_post = {
            "active_hypothesis": list(post_map),
            "posterior_probability": post_conf,
            "inclusion": inv.inclusion(),
            "expected_effects_ms": inv.expected_effects(),
            "experiment_cost": 0.0,
            "status": post_status,
            "model_mismatch_warning": False,
        }
        opt_post = MinimumInterventionOptimizer_for_drift(env, disc_post)

        result = {
            "seed": int(seed),
            "cusum_threshold": float(cusum_threshold),
            "temper_factor": float(temper_factor),
            "pre_hypothesis": list(pre_map),
            "pre_posterior_prob": pre_conf,
            "pre_status": str(disc_pre.get("status", "uncertain")),
            "post_hypothesis": list(post_map),
            "post_posterior_prob": float(post_conf),
            "post_status": post_status,
            "post_inclusion": inv.inclusion(),
            "tempered_top_prob": tempered_prob,
            "total_engine_alarms": total_engine_alarms,
            "alarm_detected": alarm_step is not None,
            "alarm_step": alarm_step,
            "timeline": timeline,
            "post_optimization": opt_post,
            "evaluator_only": {
                "pre_truth": list(init_active),
                "post_truth": list(post_truth_active),
                "regime_shift_step": regime_shift_step,
                "false_alarms": false_alarms,
                "detection_delay": (alarm_step - regime_shift_step + 1) if alarm_step is not None else None,
                "post_exact_match": set(post_map) == set(post_truth_active),
            },
        }
        st.session_state["drift_live_result"] = result
        st.session_state["drift_config_key"] = cfg_key
        return result
    except Exception as exc:
        st.session_state["drift_last_error"] = f"Drift experiment failed: {exc}"
        return None


def MinimumInterventionOptimizer_for_drift(env, disc_post: dict) -> dict:
    from rootzero.optimizer import MinimumInterventionOptimizer
    return MinimumInterventionOptimizer(target_risk=0.15, enable_mitigation=True, seed=42).optimize(
        env, disc_post, cost_budget=18.0
    )
