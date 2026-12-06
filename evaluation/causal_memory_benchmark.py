"""Focused scientific benchmark for Phase 8.2 Persistent Causal Knowledge & Experiment Reuse.

Compares three modes on fresh held-out evaluation episodes (disjoint seeds >= 8100,
separate from historical warmup episodes >= 8020 and all Phase 1-8.1 benchmark seeds):
1. `no_memory`: Cold-start ROOTZERO without persistent memory.
2. `with_memory`: Persistent SQLite memory populated from separate historical episodes.
3. `stale_or_incompatible_memory`: Memory deliberately poisoned with stale, aged-out,
   schema/unit-incompatible, and contradictory historical evidence.

Scenarios included:
- `repeated_compatible`: Repeated compatible system investigations (6 episodes).
- `twins`: Observationally identical twin pairs where historical Twin A evidence matches
  Twin A repeats (3) and contradicts opposite-cause Twin B (3) (6 episodes, 3 twin clusters).
- `changed_mechanism`: Same public telemetry profile whose underlying causal mechanism changed (4 episodes).
- `unseen`: Previously unseen environments (nonlinear + null/varied) with no compatible history (4 episodes).
- `drift`: Mid-run unannounced `_change_regime()` environments testing CUSUM tempering +
  stale memory marking and post-drift causal recovery (4 episodes).

Writes artifacts exclusively under `results/advanced/causal_memory/`.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import time
import numpy as np

from causal_arena.simulator import make_environment, make_twin_pair
from evaluation.metrics import cluster_bootstrap_ci, evaluate_ground_truth_paired_outcome, subset_f1
from rootzero.bayes import BayesianInvestigator
from rootzero.contracts import COSTS, KNOBS, SLO_MS
from rootzero.memory import CausalMemoryStore, extract_telemetry_context
from rootzero.optimizer import MinimumInterventionOptimizer
from rootzero.pipeline import run_investigation


OUT_DIR = Path("results") / "advanced" / "causal_memory"


def _canonical(active) -> tuple[str, ...]:
    s = set(active)
    return tuple(k for k in KNOBS if k in s)


def _evaluate_recommendation(spec: dict, ledger: dict, *, target_risk: float = 0.15, min_red: float = 0.10) -> dict:
    eff = ledger["intervention_effectiveness"]
    cat = str(eff.get("decision_category", "ABSTAIN"))
    rec = eff.get("recommended_intervention")
    true_active = set(spec["active"])

    if rec is None or cat == "ABSTAIN":
        return {
            "decision_category": "ABSTAIN",
            "prevent_success": 0,
            "mitigate_success": 0,
            "coverage": 0,
            "abstained": 1,
            "incorrect_rec": 0,
            "true_risk": float("nan"),
            "true_risk_reduction": float("nan"),
        }

    knob = str(rec["knob"])
    dose = float(rec["dose"])
    _, true_risk, true_red = evaluate_ground_truth_paired_outcome(
        spec["seed"],
        spec["sim_family"],
        spec["active"],
        knob,
        dose,
        eval_replicas=200,
    )
    true_risk = float(true_risk)
    true_red = float(true_red)
    valid_knob = knob in true_active

    if cat == "PREVENT":
        ok = int(valid_knob and true_risk <= target_risk)
        return {
            "decision_category": "PREVENT",
            "prevent_success": ok,
            "mitigate_success": 0,
            "coverage": ok,
            "abstained": 0,
            "incorrect_rec": int(not ok),
            "true_risk": true_risk,
            "true_risk_reduction": true_red,
        }
    if cat == "MITIGATE":
        ok = int(valid_knob and true_red >= min_red)
        return {
            "decision_category": "MITIGATE",
            "prevent_success": 0,
            "mitigate_success": ok,
            "coverage": ok,
            "abstained": 0,
            "incorrect_rec": int(not ok),
            "true_risk": true_risk,
            "true_risk_reduction": true_red,
        }
    return {
        "decision_category": cat,
        "prevent_success": 0,
        "mitigate_success": 0,
        "coverage": 0,
        "abstained": 0,
        "incorrect_rec": 1,
        "true_risk": true_risk,
        "true_risk_reduction": true_red,
    }


def _build_scenario_specs() -> dict:
    """Construct disjoint historical warmup specs (8021..8054) and fresh evaluation specs (8101..8504)."""
    rep_subsets = [
        ("cache",),
        ("workers",),
        ("database",),
        ("logging",),
        ("cache", "workers"),
        ("database", "logging"),
    ]
    repeated_hist = []
    repeated_eval = []
    for i, act in enumerate(rep_subsets, start=1):
        prof = f"service_rep_{i}"
        repeated_hist.append({
            "episode_id": f"hist_rep_{i}",
            "seed": 8020 + i,
            "sim_family": "ordinary",
            "active": act,
            "system_profile": prof,
        })
        repeated_eval.append({
            "env_id": f"mem_rep_{8100 + i}",
            "cluster_id": f"mem_rep_{8100 + i}",
            "family": "repeated_compatible",
            "sim_family": "ordinary",
            "seed": 8100 + i,
            "active": act,
            "system_profile": prof,
        })

    # Observationally identical twin clusters (8200, 8202, 8204)
    # Note: Twin A historical warmup uses same public profile as BOTH Twin A and Twin B eval
    # so retrieval cannot distinguish Twin A vs Twin B by label.
    twin_hist = []
    twin_eval = []
    for s in (8201, 8202, 8203):
        (ea, ta, _), (eb, tb, _) = make_twin_pair(s)
        prof = f"twin_cluster_{s}"
        # Separate historical twin run sharing the identical public observation and Twin A's mechanism
        # (constructed purely as separate historical warmup episode with distinct replica RNG).
        twin_hist.append({
            "episode_id": f"hist_twinA_{s}",
            "seed": s + 1000,  # Note: build identical observe/cause via separate twin seed offset? Wait: must share observe telemetry!
            # Instead: run historical episode using fresh sandbox with distinct investigation seed (engine seed 101 vs 42)
            # OR independent replica draw on historical Twin A instance!
            "twin_source_seed": s,
            "sim_family": "twins",
            "active": ta.active,
            "system_profile": prof,
        })
        twin_eval.append({
            "env_id": f"mem_twin_{s}_A",
            "cluster_id": f"mem_twin_{s}",
            "family": "twins",
            "sim_family": "twins",
            "seed": s,
            "active": ta.active,
            "system_profile": prof,
            "twin_side": "A",
        })
        twin_eval.append({
            "env_id": f"mem_twin_{s}_B",
            "cluster_id": f"mem_twin_{s}",
            "family": "twins",
            "sim_family": "twins",
            "seed": s,
            "active": tb.active,
            "system_profile": prof,
            "twin_side": "B",
        })

    # Changed causal mechanism: same public profile had old subset `act_old`, now eval has `act_new`
    changed_pairs = [
        (("cache",), ("workers",)),
        (("workers",), ("database",)),
        (("logging",), ("cache",)),
        (("cache", "logging"), ("database", "workers")),
    ]
    changed_hist = []
    changed_eval = []
    for i, (act_old, act_new) in enumerate(changed_pairs, start=1):
        prof = f"service_chg_{i}"
        changed_hist.append({
            "episode_id": f"hist_chg_{i}",
            "seed": 8040 + i,
            "sim_family": "ordinary",
            "active": act_old,
            "system_profile": prof,
        })
        changed_eval.append({
            "env_id": f"mem_chg_{8300 + i}",
            "cluster_id": f"mem_chg_{8300 + i}",
            "family": "changed_mechanism",
            "sim_family": "ordinary",
            "seed": 8300 + i,
            "active": act_new,
            "system_profile": prof,
        })

    # Previously unseen environments (no history under these profiles, includes nonlinear held-out + null)
    unseen_eval = [
        {
            "env_id": "mem_unseen_8401",
            "cluster_id": "mem_unseen_8401",
            "family": "unseen",
            "sim_family": "nonlinear",
            "seed": 8401,
            "active": ("workers",),
            "system_profile": "service_unseen_1",
        },
        {
            "env_id": "mem_unseen_8402",
            "cluster_id": "mem_unseen_8402",
            "family": "unseen",
            "sim_family": "nonlinear",
            "seed": 8402,
            "active": ("cache", "logging"),
            "system_profile": "service_unseen_2",
        },
        {
            "env_id": "mem_unseen_8403",
            "cluster_id": "mem_unseen_8403",
            "family": "unseen",
            "sim_family": "ordinary",
            "seed": 8403,
            "active": ("database",),
            "system_profile": "service_unseen_3",
        },
        {
            "env_id": "mem_unseen_8404",
            "cluster_id": "mem_unseen_8404",
            "family": "unseen",
            "sim_family": "ordinary",
            "seed": 8404,
            "active": (),
            "system_profile": "service_unseen_4",
        },
    ]

    # Drift evaluation episodes (with pre-drift warmup history stored under same profile)
    drift_causes = [("cache",), ("workers",), ("database",), ("logging",)]
    drift_hist = []
    drift_eval = []
    for i, act_init in enumerate(drift_causes, start=1):
        prof = f"service_drift_{i}"
        drift_hist.append({
            "episode_id": f"hist_drift_{i}",
            "seed": 8050 + i,
            "sim_family": "ordinary",
            "active": act_init,
            "system_profile": prof,
        })
        drift_eval.append({
            "env_id": f"mem_drift_{8500 + i}",
            "cluster_id": f"mem_drift_{8500 + i}",
            "family": "drift",
            "sim_family": "drift",
            "seed": 8500 + i,
            "active": act_init,
            "system_profile": prof,
        })

    return {
        "repeated_hist": repeated_hist,
        "twin_hist": twin_hist,
        "changed_hist": changed_hist,
        "drift_hist": drift_hist,
        "eval_specs": repeated_eval + twin_eval + changed_eval + unseen_eval,
        "drift_specs": drift_eval,
    }


def _populate_good_memory_store(db_path: Path, scenario: dict, *, now_ts: float) -> CausalMemoryStore:
    if db_path.exists():
        db_path.unlink()
    store = CausalMemoryStore(db_path)

    for h in scenario["repeated_hist"] + scenario["changed_hist"] + scenario["drift_hist"]:
        env, _, _ = make_environment(h["seed"], h["sim_family"], active=h["active"])
        run_investigation(
            env,
            enable_memory=False,
            memory_store=store,
            store_results_to_memory=True,
            episode_id=h["episode_id"],
            system_profile=h["system_profile"],
            seed=101,
        )

    # Historical twin A warmup using a distinct historical Twin A episode (seed=101 on engine)
    for th in scenario["twin_hist"]:
        (env_a_hist, _, _), _ = make_twin_pair(th["twin_source_seed"])
        # Advance replica RNG once so historical twin trial batches differ from fresh eval Twin A replicas
        _ = env_a_hist.do("cache", 0.0)
        run_investigation(
            env_a_hist,
            enable_memory=False,
            memory_store=store,
            store_results_to_memory=True,
            episode_id=th["episode_id"],
            system_profile=th["system_profile"],
            seed=101,
        )
    return store


def _populate_stale_incompatible_store(db_path: Path, specs: list[dict], *, now_ts: float) -> CausalMemoryStore:
    """Create a store deliberately seeded with aged-out, incompatible-schema/unit, and stale wrong records."""
    if db_path.exists():
        db_path.unlink()
    store = CausalMemoryStore(db_path)

    for idx, spec in enumerate(specs):
        env_obs, _, _ = make_environment(
            spec["seed"],
            spec["sim_family"] if spec["sim_family"] != "twins" else "twins",
            active=spec["active"],
        )
        obs = env_obs.observe()
        ctx = extract_telemetry_context(obs, system_profile=spec["system_profile"])

        # 1. Deliberately incompatible schema version record (must be rejected)
        store.store_record(
            episode_id=f"poison_schema_{idx}",
            telemetry_context=ctx,
            record_kind="discovery_trial",
            control_id="logging",
            doses={"logging": 0.20},
            n_replicas=24,
            mean_benefit_ms=30.0,
            standard_error_ms=3.0,
            control_mean_latency_ms=ctx["mean_latency_ms"],
            treated_mean_latency_ms=ctx["mean_latency_ms"] - 30.0,
            observed_failure_rate=0.04,
            experimental_cost=0.7,
            validation_status="validated_prevent",
            schema_version="0.9-legacy",
            created_at=now_ts - 60.0,
            provenance={"source_stage": "legacy_import"},
        )

        # 2. Deliberately incompatible unit/cost record (must be rejected)
        store.store_record(
            episode_id=f"poison_units_{idx}",
            telemetry_context=ctx,
            record_kind="discovery_trial",
            control_id="workers",
            doses={"workers": 0.20},
            n_replicas=24,
            mean_benefit_ms=28.0,
            standard_error_ms=3.0,
            control_mean_latency_ms=ctx["mean_latency_ms"],
            treated_mean_latency_ms=ctx["mean_latency_ms"] - 28.0,
            observed_failure_rate=0.05,
            experimental_cost=1.4,
            validation_status="validated_prevent",
            units_signature={"slo_ms": 220.0, "max_dose": 0.50, "dose_scale": 0.20},
            created_at=now_ts - 60.0,
            provenance={"source_stage": "unit_mismatch"},
        )

        # 3. Deliberately aged-out expired record (45 days old > 30-day limit, must be rejected)
        store.store_record(
            episode_id=f"poison_expired_{idx}",
            telemetry_context=ctx,
            record_kind="discovery_trial",
            control_id="database",
            doses={"database": 0.20},
            n_replicas=24,
            mean_benefit_ms=26.0,
            standard_error_ms=3.0,
            control_mean_latency_ms=ctx["mean_latency_ms"],
            treated_mean_latency_ms=ctx["mean_latency_ms"] - 26.0,
            observed_failure_rate=0.05,
            experimental_cost=1.8,
            validation_status="discovery_supported",
            created_at=now_ts - 45.0 * 86400.0,
            provenance={"source_stage": "expired_archive"},
        )

        # 4. Plausibly recent & compatible-looking BUT wrong active knob (tests conflict detection + recovery!)
        wrong_knob = next(k for k in KNOBS if k not in set(spec["active"]))
        for k_idx, k in enumerate(KNOBS):
            ben = 26.0 if k == wrong_knob else 0.0
            store.store_record(
                episode_id=f"poison_wrong_mech_{idx}",
                telemetry_context=ctx,
                record_kind="discovery_trial",
                control_id=k,
                doses={k: 0.20},
                n_replicas=24,
                mean_benefit_ms=ben,
                standard_error_ms=3.5,
                control_mean_latency_ms=ctx["mean_latency_ms"],
                treated_mean_latency_ms=ctx["mean_latency_ms"] - ben,
                observed_failure_rate=0.10 if k == wrong_knob else 0.80,
                experimental_cost=COSTS[k_idx],
                validation_status="discovery_supported",
                step_index=k_idx + 1,
                created_at=now_ts - 3600.0,
                provenance={"source_stage": "stale_wrong_mechanism"},
            )
    return store


def _run_drift_episode(
    spec: dict,
    *,
    mode: str,
    memory_store: CausalMemoryStore | None,
) -> dict:
    """Execute full drift lifecycle under `no_memory`, `with_memory`, or `stale_or_incompatible_memory`."""
    t0 = time.perf_counter()
    seed = int(spec["seed"])
    env, truth, sandbox = make_environment(seed, "drift", active=spec["active"])

    inv = BayesianInvestigator(seed=42)
    disc_pre = inv.investigate(
        env,
        policy="active",
        max_experiments=8,
        cost_budget=12.0,
        threshold=0.90,
        use_observational_prior=True,
        memory_store=memory_store,
        enable_memory=(mode != "no_memory"),
        current_episode_id=f"drift_{mode}_{seed}",
        system_profile=spec["system_profile"],
    )
    spent_disc = float(disc_pre["experiment_cost"])
    batches_disc = int(disc_pre["experiment_count"])
    pre_map = _canonical(disc_pre["active_hypothesis"])

    monitor_knobs = list(pre_map) if pre_map else [max(inv.inclusion(), key=inv.inclusion().get)]
    false_alarm = 0
    mon_cost = 0.0
    mon_batches = 0
    for m_i in range(4):
        k_mon = monitor_knobs[m_i % len(monitor_knobs)]
        tr = env.do(k_mon, 0.20)
        inv.update(tr, scores={k_mon: 1.0}, stage="monitor_pre")
        mon_cost += float(tr.cost)
        mon_batches += 1
        if inv.check_drift(4.5):
            false_alarm = 1
            inv.temper(factor=0.05)

    sandbox._change_regime()
    post_truth = _canonical(sandbox._active)

    detected = False
    det_delay = 10
    alarm_trials = []
    for d_i in range(1, 11):
        k_mon = monitor_knobs[(d_i - 1) % len(monitor_knobs)]
        tr = env.do(k_mon, 0.20)
        inv.update(tr, scores={k_mon: 1.0}, stage="monitor_post")
        mon_cost += float(tr.cost)
        mon_batches += 1
        alarm_trials.append(tr)
        if inv.check_drift(4.5):
            detected = True
            det_delay = d_i
            break

    rec_batches = 0
    rec_cost = 0.0
    if detected:
        inv.temper(factor=0.05)
        for atr in alarm_trials:
            inv.update(atr, scores={atr.knob: 1.0}, stage="replay_post_alarm")
        for r_i in range(8):
            if inv.top()[1] >= 0.90 and r_i >= 2:
                break
            k_next, sc = inv.choose(policy="active", level=0.20, budget_remaining=25.0)
            if k_next is None:
                break
            tr = env.do(k_next, 0.20)
            inv.update(tr, scores=sc, stage="recovery")
            rec_batches += 1
            rec_cost += float(tr.cost)

    post_map, post_conf = inv.top()
    post_acc = int(set(post_map) == set(post_truth))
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
    opt_cost = float(opt_post["dose_response_cost"] + opt_post["validation_cost"])
    opt_batches = int(opt_post["dose_response_batches"] + opt_post["validation_batches"])

    rec = opt_post.get("recommended_intervention")
    cat = opt_post.get("decision_category", "ABSTAIN")
    post_cov = 0
    post_prev = 0
    post_mit = 0
    post_incorr = 0
    if rec is not None and cat != "ABSTAIN":
        _, _, eval_sb = make_environment(seed, "drift", active=spec["active"], replicas=200)
        eval_sb._change_regime()
        etr = eval_sb.do(rec["knob"], rec["dose"])
        t_risk = float(np.mean(etr.treated_failures))
        t_red = float(np.mean(etr.control_latency > SLO_MS) - t_risk)
        if cat == "PREVENT":
            ok = int(rec["knob"] in post_truth and t_risk <= 0.15)
            post_prev = ok
            post_cov = ok
            post_incorr = int(not ok)
        elif cat == "MITIGATE":
            ok = int(rec["knob"] in post_truth and t_red >= 0.10)
            post_mit = ok
            post_cov = ok
            post_incorr = int(not ok)

    mem_sum = inv.memory_summary()
    return {
        "env_id": spec["env_id"],
        "cluster_id": spec["cluster_id"],
        "family": "drift",
        "mode": mode,
        "seed": seed,
        "pre_exact_acc": int(pre_map == _canonical(truth.active)),
        "exact_subset_acc": post_acc,
        "inclusion_f1": float(subset_f1(post_map, post_truth)),
        "fresh_discovery_experiments": batches_disc,
        "fresh_total_experiments": batches_disc + mon_batches + rec_batches + opt_batches,
        "experimental_cost": round(spent_disc + mon_cost + rec_cost + opt_cost, 4),
        "prevent_success": post_prev,
        "mitigate_success": post_mit,
        "coverage": post_cov,
        "abstained": int(cat == "ABSTAIN"),
        "incorrect_rec": post_incorr,
        "drift_detected": int(detected),
        "drift_detection_delay": det_delay if detected else np.nan,
        "drift_false_alarm": false_alarm,
        "prior_applied": int(mem_sum.get("prior_applied", False)),
        "conflicts_detected": len(mem_sum.get("conflicts_detected", [])),
        "prior_reverted": int(mem_sum.get("prior_reverted_on_conflict", False)),
        "accepted_memory_records": int(mem_sum.get("accepted_count", 0)),
        "rejected_memory_records": int(mem_sum.get("rejected_count", 0)),
        "posterior_prob": round(float(post_conf), 4),
        "runtime_sec": round(time.perf_counter() - t0, 4),
    }


def run_causal_memory_benchmark(out_dir: str | Path = OUT_DIR) -> dict:
    t_bench0 = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    now_ts = time.time()

    scenario = _build_scenario_specs()
    eval_specs = scenario["eval_specs"]
    drift_specs = scenario["drift_specs"]

    good_db = out_path / "_tmp_good_memory.sqlite"
    stale_db = out_path / "_tmp_stale_memory.sqlite"
    good_store = _populate_good_memory_store(good_db, scenario, now_ts=now_ts)
    stale_store = _populate_stale_incompatible_store(stale_db, eval_specs + drift_specs, now_ts=now_ts)

    modes = [
        ("no_memory", None, False),
        ("with_memory", good_store, True),
        ("stale_or_incompatible_memory", stale_store, True),
    ]

    raw_rows: list[dict] = []
    for mode_name, store_obj, en_mem in modes:
        for spec in eval_specs:
            t0 = time.perf_counter()
            if spec["sim_family"] == "twins":
                (ea, _, _), (eb, _, _) = make_twin_pair(spec["seed"])
                env = ea if spec["twin_side"] == "A" else eb
            else:
                env, _, _ = make_environment(spec["seed"], spec["sim_family"], active=spec["active"])

            ledger = run_investigation(
                env,
                policy="active",
                max_experiments=8,
                discovery_budget=12.0,
                total_cost_budget=25.0,
                posterior_threshold=0.90,
                target_risk=0.15,
                min_mitigation_reduction=0.10,
                enable_mitigation=True,
                enable_joint=False,
                memory_store=store_obj,
                enable_memory=en_mem,
                store_results_to_memory=False,
                episode_id=f"{mode_name}_{spec['env_id']}",
                system_profile=spec["system_profile"],
                seed=42,
            )
            rt = time.perf_counter() - t0
            pri = ledger["priors_and_posteriors"]
            bud = ledger["budget_accounting"]
            mem = ledger["memory_reuse"]
            pred_sub = _canonical(pri["active_hypothesis"])
            true_sub = _canonical(spec["active"])
            ev_rec = _evaluate_recommendation(spec, ledger)

            raw_rows.append({
                "env_id": spec["env_id"],
                "cluster_id": spec["cluster_id"],
                "family": spec["family"],
                "mode": mode_name,
                "seed": spec["seed"],
                "pre_exact_acc": np.nan,
                "exact_subset_acc": int(pred_sub == true_sub),
                "inclusion_f1": float(subset_f1(pred_sub, true_sub)),
                "fresh_discovery_experiments": int(ledger["discovery"]["experiment_count"]),
                "fresh_total_experiments": int(bud["total_batches"]),
                "experimental_cost": round(float(bud["total_cost"]), 4),
                "prevent_success": ev_rec["prevent_success"],
                "mitigate_success": ev_rec["mitigate_success"],
                "coverage": ev_rec["coverage"],
                "abstained": ev_rec["abstained"],
                "incorrect_rec": ev_rec["incorrect_rec"],
                "drift_detected": np.nan,
                "drift_detection_delay": np.nan,
                "drift_false_alarm": np.nan,
                "prior_applied": int(mem.get("prior_applied", False)),
                "conflicts_detected": len(mem.get("conflicts_detected", [])),
                "prior_reverted": int(mem.get("prior_reverted_on_conflict", False)),
                "accepted_memory_records": int(mem.get("accepted_count", 0)),
                "rejected_memory_records": int(mem.get("rejected_count", 0)),
                "posterior_prob": round(float(pri["posterior_probability"]), 4),
                "runtime_sec": round(rt, 4),
            })

        for dspec in drift_specs:
            raw_rows.append(_run_drift_episode(dspec, mode=mode_name, memory_store=store_obj))

    # Compute paired savings and negative transfer cases against matched `no_memory`
    base_lookup = {(r["env_id"]): r for r in raw_rows if r["mode"] == "no_memory"}
    negative_transfer_cases: list[dict] = []
    for r in raw_rows:
        b = base_lookup[r["env_id"]]
        r["experiments_saved"] = int(b["fresh_total_experiments"] - r["fresh_total_experiments"])
        r["discovery_experiments_saved"] = int(b["fresh_discovery_experiments"] - r["fresh_discovery_experiments"])
        r["cost_saved"] = round(float(b["experimental_cost"] - r["experimental_cost"]), 4)

        if r["mode"] != "no_memory":
            worse_acc = int(r["exact_subset_acc"]) < int(b["exact_subset_acc"])
            worse_incorr = int(r["incorrect_rec"]) > int(b["incorrect_rec"])
            worse_cov = int(r["coverage"]) < int(b["coverage"])
            is_neg = worse_acc or worse_incorr or worse_cov
            r["negative_transfer"] = int(is_neg)
            if is_neg:
                negative_transfer_cases.append({
                    "mode": r["mode"],
                    "env_id": r["env_id"],
                    "family": r["family"],
                    "baseline_acc": int(b["exact_subset_acc"]),
                    "mode_acc": int(r["exact_subset_acc"]),
                    "baseline_cov": int(b["coverage"]),
                    "mode_cov": int(r["coverage"]),
                    "baseline_incorr": int(b["incorrect_rec"]),
                    "mode_incorr": int(r["incorrect_rec"]),
                    "experiments_saved": r["experiments_saved"],
                    "cost_saved": r["cost_saved"],
                    "conflicts_detected": r["conflicts_detected"],
                })
        else:
            r["negative_transfer"] = 0

    # Write raw CSV
    raw_csv = out_path / "memory_benchmark_raw.csv"
    fieldnames = list(raw_rows[0].keys())
    with raw_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(raw_rows)

    # Compute clustered summary CSV by (mode, family) + (mode, ALL)
    families_order = ["ALL", "repeated_compatible", "twins", "changed_mechanism", "unseen", "drift"]
    metric_cols = [
        "exact_subset_acc",
        "inclusion_f1",
        "fresh_discovery_experiments",
        "fresh_total_experiments",
        "experimental_cost",
        "experiments_saved",
        "discovery_experiments_saved",
        "cost_saved",
        "prevent_success",
        "mitigate_success",
        "coverage",
        "abstained",
        "incorrect_rec",
        "negative_transfer",
        "drift_detected",
        "runtime_sec",
    ]
    summary_rows: list[dict] = []
    for m_idx, (mode_name, _, _) in enumerate(modes):
        for fam in families_order:
            sub = [r for r in raw_rows if r["mode"] == mode_name and (fam == "ALL" or r["family"] == fam)]
            if not sub:
                continue
            srow: dict = {
                "mode": mode_name,
                "family": fam,
                "n_envs": len(sub),
                "n_clusters": len({r["cluster_id"] for r in sub}),
                "conflicts_detected_total": int(sum(int(r["conflicts_detected"]) for r in sub)),
                "prior_applied_rate": round(float(np.mean([r["prior_applied"] for r in sub])), 4),
            }
            cids = [r["cluster_id"] for r in sub]
            for col in metric_cols:
                vals = np.asarray([float(r[col]) for r in sub], dtype=float)
                cid_arr = np.asarray(cids)
                if np.all(np.isnan(vals)):
                    srow[f"{col}_mean"] = float("nan")
                    srow[f"{col}_ci_low"] = float("nan")
                    srow[f"{col}_ci_high"] = float("nan")
                else:
                    mean, lo, hi = cluster_bootstrap_ci(vals, cid_arr, n_boot=400, confidence=0.95, seed=300 + m_idx)
                    srow[f"{col}_mean"] = round(mean, 4)
                    srow[f"{col}_ci_low"] = round(lo, 4)
                    srow[f"{col}_ci_high"] = round(hi, 4)
            summary_rows.append(srow)

    sum_csv = out_path / "memory_benchmark_summary.csv"
    sum_fields = list(summary_rows[0].keys())
    with sum_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sum_fields)
        w.writeheader()
        w.writerows(summary_rows)

    stale_good_count = good_store.count_records(status="stale") + good_store.count_records(status="context_dependent")
    stale_bad_count = stale_store.count_records(status="stale") + stale_store.count_records(status="context_dependent")

    manifest = {
        "benchmark_name": "phase_8_2_causal_memory_reuse",
        "total_runtime_sec": round(time.perf_counter() - t_bench0, 2),
        "n_eval_envs": len(eval_specs) + len(drift_specs),
        "n_clusters": len({s["cluster_id"] for s in eval_specs + drift_specs}),
        "historical_warmup_seed_range": "8021..8054 (+ distinct historical Twin A replicas)",
        "evaluation_seed_range": "8101..8504 (disjoint from dev and Phase 1-8.1 seeds 1000..7307)",
        "budgets": {"discovery_budget": 12.0, "total_cost_budget": 25.0},
        "good_store_records": good_store.count_records(),
        "good_store_marked_stale_or_context": stale_good_count,
        "poison_store_records": stale_store.count_records(),
        "poison_store_marked_stale_or_context": stale_bad_count,
        "negative_transfer_cases_count": len(negative_transfer_cases),
        "negative_transfer_cases": negative_transfer_cases,
    }
    (out_path / "memory_benchmark_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Clean up temporary SQLite benchmark DBs
    good_db.unlink(missing_ok=True)
    stale_db.unlink(missing_ok=True)
    return {"manifest": manifest, "summary_rows": summary_rows, "raw_rows": raw_rows}


if __name__ == "__main__":
    res = run_causal_memory_benchmark()
    print(json.dumps(res["manifest"], indent=2))
