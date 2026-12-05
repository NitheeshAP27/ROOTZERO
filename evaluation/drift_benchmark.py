"""Continuous adaptation and drift detection benchmark using CUSUM + posterior tempering.

Simulates unannounced mid-run causal mechanism shifts (`_change_regime()`)
without informing the engine. Measures pre-drift false alarms, detection delay,
recovery experiments, post-drift causal accuracy, and post-drift intervention success.
"""
import csv
import time
from pathlib import Path
import numpy as np

from causal_arena.simulator import make_environment
from rootzero.bayes import BayesianInvestigator
from rootzero.contracts import KNOBS
from rootzero.optimizer import MinimumInterventionOptimizer
from evaluation.metrics import subset_f1


def run_drift_benchmark(
    *,
    n_envs: int = 20,
    seed_start: int = 6000,
    cusum_threshold: float = 4.5,
    temper_factor: float = 0.05,
    pre_drift_monitor_steps: int = 5,
    max_post_drift_monitor_steps: int = 10,
    recovery_max_experiments: int = 8,
    target_risk: float = 0.15,
    enable_mitigation: bool = True,
    out_dir: str | Path = "results",
) -> dict:
    t0 = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    trajectory_rows: list[dict] = []

    for offset in range(n_envs):
        seed = seed_start + offset
        rng_act = np.random.default_rng(np.random.SeedSequence([seed, 88]))
        n_act = int(rng_act.choice([1, 2], p=[0.7, 0.3]))
        init_active = tuple(KNOBS[i] for i in sorted(rng_act.choice(4, size=n_act, replace=False)))
        env, truth, sandbox = make_environment(seed, "drift", active=init_active)

        inv = BayesianInvestigator(seed=42)
        disc_pre = inv.investigate(
            env,
            policy="active",
            max_experiments=8,
            cost_budget=12.0,
            threshold=0.90,
            use_observational_prior=True,
        )
        pre_map = tuple(k for k in KNOBS if k in disc_pre["active_hypothesis"])
        pre_truth_canonical = tuple(k for k in KNOBS if k in truth.active)
        pre_acc = int(pre_map == pre_truth_canonical)

        # Log discovery trajectory for first environment as illustrative trace
        global_step = 0
        for st in disc_pre["steps"]:
            global_step += 1
            if offset == 0:
                trajectory_rows.append({
                    "seed": seed,
                    "step": global_step,
                    "phase": "discovery_pre",
                    "knob": st["knob"],
                    "mean_benefit_ms": st["mean_benefit_ms"],
                    "cusum": inv.cusum_statistic,
                    "p_true_pre": float(st["posterior_after"][_mask_index(init_active)]),
                    "p_true_post": float(st["posterior_after"][_mask_index(_rolled_active(init_active))]),
                    "alarm": 0,
                })

        # Pre-drift operational monitoring (checks false alarms before regime change)
        monitor_knobs = list(pre_map) if pre_map else [max(inv.inclusion(), key=inv.inclusion().get)]
        false_alarm = 0
        for m_step in range(pre_drift_monitor_steps):
            k_mon = monitor_knobs[m_step % len(monitor_knobs)]
            tr = env.do(k_mon, 0.20)
            ev = inv.update(tr, scores={k_mon: 1.0}, stage="monitor_pre")
            global_step += 1
            alarm = int(inv.check_drift(cusum_threshold))
            if alarm:
                false_alarm = 1
                inv.temper(factor=temper_factor)
            if offset == 0:
                trajectory_rows.append({
                    "seed": seed,
                    "step": global_step,
                    "phase": "monitor_pre",
                    "knob": k_mon,
                    "mean_benefit_ms": ev["mean_benefit_ms"],
                    "cusum": inv.cusum_statistic,
                    "p_true_pre": float(inv.posterior[_mask_index(init_active)]),
                    "p_true_post": float(inv.posterior[_mask_index(_rolled_active(init_active))]),
                    "alarm": alarm,
                })

        # Unannounced regime shift in simulator (engine is NEVER informed!)
        sandbox._change_regime()
        post_truth_active = tuple(sandbox._active)

        # Post-drift monitoring until CUSUM detects drift
        detected = False
        detection_delay = max_post_drift_monitor_steps
        alarm_trials = []
        for d_step in range(1, max_post_drift_monitor_steps + 1):
            k_mon = monitor_knobs[(d_step - 1) % len(monitor_knobs)]
            tr = env.do(k_mon, 0.20)
            ev = inv.update(tr, scores={k_mon: 1.0}, stage="monitor_post")
            alarm_trials.append(tr)
            global_step += 1
            cusum_val = inv.cusum_statistic
            alarm = int(inv.check_drift(cusum_threshold))
            if offset == 0:
                trajectory_rows.append({
                    "seed": seed,
                    "step": global_step,
                    "phase": "monitor_post_shift",
                    "knob": k_mon,
                    "mean_benefit_ms": ev["mean_benefit_ms"],
                    "cusum": cusum_val,
                    "p_true_pre": float(inv.posterior[_mask_index(init_active)]),
                    "p_true_post": float(inv.posterior[_mask_index(post_truth_active)]),
                    "alarm": alarm,
                })
            if alarm:
                detected = True
                detection_delay = d_step
                break

        # Automatic adaptation: consistent power-posterior tempering + weighted replay of post-shift trials + reinvestigate
        recovery_experiments = 0
        experiments_to_correct_map = None
        if detected:
            inv.temper(factor=temper_factor)
            for atr in alarm_trials:
                inv.update(atr, scores={atr.knob: 1.0}, stage="replay_post_alarm")
            for r_step in range(1, recovery_max_experiments + 1):
                if inv.top()[1] >= 0.90 and r_step > 2:
                    break
                k_next, scores = inv.choose(policy="active", level=0.20, budget_remaining=25.0)
                if k_next is None:
                    break
                tr = env.do(k_next, 0.20)
                ev = inv.update(tr, scores=scores, stage="recovery")
                recovery_experiments += 1
                global_step += 1
                if set(inv.top()[0]) == set(post_truth_active) and experiments_to_correct_map is None:
                    experiments_to_correct_map = r_step
                if offset == 0:
                    trajectory_rows.append({
                        "seed": seed,
                        "step": global_step,
                        "phase": "recovery",
                        "knob": k_next,
                        "mean_benefit_ms": ev["mean_benefit_ms"],
                        "cusum": inv.cusum_statistic,
                        "p_true_pre": float(inv.posterior[_mask_index(init_active)]),
                        "p_true_post": float(inv.posterior[_mask_index(post_truth_active)]),
                        "alarm": 0,
                    })

        post_map, post_conf = inv.top()
        post_truth_canonical = tuple(k for k in KNOBS if k in post_truth_active)
        post_acc = int(set(post_map) == set(post_truth_active))
        post_f1 = subset_f1(post_map, post_truth_active)

        # Post-drift optimization & independent evaluator verification
        disc_post = {
            "active_hypothesis": list(post_map),
            "posterior_probability": post_conf,
            "inclusion": inv.inclusion(),
            "expected_effects_ms": inv.expected_effects(),
            "experiment_cost": 0.0,
            "status": "hypothesis_supported" if post_conf >= 0.90 else "uncertain",
            "model_mismatch_warning": False,
        }
        opt_post = MinimumInterventionOptimizer(
            target_risk=target_risk,
            enable_mitigation=enable_mitigation,
            resolution=0.01,
            seed=42,
        ).optimize(env, disc_post, cost_budget=18.0)

        rec = opt_post["recommended_intervention"]
        cat = opt_post.get("decision_category", "ABSTAIN")
        if rec is not None:
            # Evaluate true post-drift risk on 200 fresh replicas via an identical post-drift sandbox
            _, _, eval_sb = make_environment(seed, "drift", active=init_active, replicas=200)
            eval_sb._change_regime()
            eval_tr = eval_sb.do(rec["knob"], rec["dose"])
            true_post_risk = float(np.mean(eval_tr.treated_failures))
            true_post_red = float(np.mean(eval_tr.control_latency > 150.0) - true_post_risk)
            if cat == "PREVENT":
                post_succ = int(true_post_risk <= target_risk and rec["knob"] in post_truth_active)
            elif cat == "MITIGATE":
                post_succ = int(true_post_red >= 0.10 and rec["knob"] in post_truth_active)
            else:
                post_succ = 0
            rec_knob = rec["knob"]
            rec_dose = float(rec["dose"])
        else:
            true_post_risk = float("nan")
            true_post_red = float("nan")
            post_succ = 0
            rec_knob = ""
            rec_dose = float("nan")

        rows.append({
            "seed": seed,
            "pre_truth": "|".join(init_active),
            "post_truth": "|".join(post_truth_active),
            "pre_acc": pre_acc,
            "false_alarm": false_alarm,
            "detected": int(detected),
            "detection_delay": detection_delay if detected else float("nan"),
            "recovery_experiments": recovery_experiments,
            "experiments_to_correct_map": experiments_to_correct_map if experiments_to_correct_map is not None else float("nan"),
            "post_inferred": "|".join(post_map),
            "post_posterior_prob": post_conf,
            "post_subset_acc": post_acc,
            "post_f1": post_f1,
            "post_decision_category": cat,
            "post_abstained": int(opt_post["abstained"]),
            "post_rec_knob": rec_knob,
            "post_rec_dose": rec_dose,
            "post_true_risk": true_post_risk,
            "post_true_risk_reduction": true_post_red,
            "post_intervention_success": post_succ,
            "post_conditional_success": float(post_succ) if not opt_post["abstained"] else float("nan"),
        })

    _write_csv(out_path / "drift_results.csv", rows)
    _write_csv(out_path / "drift_trajectory_sample.csv", trajectory_rows)

    def _safe_mean(vals):
        clean = [float(v) for v in vals if v is not None and not np.isnan(v)]
        return float(np.mean(clean)) if clean else None

    summary = {
        "n_envs": n_envs,
        "seed_start": seed_start,
        "cusum_threshold": cusum_threshold,
        "temper_factor": temper_factor,
        "false_alarm_rate": float(np.mean([r["false_alarm"] for r in rows])),
        "detection_rate": float(np.mean([r["detected"] for r in rows])),
        "mean_detection_delay_steps": _safe_mean([r["detection_delay"] for r in rows]),
        "mean_recovery_experiments": float(np.mean([r["recovery_experiments"] for r in rows])),
        "mean_experiments_to_correct_map": _safe_mean([r["experiments_to_correct_map"] for r in rows]),
        "post_drift_subset_accuracy": float(np.mean([r["post_subset_acc"] for r in rows])),
        "post_drift_f1": float(np.mean([r["post_f1"] for r in rows])),
        "post_drift_prevention_rate": float(np.mean([r["post_decision_category"] == "PREVENT" for r in rows])),
        "post_drift_mitigation_rate": float(np.mean([r["post_decision_category"] == "MITIGATE" for r in rows])),
        "post_drift_abstention_rate": float(np.mean([r["post_abstained"] for r in rows])),
        "post_drift_intervention_success": float(np.mean([r["post_intervention_success"] for r in rows])),
        "post_drift_conditional_success": _safe_mean([r["post_conditional_success"] for r in rows]),
        "runtime_sec": time.perf_counter() - t0,
    }
    return summary


def _rolled_active(active: tuple[str, ...]) -> tuple[str, ...]:
    idx = {(KNOBS.index(k) + 1) % len(KNOBS) for k in active}
    return tuple(KNOBS[i] for i in sorted(idx))


def _mask_index(active: tuple[str, ...]) -> int:
    from rootzero.bayes import MASKS
    target = tuple(k in active for k in KNOBS)
    for i, m in enumerate(MASKS):
        if tuple(bool(x) for x in m) == target:
            return i
    return 0


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    s = run_drift_benchmark()
    print("Drift summary:", s)
