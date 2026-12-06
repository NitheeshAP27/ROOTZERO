"""Focused Phase 8.1 benchmark: Single-Control vs. Joint Multi-Control optimization.

Evaluates fresh multi-cause held-out environments (disjoint seeds >= 7100) under identical
budgets and stores artifacts strictly under `results/advanced/joint_intervention/`.
"""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np

from causal_arena.simulator import make_environment, make_twin_pair
from rootzero.contracts import KNOBS, SLO_MS, weighted_operational_cost
from rootzero.pipeline import run_investigation
from evaluation.metrics import cluster_bootstrap_ci


def build_multicause_specs() -> list[dict]:
    """Build 28 fresh held-out multi-cause environments across ordinary, twins, and nonlinear."""
    specs: list[dict] = []
    # 12 ordinary multi-cause (2 or 3 active causes)
    for s in range(7100, 7112):
        rng = np.random.default_rng(np.random.SeedSequence([s, 801]))
        n_c = int(rng.choice([2, 3], p=[0.7, 0.3]))
        active = tuple(KNOBS[i] for i in sorted(rng.choice(4, size=n_c, replace=False)))
        specs.append({
            "env_id": f"mc_ord_{s}",
            "cluster_id": f"mc_ord_{s}",
            "family": "ordinary",
            "sim_family": "ordinary",
            "seed": s,
            "active": active,
        })
    # 4 paired multi-cause twins = 8 twin environments (even seeds guarantee n=2 causes each)
    for s in (7200, 7202, 7204, 7206):
        (_, ta, _), (_, tb, _) = make_twin_pair(s)
        specs.append({
            "env_id": f"mc_twin_{s}_A",
            "cluster_id": f"mc_twin_{s}",
            "family": "twins",
            "sim_family": "twins",
            "seed": s,
            "active": ta.active,
        })
        specs.append({
            "env_id": f"mc_twin_{s}_B",
            "cluster_id": f"mc_twin_{s}",
            "family": "twins",
            "sim_family": "twins",
            "seed": s,
            "active": tb.active,
        })
    # 8 nonlinear threshold multi-cause environments
    for s in range(7300, 7308):
        rng = np.random.default_rng(np.random.SeedSequence([s, 802]))
        n_c = int(rng.choice([2, 3], p=[0.75, 0.25]))
        active = tuple(KNOBS[i] for i in sorted(rng.choice(4, size=n_c, replace=False)))
        specs.append({
            "env_id": f"mc_nonlin_{s}",
            "cluster_id": f"mc_nonlin_{s}",
            "family": "nonlinear",
            "sim_family": "nonlinear",
            "seed": s,
            "active": active,
        })
    return specs


def _evaluate_ground_truth(spec: dict, rec: dict, eval_replicas: int = 200) -> tuple[float, float, float, bool]:
    env, truth, _ = make_environment(spec["seed"], spec["sim_family"], active=spec["active"], replicas=eval_replicas)
    doses = rec.get("doses") or {rec["knob"]: float(rec["dose"])}
    tr = env.do_joint(doses)
    ctrl_r = float(np.mean(tr.control_latency > SLO_MS))
    trt_r = float(np.mean(tr.treated_failures))
    red = float(ctrl_r - trt_r)
    valid_controls = all(k in truth.active for k, d in doses.items() if float(d) > 0.0) and any(float(d) > 0.0 for d in doses.values())
    return ctrl_r, trt_r, red, valid_controls


def run_joint_benchmark(out_dir: str | Path = "results/advanced/joint_intervention") -> dict:
    t0 = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    specs = build_multicause_specs()

    cfg = {
        "max_experiments": 8,
        "discovery_budget": 12.0,
        "total_cost_budget": 25.0,
        "target_risk": 0.15,
        "min_mitigation_reduction": 0.10,
        "eval_ground_truth_replicas": 200,
        "engine_seed": 42,
    }

    raw_rows: list[dict] = []
    for method, enable_joint in [("single_frozen", False), ("joint_multi_control", True)]:
        for spec in specs:
            t_run = time.perf_counter()
            env, truth, _ = make_environment(spec["seed"], spec["sim_family"], active=spec["active"])
            ledger = run_investigation(
                env,
                max_experiments=cfg["max_experiments"],
                discovery_budget=cfg["discovery_budget"],
                total_cost_budget=cfg["total_cost_budget"],
                target_risk=cfg["target_risk"],
                min_mitigation_reduction=cfg["min_mitigation_reduction"],
                enable_mitigation=True,
                enable_joint=enable_joint,
                seed=cfg["engine_seed"],
            )
            elapsed = time.perf_counter() - t_run
            opt = ledger["optimization"]
            bud = ledger["budget_accounting"]
            rec = opt.get("recommended_intervention")
            cat = opt.get("decision_category", "ABSTAIN")
            abstained = int(opt["abstained"])

            if rec is not None:
                doses = rec.get("doses") or {rec["knob"]: float(rec["dose"])}
                rec_mode = rec.get("mode", "single")
                op_cost = weighted_operational_cost(doses)
                ctrl_r, trt_r, actual_red, valid_ctrls = _evaluate_ground_truth(spec, rec, cfg["eval_ground_truth_replicas"])
                prev_ok = int(cat == "PREVENT" and valid_ctrls and trt_r <= cfg["target_risk"])
                mit_ok = int(cat == "MITIGATE" and valid_ctrls and actual_red >= cfg["min_mitigation_reduction"])
                incorrect = int((cat == "PREVENT" and not prev_ok) or (cat == "MITIGATE" and not mit_ok))
            else:
                doses = {}
                rec_mode = ""
                op_cost = float("nan")
                trt_r = float("nan")
                actual_red = float("nan")
                prev_ok = 0
                mit_ok = 0
                incorrect = 0

            joint_info = opt.get("joint_optimization") or {}
            interaction_detected = False
            cal_probes = 0
            for jm in joint_info.get("joint_models", {}).values():
                if jm.get("interaction_detected"):
                    interaction_detected = True
                cal_probes += len(jm.get("observed_calibration_probes", []))

            raw_rows.append({
                "method": method,
                "env_id": spec["env_id"],
                "cluster_id": spec["cluster_id"],
                "family": spec["family"],
                "seed": spec["seed"],
                "truth_active": "|".join(truth.active),
                "decision_category": cat,
                "rec_mode": rec_mode,
                "rec_doses": json.dumps(doses),
                "prevent_success": prev_ok,
                "mitigate_success": mit_ok,
                "abstained": abstained,
                "incorrect_rec": incorrect,
                "true_risk_at_rec": trt_r,
                "actual_risk_reduction": actual_red,
                "actual_risk_reduction_all": actual_red if not np.isnan(actual_red) else 0.0,
                "weighted_operational_cost": op_cost,
                "discovery_cost": float(bud["discovery_cost"]),
                "experimental_cost": float(bud["total_cost"]),
                "total_batches": int(bud["total_batches"]),
                "total_replicas": int(bud["total_replicas"]),
                "calibration_probes": cal_probes,
                "interaction_detected": int(interaction_detected),
                "runtime_sec": elapsed,
            })

    summary_metrics = [
        "prevent_success",
        "mitigate_success",
        "abstained",
        "incorrect_rec",
        "actual_risk_reduction",
        "actual_risk_reduction_all",
        "weighted_operational_cost",
        "experimental_cost",
        "total_replicas",
        "runtime_sec",
    ]
    summary_rows: list[dict] = []
    for method in ("single_frozen", "joint_multi_control"):
        for fam in ("ordinary", "twins", "nonlinear", "ALL"):
            sub = [r for r in raw_rows if r["method"] == method and (fam == "ALL" or r["family"] == fam)]
            cids = np.array([r["cluster_id"] for r in sub])
            row = {
                "method": method,
                "family": fam,
                "n_envs": len(sub),
                "n_clusters": int(len(np.unique(cids))),
                "joint_rec_share": float(np.mean([r["rec_mode"] == "joint" for r in sub])),
            }
            for m_idx, metric in enumerate(summary_metrics):
                vals = np.array([float(r[metric]) for r in sub], dtype=float)
                mean, lo, hi = cluster_bootstrap_ci(vals, cids, n_boot=500, confidence=0.95, seed=200 + m_idx)
                row[f"{metric}_mean"] = mean
                row[f"{metric}_ci_low"] = lo
                row[f"{metric}_ci_high"] = hi
            summary_rows.append(row)

    # Paired head-to-head comparison cases
    by_env_s = {r["env_id"]: r for r in raw_rows if r["method"] == "single_frozen"}
    by_env_j = {r["env_id"]: r for r in raw_rows if r["method"] == "joint_multi_control"}
    outperform_cases = []
    joint_failure_cases = []
    tier_map = {"ABSTAIN": 0, "MITIGATE": 1, "PREVENT": 2}
    for eid, rs in by_env_s.items():
        rj = by_env_j[eid]
        t_s, t_j = tier_map[rs["decision_category"]], tier_map[rj["decision_category"]]
        if t_j > t_s:
            outperform_cases.append({"env_id": eid, "reason": f"tier_upgrade_{rs['decision_category']}_to_{rj['decision_category']}", "single": rs, "joint": rj})
        elif t_j == t_s >= 1 and rj["rec_mode"] == "joint":
            red_diff = rj["actual_risk_reduction"] - rs["actual_risk_reduction"]
            op_diff = rs["weighted_operational_cost"] - rj["weighted_operational_cost"]
            if red_diff >= 0.05 or op_diff >= 1.0:
                outperform_cases.append({"env_id": eid, "reason": f"red_diff={red_diff:+.3f},op_save={op_diff:+.2f}", "single": rs, "joint": rj})
        if t_j < t_s or (rj["abstained"] == 1 and rs["abstained"] == 0):
            joint_failure_cases.append({"env_id": eid, "reason": f"joint_abstained_while_single_{rs['decision_category']}", "single": rs, "joint": rj})

    _write_csv(out_path / "joint_benchmark_raw.csv", raw_rows)
    _write_csv(out_path / "joint_benchmark_summary.csv", summary_rows)

    manifest = {
        "config": cfg,
        "n_envs": len(specs),
        "n_clusters": int(len({s["cluster_id"] for s in specs})),
        "families": {f: sum(1 for s in specs if s["family"] == f) for f in ("ordinary", "twins", "nonlinear")},
        "runtime_sec": time.perf_counter() - t0,
        "joint_outperform_count": len(outperform_cases),
        "joint_outperform_envs": [c["env_id"] for c in outperform_cases],
        "joint_outperform_details": [
            {
                "env_id": c["env_id"],
                "reason": c["reason"],
                "single_cat": c["single"]["decision_category"],
                "single_doses": c["single"]["rec_doses"],
                "single_risk": c["single"]["true_risk_at_rec"],
                "single_op_cost": c["single"]["weighted_operational_cost"],
                "joint_cat": c["joint"]["decision_category"],
                "joint_doses": c["joint"]["rec_doses"],
                "joint_risk": c["joint"]["true_risk_at_rec"],
                "joint_op_cost": c["joint"]["weighted_operational_cost"],
            }
            for c in outperform_cases
        ],
        "joint_failure_count": len(joint_failure_cases),
        "joint_failure_details": [
            {
                "env_id": c["env_id"],
                "reason": c["reason"],
                "single_cat": c["single"]["decision_category"],
                "single_doses": c["single"]["rec_doses"],
                "joint_cat": c["joint"]["decision_category"],
                "joint_cost": c["joint"]["experimental_cost"],
            }
            for c in joint_failure_cases
        ],
    }
    (out_path / "joint_benchmark_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"manifest": manifest, "summary": summary_rows}


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Run Phase 8.1 joint intervention benchmark.")
    parser.add_argument("--out-dir", default="results/advanced/joint_intervention")
    args = parser.parse_args()
    res = run_joint_benchmark(args.out_dir)
    man = res["manifest"]
    print(f"Joint benchmark done in {man['runtime_sec']:.1f}s | envs={man['n_envs']} | outperform={man['joint_outperform_count']} | fail={man['joint_failure_count']}")
    for r in res["summary"]:
        if r["family"] == "ALL":
            print(
                f"  {r['method']:22s}: prev={r['prevent_success_mean']:.3f} mit={r['mitigate_success_mean']:.3f} "
                f"abst={r['abstained_mean']:.3f} incorr={r['incorrect_rec_mean']:.3f} "
                f"red={r['actual_risk_reduction_mean']:.3f} op_cost={r['weighted_operational_cost_mean']:.2f} "
                f"exp_cost={r['experimental_cost_mean']:.2f} joint_share={r['joint_rec_share']:.3f}"
            )


if __name__ == "__main__":
    main()
