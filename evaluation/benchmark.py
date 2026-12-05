"""Scientific benchmark harness for ROOTZERO (QUICK and FULL held-out modes).

Freezes configuration before held-out execution, pairs twins into identical
resampling clusters, evaluates true risk via independent evaluator replicas,
and exports machine-readable CSV/JSON artifacts to `results/`.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path
import numpy as np

from causal_arena.simulator import make_environment, make_twin_pair
from rootzero.contracts import KNOBS, MAX_DOSE
from evaluation.baselines import run_method
from evaluation.metrics import (
    check_environment_feasibility,
    cluster_bootstrap_ci,
    evaluate_ground_truth_risk,
    step_accuracy_curve,
    subset_f1,
)

FROZEN_CONFIG = {
    "version": "phase2-frozen-v1",
    "max_experiments": 8,
    "discovery_budget": 12.0,
    "total_cost_budget": 25.0,
    "exhaustive_budget": 65.0,
    "posterior_threshold": 0.90,
    "target_risk": 0.15,
    "resolution": 0.01,
    "confidence": 0.95,
    "final_validation_batches": 2,
    "eval_ground_truth_replicas": 200,
    "bootstrap_resamples": 1000,
    "engine_seed": 42,
}

ALL_METHODS = [
    ("observational_regression", "baseline"),
    ("random_forest_importance", "baseline"),
    ("random_selection", "baseline"),
    ("greedy_selection", "baseline"),
    ("rootzero_active", "rootzero"),
    ("exhaustive_reference", "reference"),
    ("ablation_no_obs_prior", "ablation"),
    ("ablation_no_abstention", "ablation"),
]


def build_environment_specs(mode: str) -> list[dict]:
    """Build deterministic, disjoint development (quick) or held-out (full) specs."""
    specs: list[dict] = []
    if mode == "quick":
        # 16 development environments (nonlinear held completely out)
        for s in range(6):
            _, truth, _ = make_environment(s, "ordinary")
            specs.append({
                "env_id": f"ord_dev_{s}",
                "cluster_id": f"ord_dev_{s}",
                "family": "ordinary",
                "seed": s,
                "active": truth.active,
                "is_twin": False,
            })
        for s in range(6, 9):
            (a, ta, _), (b, tb, _) = make_twin_pair(s)
            specs.append({
                "env_id": f"twin_dev_{s}_A",
                "cluster_id": f"twin_dev_{s}",
                "family": "twins",
                "seed": s,
                "active": ta.active,
                "is_twin": True,
            })
            specs.append({
                "env_id": f"twin_dev_{s}_B",
                "cluster_id": f"twin_dev_{s}",
                "family": "twins",
                "seed": s,
                "active": tb.active,
                "is_twin": True,
            })
        for s in range(15, 17):
            specs.append({
                "env_id": f"null_dev_{s}",
                "cluster_id": f"null_dev_{s}",
                "family": "null_control",
                "seed": s,
                "active": (),
                "is_twin": False,
                "sim_family": "ordinary",
            })
        for s in (17, 18):
            _, truth, _ = make_environment(s, "ordinary", active=("cache", "logging") if s == 17 else ("database", "workers"))
            specs.append({
                "env_id": f"multi_dev_{s}",
                "cluster_id": f"multi_dev_{s}",
                "family": "ordinary",
                "seed": s,
                "active": truth.active,
                "is_twin": False,
            })
        return specs

    if mode == "full":
        # 100 held-out environments (80 independent clusters), completely disjoint from dev seeds 0..29
        for s in range(1000, 1030):
            _, truth, _ = make_environment(s, "ordinary")
            specs.append({
                "env_id": f"ord_{s}",
                "cluster_id": f"ord_{s}",
                "family": "ordinary",
                "seed": s,
                "active": truth.active,
                "is_twin": False,
                "sim_family": "ordinary",
            })
        for s in range(2000, 2020):
            (_, ta, _), (_, tb, _) = make_twin_pair(s)
            specs.append({
                "env_id": f"twin_{s}_A",
                "cluster_id": f"twin_{s}",
                "family": "twins",
                "seed": s,
                "active": ta.active,
                "is_twin": True,
                "sim_family": "twins",
            })
            specs.append({
                "env_id": f"twin_{s}_B",
                "cluster_id": f"twin_{s}",
                "family": "twins",
                "seed": s,
                "active": tb.active,
                "is_twin": True,
                "sim_family": "twins",
            })
        for s in range(3000, 3020):
            _, truth, _ = make_environment(s, "nonlinear")
            specs.append({
                "env_id": f"nonlin_{s}",
                "cluster_id": f"nonlin_{s}",
                "family": "nonlinear",
                "seed": s,
                "active": truth.active,
                "is_twin": False,
                "sim_family": "nonlinear",
            })
        for s in range(4000, 4010):
            specs.append({
                "env_id": f"null_{s}",
                "cluster_id": f"null_{s}",
                "family": "null_control",
                "seed": s,
                "active": (),
                "is_twin": False,
                "sim_family": "ordinary",
            })
        return specs

    raise ValueError(f"Unknown mode: {mode}")


def _make_spec_env(spec: dict):
    sim_family = spec.get("sim_family", spec["family"])
    env, truth, _ = make_environment(spec["seed"], sim_family, active=spec["active"])
    return env, truth


def run_benchmark(mode: str = "quick", out_dir: str | Path = "results") -> dict:
    t_start = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cfg = dict(FROZEN_CONFIG)
    specs = build_environment_specs(mode)

    # Pre-compute ground-truth feasibility & true 7% risk cache per environment
    env_feasibility: dict[str, tuple[bool, float]] = {}
    true_07_cache: dict[tuple[str, str], float] = {}
    for spec in specs:
        sim_fam = spec.get("sim_family", spec["family"])
        feas, best_r = check_environment_feasibility(
            spec["seed"], sim_fam, spec["active"],
            target_risk=cfg["target_risk"], eval_replicas=cfg["eval_ground_truth_replicas"],
        )
        env_feasibility[spec["env_id"]] = (feas, best_r)

    raw_rows: list[dict] = []
    dose07_rows: list[dict] = []
    budget_rows: list[dict] = []
    ref_doses: dict[str, tuple[str, float] | None] = {}

    # Run exhaustive_reference first (or collect all, then compute dose gap against exhaustive_reference)
    ordered_methods = sorted(ALL_METHODS, key=lambda x: 0 if x[0] == "exhaustive_reference" else 1)

    for method, category in ordered_methods:
        for spec in specs:
            env, truth = _make_spec_env(spec)
            sim_fam = spec.get("sim_family", spec["family"])
            budget = cfg["exhaustive_budget"] if method == "exhaustive_reference" else cfg["total_cost_budget"]
            ledger = run_method(
                method,
                env,
                max_experiments=cfg["max_experiments"],
                discovery_budget=cfg["discovery_budget"],
                total_cost_budget=budget,
                target_risk=cfg["target_risk"],
                resolution=cfg["resolution"],
                seed=cfg["engine_seed"],
            )

            priors = ledger["priors_and_posteriors"]
            opt = ledger["optimization"]
            bud = ledger["budget_accounting"]
            inferred = tuple(k for k in KNOBS if k in priors["active_hypothesis"])
            truth_canonical = tuple(k for k in KNOBS if k in truth.active)
            exact_acc = int(inferred == truth_canonical)
            f1 = subset_f1(inferred, truth.active)
            abstained = int(opt["abstained"])
            rec = opt["recommended_intervention"]
            feas, _ = env_feasibility[spec["env_id"]]

            if rec is not None:
                rec_knob = rec["knob"]
                rec_dose = float(rec["dose"])
                true_risk = evaluate_ground_truth_risk(
                    spec["seed"], sim_fam, truth.active, rec_knob, rec_dose,
                    eval_replicas=cfg["eval_ground_truth_replicas"],
                )
                valid_knob = (rec_dose == 0.0 and not truth.active) or (rec_knob in truth.active)
                succ_rec = int(true_risk <= cfg["target_risk"])
                incorrect_rec = int((true_risk > cfg["target_risk"]) or (rec_dose > 0.0 and rec_knob not in truth.active))
            else:
                rec_knob = ""
                rec_dose = float("nan")
                true_risk = float("nan")
                succ_rec = 0
                incorrect_rec = 0

            if method == "exhaustive_reference":
                ref_doses[spec["env_id"]] = (rec_knob, rec_dose) if rec is not None else None

            ref = ref_doses.get(spec["env_id"])
            if rec is not None and ref is not None and rec_knob == ref[0]:
                dose_gap = float(rec_dose - ref[1])
                abs_dose_gap = float(abs(dose_gap))
            else:
                dose_gap = float("nan")
                abs_dose_gap = float("nan")

            # Correct decision: succeed on feasible envs, abstain on infeasible envs
            correct_decision = int((feas and succ_rec == 1) or ((not feas) and abstained == 1))

            raw_rows.append({
                "mode": mode,
                "method": method,
                "category": category,
                "env_id": spec["env_id"],
                "cluster_id": spec["cluster_id"],
                "family": spec["family"],
                "seed": spec["seed"],
                "truth_active": "|".join(truth.active),
                "n_true_causes": len(truth.active),
                "feasible": int(feas),
                "inferred_active": "|".join(inferred),
                "posterior_prob": float(priors["posterior_probability"]),
                "exact_subset_acc": exact_acc,
                "inclusion_f1": f1,
                "abstained": abstained,
                "coverage": 1 - abstained,
                "rec_knob": rec_knob,
                "rec_dose": rec_dose,
                "true_risk_at_rec": true_risk,
                "success_all": succ_rec,
                "success_feasible": succ_rec if feas else float("nan"),
                "success_conditional": float(succ_rec) if abstained == 0 else float("nan"),
                "incorrect_rec": incorrect_rec,
                "correct_decision": correct_decision,
                "dose_gap_vs_exhaustive": dose_gap,
                "abs_dose_gap_vs_exhaustive": abs_dose_gap,
                "discovery_cost": float(bud["discovery_cost"]),
                "dose_response_cost": float(bud["dose_response_cost"]),
                "validation_cost": float(bud["validation_cost"]),
                "total_cost": float(bud["total_cost"]),
                "total_batches": int(bud["total_batches"]),
                "total_replicas": int(bud["total_replicas"]),
                "runtime_sec": float(ledger["metadata"].get("runtime_sec", 0.0)),
            })

            # Collect budget curve rows for Bayesian/sequential methods
            if method in (
                "rootzero_active", "random_selection", "greedy_selection",
                "ablation_no_obs_prior", "ablation_no_abstention", "exhaustive_reference"
            ):
                for pt in step_accuracy_curve(ledger, truth.active, max_steps=cfg["max_experiments"]):
                    budget_rows.append({
                        "method": method,
                        "env_id": spec["env_id"],
                        "cluster_id": spec["cluster_id"],
                        "family": spec["family"],
                        "step": pt["step"],
                        "cost": pt["cost"],
                        "exact_accuracy": pt["exact_accuracy"],
                        "f1": pt["f1"],
                    })

            # Collect 7% dose prediction accuracy rows
            for knob, dr in ledger["dose_response"].items():
                p07 = dr.get("prediction_07")
                if not p07:
                    continue
                cache_key = (spec["env_id"], knob)
                if cache_key not in true_07_cache:
                    true_07_cache[cache_key] = evaluate_ground_truth_risk(
                        spec["seed"], sim_fam, truth.active, knob, 0.07,
                        eval_replicas=cfg["eval_ground_truth_replicas"],
                    )
                t07 = true_07_cache[cache_key]
                ci = p07["failure_rate_ci_95"]
                dose07_rows.append({
                    "method": method,
                    "env_id": spec["env_id"],
                    "cluster_id": spec["cluster_id"],
                    "family": spec["family"],
                    "knob": knob,
                    "knob_is_true": int(knob in truth.active),
                    "predicted_risk_07": float(p07["failure_rate"]),
                    "predicted_ci_low": float(ci[0]),
                    "predicted_ci_high": float(ci[1]),
                    "predicted_upper_95": float(p07["failure_rate_upper_95"]),
                    "true_risk_07": float(t07),
                    "abs_error_07": float(abs(p07["failure_rate"] - t07)),
                    "sq_error_07": float((p07["failure_rate"] - t07) ** 2),
                    "covered_95": int(ci[0] <= t07 <= ci[1]),
                    "nonlinear_detected": int(dr.get("nonlinear_detected", False)),
                    "mismatch_warning": int(dr.get("mismatch_warning", False)),
                })

    # Compute clustered-bootstrap summaries per (method, family) and (method, ALL)
    summary_metrics = [
        "exact_subset_acc", "inclusion_f1", "success_all", "success_feasible",
        "success_conditional", "abstained", "coverage", "incorrect_rec",
        "correct_decision", "dose_gap_vs_exhaustive", "abs_dose_gap_vs_exhaustive",
        "total_cost", "total_batches", "total_replicas", "runtime_sec",
    ]
    families_all = sorted({r["family"] for r in raw_rows}) + ["ALL"]
    summary_rows: list[dict] = []
    for method, category in ALL_METHODS:
        for fam in families_all:
            sub = [r for r in raw_rows if r["method"] == method and (fam == "ALL" or r["family"] == fam)]
            if not sub:
                continue
            cids = np.array([r["cluster_id"] for r in sub])
            row = {
                "mode": mode,
                "method": method,
                "category": category,
                "family": fam,
                "n_envs": len(sub),
                "n_clusters": int(len(np.unique(cids))),
            }
            for m_idx, metric in enumerate(summary_metrics):
                vals = np.array([float(r[metric]) for r in sub], dtype=float)
                mean, lo, hi = cluster_bootstrap_ci(
                    vals, cids, n_boot=cfg["bootstrap_resamples"], confidence=cfg["confidence"], seed=100 + m_idx
                )
                row[f"{metric}_mean"] = mean
                row[f"{metric}_ci_low"] = lo
                row[f"{metric}_ci_high"] = hi
            summary_rows.append(row)

    # Save CSVs and manifest
    _write_csv(out_path / "benchmark_raw.csv", raw_rows)
    _write_csv(out_path / "benchmark_summary.csv", summary_rows)
    _write_csv(out_path / "budget_curves.csv", budget_rows)
    _write_csv(out_path / "dose_prediction_results.csv", dose07_rows)

    total_runtime = time.perf_counter() - t_start
    manifest = {
        "mode": mode,
        "config": cfg,
        "environment_count": len(specs),
        "cluster_count": int(len({s["cluster_id"] for s in specs})),
        "family_counts": {f: sum(1 for s in specs if s["family"] == f) for f in sorted({s["family"] for s in specs})},
        "seed_allocation": {
            f: sorted({s["seed"] for s in specs if s["family"] == f})
            for f in sorted({s["family"] for s in specs})
        },
        "methods": [m for m, _ in ALL_METHODS],
        "total_runtime_sec": total_runtime,
    }
    (out_path / "benchmark_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"manifest": manifest, "summary": summary_rows, "raw_count": len(raw_rows)}


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Run ROOTZERO Phase 2 benchmark.")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    res = run_benchmark(mode=args.mode, out_dir=args.out_dir)
    man = res["manifest"]
    print(f"Benchmark [{man['mode']}] finished in {man['total_runtime_sec']:.2f}s | envs={man['environment_count']} | clusters={man['cluster_count']}")
    for row in res["summary"]:
        if row["family"] == "ALL":
            print(
                f"  {row['method']:26s}: acc={row['exact_subset_acc_mean']:.3f} "
                f"f1={row['inclusion_f1_mean']:.3f} "
                f"succ_all={row['success_all_mean']:.3f} "
                f"sel_acc={row['success_conditional_mean']:.3f} "
                f"abst={row['abstained_mean']:.3f} "
                f"cost={row['total_cost_mean']:.2f}"
            )


if __name__ == "__main__":
    main()
