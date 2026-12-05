"""Scientific benchmark harness for ROOTZERO (Phase 2.5: V1 vs V2 + PREVENT/MITIGATE/ABSTAIN).

Supports:
- `quick`: 16 development environments (nonlinear held out).
- `full`: 100 Phase 2 held-out environments (seeds 1000..4009).
- `fresh`: 100 brand-new Phase 2.5 held-out environments (seeds 1100..4109),
  evaluating both frozen V1 and revised V2 on identical environments with
  separate PREVENT / MITIGATE / ABSTAIN metrics and cluster-bootstrap CIs.
"""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np

from causal_arena.simulator import make_environment, make_twin_pair
from rootzero.contracts import KNOBS
from evaluation.baselines import run_method
from evaluation.metrics import (
    cluster_bootstrap_ci,
    evaluate_ground_truth_paired_outcome,
    evaluate_oracle_grid_reference,
    step_accuracy_curve,
    subset_f1,
)

FROZEN_CONFIG = {
    "version": "phase2.5-frozen-v2",
    "max_experiments": 8,
    "discovery_budget": 12.0,
    "total_cost_budget": 25.0,
    "exhaustive_budget": 65.0,
    "posterior_threshold": 0.90,
    "target_risk": 0.15,
    "min_mitigation_reduction": 0.10,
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
    ("rootzero_v1", "v1_frozen"),
    ("rootzero_active", "rootzero_v2"),
    ("exhaustive_v1", "v1_reference"),
    ("exhaustive_reference", "reference"),
    ("ablation_no_obs_prior", "ablation"),
    ("ablation_no_abstention", "ablation"),
]


def build_environment_specs(mode: str) -> list[dict]:
    """Build deterministic, disjoint environment specs for quick / full / fresh."""
    specs: list[dict] = []
    if mode == "quick":
        for s in range(6):
            _, truth, _ = make_environment(s, "ordinary")
            specs.append({"env_id": f"ord_dev_{s}", "cluster_id": f"ord_dev_{s}", "family": "ordinary", "seed": s, "active": truth.active, "is_twin": False, "sim_family": "ordinary"})
        for s in range(6, 9):
            (_, ta, _), (_, tb, _) = make_twin_pair(s)
            specs.append({"env_id": f"twin_dev_{s}_A", "cluster_id": f"twin_dev_{s}", "family": "twins", "seed": s, "active": ta.active, "is_twin": True, "sim_family": "twins"})
            specs.append({"env_id": f"twin_dev_{s}_B", "cluster_id": f"twin_dev_{s}", "family": "twins", "seed": s, "active": tb.active, "is_twin": True, "sim_family": "twins"})
        for s in range(15, 17):
            specs.append({"env_id": f"null_dev_{s}", "cluster_id": f"null_dev_{s}", "family": "null_control", "seed": s, "active": (), "is_twin": False, "sim_family": "ordinary"})
        for s in (17, 18):
            _, truth, _ = make_environment(s, "ordinary", active=("cache", "logging") if s == 17 else ("database", "workers"))
            specs.append({"env_id": f"multi_dev_{s}", "cluster_id": f"multi_dev_{s}", "family": "ordinary", "seed": s, "active": truth.active, "is_twin": False, "sim_family": "ordinary"})
        return specs

    if mode in ("full", "fresh"):
        base = 1000 if mode == "full" else 1100
        for s in range(base, base + 30):
            _, truth, _ = make_environment(s, "ordinary")
            specs.append({"env_id": f"ord_{s}", "cluster_id": f"ord_{s}", "family": "ordinary", "seed": s, "active": truth.active, "is_twin": False, "sim_family": "ordinary"})
        tbase = 2000 if mode == "full" else 2100
        for s in range(tbase, tbase + 20):
            (_, ta, _), (_, tb, _) = make_twin_pair(s)
            specs.append({"env_id": f"twin_{s}_A", "cluster_id": f"twin_{s}", "family": "twins", "seed": s, "active": ta.active, "is_twin": True, "sim_family": "twins"})
            specs.append({"env_id": f"twin_{s}_B", "cluster_id": f"twin_{s}", "family": "twins", "seed": s, "active": tb.active, "is_twin": True, "sim_family": "twins"})
        nbase = 3000 if mode == "full" else 3100
        for s in range(nbase, nbase + 20):
            _, truth, _ = make_environment(s, "nonlinear")
            specs.append({"env_id": f"nonlin_{s}", "cluster_id": f"nonlin_{s}", "family": "nonlinear", "seed": s, "active": truth.active, "is_twin": False, "sim_family": "nonlinear"})
        ebase = 4000 if mode == "full" else 4100
        for s in range(ebase, ebase + 10):
            specs.append({"env_id": f"null_{s}", "cluster_id": f"null_{s}", "family": "null_control", "seed": s, "active": (), "is_twin": False, "sim_family": "ordinary"})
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

    # Evaluator-only oracle grid reference (never exposed to engine) + ground-truth outcome cache
    oracle_refs: dict[str, dict] = {}
    gt_outcome_cache: dict[tuple[str, str, float], tuple[float, float, float]] = {}
    t_ora = time.perf_counter()
    for spec in specs:
        sim_fam = spec.get("sim_family", spec["family"])
        ora = evaluate_oracle_grid_reference(
            spec["seed"], sim_fam, spec["active"],
            target_risk=cfg["target_risk"],
            min_mitigation_reduction=cfg["min_mitigation_reduction"],
            eval_replicas=cfg["eval_ground_truth_replicas"],
        )
        oracle_refs[spec["env_id"]] = ora
        for (k, d), outcome in ora.get("grid_outcomes", {}).items():
            gt_outcome_cache[(spec["env_id"], k, d)] = outcome
    print(f"[{mode}] Oracle grid reference computed for {len(specs)} envs in {time.perf_counter() - t_ora:.1f}s", flush=True)

    raw_rows: list[dict] = []
    dose07_rows: list[dict] = []
    budget_rows: list[dict] = []
    exh_refs: dict[str, tuple[str, float, str] | None] = {}

    ordered_methods = sorted(ALL_METHODS, key=lambda x: 0 if x[0] == "exhaustive_reference" else 1)

    for m_idx, (method, category) in enumerate(ordered_methods, 1):
        t_m = time.perf_counter()
        for spec in specs:
            env, truth = _make_spec_env(spec)
            sim_fam = spec.get("sim_family", spec["family"])
            budget = cfg["exhaustive_budget"] if method in ("exhaustive_reference", "exhaustive_v1") else cfg["total_cost_budget"]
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
            dec_cat = opt.get("decision_category", "ABSTAIN")
            ora = oracle_refs[spec["env_id"]]
            prev_feas = int(ora["prevent_feasible"])
            mit_feas = int(ora["mitigate_feasible"])

            if rec is not None:
                rec_knob = rec["knob"]
                rec_dose = float(rec["dose"])
                gt_key = (spec["env_id"], rec_knob, round(rec_dose, 4))
                if gt_key not in gt_outcome_cache:
                    gt_outcome_cache[gt_key] = evaluate_ground_truth_paired_outcome(
                        spec["seed"], sim_fam, truth.active, rec_knob, rec_dose,
                        eval_replicas=cfg["eval_ground_truth_replicas"],
                    )
                ctrl_r, trt_r, actual_red = gt_outcome_cache[gt_key]
                valid_knob = (rec_dose == 0.0 and not truth.active) or (rec_knob in truth.active)
                is_prevent = int(dec_cat == "PREVENT")
                is_mitigate = int(dec_cat == "MITIGATE")
                prevent_ok = int(is_prevent and valid_knob and trt_r <= cfg["target_risk"])
                mitigate_ok = int(is_mitigate and valid_knob and actual_red >= cfg["min_mitigation_reduction"])
                if dec_cat == "PREVENT":
                    incorrect_rec = int(not prevent_ok)
                elif dec_cat == "MITIGATE":
                    incorrect_rec = int(not mitigate_ok)
                else:
                    # FORCED (no abstention ablation): invalid if neither prevent nor mitigate holds
                    incorrect_rec = int(not (valid_knob and (trt_r <= cfg["target_risk"] or actual_red >= cfg["min_mitigation_reduction"])))
            else:
                rec_knob = ""
                rec_dose = float("nan")
                trt_r = float("nan")
                actual_red = float("nan")
                is_prevent = 0
                is_mitigate = 0
                prevent_ok = 0
                mitigate_ok = 0
                incorrect_rec = 0

            if method == "exhaustive_reference":
                exh_refs[spec["env_id"]] = (rec_knob, rec_dose, dec_cat) if rec is not None else None

            # Comparable minimum-dose gap: only when same knob & same decision category
            ref = exh_refs.get(spec["env_id"])
            if rec is not None and ref is not None and rec_knob == ref[0] and dec_cat == ref[2]:
                dose_gap = float(rec_dose - ref[1])
                abs_dose_gap = float(abs(dose_gap))
            else:
                dose_gap = float("nan")
                abs_dose_gap = float("nan")

            # Oracle grid comparable dose gap (evaluator-only, matching knob & category)
            if rec is not None and dec_cat == "PREVENT" and rec_knob in ora["oracle_prevent_doses"]:
                oracle_gap = float(rec_dose - ora["oracle_prevent_doses"][rec_knob])
                abs_oracle_gap = float(abs(oracle_gap))
            elif rec is not None and dec_cat == "MITIGATE" and rec_knob in ora["oracle_mitigate_doses"]:
                oracle_gap = float(rec_dose - ora["oracle_mitigate_doses"][rec_knob])
                abs_oracle_gap = float(abs(oracle_gap))
            else:
                oracle_gap = float("nan")
                abs_oracle_gap = float("nan")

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
                "oracle_prevent_feasible": prev_feas,
                "oracle_mitigate_feasible": mit_feas,
                "inferred_active": "|".join(inferred),
                "posterior_prob": float(priors["posterior_probability"]),
                "exact_subset_acc": exact_acc,
                "inclusion_f1": f1,
                "decision_category": dec_cat,
                "is_prevent": is_prevent,
                "is_mitigate": is_mitigate,
                "abstained": abstained,
                "coverage": 1 - abstained,
                "prevent_success": prevent_ok,
                "prevent_success_feasible": prevent_ok if prev_feas else float("nan"),
                "mitigate_success": mitigate_ok,
                "mitigate_success_feasible": mitigate_ok if mit_feas else float("nan"),
                "incorrect_rec": incorrect_rec,
                "rec_knob": rec_knob,
                "rec_dose": rec_dose,
                "true_risk_at_rec": trt_r,
                "actual_risk_reduction": actual_red,
                "actual_risk_reduction_all": actual_red if not np.isnan(actual_red) else 0.0,
                "dose_gap_vs_exhaustive": dose_gap,
                "abs_dose_gap_vs_exhaustive": abs_dose_gap,
                "dose_gap_vs_oracle": oracle_gap,
                "abs_dose_gap_vs_oracle": abs_oracle_gap,
                "discovery_cost": float(bud["discovery_cost"]),
                "dose_response_cost": float(bud["dose_response_cost"]),
                "validation_cost": float(bud["validation_cost"]),
                "total_cost": float(bud["total_cost"]),
                "total_batches": int(bud["total_batches"]),
                "total_replicas": int(bud["total_replicas"]),
                "runtime_sec": float(ledger["metadata"].get("runtime_sec", 0.0)),
            })

            if method in (
                "rootzero_active", "rootzero_v1", "random_selection", "greedy_selection",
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

            for knob, dr in ledger["dose_response"].items():
                p07 = dr.get("prediction_07")
                if not p07:
                    continue
                cache_key = (spec["env_id"], knob, 0.07)
                if cache_key not in gt_outcome_cache:
                    gt_outcome_cache[cache_key] = evaluate_ground_truth_paired_outcome(
                        spec["seed"], sim_fam, truth.active, knob, 0.07,
                        eval_replicas=cfg["eval_ground_truth_replicas"],
                    )
                t07 = gt_outcome_cache[cache_key][1]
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

        print(f"  [{m_idx}/{len(ordered_methods)}] {method:25s} finished in {time.perf_counter() - t_m:.1f}s", flush=True)

    summary_metrics = [
        "exact_subset_acc", "inclusion_f1",
        "is_prevent", "prevent_success", "prevent_success_feasible",
        "is_mitigate", "mitigate_success", "mitigate_success_feasible",
        "abstained", "coverage", "incorrect_rec",
        "actual_risk_reduction", "actual_risk_reduction_all", "rec_dose",
        "dose_gap_vs_exhaustive", "abs_dose_gap_vs_exhaustive",
        "dose_gap_vs_oracle", "abs_dose_gap_vs_oracle",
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
    parser = argparse.ArgumentParser(description="Run ROOTZERO Phase 2.5 benchmark.")
    parser.add_argument("--mode", choices=("quick", "full", "fresh"), default="quick")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    res = run_benchmark(mode=args.mode, out_dir=args.out_dir)
    man = res["manifest"]
    print(f"Benchmark [{man['mode']}] finished in {man['total_runtime_sec']:.2f}s | envs={man['environment_count']} | clusters={man['cluster_count']}")
    for row in res["summary"]:
        if row["family"] == "ALL":
            print(
                f"  {row['method']:25s}: acc={row['exact_subset_acc_mean']:.3f} "
                f"prev={row['prevent_success_mean']:.3f} "
                f"mit={row['mitigate_success_mean']:.3f} "
                f"abst={row['abstained_mean']:.3f} "
                f"incorr={row['incorrect_rec_mean']:.3f} "
                f"risk_red={row['actual_risk_reduction_mean']:.3f} "
                f"cost={row['total_cost_mean']:.2f}"
            )


if __name__ == "__main__":
    main()
