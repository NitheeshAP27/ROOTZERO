import csv
import json
from pathlib import Path
import numpy as np
import pytest

from causal_arena.simulator import make_environment
from evaluation.baselines import run_method
from evaluation.benchmark import build_environment_specs, run_benchmark
from evaluation.drift_benchmark import run_drift_benchmark
from evaluation.metrics import cluster_bootstrap_ci, subset_f1
from evaluation.plots import generate_all_charts
from rootzero.dose_response import exact_binomial_upper_bound


def test_exact_binomial_upper_bound_monotone_and_conservative():
    ub0 = exact_binomial_upper_bound(0, 48, 0.95)
    ub2 = exact_binomial_upper_bound(2, 48, 0.95)
    ub3 = exact_binomial_upper_bound(3, 48, 0.95)
    assert np.isclose(ub0, 1.0 - 0.05 ** (1.0 / 48.0), atol=1e-12)
    assert ub0 < ub2 <= 0.15 < ub3
    assert exact_binomial_upper_bound(48, 48, 0.95) == 1.0


def test_disjoint_heldout_seeds_and_twin_clustering():
    quick_specs = build_environment_specs("quick")
    full_specs = build_environment_specs("full")
    assert len(full_specs) == 100
    quick_seeds = {(s["family"], s["seed"]) for s in quick_specs}
    full_seeds = {(s["family"], s["seed"]) for s in full_specs}
    assert quick_seeds.isdisjoint(full_seeds)

    # Paired twins must share the exact same cluster_id
    twins = [s for s in full_specs if s["family"] == "twins"]
    assert len(twins) == 40
    clusters = {}
    for t in twins:
        clusters.setdefault(t["cluster_id"], []).append(t)
    assert len(clusters) == 20
    assert all(len(v) == 2 for v in clusters.values())


def test_cluster_bootstrap_ci_bounds():
    vals = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 0.0])
    cids = np.array(["a", "a", "b", "b", "c", "d"])
    mean, lo, hi = cluster_bootstrap_ci(vals, cids, n_boot=200, seed=0)
    assert 0.0 <= lo <= mean <= hi <= 1.0
    assert subset_f1(["cache"], ("cache",)) == 1.0
    assert subset_f1([], ()) == 1.0
    assert subset_f1(["cache"], ()) == 0.0


def test_all_baselines_and_ablations_run_cleanly():
    for method in (
        "observational_regression",
        "random_forest_importance",
        "random_selection",
        "greedy_selection",
        "rootzero_active",
        "exhaustive_reference",
        "ablation_no_obs_prior",
        "ablation_no_abstention",
    ):
        env, _, _ = make_environment(19, active=("cache",))
        ledger = run_method(method, env, total_cost_budget=25.0, seed=42)
        assert "priors_and_posteriors" in ledger
        assert "discovery_confidence" in ledger
        assert "intervention_effectiveness" in ledger
        assert ledger["budget_accounting"]["total_replicas"] >= ledger["budget_accounting"]["total_batches"] * 24
        if method == "ablation_no_abstention":
            assert ledger["optimization"]["abstained"] is False
            assert ledger["optimization"]["recommended_intervention"] is not None


def test_drift_benchmark_small_run(tmp_path):
    summary = run_drift_benchmark(n_envs=2, seed_start=5100, out_dir=tmp_path)
    assert summary["n_envs"] == 2
    assert 0.0 <= summary["detection_rate"] <= 1.0
    assert 0.0 <= summary["false_alarm_rate"] <= 1.0
    assert (tmp_path / "drift_results.csv").exists()
    assert (tmp_path / "drift_trajectory_sample.csv").exists()


def test_charts_generation_from_temp_results(tmp_path):
    # Run tiny drift + copy minimal synthetic CSVs or run quick 1-env check via existing results if present
    run_drift_benchmark(n_envs=2, seed_start=5100, out_dir=tmp_path)
    charts = generate_all_charts(tmp_path)
    assert any(p.name == "06_drift_detection_and_recovery.svg" and p.exists() for p in charts)
