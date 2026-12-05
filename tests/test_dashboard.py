import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from causal_arena.simulator import make_environment
from dashboard.data_loader import fmt_metric, fmt_pct, load_benchmark_bundle
from dashboard.state import execute_manual_arena_trial
from rootzero.pipeline import run_investigation

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_startup_and_navigation_across_all_pages():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception
    assert any("ROOTZERO" in t.value for t in at.title)

    page_names = [
        "Overview",
        "Causal Arena",
        "Causal Investigation Lab",
        "Intervention Studio",
        "Continuous Causal Drift Lab",
        "Scientific Benchmark",
        "Evidence Ledger",
    ]
    for pname in page_names:
        at.sidebar.radio[0].set_value(pname).run()
        assert not at.exception, f"Exception on page {pname}: {at.exception}"


def test_causal_arena_twin_equality_execution_reset_and_isolation():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("Causal Arena").run()
    assert not at.exception

    # Exact observational equality before investigation, truth masked
    obs = at.session_state["arena_observations"]
    assert np.array_equal(obs["A"].telemetry, obs["B"].telemetry)
    assert obs["A"].events == obs["B"].events
    assert at.session_state["arena_truth_revealed"] is False
    assert at.session_state["arena_ledgers"] is None

    # Execute autonomous investigation
    run_btn = [b for b in at.button if "Run Autonomous ROOTZERO Investigation" in b.label][0]
    run_btn.click().run()
    assert not at.exception

    ledgers = at.session_state["arena_ledgers"]
    assert ledgers is not None
    assert "A" in ledgers and "B" in ledgers
    # Ground-truth isolation in ledgers
    for k in ("A", "B"):
        raw = json.dumps(ledgers[k])
        assert "evaluation_only" not in raw and "_weights" not in raw

    # Rerunning without clicking Run does NOT mutate/re-run cached ledgers
    cost_a_before = ledgers["A"]["budget_accounting"]["total_cost"]
    at.run()
    assert at.session_state["arena_ledgers"]["A"]["budget_accounting"]["total_cost"] == cost_a_before

    # Manual intervention via public Environment interface (button click)
    man_btn = [b for b in at.button if "Execute Manual do()" in b.label][0]
    man_btn.click().run()
    assert not at.exception
    assert at.session_state["arena_manual"]["spent"]["A"] > 0.0

    # Navigate to Lab, Studio, and Ledger with populated arena ledgers
    for pname in ("Causal Investigation Lab", "Intervention Studio", "Evidence Ledger"):
        at.sidebar.radio[0].set_value(pname).run()
        assert not at.exception

    # Verify Ledger JSON download button exists on Evidence Ledger page
    dl_buttons = at.get("download_button")
    assert len(dl_buttons) >= 1

    # Reset Arena State clears ledgers and truth_revealed
    at.sidebar.radio[0].set_value("Causal Arena").run()
    reset_btn = [b for b in at.button if "Reset Arena State" in b.label][0]
    reset_btn.click().run()
    assert at.session_state["arena_ledgers"] is None
    assert at.session_state["arena_truth_revealed"] is False


def test_prevent_mitigate_abstain_rendering_in_studio():
    # Prepare 3 real/controlled ledgers covering PREVENT, MITIGATE, and ABSTAIN
    env_prev, _, _ = make_environment(7, "twins", active=("workers",))
    ldg_prev = run_investigation(env_prev, target_risk=0.15, enable_mitigation=True, total_cost_budget=25.0, seed=42)

    env_mit, _, _ = make_environment(2, "ordinary", active=("workers",))
    ldg_mit = run_investigation(env_mit, target_risk=0.15, enable_mitigation=True, total_cost_budget=25.0, seed=42)

    env_abs, _, _ = make_environment(5, "ordinary", active=())
    ldg_abs = run_investigation(env_abs, target_risk=0.15, enable_mitigation=True, total_cost_budget=25.0, seed=42)

    for expected_cat, ldg in [("PREVENT", ldg_prev), ("MITIGATE", ldg_mit), ("ABSTAIN", ldg_abs)]:
        assert ldg["optimization"]["decision_category"] == expected_cat
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.session_state["lab_single_ledger"] = ldg
        at.session_state["active_ledger_source"] = "Single Lab Run"
        at.session_state["nav_page"] = "Intervention Studio"
        at.run()
        assert not at.exception
        if expected_cat == "PREVENT":
            assert len(at.success) >= 1
        elif expected_cat == "MITIGATE":
            assert len(at.warning) >= 1
        else:
            assert len(at.error) >= 1


def test_missing_artifacts_null_metrics_and_no_hardcoded_kpis(tmp_path, monkeypatch):
    # 1. Missing directory handled gracefully
    missing = load_benchmark_bundle(tmp_path / "does_not_exist")
    assert missing["summary"] is None
    assert missing["manifest"] is None
    assert fmt_metric(None) == "N/A"
    assert fmt_metric(float("nan")) == "N/A"
    assert fmt_pct(None) == "N/A"

    # Overview renders cleanly when results/ is empty
    import dashboard.pages as pages_mod
    monkeypatch.setattr(pages_mod, "RESULTS_DIR", tmp_path / "empty_results")
    monkeypatch.setattr(pages_mod, "RESULTS_V1_DIR", tmp_path / "empty_v1")
    at_empty = AppTest.from_file(APP_PATH, default_timeout=30)
    at_empty.run()
    assert not at_empty.exception
    assert len(at_empty.info) >= 1

    # 2. Custom sentinel benchmark CSV with NaN/null values proves KPIs are never hardcoded
    sentinel_dir = tmp_path / "sentinel_results"
    sentinel_dir.mkdir()
    (sentinel_dir / "benchmark_manifest.json").write_text(
        json.dumps({"mode": "sentinel", "environment_count": 12, "cluster_count": 10, "total_runtime_sec": 1.5}),
        encoding="utf-8",
    )
    pd.DataFrame([
        {
            "method": "rootzero_active",
            "category": "rootzero_v2",
            "family": "ALL",
            "n_envs": 12,
            "n_clusters": 10,
            "exact_subset_acc_mean": 0.4242,
            "inclusion_f1_mean": 0.555,
            "prevent_success_mean": 0.111,
            "mitigate_success_mean": 0.222,
            "abstained_mean": 0.667,
            "incorrect_rec_mean": float("nan"),
            "actual_risk_reduction_mean": float("nan"),
            "rec_dose_mean": float("nan"),
            "total_cost_mean": 12.34,
            "total_replicas_mean": 200.0,
            "runtime_sec_mean": 0.2,
        }
    ]).to_csv(sentinel_dir / "benchmark_summary.csv", index=False)

    monkeypatch.setattr(pages_mod, "RESULTS_DIR", sentinel_dir)
    at_sent = AppTest.from_file(APP_PATH, default_timeout=30)
    at_sent.run()
    assert not at_sent.exception
    rendered_html = " ".join(m.value for m in at_sent.markdown)
    assert "42.4%" in rendered_html
    assert "N/A" in rendered_html

    # Scientific Benchmark page also handles NaN & missing budget/dose07 files gracefully
    at_sent.sidebar.radio[0].set_value("Scientific Benchmark").run()
    assert not at_sent.exception


def test_drift_lab_live_execution():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["nav_page"] = "Continuous Causal Drift Lab"
    at.run()
    assert not at.exception
    drift_btn = [b for b in at.button if "Run Live Drift Experiment" in b.label][0]
    drift_btn.click().run()
    assert not at.exception
    res = at.session_state["drift_live_result"]
    assert res is not None
    assert len(res["timeline"]) > 0
    assert "evaluator_only" in res
    assert "detection_delay" in res["evaluator_only"]
    assert "false_alarms" in res["evaluator_only"]


def test_benchmark_complete_outcome_accounting_and_undercoverage():
    from dashboard.charts import (
        fig_causal_evidence_graph,
        fig_dose07_scatter_plotly,
        fig_entropy_progression,
        fig_posterior_16,
        fig_v1_v2_decision_stacked,
    )
    from dashboard.data_loader import (
        RESULTS_DIR,
        compute_complete_outcome_accounting,
        compute_dose07_coverage_stats,
        display_method_name,
    )

    bundle = load_benchmark_bundle(RESULTS_DIR)
    df_sum = bundle["summary"]
    df_raw = bundle["raw"]
    df_d07 = bundle["dose07"]
    assert df_sum is not None and not df_sum.empty

    for fam in ("ALL", "ordinary", "twins", "nonlinear", "null_control"):
        acc = compute_complete_outcome_accounting(df_sum, df_raw, family=fam)
        assert not acc.empty
        for _, row in acc.iterrows():
            assert abs(row["total_accounted"] - 1.0) < 1e-6, f"{row['method']} in {fam} accounted={row['total_accounted']}"
            assert row["method_label"] == display_method_name(row["method"])

    acc_all = compute_complete_outcome_accounting(df_sum, df_raw, family="ALL")
    no_abst = acc_all[acc_all["method"] == "ablation_no_abstention"].iloc[0]
    assert abs(no_abst["uncertified_forced"] - 0.28) < 1e-6
    assert abs(no_abst["issued_recommendations"] - 1.0) < 1e-6
    assert abs(no_abst["validated_total"] - 0.59) < 1e-6

    # Partial / incomplete summary without raw must NOT artificially rescale to 100% validated
    partial_sum = pd.DataFrame([
        {
            "method": "rootzero_active",
            "family": "ALL",
            "n_envs": 10,
            "prevent_success_mean": 0.10,
            "mitigate_success_mean": 0.20,
            "abstained_mean": 0.30,
            "incorrect_rec_mean": float("nan"),
            "coverage_mean": 0.70,
        }
    ])
    acc_partial = compute_complete_outcome_accounting(partial_sum, None, family="ALL").iloc[0]
    assert abs(acc_partial["validated_total"] - 0.30) < 1e-6
    assert abs(acc_partial["unclassified"] - 0.40) < 1e-6
    assert abs(acc_partial["total_accounted"] - 1.0) < 1e-6

    # Empirical 7% PI coverage audit
    cov = compute_dose07_coverage_stats(df_d07)
    rz_cov = cov[cov["method"] == "rootzero_active"].iloc[0]
    assert 0.80 <= rz_cov["empirical_ci95_coverage"] < 0.95
    assert rz_cov["undercoverage_pp"] > 4.0

    # Null-safe visualizations never crash
    assert fig_v1_v2_decision_stacked(None, None, "ALL") is not None
    assert fig_dose07_scatter_plotly(pd.DataFrame()) is not None
    assert fig_posterior_16({}) is not None
    assert fig_entropy_progression([]) is not None
    assert fig_causal_evidence_graph({}) is not None


def test_config_change_invalidates_state_and_duplicate_prevention():
    from dashboard.state import reconcile_ledger_accounting, verify_dose_07_live

    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("Causal Arena").run()

    # Run autonomous investigation once
    run_btn = [b for b in at.button if "Run Autonomous ROOTZERO Investigation" in b.label][0]
    run_btn.click().run()
    assert not at.exception
    assert at.session_state["arena_ledgers"] is not None

    # After completion with identical config, Run button is disabled to prevent accidental duplicate execution
    run_btn_after = [b for b in at.button if "Run Autonomous ROOTZERO Investigation" in b.label][0]
    assert run_btn_after.disabled is True

    # Manual sandbox state remains isolated
    man_btn = [b for b in at.button if "Execute Manual do()" in b.label][0]
    man_btn.click().run()
    spent_manual = at.session_state["arena_manual"]["spent"]["A"]
    assert spent_manual > 0.0

    # Budget, batches, and replicas reconcile on Arena System A
    acc_a = reconcile_ledger_accounting(at.session_state["arena_ledgers"]["A"])
    assert acc_a["reconciled"] is True
    assert acc_a["discovery_cost"] <= acc_a["investigation_total_cost"]

    # Studio: run 7% fresh verification once -> recorded separately, locked validation unchanged, duplicate click blocked
    at.sidebar.radio[0].set_value("Intervention Studio").run()
    assert not at.exception
    ldg_a = at.session_state["arena_ledgers"]["A"]
    val_before = list(ldg_a["optimization"]["independent_validation"])
    val_cost_before = ldg_a["budget_accounting"]["validation_cost"]

    v7_btn = [b for b in at.button if "Run Fresh 7% Verification Batch" in b.label][0]
    v7_btn.click().run()
    assert not at.exception
    assert len(at.session_state["arena_ledgers"]["A"]["post_investigation_verification"]) == 1
    assert at.session_state["arena_ledgers"]["A"]["optimization"]["independent_validation"] == val_before
    assert at.session_state["arena_ledgers"]["A"]["budget_accounting"]["validation_cost"] == val_cost_before

    # Duplicate call on same source & knob returns cached verification without adding a second batch
    verify_dose_07_live("Arena System A", ldg_a["optimization"]["independent_validation"][0]["knob"] if val_before else list(ldg_a["dose_response"].keys())[0])
    assert len(at.session_state["arena_ledgers"]["A"]["post_investigation_verification"]) == 1

    # Sync check to Evidence Ledger + downloadable JSON verification
    at.sidebar.radio[0].set_value("Evidence Ledger").run()
    assert not at.exception
    dl = at.get("download_button")
    assert len(dl) >= 1

    # Changing target_risk configuration on Causal Arena invalidates stale autonomous ledgers cleanly
    at.sidebar.radio[0].set_value("Causal Arena").run()
    at.sidebar.number_input[1].set_value(0.10).run()
    assert not at.exception
    assert at.session_state["arena_ledgers"] is None
    assert at.session_state["arena_truth_revealed"] is False
    # Manual sandbox for same seed was preserved unless seed changed or manual reset clicked
    assert at.session_state["arena_manual"]["spent"]["A"] == spent_manual


def test_human_readable_abstention_and_raw_code_preservation():
    from dashboard.data_loader import format_abstention_reason

    env_abs, _, _ = make_environment(5, "ordinary", active=())
    ldg_abs = run_investigation(env_abs, target_risk=0.15, enable_mitigation=True, total_cost_budget=25.0, seed=42)
    raw_codes = ldg_abs["optimization"]["abstention_reasons"]
    assert len(raw_codes) >= 1

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["lab_single_ledger"] = ldg_abs
    at.session_state["active_ledger_source"] = "Single Lab Run"
    at.session_state["nav_page"] = "Intervention Studio"
    at.run()
    assert not at.exception
    err_text = " ".join(e.value for e in at.error)
    assert format_abstention_reason(raw_codes[0]) in err_text
    assert ldg_abs["optimization"]["abstention_reasons"] == raw_codes

    # Check Evidence Ledger syncs to Single Lab Run and exposes raw codes cleanly in JSON
    at.sidebar.radio[0].set_value("Evidence Ledger").run()
    assert not at.exception
    assert at.session_state["active_ledger_source"] == "Single Lab Run"
    assert len(at.get("download_button")) >= 1
