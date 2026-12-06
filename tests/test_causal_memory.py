import json
from pathlib import Path
import time
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from causal_arena.simulator import make_environment, make_twin_pair
from rootzero.bayes import BayesianInvestigator
from rootzero.contracts import COSTS, KNOBS, MAX_DOSE, SLO_MS, Trial
from rootzero.memory import (
    CAUSAL_MODEL_VERSION,
    MEMORY_SCHEMA_VERSION,
    CausalMemoryStore,
    RetrievalPolicy,
    extract_telemetry_context,
)
from rootzero.pipeline import run_investigation

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def test_persistence_across_restarts_and_deduplication(tmp_path):
    db_file = tmp_path / "persistent_causal_mem.sqlite"
    store_1 = CausalMemoryStore(db_file)
    env, _, _ = make_environment(8901, "ordinary", active=("cache",))
    obs = env.observe()
    ledger = run_investigation(
        env,
        memory_store=store_1,
        enable_memory=False,
        store_results_to_memory=True,
        episode_id="restart_ep_1",
        system_profile="cluster_r1",
        seed=42,
    )
    cnt_first = store_1.count_records()
    assert cnt_first > 0
    assert ledger["memory_reuse"]["persisted_summary"]["inserted_count"] == cnt_first

    # Deduplication on identical store_ledger re-ingestion
    dup_res = store_1.store_ledger(
        ledger,
        obs,
        episode_id="restart_ep_1",
        system_profile="cluster_r1",
    )
    assert dup_res["inserted_count"] == 0
    assert dup_res["deduplicated_count"] == cnt_first
    assert store_1.count_records() == cnt_first

    # Simulate application restart: drop object and open fresh CausalMemoryStore on same SQLite file
    del store_1
    store_2 = CausalMemoryStore(db_file)
    assert store_2.count_records() == cnt_first
    rows = store_2.list_records(limit=50)
    assert all(r["schema_version"] == MEMORY_SCHEMA_VERSION for r in rows)
    assert all(r["model_version"] == CAUSAL_MODEL_VERSION for r in rows)
    assert all(r["episode_id"] == "restart_ep_1" for r in rows)

    removed = store_2.clear()
    assert removed == cnt_first
    assert store_2.count_records() == 0


def test_compatible_retrieval_and_rejection_of_incompatible_evidence(tmp_path):
    store = CausalMemoryStore(tmp_path / "compat.sqlite")
    env, _, _ = make_environment(8902, "ordinary", active=("workers",))
    obs = env.observe()
    ctx = extract_telemetry_context(obs, system_profile="svc_compat")
    now = time.time()

    # 1. Compatible valid record
    good_id, _ = store.store_record(
        episode_id="hist_ok",
        telemetry_context=ctx,
        record_kind="discovery_trial",
        control_id="workers",
        doses={"workers": 0.20},
        n_replicas=24,
        mean_benefit_ms=26.0,
        standard_error_ms=3.5,
        control_mean_latency_ms=ctx["mean_latency_ms"],
        treated_mean_latency_ms=ctx["mean_latency_ms"] - 26.0,
        observed_failure_rate=0.04,
        experimental_cost=1.4,
        validation_status="validated_prevent",
        created_at=now - 60.0,
        provenance={"source_stage": "final_validation"},
    )

    # 2. Incompatible schema version
    store.store_record(
        episode_id="hist_bad_schema",
        telemetry_context=ctx,
        record_kind="discovery_trial",
        control_id="cache",
        doses={"cache": 0.20},
        n_replicas=24,
        mean_benefit_ms=25.0,
        standard_error_ms=3.5,
        control_mean_latency_ms=ctx["mean_latency_ms"],
        treated_mean_latency_ms=ctx["mean_latency_ms"] - 25.0,
        observed_failure_rate=0.05,
        experimental_cost=1.0,
        validation_status="discovery_supported",
        schema_version="0.1-old",
        created_at=now - 60.0,
    )

    # 3. Incompatible measurement units
    store.store_record(
        episode_id="hist_bad_units",
        telemetry_context=ctx,
        record_kind="discovery_trial",
        control_id="logging",
        doses={"logging": 0.20},
        n_replicas=24,
        mean_benefit_ms=25.0,
        standard_error_ms=3.5,
        control_mean_latency_ms=ctx["mean_latency_ms"],
        treated_mean_latency_ms=ctx["mean_latency_ms"] - 25.0,
        observed_failure_rate=0.05,
        experimental_cost=0.7,
        validation_status="discovery_supported",
        units_signature={"slo_ms": 250.0, "max_dose": 0.50, "dose_scale": 0.20},
        created_at=now - 60.0,
    )

    # 4. Incompatible controls/costs
    store.store_record(
        episode_id="hist_bad_costs",
        telemetry_context=ctx,
        record_kind="discovery_trial",
        control_id="database",
        doses={"database": 0.20},
        n_replicas=24,
        mean_benefit_ms=25.0,
        standard_error_ms=3.5,
        control_mean_latency_ms=ctx["mean_latency_ms"],
        treated_mean_latency_ms=ctx["mean_latency_ms"] - 25.0,
        observed_failure_rate=0.05,
        experimental_cost=1.8,
        validation_status="discovery_supported",
        costs=(9.9, 9.9, 9.9, 9.9),
        created_at=now - 60.0,
    )

    # 5. Aged-out stale record (> 30 days)
    store.store_record(
        episode_id="hist_old",
        telemetry_context=ctx,
        record_kind="discovery_trial",
        control_id="cache",
        doses={"cache": 0.20},
        n_replicas=24,
        mean_benefit_ms=25.0,
        standard_error_ms=3.5,
        control_mean_latency_ms=ctx["mean_latency_ms"],
        treated_mean_latency_ms=ctx["mean_latency_ms"] - 25.0,
        observed_failure_rate=0.05,
        experimental_cost=1.0,
        validation_status="discovery_supported",
        created_at=now - 45.0 * 86400.0,
    )

    # 6. Telemetry context mismatch (radically different demand/latency)
    shifted_ctx = dict(ctx)
    shifted_ctx["mean_demand"] = ctx["mean_demand"] + 120.0
    shifted_ctx["mean_latency_ms"] = ctx["mean_latency_ms"] + 180.0
    shifted_ctx["pressure_ratios"] = {"cache": 0.70, "database": 0.10, "workers": 0.10, "logging": 0.10}
    store.store_record(
        episode_id="hist_mismatch_ctx",
        telemetry_context=shifted_ctx,
        record_kind="discovery_trial",
        control_id="cache",
        doses={"cache": 0.20},
        n_replicas=24,
        mean_benefit_ms=25.0,
        standard_error_ms=3.5,
        control_mean_latency_ms=shifted_ctx["mean_latency_ms"],
        treated_mean_latency_ms=shifted_ctx["mean_latency_ms"] - 25.0,
        observed_failure_rate=0.05,
        experimental_cost=1.0,
        validation_status="discovery_supported",
        created_at=now - 60.0,
    )

    ret = store.retrieve(obs, current_episode_id="cur_eval", system_profile="svc_compat", now_ts=now)
    assert ret["accepted_count"] == 1
    assert ret["accepted_records"][0]["evidence_id"] == good_id
    rej = ret["rejected_reasons"]
    assert rej["incompatible_schema_version"] == 1
    assert rej["incompatible_measurement_units"] == 1
    assert rej["incompatible_controls_or_costs"] == 1
    assert rej["expired_age_stale"] == 1
    assert rej["telemetry_context_mismatch"] == 1


def test_anti_double_counting_prior_cap_and_no_truth_leakage(tmp_path):
    store = CausalMemoryStore(tmp_path / "truth_guard.sqlite")
    env, _, _ = make_environment(8903, "ordinary", active=("cache",))
    obs = env.observe()
    ctx = extract_telemetry_context(obs)

    # Refuses hidden ground-truth / evaluator keys
    for bad_key in ("_weights", "family", "truth", "simulator_seed", "evaluation_only"):
        with pytest.raises(ValueError, match="hidden ground-truth"):
            store.store_record(
                episode_id="leak_test",
                telemetry_context=ctx,
                record_kind="discovery_trial",
                control_id="cache",
                doses={"cache": 0.20},
                n_replicas=24,
                mean_benefit_ms=25.0,
                standard_error_ms=3.0,
                control_mean_latency_ms=170.0,
                treated_mean_latency_ms=145.0,
                observed_failure_rate=0.05,
                experimental_cost=1.0,
                validation_status="discovery_supported",
                provenance={bad_key: "forbidden"},
            )

    # Flood store with 25 repeated historical runs backing 'cache' -> prior must STILL stay < 0.90 threshold!
    for rep_i in range(25):
        for k in KNOBS:
            ben = 28.0 if k == "cache" else 0.0
            store.store_record(
                episode_id=f"flood_{rep_i}",
                telemetry_context=ctx,
                record_kind="discovery_trial",
                control_id=k,
                doses={k: 0.20},
                n_replicas=24,
                mean_benefit_ms=ben,
                standard_error_ms=3.0,
                control_mean_latency_ms=170.0,
                treated_mean_latency_ms=170.0 - ben,
                observed_failure_rate=0.03 if k == "cache" else 0.80,
                experimental_cost=COSTS[KNOBS.index(k)],
                validation_status="validated_prevent" if k == "cache" else "discovery_supported",
            )

    inv = BayesianInvestigator(seed=42)
    inv.fit_observational_prior(obs)
    res = inv.apply_memory_prior(obs, store, current_episode_id="fresh_eval")
    assert res["prior_info"]["applied"] is True
    # Strict normalization and probability ceiling below 0.90 (guarantees fresh experiments are never skipped)
    assert np.isclose(np.sum(inv.posterior), 1.0, atol=1e-9)
    assert np.max(inv.posterior) <= RetrievalPolicy().max_prior_probability + 1e-6 < 0.90

    # Consumed evidence IDs cannot be double-counted in a second retrieve call from the same investigator
    ret2 = store.retrieve(obs, current_episode_id="fresh_eval", exclude_evidence_ids=inv._consumed_evidence_ids)
    assert ret2["rejected_reasons"].get("already_consumed_anti_double_count", 0) > 0


def test_twin_contradiction_discounts_memory_and_drift_marks_stale(tmp_path):
    store = CausalMemoryStore(tmp_path / "twins_drift.sqlite")
    (env_a, truth_a, _), (env_b, truth_b, _) = make_twin_pair(8910)
    assert np.array_equal(env_a.observe().telemetry, env_b.observe().telemetry)

    # Investigate Twin A and persist into store
    ledger_a = run_investigation(
        env_a,
        memory_store=store,
        enable_memory=False,
        store_results_to_memory=True,
        episode_id="twin_A_run",
        seed=42,
    )
    assert set(ledger_a["priors_and_posteriors"]["active_hypothesis"]) == set(truth_a.active)

    # Investigate Twin B (identical observations, disjoint causes) WITH Twin A memory active
    ledger_b = run_investigation(
        env_b,
        memory_store=store,
        enable_memory=True,
        store_results_to_memory=False,
        episode_id="twin_B_run",
        seed=42,
    )
    mem_b = ledger_b["memory_reuse"]
    assert mem_b["prior_applied"] is True
    assert mem_b["prior_reverted_on_conflict"] is True
    assert len(mem_b["conflicts_detected"]) >= 1
    assert set(ledger_b["priors_and_posteriors"]["active_hypothesis"]) == set(truth_b.active)
    # Records were marked context_dependent with reduced trust, never deleted from DB
    assert store.count_records(status="context_dependent") > 0

    # Drift test: CUSUM alarm + temper() marks previously applied records as 'stale'
    store_d = CausalMemoryStore(tmp_path / "drift_mem.sqlite")
    e_pre, _, sb_d = make_environment(8912, "drift", active=("cache",))
    obs_d = e_pre.observe()
    ctx_d = extract_telemetry_context(obs_d)
    for k in KNOBS:
        store_d.store_record(
            episode_id="pre_drift_hist",
            telemetry_context=ctx_d,
            record_kind="discovery_trial",
            control_id=k,
            doses={k: 0.20},
            n_replicas=24,
            mean_benefit_ms=26.0 if k == "cache" else 0.0,
            standard_error_ms=3.2,
            control_mean_latency_ms=170.0,
            treated_mean_latency_ms=144.0 if k == "cache" else 170.0,
            observed_failure_rate=0.04 if k == "cache" else 0.80,
            experimental_cost=COSTS[KNOBS.index(k)],
            validation_status="discovery_supported",
        )
    inv_d = BayesianInvestigator(seed=42)
    inv_d.fit_observational_prior(obs_d)
    inv_d.apply_memory_prior(obs_d, store_d, current_episode_id="drift_ep")
    inv_d.temper(factor=0.05)
    assert store_d.count_records(status="stale") == len(KNOBS)


def test_independent_validation_not_bypassed_and_nomem_reproducibility(tmp_path):
    # Even when memory asserts 100% safe PREVENT, a noisy/failing fresh environment MUST fail locked 48-rep validation
    class FailingFreshValidationEnv:
        def __init__(self, seed=0):
            self.rng = np.random.default_rng(seed)

        def observe(self):
            from rootzero.contracts import COLUMNS, Observation
            t = 180
            d = np.full(t, 110.0)
            p = np.column_stack([np.full(t, 110.0)] * 4)
            lat = np.full(t, 195.0)
            tel = np.column_stack([np.arange(t), d, p, lat])
            return Observation(COLUMNS, tel, ())

        def do(self, knob: str, level: float) -> Trial:
            # First discovery call succeeds slightly cleanly to confirm 'cache', subsequent validation fails SLO!
            n = 24
            ctrl = np.full(n, 195.0)
            if knob == "cache" and level >= 0.19:
                # 8/24 failures (~33% failure rate) despite benefit -> fails PREVENT 15% UB cleanly
                trt = np.array([165.0] * 10 + [135.0] * 14) + self.rng.normal(0, 1.0, n)
            else:
                trt = ctrl + self.rng.normal(0, 1.0, n)
            cm = np.ones((n, 6)) * 100.0
            tm = cm.copy()
            return Trial(knob, float(level), COSTS[KNOBS.index(knob)], ctrl, trt, cm, tm)

    store = CausalMemoryStore(tmp_path / "val_guard.sqlite")
    env_mock = FailingFreshValidationEnv(seed=7)
    obs = env_mock.observe()
    ctx = extract_telemetry_context(obs)
    store.store_record(
        episode_id="old_optimistic_prevent",
        telemetry_context=ctx,
        record_kind="validation_outcome",
        control_id="cache",
        doses={"cache": 0.20},
        n_replicas=48,
        mean_benefit_ms=55.0,
        standard_error_ms=2.5,
        control_mean_latency_ms=195.0,
        treated_mean_latency_ms=130.0,
        observed_failure_rate=0.02,
        experimental_cost=2.0,
        validation_status="validated_prevent",
    )
    ledger = run_investigation(
        env_mock,
        memory_store=store,
        enable_memory=True,
        enable_mitigation=False,
        total_cost_budget=25.0,
        seed=42,
    )
    # Never auto-accepts historical validated_prevent without fresh validation!
    assert ledger["intervention_effectiveness"]["decision_category"] != "PREVENT"

    # Reproducibility & clean no-memory fallback check
    e_a, _, _ = make_environment(8920, "ordinary", active=("workers",))
    e_b, _, _ = make_environment(8920, "ordinary", active=("workers",))
    l_a = run_investigation(e_a, enable_memory=False, seed=42)
    l_b = run_investigation(e_b, enable_memory=False, seed=42)
    assert l_a["priors_and_posteriors"] == l_b["priors_and_posteriors"]
    assert l_a["intervention_effectiveness"] == l_b["intervention_effectiveness"]
    assert l_a["budget_accounting"] == l_b["budget_accounting"]


def test_dashboard_renders_causal_memory_sections(tmp_path):
    mem_db = str(tmp_path / "ui_mem.sqlite")
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.session_state["memory_db_path"] = mem_db
    at.session_state["nav_page"] = "Causal Investigation Lab"
    at.run()
    assert not at.exception

    # Enable Persistent Causal Memory and run Lab investigation cleanly
    mem_cb = [c for c in at.checkbox if "Enable Persistent Causal Memory" in c.label][0]
    mem_cb.set_value(True).run()
    assert not at.exception

    run_btn = [b for b in at.button if "Run Lab Investigation" in b.label][0]
    run_btn.click().run()
    assert not at.exception
    ledger = at.session_state["lab_single_ledger"]
    assert ledger is not None
    assert ledger["memory_reuse"]["enabled"] is True

    # Trigger Matched No-Memory Baseline comparison & Clear Knowledge Store cleanly
    cmp_btns = [b for b in at.button if "Compare vs. Matched No-Memory Baseline" in b.label]
    assert len(cmp_btns) == 1
    cmp_btns[0].click().run()
    assert not at.exception
    assert at.session_state["lab_nomem_comparison"] is not None

    # Verify Evidence Ledger page also renders Causal Memory panel without error
    at.sidebar.radio[0].set_value("Evidence Ledger").run()
    assert not at.exception
    clr_btns = [b for b in at.button if "Clear Knowledge Store" in b.label]
    assert len(clr_btns) >= 1
    clr_btns[0].click().run()
    assert not at.exception
    assert CausalMemoryStore(mem_db).count_records() == 0
