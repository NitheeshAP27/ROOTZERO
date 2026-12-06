"""Page renderers for the 7-page ROOTZERO Causal Intelligence Command Centre."""
import json
import numpy as np
import pandas as pd
import streamlit as st

from dashboard.charts import (
    fig_budget_curves_plotly,
    fig_causal_evidence_graph,
    fig_dose07_scatter_plotly,
    fig_dose_response_curves,
    fig_drift_timeline,
    fig_entropy_progression,
    fig_inclusion_bars,
    fig_posterior_16,
    fig_twin_telemetry,
    fig_v1_v2_decision_stacked,
)
from dashboard.data_loader import (
    RESULTS_DIR,
    RESULTS_V1_DIR,
    ROOT_DIR,
    compute_complete_outcome_accounting,
    compute_dose07_coverage_stats,
    display_family_name,
    display_method_name,
    fmt_metric,
    fmt_pct,
    format_abstention_reasons,
    load_benchmark_bundle,
    load_causal_memory_benchmark_bundle,
    safe_read_json,
)
from dashboard.state import (
    clear_causal_memory_store,
    compare_lab_against_nomem_baseline,
    ensure_twin_pair,
    execute_manual_arena_trial,
    invalidate_incompatible_arena_state,
    make_arena_config_key,
    reconcile_ledger_accounting,
    run_autonomous_arena_investigation,
    run_live_drift_experiment,
    run_single_lab_environment,
    verify_dose_07_live,
)
from dashboard.theme import decision_badge_html, render_kpi_card
from rootzero.contracts import KNOBS, MAX_DOSE
from rootzero.memory import DEFAULT_MEMORY_DB_PATH, CausalMemoryStore


def _format_dose_map(doses: dict | None) -> str:
    if not doses:
        return "None"
    return " + ".join(f"{k} @ {float(v):.0%}" for k, v in doses.items())


def _format_rec_action(rec: dict | None) -> str:
    if not rec:
        return "None (Abstained)"
    if rec.get("doses"):
        return _format_dose_map(rec["doses"])
    return f"{rec['knob']} @ {rec['dose_percent']:.0f}%"


def _get_available_ledgers() -> dict[str, dict]:
    out = {}
    ledgers = st.session_state.get("arena_ledgers")
    if ledgers:
        out["Arena System A"] = ledgers["A"]
        out["Arena System B"] = ledgers["B"]
    if st.session_state.get("lab_single_ledger") is not None:
        out["Single Lab Run"] = st.session_state["lab_single_ledger"]
    return out


def _select_active_ledger(key_prefix: str) -> tuple[str | None, dict | None]:
    avail = _get_available_ledgers()
    if not avail:
        return None, None
    keys = list(avail.keys())
    cur = st.session_state.get("active_ledger_source")
    idx = keys.index(cur) if cur in keys else 0
    choice = st.selectbox("Active Investigation Ledger", keys, index=idx, key=f"{key_prefix}_ledger_select")
    st.session_state["active_ledger_source"] = choice
    return choice, avail[choice]


def _render_reconciled_budget_strip(ledger: dict) -> None:
    acc = reconcile_ledger_accounting(ledger)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Discovery Cost",
            f"{acc['discovery_cost']:.2f}",
            f"{acc['discovery_batches']} batches | {acc['discovery_replicas']} replicas",
            "blue",
        )
    with c2:
        render_kpi_card(
            "Dose-Response Cost",
            f"{acc['dose_response_cost']:.2f}",
            f"{acc['dose_response_batches']} batches | {acc['dose_response_replicas']} replicas",
            "amber",
        )
    with c3:
        render_kpi_card(
            "Locked Validation Cost",
            f"{acc['validation_cost']:.2f}",
            f"{acc['validation_batches']} batches | {acc['validation_replicas']} replicas",
            "teal",
        )
    with c4:
        post_note = (
            f"+ {acc['post_hoc_cost']:.2f} post-hoc 7% ({acc['post_hoc_replicas']} rep.)"
            if acc["post_hoc_batches"] > 0
            else f"{acc['investigation_total_batches']} batches | {acc['investigation_total_replicas']} replicas"
        )
        render_kpi_card(
            "Complete Investigation Cost",
            f"{acc['investigation_total_cost']:.2f}",
            post_note,
            "teal" if acc["reconciled"] else "red",
        )


def _render_causal_memory_panel(
    *,
    ledger: dict,
    source: str,
    allow_lab_actions: bool = False,
    lab_seed: int | None = None,
    lab_family: str | None = None,
    lab_budget: float = 25.0,
    lab_joint: bool = True,
    key_prefix: str = "mem",
) -> None:
    """Render compact Causal Memory, reuse accounting, conflict status, and benchmark savings panel."""
    mem = ledger.get("memory_reuse") or {}
    db_path = st.session_state.get("memory_db_path", str(DEFAULT_MEMORY_DB_PATH))
    from pathlib import Path as _Path
    try:
        if db_path != ":memory:" and not _Path(db_path).exists() and not mem.get("enabled"):
            stored_rows = []
            total_stored = 0
            stale_stored = 0
        else:
            store = CausalMemoryStore(db_path)
            stored_rows = store.list_records(limit=100)
            total_stored = store.count_records()
            stale_stored = store.count_records(status="stale") + store.count_records(status="context_dependent")
    except Exception:
        stored_rows = []
        total_stored = 0
        stale_stored = 0

    mem_bench = load_causal_memory_benchmark_bundle()
    bench_sum = mem_bench.get("summary")

    expanded_mem = bool(mem.get("enabled") or mem.get("conflicts_detected"))
    with st.expander("Causal Memory & Experiment Reuse Accounting", expanded=expanded_mem):
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card(
                "Memory Reuse Status",
                "ACTIVE" if mem.get("enabled") else "DISABLED",
                "Prior applied: " + ("Yes" if mem.get("prior_applied") else "No (cold start)"),
                "teal" if mem.get("prior_applied") else "slate",
            )
        with m2:
            render_kpi_card(
                "Retrieved / Accepted",
                f"{int(mem.get('accepted_count', 0))} / {int(mem.get('retrieved_count', 0))}",
                f"Rejected: {int(mem.get('rejected_count', 0))} | Store total: {total_stored}",
                "blue",
            )
        with m3:
            conf_list = mem.get("conflicts_detected", [])
            confirmed_knobs = mem.get("fresh_confirmed_knobs", [])
            conf_str = ", ".join(confirmed_knobs) if confirmed_knobs else "None"
            render_kpi_card(
                "Fresh Confirmation / Conflicts",
                f"{len(confirmed_knobs)} confirmed | {len(conf_list)} conflict",
                f"Confirmed: {conf_str}" if not mem.get("prior_reverted_on_conflict") else "Conflict reverted to fresh Bayes",
                "amber" if conf_list else ("teal" if confirmed_knobs else "slate"),
            )
        with m4:
            # Show matched comparison savings if actually measured, else benchmark savings if file exists, else N/A
            matched = mem.get("matched_baseline_comparison") or (
                st.session_state.get("lab_nomem_comparison") if allow_lab_actions else None
            )
            if matched:
                sav_val = f"{matched['experiments_saved']:+d} exp / {matched['cost_saved']:+.2f} cost"
                sav_sub = f"Matched baseline: {matched['baseline_total_experiments']} vs {matched['memory_total_experiments']} batches"
                sav_acc = "teal" if matched["experiments_saved"] > 0 else "amber"
            elif bench_sum is not None and not bench_sum.empty and "experiments_saved_mean" in bench_sum.columns:
                row_m = bench_sum[(bench_sum["mode"] == "with_memory") & (bench_sum["family"] == "ALL")]
                if not row_m.empty:
                    r0 = row_m.iloc[0]
                    sav_val = f"{fmt_metric(r0.get('experiments_saved_mean'), '{:+.2f}')} exp"
                    sav_sub = f"Benchmarked cost saved: {fmt_metric(r0.get('cost_saved_mean'), '{:+.2f}')} | Acc: {fmt_pct(r0.get('exact_subset_acc_mean'))}"
                    sav_acc = "teal"
                else:
                    sav_val, sav_sub, sav_acc = "N/A", "Run benchmark or matched check", "slate"
            else:
                sav_val, sav_sub, sav_acc = "N/A", "Run matched baseline check (no fabricated savings)", "slate"
            render_kpi_card("Measured Experiment Savings", sav_val, sav_sub, sav_acc)

        if mem.get("conflicts_detected"):
            st.warning(
                "Stale or Contradictory Historical Evidence Detected: Fresh confirmatory observations disagreed with "
                "retrieved memory, so historical pseudo-statistics were reverted and affected records downweighted for auditing."
            )
            st.dataframe(pd.DataFrame(mem["conflicts_detected"]), width="stretch", hide_index=True)

        if mem.get("rejected_reasons"):
            st.caption(f"Compatibility Rejection Breakdown: `{mem['rejected_reasons']}`")

        # Interactive Lab controls to compare against matched baseline or disable/clear memory
        b_col1, b_col2, b_col3 = st.columns([1.4, 1.0, 1.0])
        if allow_lab_actions and lab_seed is not None and lab_family is not None:
            if b_col1.button(
                "Compare vs. Matched No-Memory Baseline",
                key=f"{key_prefix}_cmp_nomem",
                width="stretch",
            ):
                compare_lab_against_nomem_baseline(
                    lab_seed,
                    lab_family,
                    total_cost_budget=float(lab_budget),
                    enable_joint=bool(lab_joint),
                )
                st.rerun()
        if b_col2.button("Disable Causal Memory", key=f"{key_prefix}_disable_mem", width="stretch"):
            st.session_state["memory_enabled"] = False
            st.session_state["memory_last_notice"] = "Persistent Causal Memory disabled for subsequent runs."
            st.rerun()
        if b_col3.button("Clear Knowledge Store", key=f"{key_prefix}_clear_store", width="stretch"):
            clear_causal_memory_store()
            st.rerun()

        t_acc, t_store, t_bench = st.tabs([
            "Retrieved & Compatibility Log",
            f"SQLite Store ({total_stored} total / {stale_stored} stale)",
            "Benchmarked Savings (results/advanced/causal_memory/)",
        ])
        with t_acc:
            acc_recs = mem.get("accepted_records_summary", [])
            rej_recs = mem.get("rejected_records_summary", [])
            if acc_recs:
                st.markdown("**Accepted Compatible Evidence**")
                st.dataframe(
                    pd.DataFrame([
                        {
                            "ID": r["evidence_id"],
                            "Episode": r["episode_id"],
                            "Control": r["control_id"],
                            "Dose": f"{float(r['dose']):.0%}",
                            "Benefit (ms)": round(float(r["mean_benefit_ms"]), 2),
                            "Similarity": r.get("similarity"),
                            "Trust": r.get("trust_weight"),
                            "Alpha": r.get("discount_alpha"),
                            "Age (s)": r.get("age_sec"),
                            "Status": r.get("status"),
                            "Validation": r.get("validation_status"),
                            "Stage": (r.get("provenance") or {}).get("source_stage", ""),
                        }
                        for r in acc_recs
                    ]),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption("No historical records accepted for this ledger.")
            if rej_recs:
                st.markdown("**Rejected / Filtered Historical Evidence**")
                st.dataframe(pd.DataFrame(rej_recs), width="stretch", hide_index=True)

        with t_store:
            if stored_rows:
                st.dataframe(
                    pd.DataFrame([
                        {
                            "Evidence ID": r["evidence_id"],
                            "Episode": r["episode_id"],
                            "Kind": r["record_kind"],
                            "Control": r["control_id"],
                            "Dose": f"{float(r['dose']):.0%}",
                            "Benefit (ms)": round(float(r["mean_benefit_ms"]), 2),
                            "Fail Rate": f"{float(r['observed_failure_rate']):.1%}",
                            "Cost": r["experimental_cost"],
                            "Validation": r["validation_status"],
                            "Trust": round(float(r["trust_weight"]), 3),
                            "Status": r["status"],
                            "Conflicts": r["conflict_count"],
                            "Reason": r.get("last_status_reason", ""),
                            "Schema/Model": f"{r['schema_version']} / {r['model_version']}",
                        }
                        for r in stored_rows
                    ]),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption("Local SQLite causal memory store is empty.")

        with t_bench:
            if bench_sum is None or bench_sum.empty:
                st.info("No `results/advanced/causal_memory/memory_benchmark_summary.csv` found yet. Run `python -m evaluation.causal_memory_benchmark` to populate benchmarked savings.")
            else:
                st.dataframe(bench_sum, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 1 — OVERVIEW
# ---------------------------------------------------------------------------
def render_overview() -> None:
    st.title("ROOTZERO")
    st.markdown(
        """
        <div class="rz-hero">
            <div class="rz-brand-kicker">Autonomous Causal Digital Twin | SNH-AI-01 CausalTwin</div>
            <div class="rz-hero-headline">Don't just predict failures.<br/>Discover what causes them.</div>
            <div class="rz-hero-tagline">Same symptoms. Different causes. Minimum intervention.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta_l, cta_m, cta_r = st.columns([1.4, 1.0, 1.0])
    if cta_l.button("Launch Causal Arena (Twin Demo)", type="primary", width="stretch"):
        st.session_state["nav_page"] = "Causal Arena"
        st.rerun()
    if cta_m.button("Open Investigation Lab", width="stretch"):
        st.session_state["nav_page"] = "Causal Investigation Lab"
        st.rerun()
    if cta_r.button("Inspect Scientific Benchmark", width="stretch"):
        st.session_state["nav_page"] = "Scientific Benchmark"
        st.rerun()

    st.markdown("#### Closed-Loop Causal Workflow")
    w_cols = st.columns(5)
    workflow = [
        ("1. Observe", "Monitor latency & pressure proxies without trusting observational correlation."),
        ("2. Intervene", "Select active do(knob, dose) batches maximizing information gain per cost."),
        ("3. Discover", "Update conjugate Bayes posteriors over all 16 causal control subsets."),
        ("4. Validate", "Learn monotone dose curves and certify PREVENT or MITIGATE on locked replicas."),
        ("5. Adapt", "Track rolling CUSUM residuals and temper stale weights under causal drift."),
    ]
    for col, (w_title, w_desc) in zip(w_cols, workflow):
        with col:
            st.markdown(
                f"""
                <div class="rz-workflow-step">
                    <div class="rz-workflow-title">{w_title}</div>
                    <div class="rz-workflow-desc">{w_desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    bundle = load_benchmark_bundle(RESULTS_DIR)
    df_sum = bundle["summary"]
    df_raw = bundle["raw"]
    manifest = bundle["manifest"]
    df_drift = bundle["drift"]

    st.subheader("Measured Benchmark Performance (Synthetic Evaluation Results)")
    st.caption("All values below are dynamically read from recorded CSV/JSON artifacts in `results/` (never hardcoded).")

    if df_sum is None or df_sum.empty or manifest is None:
        st.info("Benchmark artifacts in `results/` were not found or are empty. Run `evaluation.benchmark` to populate KPIs, or explore live investigations in **Causal Arena**.")
    else:
        rz_all = df_sum[(df_sum["method"] == "rootzero_active") & (df_sum["family"] == "ALL")]
        v1_all = df_sum[(df_sum["method"] == "rootzero_v1") & (df_sum["family"] == "ALL")]
        n_envs = manifest.get("environment_count", "N/A")
        mode_lbl = str(manifest.get("mode", "unknown")).upper()

        c1, c2, c3, c4 = st.columns(4)
        if not rz_all.empty:
            row = rz_all.iloc[0]
            prev_r = row.get("prevent_success_mean")
            mit_r = row.get("mitigate_success_mean")
            inc_r = row.get("incorrect_rec_mean")
            abst_r = row.get("abstained_mean")
            with c1:
                render_kpi_card("Exact Subset Accuracy", fmt_pct(row.get("exact_subset_acc_mean")), f"{n_envs} {mode_lbl} synthetic held-out envs", "teal")
            with c2:
                render_kpi_card("Validated PREVENT Rate", fmt_pct(prev_r), "Certified risk <= 15% (95% exact UB)", "teal")
            with c3:
                render_kpi_card("Validated MITIGATE Rate", fmt_pct(mit_r), "Certified >= 10 pp reduction (95% LCB)", "amber")
            with c4:
                render_kpi_card("Incorrect Recommendations", fmt_pct(inc_r), f"Safe abstention rate: {fmt_pct(abst_r)}", "teal")
        else:
            for col, title in [
                (c1, "Exact Subset Accuracy"),
                (c2, "Validated PREVENT Rate"),
                (c3, "Validated MITIGATE Rate"),
                (c4, "Incorrect Recommendations"),
            ]:
                with col:
                    render_kpi_card(title, "N/A", "rootzero_active row unavailable", "slate")

        if not v1_all.empty and not rz_all.empty:
            v1r, v2r = v1_all.iloc[0], rz_all.iloc[0]
            v1_cov = fmt_pct(v1r.get("coverage_mean"))
            v2_cov = fmt_pct(v2r.get("coverage_mean"))
            v1_prev = fmt_pct(v1r.get("prevent_success_mean"))
            v2_prev = fmt_pct(v2r.get("prevent_success_mean"))
            v2_mit = fmt_pct(v2r.get("mitigate_success_mean"))
            d_acc = df_drift["post_subset_acc"].mean() if (df_drift is not None and not df_drift.empty and "post_subset_acc" in df_drift.columns) else float("nan")
            st.markdown(
                f"""
                <div class="rz-panel">
                    <strong>V1 vs. V2 Paired Coverage on Identical {n_envs} {mode_lbl} Synthetic Environments:</strong>
                    Frozen V1 (PREVENT-only) certified {v1_prev} PREVENT with {v1_cov} total intervention coverage ({fmt_pct(v1r.get("abstained_mean"))} abstention).
                    Revised V2 preserves identical statistical rigor while separating partial relief: certifying {v2_prev} PREVENT plus {v2_mit} MITIGATE
                    ({v2_cov} validated coverage, {fmt_pct(v2r.get("abstained_mean"))} abstention, {fmt_pct(v2r.get("incorrect_rec_mean"))} incorrect).
                    Held-out drift subset recovery: {fmt_pct(d_acc)}.
                </div>
                """,
                unsafe_allow_html=True,
            )

        col_l, col_r = st.columns([1.45, 1.0])
        with col_l:
            st.plotly_chart(fig_v1_v2_decision_stacked(df_sum, df_raw, "ALL"), width="stretch")
        with col_r:
            st.markdown("#### Why Interventions Beat Correlation")
            st.markdown(
                "- **Exact Observational Twins**: System A and System B emit bit-for-bit identical telemetry queues and pressure proxies while masking distinct root causes.\n"
                "- **Bounded Conjugate Discovery**: Evaluates all 16 subsets via 31-point Gauss-Hermite numerical EIG/cost quadrature.\n"
                "- **Minimum Supported Dose**: PAVA isotonic interpolation + stratified bootstrap predicts untested doses (7%) within observed bounds.\n"
                "- **Locked Validation Contract**: Final 48-replica batch is locked pre-test with exact binomial (PREVENT) and paired McNemar-style reduction (MITIGATE) bounds."
            )


# ---------------------------------------------------------------------------
# PAGE 2 — CAUSAL ARENA
# ---------------------------------------------------------------------------
def render_causal_arena() -> None:
    st.title("Causal Arena — Observationally Identical Twins")
    st.markdown('<div class="rz-subtitle">Identical symptoms. Different hidden causes. Discovered live strictly through active intervention.</div>', unsafe_allow_html=True)

    with st.sidebar:
        st.subheader("Arena Configuration")
        seed = st.number_input("Twin Pair Seed", min_value=0, max_value=99999, value=int(st.session_state["arena_seed"]), step=1)
        max_exp = st.slider("Max Discovery Experiments", 2, 12, int(st.session_state["arena_max_experiments"]))
        disc_bud = st.slider("Discovery Cost Budget", 4.0, 20.0, float(st.session_state["arena_discovery_budget"]), 0.5)
        tot_bud = st.slider("Total Cost Budget", 10.0, 40.0, float(st.session_state["arena_total_budget"]), 1.0)
        target_risk = st.number_input("Prevention Target Risk", min_value=0.05, max_value=0.40, value=float(st.session_state["arena_target_risk"]), step=0.01, format="%.2f")
        enable_mit = st.checkbox("Enable MITIGATE (>=10 pp paired reduction)", value=bool(st.session_state["arena_enable_mitigation"]))
        enable_joint = st.checkbox("Enable Joint Multi-Control Search (Pairwise)", value=bool(st.session_state.get("arena_enable_joint", True)))

        st.session_state["arena_seed"] = int(seed)
        st.session_state["arena_max_experiments"] = int(max_exp)
        st.session_state["arena_discovery_budget"] = float(disc_bud)
        st.session_state["arena_total_budget"] = float(tot_bud)
        st.session_state["arena_target_risk"] = float(target_risk)
        st.session_state["arena_enable_mitigation"] = bool(enable_mit)
        st.session_state["arena_enable_joint"] = bool(enable_joint)

    cur_cfg = make_arena_config_key(int(seed), int(max_exp), float(disc_bud), float(tot_bud), float(target_risk), bool(enable_mit), bool(enable_joint))
    ensure_twin_pair(int(seed))
    invalidate_incompatible_arena_state(cur_cfg)

    if st.session_state.get("arena_last_error"):
        st.error(st.session_state["arena_last_error"])
    if st.session_state.get("arena_stale_notice"):
        st.info(st.session_state["arena_stale_notice"])

    obs = st.session_state["arena_observations"]
    if obs is None:
        return
    obs_a, obs_b = obs["A"], obs["B"]

    eq_telemetry = bool(np.array_equal(obs_a.telemetry, obs_b.telemetry))
    eq_events = bool(obs_a.events == obs_b.events)
    mean_lat = float(np.mean(obs_a.telemetry[:, 6]))
    tick_fail = float(np.mean(obs_a.telemetry[:, 6] > 150.0))

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Observational Equality Verification", "EXACT MATCH" if (eq_telemetry and eq_events) else "DIFFERENT", f"{len(obs_a.telemetry)} ticks x {len(obs_a.columns)} features | {len(obs_a.events)} events", "teal" if (eq_telemetry and eq_events) else "red")
    with c2:
        render_kpi_card("Shared Baseline Severity", f"{mean_lat:.1f} ms mean", f"Tick SLO failure (>150 ms): {tick_fail:.1%}", "amber")
    with c3:
        revealed = st.session_state.get("arena_truth_revealed", False)
        ledgers = st.session_state.get("arena_ledgers")
        if revealed and ledgers:
            ta = st.session_state["arena_eval_truth"]["A"].active
            tb = st.session_state["arena_eval_truth"]["B"].active
            render_kpi_card("Evaluator Ground Truth (Post-Hoc)", f"A: {', '.join(ta) or 'None'}", f"B: {', '.join(tb) or 'None'}", "amber")
        else:
            render_kpi_card("Evaluator Ground Truth", "HIDDEN / MASKED", "Engine sees observe() and do() only", "slate")

    # Action bar placed prominently ABOVE baseline telemetry details
    already_ran = ledgers is not None and st.session_state.get("arena_config_key") == cur_cfg
    b_col1, b_col2, b_col3 = st.columns([1.6, 1.0, 0.9])
    run_clicked = b_col1.button(
        "Run Autonomous ROOTZERO Investigation",
        type="primary",
        disabled=already_ran,
        width="stretch",
    )
    if b_col2.button("Reveal Evaluator Ground Truth", disabled=(ledgers is None or st.session_state.get("arena_truth_revealed", False)), width="stretch"):
        st.session_state["arena_truth_revealed"] = True
        st.rerun()
    if b_col3.button("Reset Arena State", width="stretch"):
        ensure_twin_pair(int(seed), force_reset=True)
        st.rerun()

    if run_clicked and not already_ran:
        with st.status("Running autonomous ROOTZERO twin investigations...", expanded=True) as status_box:
            def _progress(_idx: int, _tot: int, msg: str) -> None:
                status_box.write(msg)

            ok = run_autonomous_arena_investigation(
                int(seed),
                max_experiments=int(max_exp),
                discovery_budget=float(disc_bud),
                total_cost_budget=float(tot_bud),
                target_risk=float(target_risk),
                enable_mitigation=bool(enable_mit),
                enable_joint=bool(enable_joint),
                progress_cb=_progress,
            )
            status_box.update(
                label="Autonomous twin investigations complete." if ok else "Autonomous investigation encountered an error.",
                state="complete" if ok else "error",
            )
        st.rerun()

    if ledgers:
        st.subheader("Side-by-Side Twin Investigation Results")
        col_a, col_b = st.columns(2)
        for col, sys_lbl in [(col_a, "A"), (col_b, "B")]:
            ldg = ledgers[sys_lbl]
            pri = ldg["priors_and_posteriors"]
            disc = ldg["discovery"]
            conf = ldg["discovery_confidence"]
            eff_ldg = ldg["intervention_effectiveness"]
            opt = ldg["optimization"]
            bud = ldg["budget_accounting"]
            cat = opt.get("decision_category", "ABSTAIN")
            rec = opt.get("recommended_intervention")
            target_r = float(eff_ldg.get("target_risk", 0.15))
            inferred = ", ".join(pri["active_hypothesis"]) or "Empty ()"
            post_p = float(pri["posterior_probability"])
            conf_badge = decision_badge_html("SUPPORTED" if conf["status"] == "hypothesis_supported" else "UNCERTAIN")
            incl_str = " | ".join(f"{k}: {float(pri['posterior_inclusion'].get(k, 0.0)):.0%}" for k in KNOBS)

            with col:
                st.markdown(
                    f"""
                    <div class="rz-panel">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.4rem;">
                            <strong style="font-size:1.1rem; color:#f8fafc;">System {sys_lbl}</strong>
                            <span>{conf_badge} {decision_badge_html(cat)}</span>
                        </div>
                        <div style="color:#e2e8f0; font-size:0.9rem; line-height:1.5;">
                            <strong>Leading Hypothesis:</strong> <code>{inferred}</code><br/>
                            <strong>Joint Posterior Confidence:</strong> <code>{post_p:.1%}</code> (threshold {conf['posterior_threshold']:.0%})<br/>
                            <strong>Marginal Inclusion:</strong> <span style="color:#94a3b8;">{incl_str}</span><br/>
                            <strong>Discovery Stage:</strong> {disc['experiment_count']} batches, {bud['discovery_replicas']} replicas, cost <code>{bud['discovery_cost']:.2f}</code><br/>
                            <strong>Complete Investigation:</strong> {bud['total_batches']} batches, {bud['total_replicas']} replicas, cost <code>{bud['total_cost']:.2f}</code>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if rec:
                    rec_mode_lbl = "JOINT" if rec.get("mode") == "joint" else "SINGLE"
                    op_cost_txt = f" | Op cost `{rec['weighted_operational_cost']:.1f}`" if "weighted_operational_cost" in rec else ""
                    if cat == "PREVENT":
                        st.success(
                            f"PREVENT Certified ({rec_mode_lbl}): `{_format_rec_action(rec)}`{op_cost_txt} | "
                            f"Validated risk `{rec['validated_failure_rate']:.1%}` (exact 95% UB `{rec['validated_exact_binomial_upper_95']:.1%}` <= `{target_r:.0%}`, `n={rec['final_validation_n']}`)."
                        )
                    else:
                        st.warning(
                            f"MITIGATE Certified ({rec_mode_lbl}): `{_format_rec_action(rec)}`{op_cost_txt} | "
                            f"Paired reduction `{rec['validated_risk_reduction']*100:.1f} pp` (95% LCB `{rec['validated_risk_reduction_lcb_95']*100:.1f} pp`). "
                            f"Remaining failure risk: `{rec['remaining_failure_risk']:.1%}` (`n={rec['final_validation_n']}`)."
                        )
                else:
                    reasons_hr = format_abstention_reasons(opt.get("abstention_reasons", []))
                    st.info("ABSTAIN: " + (" ".join(reasons_hr) if reasons_hr else "Validation thresholds not satisfied."))

                if st.session_state.get("arena_truth_revealed"):
                    tr_truth = st.session_state["arena_eval_truth"][sys_lbl]
                    match_ok = set(pri["active_hypothesis"]) == set(tr_truth.active)
                    st.caption(f"Evaluator Truth (Post-Hoc Reveal): `{tr_truth.active}` | Exact subset match: `{match_ok}`")

                step_df = pd.DataFrame([
                    {
                        "Step": s["step_index"],
                        "Knob": s["knob"],
                        "Dose": f"{s['dose']:.0%}",
                        "Cost": s["cost"],
                        "Benefit (ms)": round(s["mean_benefit_ms"], 2),
                        "SE (ms)": round(s["standard_error_ms"], 2),
                        "Top IG/Cost": round(max(s["selection_scores"].values()), 4) if s.get("selection_scores") else None,
                        "Max Post.": f"{max(s['posterior_after']):.1%}",
                    }
                    for s in disc["steps"]
                ])
                st.dataframe(step_df, width="stretch", hide_index=True)

    with st.expander("Baseline Telemetry & Event Streams (System A = System B)", expanded=not already_ran):
        st.plotly_chart(fig_twin_telemetry(obs_a, obs_b), width="stretch")
        st.caption(f"Public event stream (identical across System A and System B): {obs_a.events[:4]} ...")

    with st.expander("Manual Intervention Mode (Isolated Manual Twin Sandbox)", expanded=False):
        st.caption("Uses an independent manual environment pair and separate sandbox budget so exploratory clicks never mutate autonomous ledgers.")
        manual = st.session_state.get("arena_manual")
        if manual:
            man_bud = st.slider(
                "Manual Sandbox Cost Budget",
                4.0,
                25.0,
                float(st.session_state.get("arena_manual_budget", 12.0)),
                0.5,
                key="man_budget_slider",
            )
            st.session_state["arena_manual_budget"] = float(man_bud)
            m1, m2, m3, m4 = st.columns([1, 1, 1, 1.2])
            m_sys = m1.selectbox("Target Twin", ["A", "B"], key="man_sys")
            m_knob = m2.selectbox("Control Knob", list(KNOBS), key="man_knob")
            m_dose = m3.slider("Dose Magnitude", 0.0, float(MAX_DOSE), 0.20, 0.05, key="man_dose")
            if m4.button("Execute Manual do()", width="stretch"):
                ok, msg = execute_manual_arena_trial(m_sys, m_knob, m_dose, float(man_bud))
                if ok:
                    st.success(msg)
                else:
                    st.warning(msg)

            inv_m = manual["investigators"][m_sys]
            spent_m = manual["spent"][m_sys]
            top_m, prob_m = inv_m.top()
            st.caption(f"Manual Sandbox System {m_sys} Belief: Leading `{top_m or 'Empty ()'}` (`{prob_m:.1%}`) | Manual Budget Used: `{spent_m:.2f} / {man_bud:.2f}`")
            if inv_m.log:
                st.dataframe(
                    pd.DataFrame([
                        {
                            "Step": e["step_index"],
                            "Knob": e["knob"],
                            "Dose": f"{e['dose']:.0%}",
                            "Benefit (ms)": round(e["mean_benefit_ms"], 2),
                            "Top Post.": f"{max(e['posterior_after']):.1%}",
                        }
                        for e in inv_m.log if "knob" in e
                    ]),
                    width="stretch",
                    hide_index=True,
                )


# ---------------------------------------------------------------------------
# PAGE 3 — CAUSAL INVESTIGATION LAB
# ---------------------------------------------------------------------------
def render_investigation_lab() -> None:
    st.title("Causal Investigation Lab")
    st.markdown('<div class="rz-subtitle">Conjugate Bayesian subset posteriors, marginal inclusions, entropy reduction, and restricted control-to-outcome evidence.</div>', unsafe_allow_html=True)

    if st.session_state.get("lab_last_error"):
        st.error(st.session_state["lab_last_error"])

    with st.expander("Run Single-Environment Investigation (Ordinary / Twins / Nonlinear / Null Control)", expanded=False):
        sc1, sc2, sc3, sc4, sc5 = st.columns([1.1, 0.9, 1.0, 0.9, 1.1])
        s_fam = sc1.selectbox("Generator Family", ["ordinary", "twins", "nonlinear", "null_control"])
        s_seed = sc2.number_input("Seed", min_value=0, max_value=99999, value=19, step=1)
        s_bud = sc3.slider("Total Budget", 10.0, 35.0, 25.0, 1.0, key="lab_bud")
        s_joint = sc4.checkbox("Joint Search", value=True, key="lab_joint")
        mc1, mc2, mc3 = st.columns([1.1, 1.1, 1.2])
        s_mem = mc1.checkbox(
            "Enable Persistent Causal Memory",
            value=bool(st.session_state.get("memory_enabled", False)),
            key="lab_mem_enabled",
        )
        st.session_state["memory_enabled"] = bool(s_mem)
        s_save_mem = mc2.checkbox(
            "Persist Fresh Evidence to Store",
            value=bool(st.session_state.get("memory_store_to_db", True)),
            disabled=not s_mem,
            key="lab_mem_save",
        )
        st.session_state["memory_store_to_db"] = bool(s_save_mem)
        if mc3.button("Clear Knowledge Store", key="lab_clear_mem", width="stretch"):
            clear_causal_memory_store()
            st.rerun()

        if sc5.button("Run Lab Investigation", type="primary", width="stretch"):
            run_single_lab_environment(
                int(s_seed),
                s_fam,
                total_cost_budget=float(s_bud),
                enable_joint=bool(s_joint),
                enable_memory=bool(s_mem),
                store_results_to_memory=bool(s_save_mem),
                force_rerun=True,
            )
            st.rerun()

    if st.session_state.get("memory_last_notice"):
        st.info(st.session_state["memory_last_notice"])

    source, ledger = _select_active_ledger("lab")
    if ledger is None:
        st.info("No active investigation ledger yet. Run an investigation in **Causal Arena** or run a single environment above.")
        return

    pri = ledger["priors_and_posteriors"]
    disc = ledger["discovery"]
    conf = ledger["discovery_confidence"]
    acc = reconcile_ledger_accounting(ledger)

    k1, k2, k3, k4 = st.columns(4)
    leading = ", ".join(pri["active_hypothesis"]) or "Empty ()"
    with k1:
        render_kpi_card("Leading MAP Hypothesis", leading, f"Joint posterior: {pri['posterior_probability']:.1%}", "teal" if conf["status"] == "hypothesis_supported" else "amber")
    with k2:
        render_kpi_card("Discovery Threshold Status", conf["status"].replace("_", " ").upper(), "Separated from intervention validation", "teal" if conf["status"] == "hypothesis_supported" else "amber")
    with k3:
        render_kpi_card(
            "Discovery vs. Complete Cost",
            f"{acc['discovery_cost']:.2f} / {acc['investigation_total_cost']:.2f}",
            f"Discovery: {acc['discovery_batches']}b ({acc['discovery_replicas']}r) | Total: {acc['investigation_total_batches']}b ({acc['investigation_total_replicas']}r)",
            "blue",
        )
    with k4:
        render_kpi_card("Final Posterior Entropy", f"{pri['entropy_final']:.3f} nats", f"Stop: {disc.get('stopping_reason', '')}", "slate")

    c_left, c_right = st.columns([1.15, 1.0])
    with c_left:
        st.plotly_chart(fig_posterior_16(pri), width="stretch")
    with c_right:
        st.plotly_chart(fig_inclusion_bars(pri["posterior_inclusion"], pri.get("prior_inclusion")), width="stretch")

    g_left, g_right = st.columns([1.15, 1.0])
    with g_left:
        st.plotly_chart(fig_causal_evidence_graph(ledger), width="stretch")
        st.caption(
            "Scientific Scope Note: Edges reflect total control-to-outcome intervention effects within permitted doses (`<= 30%`), "
            "not full internal DAG recovery. Solid teal edges require experimental inclusion >= 90%; dashed blue lines denote "
            "observational associations unsupported by intervention."
        )
    with g_right:
        st.plotly_chart(fig_entropy_progression(disc["steps"]), width="stretch")

    st.subheader("Step-by-Step Evidence Summary & Selection Scores")
    if disc["steps"]:
        rows = []
        for s in disc["steps"]:
            sc_str = ", ".join(f"{k}:{v:.3f}" for k, v in s.get("selection_scores", {}).items())
            rows.append({
                "Step": s["step_index"],
                "Action": f"{s['knob']} @ {s['dose']:.0%}",
                "Cost": s["cost"],
                "n": s["n"],
                "Benefit (ms)": round(s["mean_benefit_ms"], 2),
                "SE (ms)": round(s["standard_error_ms"], 2),
                "Treated Fail Rate": f"{s.get('observed_failure_rate', 0.0):.1%}",
                "Entropy After": round(s.get("entropy_after", 0.0), 3),
                "IG / Cost Scores": sc_str,
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.markdown("#### Ledger-Grounded Evidence Summary")
    incl_sorted = sorted(pri["posterior_inclusion"].items(), key=lambda x: -x[1])
    eff_ms = pri.get("expected_effects_ms", {})
    lines = [
        f"- **Observational Baseline**: Mean latency `{ledger['observation_summary'].get('mean_latency_ms', 0.0):.1f} ms`, "
        f"pressure proxies identical = `{ledger['observation_summary'].get('pressures_identical', False)}`.",
        f"- **Leading Subset (`{leading}`)**: Joint posterior `{pri['posterior_probability']:.1%}` "
        f"({'meets' if pri['posterior_probability'] >= conf['posterior_threshold'] else 'below'} {conf['posterior_threshold']:.0%} threshold; `{conf['status']}`).",
        "- **Marginal Causal Inclusions**: " + "; ".join(f"`{k}`: {v:.1%} (E[effect]={eff_ms.get(k, 0.0):+.1f} ms)" for k, v in incl_sorted),
    ]
    st.markdown("\n".join(lines))

    _render_causal_memory_panel(
        ledger=ledger,
        source=source,
        allow_lab_actions=(source == "Single Lab Run"),
        lab_seed=int(st.session_state.get("lab_config_key", (19,))[0]) if st.session_state.get("lab_config_key") else None,
        lab_family=str(st.session_state.get("lab_config_key", (19, "ordinary"))[1]) if st.session_state.get("lab_config_key") else None,
        lab_budget=float(st.session_state.get("lab_config_key", (19, "ordinary", 8, 12.0, 25.0))[4]) if st.session_state.get("lab_config_key") else 25.0,
        lab_joint=bool(st.session_state.get("lab_config_key", (19, "ordinary", 8, 12.0, 25.0, True))[5]) if st.session_state.get("lab_config_key") else True,
        key_prefix="lab",
    )


# ---------------------------------------------------------------------------
# PAGE 4 — INTERVENTION STUDIO
# ---------------------------------------------------------------------------
def render_intervention_studio() -> None:
    st.title("Intervention Studio — Dose-Response & Locked Validation")
    st.markdown('<div class="rz-subtitle">Separating observed probes, predicted dose-response interpolation, and independently locked validation.</div>', unsafe_allow_html=True)

    if st.session_state.get("studio_last_error"):
        st.error(st.session_state["studio_last_error"])

    source, ledger = _select_active_ledger("studio")
    if ledger is None:
        st.info("Run an investigation in **Causal Arena** or **Causal Investigation Lab** to inspect dose-response curves and validation outcomes.")
        return

    _render_reconciled_budget_strip(ledger)

    opt = ledger["optimization"]
    eff = ledger["intervention_effectiveness"]
    cat = opt.get("decision_category", "ABSTAIN")
    rec = opt.get("recommended_intervention")
    val_records = opt.get("independent_validation", [])
    rec_mode = rec.get("mode", "single").upper() if rec else ""
    mode_badge = f" {decision_badge_html(rec_mode)}" if rec_mode else ""

    st.markdown(f"### Decision Outcome {decision_badge_html(cat)}{mode_badge}", unsafe_allow_html=True)
    if cat == "PREVENT" and rec:
        op_txt = f", weighted operational cost `{rec['weighted_operational_cost']:.1f}`" if "weighted_operational_cost" in rec else ""
        st.success(
            f"**PREVENT Certified ({rec_mode})**: Recommend `{_format_rec_action(rec)}` "
            f"— independently validated failure risk is `{rec['validated_failure_rate']:.1%}` "
            f"(one-sided 95% exact binomial UB `{rec['validated_exact_binomial_upper_95']:.1%}` <= `{eff['target_risk']:.0%}`, "
            f"`n={rec['final_validation_n']}` replicas{op_txt}). Claim: `{rec['optimality_claim']}` (not a global optimum proof)."
        )
    elif cat == "MITIGATE" and rec:
        op_txt = f", weighted operational cost `{rec['weighted_operational_cost']:.1f}`" if "weighted_operational_cost" in rec else ""
        st.warning(
            f"**MITIGATE Certified ({rec_mode} — Partial Relief Only; Prevention <= {eff['target_risk']:.0%} Not Met)**: "
            f"Recommend `{_format_rec_action(rec)}` — validated paired absolute risk reduction "
            f"`{rec['validated_risk_reduction']*100:.1f} pp` (95% LCB `{rec['validated_risk_reduction_lcb_95']*100:.1f} pp` >= `{eff['min_mitigation_reduction']*100:.0f} pp`{op_txt}). "
            f"**Remaining failure risk**: `{rec['remaining_failure_risk']:.1%}` (95% exact UB `{rec['remaining_failure_risk_upper_95']:.1%}`, `n={rec['final_validation_n']}`)."
        )
    else:
        reasons_hr = format_abstention_reasons(opt.get("abstention_reasons", []))
        st.error(
            "**ABSTAIN**: Safety and efficacy certification requirements were not met.\n\n"
            + ("\n".join(f"- {r}" for r in reasons_hr) if reasons_hr else "- No permitted control passed locked validation.")
        )

    # Joint vs Single Multi-Control Comparison Panel
    joint_opt = opt.get("joint_optimization")
    if joint_opt and joint_opt.get("enabled"):
        with st.expander("Joint Multi-Control vs. Single-Control Comparison & Interaction Diagnostics", expanded=True):
            s_cand = joint_opt.get("single_candidate_summary")
            j_cand = joint_opt.get("joint_candidate_summary")
            comp_rows = []
            if s_cand:
                comp_rows.append({
                    "Candidate Mode": "Best Single-Control (Pre-Lock)",
                    "Controls & Magnitudes": _format_dose_map(s_cand["doses"]),
                    "Intended Category": s_cand["intended_category"],
                    "Weighted Op. Cost": round(s_cand["weighted_operational_cost"], 2),
                    "Pred. Risk (95% UB)": f"{s_cand['predicted_failure_rate']:.1%} (UB {s_cand['predicted_failure_rate_upper_95']:.1%})",
                    "Pred. Reduction (95% LCB)": f"{s_cand['predicted_risk_reduction']*100:.1f} pp (LCB {s_cand['predicted_risk_reduction_lower_95']*100:.1f} pp)",
                    "Effect Basis": s_cand.get("effect_basis", "single_control_pava"),
                })
            if j_cand:
                comp_rows.append({
                    "Candidate Mode": "Best Joint 2-Control (Pre-Lock)",
                    "Controls & Magnitudes": _format_dose_map(j_cand["doses"]),
                    "Intended Category": j_cand["intended_category"],
                    "Weighted Op. Cost": round(j_cand["weighted_operational_cost"], 2),
                    "Pred. Risk (95% UB)": f"{j_cand['predicted_failure_rate']:.1%} (UB {j_cand['predicted_failure_rate_upper_95']:.1%})",
                    "Pred. Reduction (95% LCB)": f"{j_cand['predicted_risk_reduction']*100:.1f} pp (LCB {j_cand['predicted_risk_reduction_lower_95']*100:.1f} pp)",
                    "Effect Basis": j_cand.get("effect_basis", "additive_latency_decomposition_unverified"),
                })
            if val_records:
                lv = val_records[-1]
                comp_rows.append({
                    "Candidate Mode": f"Locked Validation ({lv.get('mode', 'single').upper()})",
                    "Controls & Magnitudes": _format_dose_map(lv.get("doses")) if lv.get("doses") else f"{lv['knob']} @ {lv['dose_percent']:.0f}%",
                    "Intended Category": lv["intended_category"],
                    "Weighted Op. Cost": round(lv["weighted_operational_cost"], 2) if "weighted_operational_cost" in lv else None,
                    "Pred. Risk (95% UB)": f"{lv['observed_failure_rate']:.1%} (Exact UB {lv['exact_binomial_upper_95']:.1%})",
                    "Pred. Reduction (95% LCB)": f"{lv['paired_risk_reduction']*100:.1f} pp (LCB {lv['paired_risk_reduction_lcb_95']*100:.1f} pp)",
                    "Effect Basis": "Locked 48-replica independent verification" if lv.get("passed_locked_validation") else "Failed locked validation",
                })
            if comp_rows:
                st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)
            else:
                st.caption(f"Joint search status: `{joint_opt.get('status')}` ({joint_opt.get('reason', 'single candidate only')}).")

            j_models = joint_opt.get("joint_models", {})
            if j_models:
                for p_key, jm in j_models.items():
                    st.markdown(
                        f"- **Pair `{p_key}`**: Interaction status `{jm['interaction_type']}` | "
                        f"Calibration factor `{jm['calibration_factor']:.3f}` | "
                        f"Disagreement detected: `{jm['interaction_detected']}`"
                    )
                    cal_probes = jm.get("observed_calibration_probes", [])
                    if cal_probes:
                        cp = cal_probes[-1]
                        st.caption(
                            f"  Pre-lock calibration probe (`{_format_dose_map(cp['doses'])}`, n={cp['n']}, cost={cp['cost']:.2f}): "
                            f"Observed benefit `{cp['observed_mean_benefit_ms']:+.1f} ms` vs Additive pred `{cp['predicted_mean_benefit_ms']:+.1f} ms` "
                            f"(z=`{cp['interaction_z']:+.2f}`) | Observed risk `{cp['observed_failure_rate']:.1%}` vs Pred `{cp['predicted_failure_rate']:.1%}`."
                        )

            # Combined downstream pressure effects if joint validation or joint candidate exists
            ds_joint = (rec.get("downstream_effects") if rec and rec.get("mode") == "joint" else None) or (
                j_cand.get("downstream_effects") if j_cand else None
            )
            if ds_joint:
                ds_rows = [
                    {
                        "Downstream Metric": m_name,
                        "Predicted Reduction": round(float(vals.get("predicted_reduction", 0.0)), 3),
                        "Observed Reduction (Validated)": round(float(vals["mean_reduction"]), 3) if "mean_reduction" in vals else None,
                    }
                    for m_name, vals in ds_joint.items()
                ]
                st.dataframe(pd.DataFrame(ds_rows), width="stretch", hide_index=True)

            st.caption(f"**Search Limitations:** {joint_opt.get('search_limitation', 'Restricted 2-control discrete search.')}")

    # Clear statistical explanation of why promising probes can still fail certification
    with st.expander("Statistical Certification Rules: Why Promising Probes Can Fail Validation or Trigger ABSTAIN", expanded=(cat == "ABSTAIN" or len(val_records) > 0)):
        st.markdown(
            "- **Strict Finite-Sample Certification (`n=48`)**: For `PREVENT <= 15%`, the one-sided 95% exact binomial upper confidence bound requires at most `2 / 48` failures (`4.17%`). A candidate showing `1 / 24` (`4.2%`) or `2 / 24` (`8.3%`) in small exploration probes has upper uncertainty reaching `~20–24%` and can still fail locked `48`-replica confirmation due to sampling noise.\n"
            "- **No Candidate Switching After Locking**: Once a candidate clears pre-lock selection and consumes its independent 48-replica batch, ROOTZERO refuses to re-roll alternative knobs/doses on failure (`Single-Pass Locked Protocol`).\n"
            "- **Conservative Mitigation (`>= 10 pp` LCB)**: Even if baseline latency drops slightly, noisy or marginal shifts whose one-sided 95% paired risk-reduction lower bound falls below `10.0 pp` trigger `ABSTAIN` rather than overclaiming benefit."
        )
        if val_records:
            st.dataframe(
                pd.DataFrame([
                    {
                        "Knob": v["knob"],
                        "Dose": f"{v['dose_percent']:.0f}%",
                        "Intended": v["intended_category"],
                        "Source": "Independently Validated (Locked)",
                        "n": v["n"],
                        "Obs. Risk": f"{v['observed_failure_rate']:.1%}",
                        "95% Exact UB": f"{v['exact_binomial_upper_95']:.1%}",
                        "Paired Red.": f"{v['paired_risk_reduction']*100:.1f} pp",
                        "Red. 95% LCB": f"{v['paired_risk_reduction_lcb_95']*100:.1f} pp",
                        "Certified": v["passed_locked_validation"],
                    }
                    for v in val_records
                ]),
                width="stretch",
                hide_index=True,
            )

    dr_map = ledger.get("dose_response", {})
    if not dr_map:
        st.info("No dose-response curves were fitted for this ledger (for example, empty hypothesis or insufficient budget before probing).")
        return

    knob_choice = st.selectbox("Evaluated Causal Control", list(dr_map.keys()), key="studio_knob")
    dr_report = dr_map[knob_choice]

    fig_r, fig_m = fig_dose_response_curves(
        dr_report,
        val_records,
        target_risk=float(eff.get("target_risk", 0.15)),
        min_mitigation=float(eff.get("min_mitigation_reduction", 0.10)),
    )
    st.plotly_chart(fig_r, width="stretch")
    st.plotly_chart(fig_m, width="stretch")

    # Highlighted 7% Untested-Dose Prediction + Guarded Fresh Verification
    p07 = dr_report.get("prediction_07")
    if p07:
        st.subheader("Untested 7% Intervention Prediction & Fresh Verification")
        check_key = f"{source}:{knob_choice}"
        chk = st.session_state.get("studio_07_checks", {}).get(check_key)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Predicted Failure Risk (7%)", fmt_pct(p07["failure_rate"]), f"95% CI: [{p07['failure_rate_ci_95'][0]:.1%}, {p07['failure_rate_ci_95'][1]:.1%}]", "amber")
        with c2:
            render_kpi_card("Predicted Paired Reduction", f"{p07.get('paired_risk_reduction', 0.0)*100:.1f} pp", f"95% LCB: {p07.get('paired_risk_reduction_lower_95', 0.0)*100:.1f} pp", "blue")
        with c3:
            render_kpi_card("Predicted Mean Latency", f"{p07['mean_latency_ms']:.1f} ms", f"95% CI: [{p07['latency_ci_95'][0]:.1f}, {p07['latency_ci_95'][1]:.1f}] ms", "teal")
        with c4:
            if st.button("Run Fresh 7% Verification Batch", disabled=(chk is not None), width="stretch"):
                verify_dose_07_live(source, knob_choice)
                st.rerun()

        if chk:
            st.info(
                f"Post-Investigation Fresh 7% Verification (`n={chk['n']}`, separate cost `{chk['cost']:.2f}` — locked validation unchanged): "
                f"Observed risk `{chk['observed_risk']:.1%}` vs. Predicted `{chk['predicted_risk']:.1%}` "
                f"(Abs error `{chk['abs_error_risk']*100:.1f} pp`, within 95% CI: `{chk['within_ci']}` | Observed latency `{chk['observed_latency_ms']:.1f} ms`)."
            )

    t1, t2, t3 = st.tabs(["Observed Probe Batches", "Predicted Grid (1% Resolution)", "Locked Validation Records"])
    with t1:
        obs_rows = []
        p_map = {"cache": "cache_pressure", "database": "db_pressure", "workers": "worker_pressure", "logging": "log_pressure"}
        p_col = p_map.get(knob_choice, "cache_pressure")
        for o in dr_report.get("observed_outcomes", []):
            ds = o.get("downstream_effects", {})
            obs_rows.append({
                "Tier": "Observed (Exploration Probe)",
                "Dose (%)": o["dose_percent"],
                "n": o["n"],
                "Cost": o["cost"],
                "Failure Rate": f"{o['failure_rate']:.1%}",
                "Wilson 95% CI": f"[{o['failure_rate_ci_95'][0]:.1%}, {o['failure_rate_ci_95'][1]:.1%}]",
                "Paired Red. (pp)": round(o.get("paired_risk_reduction", 0.0) * 100.0, 1),
                "Mean Latency (ms)": round(o["mean_latency_ms"], 1),
                f"{p_col} Red.": round(ds.get(p_col, {}).get("mean_reduction", 0.0), 2) if ds else 0.0,
            })
        st.dataframe(pd.DataFrame(obs_rows), width="stretch", hide_index=True)

    with t2:
        pred_rows = [
            {
                "Tier": "Predicted (Obs. Grid)" if p["is_observed_dose"] else "Predicted (Interpolated)",
                "Dose (%)": p["dose_percent"],
                "Pred. Risk": f"{p['failure_rate']:.1%}",
                "Bootstrap 95% CI": f"[{p['failure_rate_ci_95'][0]:.1%}, {p['failure_rate_ci_95'][1]:.1%}]",
                "Upper 95% Bound": f"{p['failure_rate_upper_95']:.1%}",
                "Pred. Red. (pp)": round(p.get("paired_risk_reduction", 0.0) * 100.0, 1),
                "Red. 95% LCB (pp)": round(p.get("paired_risk_reduction_lower_95", 0.0) * 100.0, 1),
                "Pred. Latency (ms)": round(p["mean_latency_ms"], 1),
            }
            for p in dr_report.get("predicted_outcomes", [])
        ]
        st.dataframe(pd.DataFrame(pred_rows), width="stretch", hide_index=True)

    with t3:
        if val_records:
            st.dataframe(pd.DataFrame(val_records), width="stretch", hide_index=True)
        else:
            st.caption("No locked independent validation trials were executed for this ledger.")


# ---------------------------------------------------------------------------
# PAGE 5 — CONTINUOUS CAUSAL DRIFT LAB
# ---------------------------------------------------------------------------
def render_drift_lab() -> None:
    st.title("Continuous Causal Drift Lab")
    st.markdown('<div class="rz-subtitle">CUSUM forecast residual monitoring, consistent power-posterior tempering, and post-shift causal recovery.</div>', unsafe_allow_html=True)

    if st.session_state.get("drift_last_error"):
        st.error(st.session_state["drift_last_error"])

    tab_live, tab_bench = st.tabs(["Live Drift Experiment", "Recorded Drift Benchmark (results/drift_results.csv)"])

    with tab_live:
        c1, c2, c3, c4, c5 = st.columns([0.9, 0.9, 0.9, 1.3, 0.8])
        d_seed = c1.number_input("Drift Seed", min_value=0, max_value=99999, value=6000, step=1)
        d_thresh = c2.slider("CUSUM Threshold", 2.5, 7.0, 4.5, 0.25)
        d_factor = c3.slider("Temper Factor", 0.02, 0.50, 0.05, 0.01)
        cur_res = st.session_state.get("drift_live_result")
        cur_key = (int(d_seed), round(float(d_thresh), 4), round(float(d_factor), 4))
        already_drift = cur_res is not None and st.session_state.get("drift_config_key") == cur_key
        if c4.button("Run Live Drift Experiment", type="primary", disabled=already_drift, width="stretch"):
            run_live_drift_experiment(int(d_seed), cusum_threshold=float(d_thresh), temper_factor=float(d_factor))
            st.rerun()
        if c5.button("Reset Drift", width="stretch"):
            st.session_state["drift_live_result"] = None
            st.session_state["drift_config_key"] = None
            st.session_state["drift_last_error"] = None
            st.rerun()

        res = st.session_state.get("drift_live_result")
        if res is None:
            st.info("Click **Run Live Drift Experiment** to execute a real unannounced causal mechanism shift and observe CUSUM detection + posterior tempering.")
        else:
            ev_only = res["evaluator_only"]
            p_opt = res["post_optimization"]
            dec_cat = p_opt.get("decision_category", "ABSTAIN")
            post_status = res.get("post_status", "uncertain")

            # Gracefully report undetected drift or incomplete post-drift recovery
            if not res["alarm_detected"]:
                st.warning("Engine CUSUM Alarm Not Triggered: The rolling residual did not cross the threshold within the monitoring window, so stale pre-drift weights remained untempered.")
            elif p_opt.get("abstained"):
                reasons_hr = format_abstention_reasons(p_opt.get("abstention_reasons", []))
                st.info("Post-Drift Recovery Detected Shift, Intervention Abstained: " + " ".join(reasons_hr))

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card("Pre-Drift Hypothesis", ", ".join(res["pre_hypothesis"]) or "None", f"Pre posterior: {res.get('pre_posterior_prob', 0.0):.1%}", "blue")
            with k2:
                render_kpi_card("Engine CUSUM Alarm", f"Step {res['alarm_step']}" if res["alarm_detected"] else "Not Triggered", f"Total engine alarms: {res.get('total_engine_alarms', 0)} | Temper: {res['temper_factor']}", "amber" if res["alarm_detected"] else "red")
            with k3:
                render_kpi_card("Post-Drift Hypothesis", ", ".join(res["post_hypothesis"]) or "None", f"Joint posterior: {res['post_posterior_prob']:.1%} ({post_status.replace('_', ' ').upper()})", "teal" if post_status == "hypothesis_supported" else "amber")
            with k4:
                rec = p_opt.get("recommended_intervention")
                rec_txt = f"{rec['knob']} @ {rec['dose_percent']:.0f}%" if rec else "Safety Withheld"
                render_kpi_card("Post-Drift Intervention", dec_cat, rec_txt, "teal" if dec_cat == "PREVENT" else ("amber" if dec_cat == "MITIGATE" else "slate"))

            show_eval = st.checkbox("Show Evaluator-Derived Regime Annotations (Post-Hoc Only — Hidden from Engine)", value=False)
            if show_eval:
                delay_txt = f"{ev_only['detection_delay']} steps" if ev_only["detection_delay"] is not None else "Undetected (N/A)"
                st.info(
                    f"**Evaluator-Derived Metrics (Hidden Regime Labels):** Pre-drift truth `{ev_only['pre_truth']}` -> Post-drift truth `{ev_only['post_truth']}` "
                    f"at step `{ev_only['regime_shift_step']}` | Detection delay: `{delay_txt}` | "
                    f"Pre-shift false alarms: `{ev_only['false_alarms']}` | Post-drift exact match: `{ev_only['post_exact_match']}`."
                )

            st.plotly_chart(
                fig_drift_timeline(
                    res["timeline"],
                    res["cusum_threshold"],
                    shift_step=ev_only["regime_shift_step"] if show_eval else None,
                    alarm_step=res["alarm_step"],
                ),
                width="stretch",
            )
            st.dataframe(pd.DataFrame([{k: v for k, v in row.items() if k != "inclusion"} for row in res["timeline"]]), width="stretch", hide_index=True)

    with tab_bench:
        bundle = load_benchmark_bundle(RESULTS_DIR)
        df_dr = bundle["drift"]
        if df_dr is None or df_dr.empty:
            st.info("No `results/drift_results.csv` found.")
        else:
            st.caption("Metrics below combine engine outcomes (`post_decision_category`, `post_abstained`) with evaluator-derived regime shift truth (`detected`, `detection_delay`, `false_alarm`, `post_subset_acc`).")
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                render_kpi_card("Evaluator Detection Rate", fmt_pct(df_dr["detected"].mean()), f"Evaluator false alarms: {fmt_pct(df_dr['false_alarm'].mean())}", "teal")
            with m2:
                render_kpi_card("Evaluator Mean Delay", f"{df_dr['detection_delay'].dropna().mean():.2f} steps", f"Across n={len(df_dr)} drift envs", "amber")
            with m3:
                render_kpi_card("Evaluator Post-Drift Acc.", fmt_pct(df_dr["post_subset_acc"].mean()), f"Mean F1: {fmt_metric(df_dr['post_f1'].mean())}", "teal")
            with m4:
                mit_rate = (df_dr["post_decision_category"] == "MITIGATE").mean() if "post_decision_category" in df_dr.columns else float("nan")
                render_kpi_card("Post-Drift Mitigation", fmt_pct(mit_rate), f"Abstention: {fmt_pct(df_dr['post_abstained'].mean())}", "blue")
            st.dataframe(df_dr, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 6 — SCIENTIFIC BENCHMARK
# ---------------------------------------------------------------------------
def render_scientific_benchmark() -> None:
    st.title("Scientific Benchmark & Ablation Analysis")
    st.markdown('<div class="rz-subtitle">Read-only reporting from archived V1 and fresh V2 synthetic benchmark artifacts with complete outcome accounting.</div>', unsafe_allow_html=True)

    fresh = load_benchmark_bundle(RESULTS_DIR)
    v1_arch = load_benchmark_bundle(RESULTS_V1_DIR)

    st.info(
        "**Benchmark Transparency & Post-Benchmark Disclosure**: "
        "Archived Phase 2 V1 results (`results/v1/`, seeds `1000..4009`) and Fresh Phase 2.5 results (`results/`, seeds `1100..4109`, comparing frozen V1 and revised V2 on identical synthetic environments) are kept separate and unmodified. "
        "A 4-line post-benchmark refinement step-down guard in `rootzero/optimizer.py` (requiring `paired_risk_reduction_lcb_95 >= 0.10` before stepping down pre-lock mitigation candidates) was added after these benchmark artifacts were generated and verified by automated unit tests."
    )

    view_choice = st.radio(
        "Benchmark Artifact Set",
        ["Fresh Phase 2.5 Paired Benchmark (results/)", "Archived Phase 2 V1 Benchmark (results/v1/)"],
        horizontal=True,
    )
    bundle = fresh if "Fresh" in view_choice else v1_arch
    df_sum = bundle["summary"]
    df_raw = bundle["raw"]
    manifest = bundle["manifest"]
    df_bud = bundle["budget_curves"]
    df_d07 = bundle["dose07"]

    if df_sum is None or df_sum.empty:
        st.warning(f"Benchmark summary CSV not found in `{bundle['dir']}`.")
        return

    if manifest:
        st.caption(
            f"Mode: `{manifest.get('mode')}` | Synthetic Environments: `{manifest.get('environment_count')}` | "
            f"Clusters: `{manifest.get('cluster_count')}` | Runtime: `{fmt_metric(manifest.get('total_runtime_sec'), '{:.1f}')}s` | "
            f"Families: `{manifest.get('family_counts')}`"
        )

    fam_opts = ["ALL", "ordinary", "twins", "nonlinear", "null_control"]
    fam_sel = st.selectbox(
        "Filter by Environment Family",
        [f for f in fam_opts if f in set(df_sum["family"])],
        format_func=display_family_name,
        key="bench_fam",
    )

    st.plotly_chart(fig_v1_v2_decision_stacked(df_sum, df_raw, fam_sel), width="stretch")

    acc_df = compute_complete_outcome_accounting(df_sum, df_raw, family=fam_sel)
    if not acc_df.empty:
        with st.expander("Complete Outcome Accounting Audit (Issued Recommendations vs. Validated Success = 100%)", expanded=False):
            st.caption(
                "`Issued Recommendations` measures any non-abstaining output (including uncertified forced recommendations in the no-abstention ablation), "
                "whereas `Validated Total` counts only recommendations verified effective and valid on evaluator replicas."
            )
            fmt_acc = pd.DataFrame([
                {
                    "Method": r["method_label"],
                    "Envs": r["n_envs"],
                    "Issued Recs": fmt_pct(r["issued_recommendations"]),
                    "Validated PREVENT": fmt_pct(r["validated_prevent"]),
                    "Validated MITIGATE": fmt_pct(r["validated_mitigate"]),
                    "Validated Total": fmt_pct(r["validated_total"]),
                    "Forced / Uncertified": fmt_pct(r["uncertified_forced"]),
                    "Incorrect Rec.": fmt_pct(r["incorrect_rec"]),
                    "Abstained": fmt_pct(r["abstained"]),
                    "Unclassified": fmt_pct(r["unclassified"]),
                    "Accounted Total": fmt_pct(r["total_accounted"]),
                }
                for _, r in acc_df.iterrows()
            ])
            st.dataframe(fmt_acc, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(fig_budget_curves_plotly(df_bud), width="stretch")
    with c2:
        st.plotly_chart(fig_dose07_scatter_plotly(df_d07), width="stretch")

    # Empirical 7% Prediction Interval Coverage Audit
    cov_df = compute_dose07_coverage_stats(df_d07)
    if not cov_df.empty:
        rz_cov = cov_df[cov_df["method"] == "rootzero_active"]
        if not rz_cov.empty:
            r0 = rz_cov.iloc[0]
            st.warning(
                f"**Empirical Prediction Interval Undercoverage (Untested 7% Dose):** Across `n={r0['n_predictions']}` causal knob predictions for "
                f"{r0['method_label']}, MAE is `{r0['mae_pp']:.2f} pp` (`RMSE {r0['rmse_pp']:.2f} pp`), and empirical 95% bootstrap interval coverage is "
                f"**`{r0['empirical_ci95_coverage']*100:.1f}%`** (`{r0['undercoverage_pp']:.1f} pp` below nominal `95.0%`) due to finite `n=24` probe-batch bootstrap bounds and PAVA step interpolation."
            )

    st.subheader(f"Method & Ablation Comparison Table ({display_family_name(fam_sel)})")
    sub = df_sum[df_sum["family"] == fam_sel].copy()
    sub["Method"] = sub["method"].map(display_method_name)
    display_cols = [c for c in [
        "Method", "n_envs", "n_clusters",
        "exact_subset_acc_mean", "inclusion_f1_mean",
        "prevent_success_mean", "mitigate_success_mean", "coverage_mean",
        "abstained_mean", "incorrect_rec_mean",
        "actual_risk_reduction_mean", "rec_dose_mean",
        "abs_dose_gap_vs_exhaustive_mean", "abs_dose_gap_vs_oracle_mean",
        "total_cost_mean", "total_replicas_mean", "runtime_sec_mean",
    ] if c in sub.columns]
    st.dataframe(sub[display_cols].round(4), width="stretch", hide_index=True)

    if not sub.empty:
        st.subheader("Honest Baseline Tradeoffs & Limitations")
        rz_r = sub[sub["method"] == "rootzero_active"]
        rnd_r = sub[sub["method"] == "random_selection"]
        exh_r = sub[sub["method"] == "exhaustive_reference"]
        notes = []
        if not rz_r.empty and not rnd_r.empty:
            rz0, rn0 = rz_r.iloc[0], rnd_r.iloc[0]
            notes.append(
                f"- **Random Selection Outperforms ROOTZERO on Some Final Metrics ({display_family_name(fam_sel)})**: "
                f"`{display_method_name('random_selection')}` achieved `{fmt_pct(rn0.get('exact_subset_acc_mean'))}` final subset accuracy "
                f"and `{fmt_pct(rn0.get('mitigate_success_mean', rn0.get('success_all_mean')))}` validated success at cost `{fmt_metric(rn0.get('total_cost_mean'), '{:.2f}')}` "
                f"(vs. `{fmt_pct(rz0.get('exact_subset_acc_mean'))}` subset accuracy and `{fmt_pct(rz0.get('mitigate_success_mean', rz0.get('success_all_mean')))}` validated success "
                f"at cost `{fmt_metric(rz0.get('total_cost_mean'), '{:.2f}')}` for `{display_method_name('rootzero_active')}`), "
                f"reflecting higher total exploration sampling in random policy whereas ROOTZERO reaches higher accuracy earlier in the budget curve."
            )
        if not rz_r.empty and not exh_r.empty and "prevent_success_mean" in sub.columns:
            rz0, ex0 = rz_r.iloc[0], exh_r.iloc[0]
            notes.append(
                f"- **Exhaustive Search Reference ({display_family_name(fam_sel)})**: `{display_method_name('exhaustive_reference')}` achieved "
                f"`{fmt_pct(ex0.get('prevent_success_mean'))}` PREVENT / `{fmt_pct(ex0.get('mitigate_success_mean'))}` MITIGATE "
                f"at higher cost (`{fmt_metric(ex0.get('total_cost_mean'), '{:.2f}')}` vs. `{fmt_metric(rz0.get('total_cost_mean'), '{:.2f}')}`)."
            )
        notes.append("- **Statistical Power Ceiling of Locked 48-Replica Validation**: Certifying `exact_binomial_upper_95 <= 15%` requires `<= 2/48` failures (`4.17%`), keeping `PREVENT` conservative when residual risk sits near 5–15%.")
        notes.append("- **Single-Control Scope**: Combined simultaneous multi-control dose optimization is out of scope for this phase.")
        st.markdown("\n".join(notes))


# ---------------------------------------------------------------------------
# PAGE 7 — EVIDENCE LEDGER
# ---------------------------------------------------------------------------
def render_evidence_ledger() -> None:
    st.title("Evidence Ledger — Complete Audit Trail")
    st.markdown('<div class="rz-subtitle">Full machine-readable JSON audit of priors, active selection scores, dose curves, locked validation, and costs.</div>', unsafe_allow_html=True)

    avail = _get_available_ledgers()
    options = list(avail.keys()) + ["Archived smoke_results.json"]
    cur = st.session_state.get("active_ledger_source")
    idx = options.index(cur) if cur in options else 0
    choice = st.selectbox("Select Ledger Source", options, index=idx, key="ledger_page_src")
    if choice in avail:
        st.session_state["active_ledger_source"] = choice

    if choice == "Archived smoke_results.json":
        smoke = safe_read_json(ROOT_DIR / "smoke_results.json")
        if not smoke:
            st.warning("`smoke_results.json` not found.")
            return
        sys_idx = st.radio("Smoke System", [0, 1], format_func=lambda i: f"System {smoke[i]['system']}", horizontal=True)
        ledger = smoke[sys_idx].get("ledger", smoke[sys_idx].get("investigation", {}))
    else:
        ledger = avail.get(choice)

    if not ledger:
        st.info("No ledger data available. Run an investigation in **Causal Arena** or **Causal Investigation Lab**.")
        return

    eff = ledger.get("intervention_effectiveness", {})
    opt = ledger.get("optimization", {})
    cat = eff.get("decision_category", opt.get("decision_category", "ABSTAIN"))
    rec = eff.get("recommended_intervention")
    reasons_raw = opt.get("abstention_reasons", [])
    reasons_hr = format_abstention_reasons(reasons_raw)

    _render_reconciled_budget_strip(ledger)

    k1, k2, k3 = st.columns([0.8, 1.4, 1.0])
    with k1:
        st.markdown(f"**Decision Category**<br/>{decision_badge_html(cat)}", unsafe_allow_html=True)
        val_n = int(eff.get("final_validation_n", 0))
        val_f = int(eff.get("final_validation_failures", 0))
        st.caption(f"Locked Validation: `n={val_n}`, `failures={val_f}`")
    with k2:
        rec_lbl = _format_rec_action(rec)
        sub_txt = reasons_hr[0] if reasons_hr else "Certified via locked independent validation."
        render_kpi_card("Recommendation Summary", rec_lbl, sub_txt, "teal" if rec else "slate")
    with k3:
        rem_r = eff.get("remaining_failure_risk")
        ub_r = eff.get("remaining_failure_risk_upper_95") or eff.get("exact_binomial_upper_95")
        render_kpi_card("Remaining Risk / 95% UB", f"{fmt_pct(rem_r)} / {fmt_pct(ub_r)}", "Independent post-intervention risk", "amber" if rem_r is not None else "slate")

    if reasons_hr:
        with st.expander("Human-Readable Abstention Explanations (Original Technical Codes Preserved in JSON)", expanded=True):
            for code, msg in zip(reasons_raw, reasons_hr):
                st.markdown(f"- {msg} *(raw code: `{code}`)*")

    st.subheader("Chronological Experiment Timeline")
    tl = ledger.get("timeline", [])
    if tl:
        tl_df = pd.DataFrame([
            {
                "Step": e.get("step_index"),
                "Stage": e.get("stage", ""),
                "Role": e.get("role", ""),
                "Knob": e.get("knob", ""),
                "Dose": f"{float(e['dose']):.0%}" if e.get("dose") is not None else None,
                "Cost": e.get("cost"),
                "n": e.get("n"),
                "Benefit (ms)": round(e["mean_benefit_ms"], 2) if e.get("mean_benefit_ms") is not None else None,
                "Fail Rate": f"{float(e['observed_failure_rate']):.1%}" if e.get("observed_failure_rate") is not None else None,
                "Top Post. Before": f"{max(e['posterior_before']):.1%}" if e.get("posterior_before") else None,
                "Top Post. After": f"{max(e['posterior_after']):.1%}" if e.get("posterior_after") else None,
            }
            for e in tl
        ])
        st.dataframe(tl_df, width="stretch", hide_index=True)

    st.subheader("Locked Independent Validation Evidence")
    vals = opt.get("independent_validation", [])
    if vals:
        st.dataframe(pd.DataFrame(vals), width="stretch", hide_index=True)
    else:
        st.caption("No locked validation trials executed (abstained prior to validation or insufficient budget).")

    post_ver = ledger.get("post_investigation_verification", [])
    if post_ver:
        st.subheader("Post-Investigation 7% Dose Verification Log (Separate from Locked Validation)")
        st.caption("Fresh 7% batches triggered interactively in Intervention Studio are accounted separately and never overwrite locked validation records.")
        st.dataframe(pd.DataFrame(post_ver), width="stretch", hide_index=True)

    _render_causal_memory_panel(ledger=ledger, source=choice, allow_lab_actions=False, key_prefix="ledger")

    ledger_json = json.dumps(ledger, indent=2)
    st.download_button(
        label="Download JSON Evidence Ledger",
        data=ledger_json,
        file_name=f"rootzero_evidence_ledger_{choice.lower().replace(' ', '_')}.json",
        mime="application/json",
        type="primary",
    )

    with st.expander("Raw JSON Evidence Ledger (Preserves Technical Reason Codes)", expanded=False):
        st.json(ledger)
