"""Page renderers for the 7-page ROOTZERO Causal Intelligence Command Centre."""
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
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
    fmt_metric,
    fmt_pct,
    load_benchmark_bundle,
    safe_read_json,
)
from dashboard.state import (
    ensure_twin_pair,
    execute_manual_arena_trial,
    run_autonomous_arena_investigation,
    run_live_drift_experiment,
    run_single_lab_environment,
    verify_dose_07_live,
)
from dashboard.theme import COLORS, PLOTLY_LAYOUT, decision_badge_html, render_kpi_card
from rootzero.contracts import COSTS, KNOBS, MAX_DOSE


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


# ---------------------------------------------------------------------------
# PAGE 1 — OVERVIEW
# ---------------------------------------------------------------------------
def render_overview() -> None:
    st.title("ROOTZERO — The AI That Learns by Intervening")
    st.markdown(
        '<div class="rz-subtitle">Same symptoms. Different causes. Minimum intervention. | SpectoV National Hackathon 2026 (SNH-AI-01 CausalTwin)</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="rz-panel">
            <strong>Problem &amp; Core Principle:</strong> Observationally identical cloud systems can exhibit
            identical telemetry and SLO latency spikes while hiding completely different causal mechanisms.
            ROOTZERO resolves observational equivalence by designing cost-aware active interventions, learning
            nonparametric dose-response curves, and certifying actions under a locked
            <strong>PREVENT / MITIGATE / ABSTAIN</strong> validation protocol.
        </div>
        """,
        unsafe_allow_html=True,
    )

    bundle = load_benchmark_bundle(RESULTS_DIR)
    df_sum = bundle["summary"]
    manifest = bundle["manifest"]
    df_drift = bundle["drift"]

    st.subheader("Measured Benchmark Summary (Synthetic Evaluation)")
    st.caption("All KPIs below are dynamically read from recorded artifacts in results/ (never hardcoded).")

    if df_sum is None or df_sum.empty or manifest is None:
        st.info("Benchmark artifacts in `results/` were not found or are empty. Run `evaluation.benchmark` to populate benchmark KPIs, or explore live investigations in Causal Arena.")
    else:
        rz_all = df_sum[(df_sum["method"] == "rootzero_active") & (df_sum["family"] == "ALL")]
        v1_all = df_sum[(df_sum["method"] == "rootzero_v1") & (df_sum["family"] == "ALL")]
        n_envs = manifest.get("environment_count", "N/A")
        mode_lbl = str(manifest.get("mode", "unknown")).upper()

        c1, c2, c3, c4 = st.columns(4)
        if not rz_all.empty:
            row = rz_all.iloc[0]
            with c1:
                render_kpi_card("Exact Subset Accuracy", fmt_pct(row.get("exact_subset_acc_mean")), f"Across {n_envs} {mode_lbl} held-out envs", "teal")
            with c2:
                prev_r = row.get("prevent_success_mean")
                mit_r = row.get("mitigate_success_mean")
                render_kpi_card("Validated Prevent / Mitigate", f"{fmt_pct(prev_r)} / {fmt_pct(mit_r)}", "Separated certified PREVENT vs MITIGATE", "amber")
            with c3:
                inc_r = row.get("incorrect_rec_mean")
                abst_r = row.get("abstained_mean")
                render_kpi_card("Incorrect Recommendations", fmt_pct(inc_r), f"Abstention rate: {fmt_pct(abst_r)}", "teal")
        else:
            with c1:
                render_kpi_card("Exact Subset Accuracy", "N/A", "rootzero_active row unavailable", "slate")
            with c2:
                render_kpi_card("Validated Prevent / Mitigate", "N/A", "rootzero_active row unavailable", "slate")
            with c3:
                render_kpi_card("Incorrect Recommendations", "N/A", "rootzero_active row unavailable", "slate")

        with c4:
            if df_drift is not None and not df_drift.empty and "post_subset_acc" in df_drift.columns:
                d_acc = df_drift["post_subset_acc"].mean()
                d_del = df_drift["detection_delay"].dropna().mean() if "detection_delay" in df_drift.columns else float("nan")
                render_kpi_card("Drift Recovery Accuracy", fmt_pct(d_acc), f"Mean delay: {fmt_metric(d_del, '{:.2f}')} steps (n={len(df_drift)})", "blue")
            else:
                render_kpi_card("Drift Recovery Accuracy", "N/A", "No drift_results.csv found", "slate")

        col_l, col_r = st.columns([1.4, 1.0])
        with col_l:
            st.plotly_chart(fig_v1_v2_decision_stacked(df_sum, "ALL"), width="stretch")
        with col_r:
            st.markdown("#### Engine Capabilities")
            st.markdown(
                "- **Exact Conjugate Subset Inference**: Evaluates all 16 causal subsets over `{cache, database, workers, logging}`.\n"
                "- **Active EIG / Cost Selection**: Deterministic 31-point Gauss-Hermite numerical quadrature.\n"
                "- **Dose-Response & 7% Prediction**: Monotone PAVA interpolation with episode-level stratified bootstrap CIs.\n"
                "- **PREVENT / MITIGATE / ABSTAIN**: Locked 48-replica validation using one-sided 95% exact binomial (`<=15%`) or paired risk-reduction (`>=10 pp`) bounds.\n"
                "- **Continuous Drift Adaptation**: Rolling CUSUM alarm + consistent marginal-likelihood power-posterior tempering."
            )
            if not v1_all.empty and not rz_all.empty:
                st.caption(
                    f"Paired V1 vs V2 on {n_envs} {mode_lbl} envs: V1 abstained {fmt_pct(v1_all.iloc[0]['abstained_mean'])}; "
                    f"V2 abstains {fmt_pct(rz_all.iloc[0]['abstained_mean'])} while certifying {fmt_pct(rz_all.iloc[0]['mitigate_success_mean'])} MITIGATE."
                )

    st.subheader("Interactive Navigation")
    n1, n2, n3, n4 = st.columns(4)
    if n1.button("Launch Causal Arena", width="stretch", type="primary"):
        st.session_state["nav_page"] = "Causal Arena"
        st.rerun()
    if n2.button("Investigation Lab", width="stretch"):
        st.session_state["nav_page"] = "Causal Investigation Lab"
        st.rerun()
    if n3.button("Intervention Studio", width="stretch"):
        st.session_state["nav_page"] = "Intervention Studio"
        st.rerun()
    if n4.button("Scientific Benchmark", width="stretch"):
        st.session_state["nav_page"] = "Scientific Benchmark"
        st.rerun()


# ---------------------------------------------------------------------------
# PAGE 2 — CAUSAL ARENA
# ---------------------------------------------------------------------------
def render_causal_arena() -> None:
    st.title("Causal Arena — Observationally Identical Twins")
    st.markdown('<div class="rz-subtitle">Identical telemetry. Hidden causal differences. Discovered strictly through controlled intervention.</div>', unsafe_allow_html=True)

    with st.sidebar:
        st.subheader("Arena Configuration")
        seed = st.number_input("Twin Pair Seed", min_value=0, max_value=99999, value=int(st.session_state["arena_seed"]), step=1)
        max_exp = st.slider("Max Discovery Experiments", 2, 12, int(st.session_state["arena_max_experiments"]))
        disc_bud = st.slider("Discovery Cost Budget", 4.0, 20.0, float(st.session_state["arena_discovery_budget"]), 0.5)
        tot_bud = st.slider("Total Cost Budget", 10.0, 40.0, float(st.session_state["arena_total_budget"]), 1.0)
        target_risk = st.number_input("Prevention Target Risk", min_value=0.05, max_value=0.40, value=float(st.session_state["arena_target_risk"]), step=0.01, format="%.2f")
        enable_mit = st.checkbox("Enable MITIGATE (>=10 pp paired reduction)", value=bool(st.session_state["arena_enable_mitigation"]))

        st.session_state["arena_seed"] = int(seed)
        st.session_state["arena_max_experiments"] = int(max_exp)
        st.session_state["arena_discovery_budget"] = float(disc_bud)
        st.session_state["arena_total_budget"] = float(tot_bud)
        st.session_state["arena_target_risk"] = float(target_risk)
        st.session_state["arena_enable_mitigation"] = bool(enable_mit)

    ensure_twin_pair(int(seed))
    obs = st.session_state["arena_observations"]
    obs_a, obs_b = obs["A"], obs["B"]

    eq_telemetry = bool(np.array_equal(obs_a.telemetry, obs_b.telemetry))
    eq_events = bool(obs_a.events == obs_b.events)

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Observational Telemetry Equality", "EXACT MATCH" if eq_telemetry else "DIFFERENT", f"{len(obs_a.telemetry)} ticks x {len(obs_a.columns)} features", "teal" if eq_telemetry else "red")
    with c2:
        render_kpi_card("Public Event Stream Equality", "EXACT MATCH" if eq_events else "DIFFERENT", f"{len(obs_a.events)} workload events", "teal" if eq_events else "red")
    with c3:
        revealed = st.session_state.get("arena_truth_revealed", False)
        ledgers = st.session_state.get("arena_ledgers")
        if revealed and ledgers:
            ta = st.session_state["arena_eval_truth"]["A"].active
            tb = st.session_state["arena_eval_truth"]["B"].active
            render_kpi_card("Evaluator Ground Truth (Post-Hoc)", f"A: {', '.join(ta) or 'None'}", f"B: {', '.join(tb) or 'None'}", "amber")
        else:
            render_kpi_card("Hidden Causal Mechanisms", "MASKED", "Engine sees public observe() and do() only", "slate")

    with st.expander("Baseline Telemetry & Event Streams (System A = System B)", expanded=True):
        st.plotly_chart(fig_twin_telemetry(obs_a, obs_b), width="stretch")
        st.caption(f"Event streams (identical): {obs_a.events[:4]} ...")

    b_col1, b_col2, b_col3 = st.columns([1.4, 1.0, 1.0])
    if b_col1.button("Run Autonomous ROOTZERO Investigation", type="primary", width="stretch"):
        run_autonomous_arena_investigation(
            int(seed),
            max_experiments=int(max_exp),
            discovery_budget=float(disc_bud),
            total_cost_budget=float(tot_bud),
            target_risk=float(target_risk),
            enable_mitigation=bool(enable_mit),
        )
        st.rerun()

    ledgers = st.session_state.get("arena_ledgers")
    if b_col2.button("Reveal Evaluator Ground Truth", disabled=(ledgers is None), width="stretch"):
        st.session_state["arena_truth_revealed"] = True
        st.rerun()

    if b_col3.button("Reset Arena State", width="stretch"):
        ensure_twin_pair(int(seed), force_reset=True)
        st.rerun()

    if ledgers:
        st.subheader("Autonomous Investigation Results: System A vs. System B")
        col_a, col_b = st.columns(2)
        for col, sys_lbl in [(col_a, "A"), (col_b, "B")]:
            ldg = ledgers[sys_lbl]
            pri = ldg["priors_and_posteriors"]
            disc = ldg["discovery"]
            opt = ldg["optimization"]
            bud = ldg["budget_accounting"]
            cat = opt.get("decision_category", "ABSTAIN")
            rec = opt.get("recommended_intervention")
            with col:
                st.markdown(f"#### System {sys_lbl} {decision_badge_html(cat)}", unsafe_allow_html=True)
                inferred = ", ".join(pri["active_hypothesis"]) or "Empty ()"
                st.markdown(
                    f"- **Leading Hypothesis**: `{inferred}` (Joint posterior: `{pri['posterior_probability']:.3f}` | `{disc['status']}`)\n"
                    f"- **Discovery**: `{disc['experiment_count']}` batches, cost `{bud['discovery_cost']:.2f}` | Total cost: `{bud['total_cost']:.2f}` (`{bud['total_replicas']}` replicas)"
                )
                if rec:
                    if cat == "PREVENT":
                        st.success(f"PREVENT: `{rec['knob']}` @ `{rec['dose_percent']:.0f}%` | Validated risk `{rec['validated_failure_rate']:.3f}` (exact 95% UB `{rec['validated_exact_binomial_upper_95']:.3f}`)")
                    else:
                        st.warning(f"MITIGATE: `{rec['knob']}` @ `{rec['dose_percent']:.0f}%` | Paired reduction `{rec['validated_risk_reduction']*100:.1f} pp` (95% LCB `{rec['validated_risk_reduction_lcb_95']*100:.1f} pp`), remaining risk `{rec['remaining_failure_risk']:.3f}`")
                else:
                    st.info(f"ABSTAIN: {', '.join(opt.get('abstention_reasons', []))}")

                if st.session_state.get("arena_truth_revealed"):
                    tr_truth = st.session_state["arena_eval_truth"][sys_lbl]
                    match_ok = set(pri["active_hypothesis"]) == set(tr_truth.active)
                    st.caption(f"Evaluator Truth (revealed post-hoc): `{tr_truth.active}` | Exact subset match: `{match_ok}`")

                step_df = pd.DataFrame([
                    {
                        "Step": s["step_index"],
                        "Knob": s["knob"],
                        "Dose": s["dose"],
                        "Cost": s["cost"],
                        "Benefit (ms)": round(s["mean_benefit_ms"], 2),
                        "SE (ms)": round(s["standard_error_ms"], 2),
                        "Top Score": round(max(s["selection_scores"].values()), 4) if s.get("selection_scores") else None,
                        "Max Post": round(max(s["posterior_after"]), 3),
                    }
                    for s in disc["steps"]
                ])
                st.dataframe(step_df, width="stretch", hide_index=True)

    with st.expander("Manual Intervention Mode (Public Environment Interface)", expanded=False):
        manual = st.session_state.get("arena_manual")
        if manual:
            m1, m2, m3, m4 = st.columns([1, 1, 1, 1.2])
            m_sys = m1.selectbox("Target Twin", ["A", "B"], key="man_sys")
            m_knob = m2.selectbox("Control Knob", list(KNOBS), key="man_knob")
            m_dose = m3.slider("Dose Magnitude", 0.0, float(MAX_DOSE), 0.20, 0.05, key="man_dose")
            if m4.button("Execute Manual do()", width="stretch"):
                ok, msg = execute_manual_arena_trial(m_sys, m_knob, m_dose, float(disc_bud))
                if ok:
                    st.success(msg)
                else:
                    st.warning(msg)

            inv_m = manual["investigators"][m_sys]
            spent_m = manual["spent"][m_sys]
            top_m, prob_m = inv_m.top()
            st.caption(f"System {m_sys} Manual Belief: Leading `{top_m or 'Empty ()'}` (`p={prob_m:.3f}`), Spent `{spent_m:.2f} / {disc_bud:.2f}`")
            if inv_m.log:
                st.dataframe(pd.DataFrame([
                    {"Step": e["step_index"], "Knob": e["knob"], "Dose": e["dose"], "Benefit (ms)": round(e["mean_benefit_ms"], 2), "Top Post": round(max(e["posterior_after"]), 3)}
                    for e in inv_m.log if "knob" in e
                ]), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 3 — CAUSAL INVESTIGATION LAB
# ---------------------------------------------------------------------------
def render_investigation_lab() -> None:
    st.title("Causal Investigation Lab")
    st.markdown('<div class="rz-subtitle">Bayesian subset posteriors, marginal inclusions, entropy reduction, and restricted causal evidence graph.</div>', unsafe_allow_html=True)

    with st.expander("Run Single-Environment Investigation (Ordinary / Twins / Nonlinear / Null Control)", expanded=False):
        sc1, sc2, sc3, sc4 = st.columns([1.2, 1, 1, 1.2])
        s_fam = sc1.selectbox("Generator Family", ["ordinary", "twins", "nonlinear", "null_control"])
        s_seed = sc2.number_input("Seed", min_value=0, max_value=99999, value=19, step=1)
        s_bud = sc3.slider("Total Budget", 10.0, 35.0, 25.0, 1.0, key="lab_bud")
        if sc4.button("Run Lab Investigation", type="primary", width="stretch"):
            run_single_lab_environment(int(s_seed), s_fam, total_cost_budget=float(s_bud))
            st.rerun()

    source, ledger = _select_active_ledger("lab")
    if ledger is None:
        st.info("No active investigation ledger yet. Run an investigation in **Causal Arena** or run a single environment above.")
        return

    pri = ledger["priors_and_posteriors"]
    disc = ledger["discovery"]
    bud = ledger["budget_accounting"]
    conf = ledger["discovery_confidence"]

    k1, k2, k3, k4 = st.columns(4)
    leading = ", ".join(pri["active_hypothesis"]) or "Empty ()"
    with k1:
        render_kpi_card("Leading MAP Hypothesis", leading, f"Joint posterior: {pri['posterior_probability']:.3f}", "teal" if conf["status"] == "hypothesis_supported" else "amber")
    with k2:
        render_kpi_card("90% Threshold Status", conf["status"].upper(), "Separated from intervention effectiveness", "teal" if conf["status"] == "hypothesis_supported" else "amber")
    with k3:
        render_kpi_card("Batches & Replicas", f"{bud['discovery_batches']} / {bud['discovery_replicas']}", f"Total investigation cost: {bud['discovery_cost']:.2f}", "blue")
    with k4:
        render_kpi_card("Final Entropy", f"{pri['entropy_final']:.3f} nats", f"Stopping: {disc.get('stopping_reason', '')}", "slate")

    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(fig_posterior_16(pri), width="stretch")
    with c_right:
        st.plotly_chart(fig_inclusion_bars(pri["posterior_inclusion"], pri.get("prior_inclusion")), width="stretch")

    g_left, g_right = st.columns([1.15, 1.0])
    with g_left:
        st.plotly_chart(fig_causal_evidence_graph(ledger), width="stretch")
        st.caption(
            "Scientific Scope Note: Edges represent total control-to-outcome intervention effects within permitted doses, "
            "not proof of individual direct internal DAG edges. Leading MAP hypotheses (< 90% joint posterior) remain uncertain."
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
                "Benefit (ms)": round(s["mean_benefit_ms"], 2),
                "SE (ms)": round(s["standard_error_ms"], 2),
                "Treated Fail Rate": round(s.get("observed_failure_rate", 0.0), 3),
                "Entropy After": round(s.get("entropy_after", 0.0), 3),
                "IG / Cost Scores": sc_str,
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    # Human-readable evidence explanation grounded strictly in ledger values
    st.markdown("#### Ledger-Grounded Evidence Explanation")
    incl_sorted = sorted(pri["posterior_inclusion"].items(), key=lambda x: -x[1])
    eff = pri.get("expected_effects_ms", {})
    lines = [
        f"- **Observational Baseline**: Mean latency `{ledger['observation_summary'].get('mean_latency_ms', 0.0):.1f} ms`, "
        f"pressure proxies identical = `{ledger['observation_summary'].get('pressures_identical', False)}`.",
        f"- **Leading Hypothesis (`{leading}`)**: Joint posterior `{pri['posterior_probability']:.3f}` "
        f"({'meets' if pri['posterior_probability'] >= conf['posterior_threshold'] else 'below'} {conf['posterior_threshold']:.0%} threshold; status `{conf['status']}`).",
        "- **Marginal Causal Inclusions**: " + "; ".join(f"`{k}`: P={v:.3f} (E[effect]={eff.get(k, 0.0):+.1f} ms)" for k, v in incl_sorted),
    ]
    st.markdown("\n".join(lines))


# ---------------------------------------------------------------------------
# PAGE 4 — INTERVENTION STUDIO
# ---------------------------------------------------------------------------
def render_intervention_studio() -> None:
    st.title("Intervention Studio — Dose-Response & Locked Validation")
    st.markdown('<div class="rz-subtitle">Observed, predicted, and independently validated intervention curves within supported operational bounds.</div>', unsafe_allow_html=True)

    source, ledger = _select_active_ledger("studio")
    if ledger is None:
        st.info("Run an investigation in **Causal Arena** or **Causal Investigation Lab** to inspect dose-response curves and validation outcomes.")
        return

    opt = ledger["optimization"]
    eff = ledger["intervention_effectiveness"]
    cat = opt.get("decision_category", "ABSTAIN")
    rec = opt.get("recommended_intervention")
    val_records = opt.get("independent_validation", [])

    # Outcome Banner
    st.markdown(f"### Decision Outcome {decision_badge_html(cat)}", unsafe_allow_html=True)
    if cat == "PREVENT" and rec:
        st.success(
            f"**PREVENT Certified**: Recommend `{rec['knob']}` at `{rec['dose_percent']:.0f}%` "
            f"(validated failure risk `{rec['validated_failure_rate']:.3f}`, one-sided 95% exact binomial UB `{rec['validated_exact_binomial_upper_95']:.3f}` <= `{eff['target_risk']:.2f}`, "
            f"`n={rec['final_validation_n']}` independent replicas). Claim: `{rec['optimality_claim']}` (not a global optimum proof)."
        )
    elif cat == "MITIGATE" and rec:
        st.warning(
            f"**MITIGATE Certified (Prevention NOT Achieved)**: Recommend `{rec['knob']}` at `{rec['dose_percent']:.0f}%` — "
            f"validated absolute paired risk reduction `{rec['validated_risk_reduction']*100:.1f} pp` "
            f"(95% LCB `{rec['validated_risk_reduction_lcb_95']*100:.1f} pp >= {eff['min_mitigation_reduction']*100:.0f} pp`). "
            f"Remaining failure risk is `{rec['remaining_failure_risk']:.3f}` (95% exact UB `{rec['remaining_failure_risk_upper_95']:.3f}`), "
            f"`n={rec['final_validation_n']}` independent replicas. Claim: `{rec['optimality_claim']}`."
        )
    else:
        st.error(
            f"**ABSTAIN**: No intervention satisfied locked prevention or mitigation validation. "
            f"Reasons: `{', '.join(opt.get('abstention_reasons', []))}`"
        )

    dr_map = ledger.get("dose_response", {})
    if not dr_map:
        st.info("No dose-response curves were fitted for this ledger (for example, empty hypothesis or insufficient budget before probing).")
        return

    knob_choice = st.selectbox("Evaluated Causal Control", list(dr_map.keys()), key="studio_knob")
    dr_report = dr_map[knob_choice]

    fig_r, fig_m = fig_dose_response_curves(
        dr_report, val_records,
        target_risk=float(eff.get("target_risk", 0.15)),
        min_mitigation=float(eff.get("min_mitigation_reduction", 0.10)),
    )
    st.plotly_chart(fig_r, width="stretch")
    st.plotly_chart(fig_m, width="stretch")

    # Highlighted 7% Untested-Dose Prediction + Live Verification
    p07 = dr_report.get("prediction_07")
    if p07:
        st.subheader("Untested 7% Intervention Prediction & Fresh Verification")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Predicted Failure Risk (7%)", fmt_pct(p07["failure_rate"]), f"95% CI: [{p07['failure_rate_ci_95'][0]:.3f}, {p07['failure_rate_ci_95'][1]:.3f}]", "amber")
        with c2:
            render_kpi_card("Predicted Paired Reduction", f"{p07.get('paired_risk_reduction', 0.0)*100:.1f} pp", f"95% LCB: {p07.get('paired_risk_reduction_lower_95', 0.0)*100:.1f} pp", "blue")
        with c3:
            render_kpi_card("Predicted Mean Latency", f"{p07['mean_latency_ms']:.1f} ms", f"95% CI: [{p07['latency_ci_95'][0]:.1f}, {p07['latency_ci_95'][1]:.1f}] ms", "teal")
        with c4:
            if st.button("Run Fresh 7% Verification Batch", width="stretch"):
                verify_dose_07_live(source, knob_choice)
                st.rerun()

        check_key = f"{source}:{knob_choice}"
        chk = st.session_state.get("studio_07_checks", {}).get(check_key)
        if chk:
            st.info(
                f"Fresh 7% Batch (`n={chk['n']}`, cost `{chk['cost']:.2f}`): Observed risk `{chk['observed_risk']:.3f}` vs Predicted `{chk['predicted_risk']:.3f}` "
                f"(Abs error `{chk['abs_error_risk']:.3f}`, within 95% CI: `{chk['within_ci']}` | Observed latency `{chk['observed_latency_ms']:.1f} ms`)."
            )

    # Observed vs. Predicted & Downstream Pressure Effects
    t1, t2 = st.tabs(["Observed Outcomes & Downstream Pressures", "Predicted Grid (1% Resolution)"])
    with t1:
        obs_rows = []
        for o in dr_report.get("observed_outcomes", []):
            ds = o.get("downstream_effects", {})
            p_map = {"cache": "cache_pressure", "database": "db_pressure", "workers": "worker_pressure", "logging": "log_pressure"}
            p_col = p_map.get(knob_choice, "cache_pressure")
            obs_rows.append({
                "Source": "Observed",
                "Dose (%)": o["dose_percent"],
                "n": o["n"],
                "Cost": o["cost"],
                "Failure Rate": round(o["failure_rate"], 3),
                "Wilson 95% CI": f"[{o['failure_rate_ci_95'][0]:.3f}, {o['failure_rate_ci_95'][1]:.3f}]",
                "Paired Red. (pp)": round(o.get("paired_risk_reduction", 0.0) * 100.0, 1),
                "Mean Latency (ms)": round(o["mean_latency_ms"], 1),
                f"{p_col} Red.": round(ds.get(p_col, {}).get("mean_reduction", 0.0), 2) if ds else 0.0,
            })
        st.dataframe(pd.DataFrame(obs_rows), width="stretch", hide_index=True)

    with t2:
        pred_rows = [
            {
                "Source": "Predicted (Obs. Dose)" if p["is_observed_dose"] else "Predicted (Untested)",
                "Dose (%)": p["dose_percent"],
                "Pred. Risk": round(p["failure_rate"], 3),
                "Risk 95% CI": f"[{p['failure_rate_ci_95'][0]:.3f}, {p['failure_rate_ci_95'][1]:.3f}]",
                "Upper 95% Bound": round(p["failure_rate_upper_95"], 3),
                "Pred. Red. (pp)": round(p.get("paired_risk_reduction", 0.0) * 100.0, 1),
                "Red. 95% LCB (pp)": round(p.get("paired_risk_reduction_lower_95", 0.0) * 100.0, 1),
                "Pred. Latency (ms)": round(p["mean_latency_ms"], 1),
            }
            for p in dr_report.get("predicted_outcomes", [])
        ]
        st.dataframe(pd.DataFrame(pred_rows), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 5 — CONTINUOUS CAUSAL DRIFT LAB
# ---------------------------------------------------------------------------
def render_drift_lab() -> None:
    st.title("Continuous Causal Drift Lab")
    st.markdown('<div class="rz-subtitle">CUSUM residual monitoring, consistent power-posterior tempering, and post-shift causal recovery.</div>', unsafe_allow_html=True)

    tab_live, tab_bench = st.tabs(["Live Drift Experiment", "Recorded Drift Benchmark (results/drift_results.csv)"])

    with tab_live:
        c1, c2, c3, c4 = st.columns([1, 1, 1, 1.3])
        d_seed = c1.number_input("Drift Seed", min_value=0, max_value=99999, value=6000, step=1)
        d_thresh = c2.slider("CUSUM Threshold", 2.5, 7.0, 4.5, 0.25)
        d_factor = c3.slider("Temper Factor", 0.02, 0.50, 0.05, 0.01)
        if c4.button("Run Live Drift Experiment", type="primary", width="stretch"):
            run_live_drift_experiment(int(d_seed), cusum_threshold=float(d_thresh), temper_factor=float(d_factor))
            st.rerun()

        res = st.session_state.get("drift_live_result")
        if res is None:
            st.info("Click **Run Live Drift Experiment** to execute a real unannounced mechanism shift and observe CUSUM detection + tempering.")
        else:
            ev_only = res["evaluator_only"]
            show_eval = st.checkbox("Show Evaluator-Known Regime Annotations (Post-Hoc Only)", value=False)
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card("Pre-Drift Belief", ", ".join(res["pre_hypothesis"]) or "None", f"False alarms: {res['false_alarms']}", "blue")
            with k2:
                render_kpi_card("Engine CUSUM Alarm", f"Step {res['alarm_step']}" if res["alarm_detected"] else "Not Triggered", f"Temper factor: {res['temper_factor']}", "amber" if res["alarm_detected"] else "slate")
            with k3:
                render_kpi_card("Post-Drift Belief", ", ".join(res["post_hypothesis"]) or "None", f"Posterior prob: {res['post_posterior_prob']:.3f}", "teal")
            with k4:
                p_opt = res["post_optimization"]
                render_kpi_card("Post-Drift Decision", p_opt.get("decision_category", "ABSTAIN"), f"Delay: {res['detection_delay'] if res['detection_delay'] is not None else 'N/A'} steps", "teal" if not p_opt.get("abstained") else "slate")

            if show_eval:
                st.caption(
                    f"Evaluator-Only Regime Labels: Pre-drift truth `{ev_only['pre_truth']}` -> Post-drift truth `{ev_only['post_truth']}` "
                    f"(shift occurred unannounced at step `{ev_only['regime_shift_step']}`; engine never observed these labels)."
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
            st.dataframe(pd.DataFrame([
                {k: v for k, v in row.items() if k != "inclusion"}
                for row in res["timeline"]
            ]), width="stretch", hide_index=True)

    with tab_bench:
        bundle = load_benchmark_bundle(RESULTS_DIR)
        df_dr = bundle["drift"]
        if df_dr is None or df_dr.empty:
            st.info("No `results/drift_results.csv` found.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                render_kpi_card("Detection Rate", fmt_pct(df_dr["detected"].mean()), f"False alarms: {fmt_pct(df_dr['false_alarm'].mean())}", "teal")
            with m2:
                render_kpi_card("Mean Detection Delay", f"{df_dr['detection_delay'].dropna().mean():.2f} steps", f"n={len(df_dr)} held-out drift envs", "amber")
            with m3:
                render_kpi_card("Post-Drift Accuracy", fmt_pct(df_dr["post_subset_acc"].mean()), f"Post-drift F1: {fmt_metric(df_dr['post_f1'].mean())}", "teal")
            with m4:
                mit_col = "post_decision_category" if "post_decision_category" in df_dr.columns else None
                mit_rate = (df_dr[mit_col] == "MITIGATE").mean() if mit_col else 0.0
                render_kpi_card("Post-Drift Mitigation", fmt_pct(mit_rate), f"Abstention: {fmt_pct(df_dr['post_abstained'].mean())}", "blue")
            st.dataframe(df_dr, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 6 — SCIENTIFIC BENCHMARK
# ---------------------------------------------------------------------------
def render_scientific_benchmark() -> None:
    st.title("Scientific Benchmark & Ablation Analysis")
    st.markdown('<div class="rz-subtitle">Read-only presentation of archived V1 and fresh V2 benchmark CSV/JSON artifacts.</div>', unsafe_allow_html=True)

    fresh = load_benchmark_bundle(RESULTS_DIR)
    v1_arch = load_benchmark_bundle(RESULTS_V1_DIR)

    st.info(
        "**Benchmark Transparency & Versioning Notice**: "
        "Archived Phase 2 V1 results (`results/v1/`, seeds `1000..4009`) and Fresh Phase 2.5 results (`results/`, seeds `1100..4109`, comparing frozen V1 and revised V2 on identical environments) are displayed separately. "
        "A 4-line post-benchmark refinement step-down guard in `rootzero/optimizer.py` (requiring `paired_risk_reduction_lcb_95 >= 0.10` before stepping down in mitigation pre-lock refinement) was added after the fresh benchmark artifacts were written and verified via all 60 tests."
    )

    view_choice = st.radio(
        "Benchmark Artifact Set",
        ["Fresh Phase 2.5 Paired Benchmark (results/)", "Archived Phase 2 V1 Benchmark (results/v1/)"],
        horizontal=True,
    )
    bundle = fresh if "Fresh" in view_choice else v1_arch
    df_sum = bundle["summary"]
    manifest = bundle["manifest"]
    df_bud = bundle["budget_curves"]
    df_d07 = bundle["dose07"]

    if df_sum is None or df_sum.empty:
        st.warning(f"Benchmark summary CSV not found in `{bundle['dir']}`.")
        return

    if manifest:
        st.caption(
            f"Mode: `{manifest.get('mode')}` | Environments: `{manifest.get('environment_count')}` | "
            f"Clusters: `{manifest.get('cluster_count')}` | Runtime: `{fmt_metric(manifest.get('total_runtime_sec'), '{:.1f}')}s` | "
            f"Families: `{manifest.get('family_counts')}`"
        )

    fam_opts = ["ALL", "ordinary", "twins", "nonlinear", "null_control"]
    fam_sel = st.selectbox("Filter by Environment Family", [f for f in fam_opts if f in set(df_sum["family"])], key="bench_fam")

    st.plotly_chart(fig_v1_v2_decision_stacked(df_sum, fam_sel), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(fig_budget_curves_plotly(df_bud), width="stretch")
    with c2:
        st.plotly_chart(fig_dose07_scatter_plotly(df_d07), width="stretch")

    st.subheader(f"Method & Ablation Table ({fam_sel})")
    sub = df_sum[df_sum["family"] == fam_sel].copy()
    display_cols = [c for c in [
        "method", "category", "n_envs", "n_clusters",
        "exact_subset_acc_mean", "inclusion_f1_mean",
        "prevent_success_mean", "mitigate_success_mean", "success_all_mean",
        "abstained_mean", "incorrect_rec_mean",
        "actual_risk_reduction_mean", "rec_dose_mean",
        "abs_dose_gap_vs_exhaustive_mean", "abs_dose_gap_vs_oracle_mean",
        "total_cost_mean", "total_replicas_mean", "runtime_sec_mean",
    ] if c in sub.columns]
    st.dataframe(sub[display_cols].round(4), width="stretch", hide_index=True)

    if not sub.empty:
        st.subheader("Honest Comparison & Limitations")
        rz_r = sub[sub["method"] == "rootzero_active"]
        rnd_r = sub[sub["method"] == "random_selection"]
        exh_r = sub[sub["method"] == "exhaustive_reference"]
        notes = []
        if not rz_r.empty and not rnd_r.empty and "mitigate_success_mean" in sub.columns:
            rz0, rn0 = rz_r.iloc[0], rnd_r.iloc[0]
            notes.append(
                f"- **Baseline Tradeoffs ({fam_sel})**: `random_selection` achieved `{fmt_metric(rn0.get('exact_subset_acc_mean'))}` subset accuracy "
                f"and `{fmt_metric(rn0.get('mitigate_success_mean'))}` mitigation at cost `{fmt_metric(rn0.get('total_cost_mean'), '{:.2f}')}` "
                f"(vs. `{fmt_metric(rz0.get('exact_subset_acc_mean'))}` / `{fmt_metric(rz0.get('mitigate_success_mean'))}` at cost `{fmt_metric(rz0.get('total_cost_mean'), '{:.2f}')}` for `rootzero_active`)."
            )
        if not rz_r.empty and not exh_r.empty and "prevent_success_mean" in sub.columns:
            rz0, ex0 = rz_r.iloc[0], exh_r.iloc[0]
            notes.append(
                f"- **Exhaustive Reference ({fam_sel})**: `exhaustive_reference` achieved `{fmt_metric(ex0.get('prevent_success_mean'))}` prevent / "
                f"`{fmt_metric(ex0.get('mitigate_success_mean'))}` mitigate at higher experimental cost (`{fmt_metric(ex0.get('total_cost_mean'), '{:.2f}')}` vs. `{fmt_metric(rz0.get('total_cost_mean'), '{:.2f}')}`)."
            )
        notes.append("- **Statistical Power of Locked 48-Replica Validation**: Certifying `exact_binomial_upper_95 <= 0.15` requires `<= 2/48` failures (`4.17%`), limiting `PREVENT` certification when true residual risk lies near the threshold.")
        notes.append("- **Single-Control Scope**: Simultaneous multi-knob dose optimization is not included in this phase.")
        st.markdown("\n".join(notes))


# ---------------------------------------------------------------------------
# PAGE 7 — EVIDENCE LEDGER
# ---------------------------------------------------------------------------
def render_evidence_ledger() -> None:
    st.title("Evidence Ledger — Complete Audit Trail")
    st.markdown('<div class="rz-subtitle">Full machine-readable record of priors, selection scores, observations, predictions, validation, and decisions.</div>', unsafe_allow_html=True)

    avail = _get_available_ledgers()
    options = list(avail.keys()) + ["Archived smoke_results.json"]
    choice = st.selectbox("Select Ledger Source", options, key="ledger_page_src")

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
        st.info("No ledger data available.")
        return

    eff = ledger.get("intervention_effectiveness", {})
    opt = ledger.get("optimization", {})
    bud = ledger.get("budget_accounting", {})
    cat = eff.get("decision_category", opt.get("decision_category", "ABSTAIN"))

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f"**Decision Category**<br/>{decision_badge_html(cat)}", unsafe_allow_html=True)
    with k2:
        rec = eff.get("recommended_intervention")
        rec_lbl = f"{rec['knob']} @ {rec['dose_percent']:.0f}%" if rec else "None (Abstained)"
        render_kpi_card("Recommendation", rec_lbl, f"Abstention reasons: {', '.join(opt.get('abstention_reasons', [])) or 'None'}", "teal" if rec else "slate")
    with k3:
        render_kpi_card("Total Cost / Batches", f"{bud.get('total_cost', 0.0):.2f} / {bud.get('total_batches', 0)}", f"Total replicas: {bud.get('total_replicas', 0)}", "blue")
    with k4:
        render_kpi_card("Locked Validation n", f"{eff.get('final_validation_n', 0)}", f"Failures: {eff.get('final_validation_failures', 0)}", "amber")

    st.subheader("Chronological Experiment Timeline")
    tl = ledger.get("timeline", [])
    if tl:
        tl_df = pd.DataFrame([
            {
                "Step": e.get("step_index"),
                "Stage": e.get("stage", ""),
                "Role": e.get("role", ""),
                "Knob": e.get("knob", ""),
                "Dose": e.get("dose"),
                "Cost": e.get("cost"),
                "n": e.get("n"),
                "Benefit (ms)": round(e["mean_benefit_ms"], 2) if e.get("mean_benefit_ms") is not None else None,
                "Fail Rate": round(e["observed_failure_rate"], 3) if e.get("observed_failure_rate") is not None else None,
                "Top Subset Before": round(max(e["posterior_before"]), 3) if e.get("posterior_before") else None,
                "Top Subset After": round(max(e["posterior_after"]), 3) if e.get("posterior_after") else None,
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

    ledger_json = json.dumps(ledger, indent=2)
    st.download_button(
        label="Download JSON Evidence Ledger",
        data=ledger_json,
        file_name=f"rootzero_evidence_ledger_{choice.lower().replace(' ', '_')}.json",
        mime="application/json",
        type="primary",
    )

    with st.expander("Raw JSON Evidence Ledger", expanded=False):
        st.json(ledger)
