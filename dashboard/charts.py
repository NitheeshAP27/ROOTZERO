"""Interactive Plotly visualizations for ROOTZERO's dark scientific UI."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard.theme import COLORS, PLOTLY_LAYOUT
from rootzero.contracts import KNOBS, SLO_MS


def _apply_layout(fig: go.Figure, title: str = "", height: int = 360) -> go.Figure:
    fig.update_layout(**PLOTLY_LAYOUT, title=dict(text=title, font=dict(size=14, color="#f8fafc")), height=height)
    return fig


def fig_twin_telemetry(obs_a, obs_b) -> go.Figure:
    """Plot System A & System B baseline telemetry confirming exact observational equality."""
    df_a = obs_a.telemetry
    df_b = obs_b.telemetry
    ticks = df_a[:, 0]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
                        subplot_titles=("Baseline Latency (ms) — Identical Across Twins", "Observed Pressure Proxies (Twin A & Twin B Overlaid)"))

    fig.add_trace(go.Scatter(x=ticks, y=df_a[:, 6], name="System A Latency", line=dict(color=COLORS["blue"], width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=ticks, y=df_b[:, 6], name="System B Latency", line=dict(color=COLORS["teal"], width=1.5, dash="dot")), row=1, col=1)
    fig.add_hline(y=SLO_MS, line_dash="dash", line_color=COLORS["red"], annotation_text="SLO 150 ms", row=1, col=1)

    p_cols = ["cache_pressure", "db_pressure", "worker_pressure", "log_pressure"]
    p_colors = [COLORS["teal"], COLORS["amber"], COLORS["blue"], "#a78bfa"]
    for idx, (pname, pcol) in enumerate(zip(p_cols, p_colors)):
        fig.add_trace(go.Scatter(x=ticks, y=df_a[:, 2 + idx], name=f"{pname} (A=B)", line=dict(color=pcol, width=1.4)), row=2, col=1)

    fig.update_yaxes(title_text="Latency (ms)", row=1, col=1, gridcolor="#1e293b")
    fig.update_yaxes(title_text="Pressure", row=2, col=1, gridcolor="#1e293b")
    fig.update_xaxes(title_text="Tick", row=2, col=1, gridcolor="#1e293b")
    return _apply_layout(fig, "", height=440)


def fig_posterior_16(priors_and_post: dict) -> go.Figure:
    labels = [" & ".join(s) if s else "Empty ()" for s in priors_and_post.get("subset_labels", [])]
    prior = priors_and_post.get("prior_probabilities", [])
    post = priors_and_post.get("posterior_probabilities", [])
    if not labels or not post:
        return _apply_layout(go.Figure(), "Posterior Over 16 Causal Subsets (No Data)", height=320)

    order = np.argsort(post)[::-1]
    labels_s = [labels[i] for i in order]
    post_s = [float(post[i]) for i in order]
    prior_s = [float(prior[i]) if i < len(prior) else 0.0 for i in order]

    bar_cols = [COLORS["teal"] if i == 0 and post_s[0] >= 0.90 else (COLORS["amber"] if i == 0 else "#334155") for i in range(len(labels_s))]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels_s, y=post_s, name="Posterior", marker_color=bar_cols))
    fig.add_trace(go.Scatter(x=labels_s, y=prior_s, name="Prior", mode="markers", marker=dict(color=COLORS["blue"], size=7, symbol="diamond")))
    fig.add_hline(y=0.90, line_dash="dash", line_color=COLORS["teal"], annotation_text="90% Support Threshold")
    fig.update_xaxes(tickangle=-35)
    fig.update_yaxes(range=[0, 1.05], title_text="Probability")
    return _apply_layout(fig, "Posterior Distribution Across All 16 Causal Subsets", height=360)


def fig_inclusion_bars(inclusion: dict, prior_inclusion: dict | None = None) -> go.Figure:
    knobs = list(KNOBS)
    post_vals = [float(inclusion.get(k, 0.0)) for k in knobs]
    prior_vals = [float((prior_inclusion or {}).get(k, 0.5)) for k in knobs]
    cols = [COLORS["teal"] if v >= 0.90 else (COLORS["amber"] if v >= 0.25 else "#475569") for v in post_vals]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=knobs, y=post_vals, name="Posterior Inclusion", marker_color=cols, text=[f"{v:.3f}" for v in post_vals], textposition="outside"))
    fig.add_trace(go.Scatter(x=knobs, y=prior_vals, name="Prior Inclusion", mode="markers", marker=dict(color=COLORS["blue"], size=9, symbol="diamond")))
    fig.update_yaxes(range=[0, 1.12], title_text="Marginal Inclusion P(knob in S)")
    return _apply_layout(fig, "Marginal Causal Inclusion Probabilities", height=340)


def fig_entropy_progression(steps: list[dict]) -> go.Figure:
    if not steps:
        return _apply_layout(go.Figure(), "Posterior Entropy Progression (No Discovery Trials)", height=300)
    xs = [0] + [int(s.get("step_index", i + 1)) for i, s in enumerate(steps)]
    hs = [float(steps[0].get("entropy_before", np.log(16)))] + [float(s.get("entropy_after", 0.0)) for s in steps]
    labels = ["Prior"] + [f"{s['knob']} ({s['mean_benefit_ms']:+.1f} ms)" for s in steps]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=hs, mode="lines+markers+text", text=labels, textposition="top center",
                             line=dict(color=COLORS["teal"], width=2.5), marker=dict(size=8, color=COLORS["teal"]), name="Entropy (nats)"))
    fig.update_xaxes(title_text="Discovery Experiment Step", dtick=1)
    fig.update_yaxes(title_text="Posterior Entropy (nats)", rangemode="tozero")
    return _apply_layout(fig, "Bayesian Posterior Entropy Progression", height=330)


def fig_causal_evidence_graph(ledger: dict) -> go.Figure:
    """Interactive restricted causal evidence graph (total control-to-outcome effects only)."""
    priors = ledger.get("priors_and_posteriors", {})
    inclusion = priors.get("posterior_inclusion", {})
    effects = priors.get("expected_effects_ms", {})
    obs_summary = ledger.get("observation_summary", {})
    pressures_identical = bool(obs_summary.get("pressures_identical", False))

    pos = {
        "cache": (0.15, 0.82),
        "database": (0.15, 0.58),
        "workers": (0.15, 0.34),
        "logging": (0.15, 0.10),
        "outcome": (0.82, 0.46),
    }

    fig = go.Figure()
    for k in KNOBS:
        incl = float(inclusion.get(k, 0.0))
        eff = float(effects.get(k, 0.0))
        x0, y0 = pos[k]
        x1, y1 = pos["outcome"]
        if incl >= 0.90 and eff > 1.0:
            col, width, dash, tier = COLORS["teal"], 4.0, "solid", "Supported intervention effect"
        elif incl >= 0.25:
            col, width, dash, tier = COLORS["amber"], 2.4, "dot", "Uncertain hypothesis"
        elif not pressures_identical and float(priors.get("prior_inclusion", {}).get(k, 0.5)) > 0.55:
            col, width, dash, tier = COLORS["slate"], 1.8, "dash", "Observational association only"
        else:
            col, width, dash, tier = "#334155", 1.2, "dot", "Unsupported / inactive"

        fig.add_trace(go.Scatter(
            x=[x0, x1], y=[y0, y1], mode="lines",
            line=dict(color=col, width=width, dash=dash),
            hoverinfo="text",
            text=f"{k} -> SLO Outcome | {tier} | P(incl)={incl:.3f}, E[benefit]={eff:+.1f} ms",
            showlegend=False,
        ))
        mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        fig.add_annotation(x=mx, y=my + 0.03, text=f"P={incl:.2f} | {eff:+.1f} ms", showarrow=False,
                           font=dict(size=10, color=col))

    # Legend dummy traces for evidence tiers
    for lbl, col, dash in [
        ("Experimentally Supported Total Effect (P>=0.90)", COLORS["teal"], "solid"),
        ("Uncertain Hypothesis (0.25<=P<0.90)", COLORS["amber"], "dot"),
        ("Observational Association / Low Support", COLORS["slate"], "dash"),
    ]:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=col, width=3, dash=dash), name=lbl))

    node_x = [pos[k][0] for k in KNOBS] + [pos["outcome"][0]]
    node_y = [pos[k][1] for k in KNOBS] + [pos["outcome"][1]]
    node_txt = [f"Control: {k}" for k in KNOBS] + ["Outcome: Latency & SLO Failure"]
    node_cols = [
        COLORS["teal"] if float(inclusion.get(k, 0.0)) >= 0.90 else (COLORS["amber"] if float(inclusion.get(k, 0.0)) >= 0.25 else "#334155")
        for k in KNOBS
    ] + [COLORS["blue"]]
    fig.add_trace(go.Scatter(
        x=node_x, y=node_y, mode="markers+text", text=node_txt,
        textposition=["middle left"] * 4 + ["middle right"],
        marker=dict(size=22, color=node_cols, line=dict(width=1.5, color="#f8fafc")),
        showlegend=False,
    ))
    fig.update_xaxes(visible=False, range=[-0.12, 1.15])
    fig.update_yaxes(visible=False, range=[-0.05, 1.0])
    return _apply_layout(fig, "Restricted Causal Evidence Graph (Control-to-Outcome Total Effects)", height=380)


def fig_dose_response_curves(
    dr_report: dict,
    validation_records: list[dict],
    *,
    target_risk: float = 0.15,
    min_mitigation: float = 0.10,
) -> tuple[go.Figure, go.Figure]:
    """Return (failure_risk_figure, risk_reduction_and_latency_figure)."""
    obs = dr_report.get("observed_outcomes", [])
    pred = dr_report.get("predicted_outcomes", [])
    knob = dr_report.get("knob", "")

    # 1. Failure Probability Curve
    fig_r = go.Figure()
    if pred:
        pd_x = [p["dose"] * 100.0 for p in pred]
        pd_y = [p["failure_rate"] for p in pred]
        ci_lo = [p["failure_rate_ci_95"][0] for p in pred]
        ci_hi = [p["failure_rate_ci_95"][1] for p in pred]
        ub_95 = [p["failure_rate_upper_95"] for p in pred]
        fig_r.add_trace(go.Scatter(x=pd_x + pd_x[::-1], y=ci_hi + ci_lo[::-1], fill="toself",
                                   fillcolor="rgba(56, 189, 248, 0.16)", line=dict(color="rgba(0,0,0,0)"),
                                   name="Predicted 95% Bootstrap CI"))
        fig_r.add_trace(go.Scatter(x=pd_x, y=pd_y, mode="lines", name="Predicted Failure Risk",
                                   line=dict(color=COLORS["blue"], width=2.4)))
        fig_r.add_trace(go.Scatter(x=pd_x, y=ub_95, mode="lines", name="Conservative 95% Upper Bound",
                                   line=dict(color=COLORS["amber"], width=1.6, dash="dot")))

    if obs:
        ox = [o["dose"] * 100.0 for o in obs]
        oy = [o["failure_rate"] for o in obs]
        err_hi = [o["failure_rate_ci_95"][1] - o["failure_rate"] for o in obs]
        err_lo = [o["failure_rate"] - o["failure_rate_ci_95"][0] for o in obs]
        fig_r.add_trace(go.Scatter(
            x=ox, y=oy, mode="markers", name="Observed Batch (Wilson 95% CI)",
            marker=dict(color="#f8fafc", size=9, line=dict(width=1.5, color=COLORS["blue"])),
            error_y=dict(type="data", symmetric=False, array=err_hi, arrayminus=err_lo, color="#cbd5e1"),
        ))

    p07 = dr_report.get("prediction_07")
    if p07:
        fig_r.add_trace(go.Scatter(
            x=[7.0], y=[p07["failure_rate"]], mode="markers",
            name="Untested 7% Prediction",
            marker=dict(color=COLORS["amber"], size=11, symbol="diamond"),
        ))

    knob_vals = [v for v in validation_records if v.get("knob") == knob]
    if knob_vals:
        vx = [v["dose"] * 100.0 for v in knob_vals]
        vy = [v["observed_failure_rate"] for v in knob_vals]
        v_cols = [COLORS["teal"] if v.get("passed_locked_validation") else COLORS["red"] for v in knob_vals]
        fig_r.add_trace(go.Scatter(
            x=vx, y=vy, mode="markers", name="Locked Independent Validation",
            marker=dict(color=v_cols, size=14, symbol="star", line=dict(width=1, color="#ffffff")),
        ))

    fig_r.add_hline(y=target_risk, line_dash="dash", line_color=COLORS["teal"], annotation_text=f"PREVENT Target ({target_risk:.0%})")
    fig_r.update_xaxes(title_text="Intervention Magnitude (%)")
    fig_r.update_yaxes(title_text="SLO Failure Probability (>150 ms)", range=[-0.02, 1.05])
    _apply_layout(fig_r, f"Dose-Response Failure Risk Curve ({knob})", height=370)

    # 2. Paired Absolute Risk Reduction & Mean Latency
    fig_m = make_subplots(rows=1, cols=2, subplot_titles=("Paired Absolute Risk Reduction (pp)", "Predicted & Observed Latency (ms)"))
    if pred:
        pd_x = [p["dose"] * 100.0 for p in pred]
        rr_y = [p.get("paired_risk_reduction", 0.0) * 100.0 for p in pred]
        rr_lcb = [p.get("paired_risk_reduction_lower_95", 0.0) * 100.0 for p in pred]
        fig_m.add_trace(go.Scatter(x=pd_x, y=rr_y, mode="lines", name="Pred. Risk Reduction (pp)", line=dict(color=COLORS["teal"], width=2.2)), row=1, col=1)
        fig_m.add_trace(go.Scatter(x=pd_x, y=rr_lcb, mode="lines", name="Conservative 95% LCB (pp)", line=dict(color=COLORS["amber"], width=1.6, dash="dot")), row=1, col=1)

        lat_y = [p["mean_latency_ms"] for p in pred]
        fig_m.add_trace(go.Scatter(x=pd_x, y=lat_y, mode="lines", name="Predicted Mean Latency", line=dict(color=COLORS["blue"], width=2.2)), row=1, col=2)

    if obs:
        ox = [o["dose"] * 100.0 for o in obs]
        fig_m.add_trace(go.Scatter(x=ox, y=[o.get("paired_risk_reduction", 0.0) * 100.0 for o in obs], mode="markers",
                                   name="Obs. Risk Reduction", marker=dict(color="#f8fafc", size=8)), row=1, col=1)
        fig_m.add_trace(go.Scatter(x=ox, y=[o["mean_latency_ms"] for o in obs], mode="markers",
                                   name="Obs. Mean Latency", marker=dict(color="#f8fafc", size=8)), row=1, col=2)

    fig_m.add_hline(y=min_mitigation * 100.0, line_dash="dash", line_color=COLORS["amber"], annotation_text="MITIGATE >=10 pp", row=1, col=1)
    fig_m.add_hline(y=SLO_MS, line_dash="dash", line_color=COLORS["red"], annotation_text="150 ms SLO", row=1, col=2)
    fig_m.update_xaxes(title_text="Magnitude (%)", row=1, col=1, gridcolor="#1e293b")
    fig_m.update_xaxes(title_text="Magnitude (%)", row=1, col=2, gridcolor="#1e293b")
    fig_m.update_yaxes(title_text="Risk Reduction (pp)", row=1, col=1, gridcolor="#1e293b")
    fig_m.update_yaxes(title_text="Latency (ms)", row=1, col=2, gridcolor="#1e293b")
    _apply_layout(fig_m, "", height=340)
    return fig_r, fig_m


def fig_drift_timeline(
    timeline: list[dict],
    cusum_threshold: float,
    *,
    shift_step: int | None = None,
    alarm_step: int | None = None,
) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=("CUSUM Residual Statistic & Engine Alarm", "Marginal Causal Inclusion Probabilities"))
    steps = [int(r["step"]) for r in timeline]
    cusums = [float(r["cusum"]) for r in timeline]
    fig.add_trace(go.Scatter(x=steps, y=cusums, mode="lines+markers", name="CUSUM Statistic",
                             line=dict(color=COLORS["amber"], width=2.4)), row=1, col=1)
    fig.add_hline(y=cusum_threshold, line_dash="dash", line_color=COLORS["red"], annotation_text=f"Alarm Threshold ({cusum_threshold})", row=1, col=1)

    p_cols = [COLORS["teal"], COLORS["blue"], COLORS["amber"], "#a78bfa"]
    for k, col in zip(KNOBS, p_cols):
        ys = [float(r["inclusion"].get(k, 0.0)) for r in timeline]
        fig.add_trace(go.Scatter(x=steps, y=ys, mode="lines+markers", name=f"P({k})", line=dict(color=col, width=2)), row=2, col=1)

    if shift_step is not None:
        fig.add_vline(x=shift_step - 0.5, line_dash="dash", line_color=COLORS["red"],
                      annotation_text="Evaluator Regime Shift (Hidden)", annotation_position="top left")
    if alarm_step is not None:
        fig.add_vline(x=alarm_step, line_dash="dot", line_color=COLORS["teal"],
                      annotation_text="Engine Alarm & Temper", annotation_position="bottom right")

    fig.update_yaxes(title_text="CUSUM", row=1, col=1, gridcolor="#1e293b")
    fig.update_yaxes(title_text="Inclusion Prob.", range=[-0.02, 1.05], row=2, col=1, gridcolor="#1e293b")
    fig.update_xaxes(title_text="Experiment Step", row=2, col=1, gridcolor="#1e293b")
    return _apply_layout(fig, "", height=480)


def fig_budget_curves_plotly(df_budget: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if df_budget is None or df_budget.empty:
        return _apply_layout(fig, "Accuracy vs. Experiment Budget (Unavailable)", height=340)
    methods = [
        ("rootzero_active", "ROOTZERO (Active EIG)", COLORS["teal"], "solid"),
        ("random_selection", "Random Selection", COLORS["slate"], "dot"),
        ("greedy_selection", "Greedy Benefit", COLORS["amber"], "dash"),
        ("ablation_no_obs_prior", "No Obs. Prior Ablation", COLORS["blue"], "dashdot"),
    ]
    for m, lbl, col, dash in methods:
        sub = df_budget[df_budget["method"] == m]
        if sub.empty:
            continue
        grp = sub.groupby("step")["exact_accuracy"].mean().reset_index()
        fig.add_trace(go.Scatter(x=grp["step"], y=grp["exact_accuracy"], mode="lines+markers",
                                 name=lbl, line=dict(color=col, width=2.4, dash=dash)))
    fig.update_xaxes(title_text="Discovery Experiments (Batches)", dtick=1)
    fig.update_yaxes(title_text="Exact Subset Accuracy", range=[0.0, 1.05])
    return _apply_layout(fig, "Causal Subset Accuracy vs. Experiment Budget", height=360)


def fig_v1_v2_decision_stacked(df_summary: pd.DataFrame, family: str = "ALL") -> go.Figure:
    fig = go.Figure()
    if df_summary is None or df_summary.empty:
        return _apply_layout(fig, "Decision Breakdown (No Benchmark Data)", height=340)
    sub = df_summary[df_summary["family"] == family].copy()
    if sub.empty:
        return _apply_layout(fig, f"No Summary Data for {family}", height=340)
    has_v2 = "prevent_success_mean" in sub.columns
    methods = sub["method"].tolist()
    if has_v2:
        prev = sub["prevent_success_mean"].fillna(0.0)
        mit = sub["mitigate_success_mean"].fillna(0.0)
        abst = sub["abstained_mean"].fillna(0.0)
        incorr = sub["incorrect_rec_mean"].fillna(0.0)
    else:
        prev = sub["success_all_mean"].fillna(0.0)
        mit = np.zeros(len(sub))
        abst = sub["abstained_mean"].fillna(0.0)
        incorr = sub["incorrect_rec_mean"].fillna(0.0)

    fig.add_trace(go.Bar(x=methods, y=prev, name="Validated PREVENT", marker_color=COLORS["teal"]))
    fig.add_trace(go.Bar(x=methods, y=mit, name="Validated MITIGATE", marker_color=COLORS["amber"]))
    fig.add_trace(go.Bar(x=methods, y=abst, name="ABSTAIN", marker_color="#475569"))
    fig.add_trace(go.Bar(x=methods, y=incorr, name="Incorrect Rec.", marker_color=COLORS["red"]))
    fig.update_layout(barmode="stack")
    fig.update_xaxes(tickangle=-25)
    fig.update_yaxes(title_text="Proportion of Environments", range=[0, 1.05])
    return _apply_layout(fig, f"PREVENT / MITIGATE / ABSTAIN Distribution ({family})", height=370)


def fig_dose07_scatter_plotly(df_dose07: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if df_dose07 is None or df_dose07.empty:
        return _apply_layout(fig, "Untested 7% Dose Calibration (No Data)", height=340)
    sub = df_dose07[df_dose07["method"] == "rootzero_active"]
    if sub.empty:
        sub = df_dose07
    fam_cols = {"ordinary": COLORS["blue"], "twins": COLORS["teal"], "nonlinear": COLORS["red"]}
    for fam, col in fam_cols.items():
        fsub = sub[sub["family"] == fam]
        if fsub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=fsub["true_risk_07"], y=fsub["predicted_risk_07"], mode="markers", name=fam,
            marker=dict(color=col, size=8, opacity=0.8),
        ))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Ideal y = x", line=dict(color="#f8fafc", dash="dash", width=1.4)))
    fig.update_xaxes(title_text="True Observed Risk at 7% (200 replicas)", range=[-0.02, 1.02])
    fig.update_yaxes(title_text="Predicted Risk at 7%", range=[-0.02, 1.02])
    return _apply_layout(fig, "Predicted vs. Observed Failure Risk at Untested 7% Dose", height=360)
