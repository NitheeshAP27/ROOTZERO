"""Interactive Plotly visualizations for ROOTZERO's dark scientific UI."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard.data_loader import (
    compute_complete_outcome_accounting,
    display_family_name,
    display_method_name,
)
from dashboard.theme import COLORS, PLOTLY_LAYOUT
from rootzero.contracts import KNOBS, SLO_MS


def _apply_layout(fig: go.Figure, title: str = "", height: int = 380, **extra) -> go.Figure:
    layout_kwargs = dict(PLOTLY_LAYOUT)
    layout_kwargs.update(extra)
    fig.update_layout(**layout_kwargs, title=dict(text=title, font=dict(size=14, color="#f8fafc")), height=height)
    return fig


def fig_twin_telemetry(obs_a, obs_b) -> go.Figure:
    """Plot System A & System B baseline telemetry confirming exact observational equality."""
    df_a = obs_a.telemetry
    df_b = obs_b.telemetry
    ticks = df_a[:, 0]
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            "Baseline Latency (ms) — Exact Match Between Twin A and Twin B",
            "Observed Pressure Proxies (Twin A & Twin B Overlaid)",
        ),
    )

    fig.add_trace(
        go.Scatter(x=ticks, y=df_a[:, 6], name="System A Latency", line=dict(color=COLORS["blue"], width=2.1)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=ticks, y=df_b[:, 6], name="System B Latency", line=dict(color=COLORS["teal"], width=1.6, dash="dot")),
        row=1,
        col=1,
    )
    fig.add_hline(y=SLO_MS, line_dash="dash", line_color=COLORS["red"], annotation_text="SLO 150 ms", row=1, col=1)

    p_cols = ["cache_pressure", "db_pressure", "worker_pressure", "log_pressure"]
    p_colors = [COLORS["teal"], COLORS["amber"], COLORS["blue"], "#a78bfa"]
    for idx, (pname, pcol) in enumerate(zip(p_cols, p_colors)):
        fig.add_trace(
            go.Scatter(x=ticks, y=df_a[:, 2 + idx], name=f"{pname} (A=B)", line=dict(color=pcol, width=1.4)),
            row=2,
            col=1,
        )

    fig.update_yaxes(title_text="Latency (ms)", row=1, col=1, gridcolor="#1e293b")
    fig.update_yaxes(title_text="Pressure", row=2, col=1, gridcolor="#1e293b")
    fig.update_xaxes(title_text="Tick", row=2, col=1, gridcolor="#1e293b")
    return _apply_layout(
        fig,
        "",
        height=450,
        margin=dict(l=58, r=28, t=58, b=46),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0.0, bgcolor="rgba(19,28,46,0.85)", bordercolor="#263452", borderwidth=1),
    )


def fig_posterior_16(priors_and_post: dict) -> go.Figure:
    """Readable horizontal bar chart across all 16 causal subsets with prior markers and 90% threshold."""
    labels = [" & ".join(s) if s else "Empty ()" for s in priors_and_post.get("subset_labels", [])]
    prior = priors_and_post.get("prior_probabilities", [])
    post = priors_and_post.get("posterior_probabilities", [])
    if not labels or not post:
        return _apply_layout(go.Figure(), "Posterior Over 16 Causal Subsets (No Data)", height=340)

    order = np.argsort(post)[::-1]
    labels_s = [labels[i] for i in order]
    post_s = [float(post[i]) for i in order]
    prior_s = [float(prior[i]) if i < len(prior) else 0.0 for i in order]

    bar_cols = [
        COLORS["teal"] if i == 0 and post_s[0] >= 0.90 else (COLORS["amber"] if i == 0 else "#334155")
        for i in range(len(labels_s))
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=labels_s,
            x=post_s,
            orientation="h",
            name="Posterior Probability",
            marker_color=bar_cols,
            text=[f"{v * 100:.1f}%" for v in post_s],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Posterior: %{x:.1%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            y=labels_s,
            x=prior_s,
            name="Prior Probability",
            mode="markers",
            marker=dict(color=COLORS["blue"], size=8, symbol="diamond"),
            hovertemplate="<b>%{y}</b><br>Prior: %{x:.1%}<extra></extra>",
        )
    )
    fig.add_vline(
        x=0.90,
        line_dash="dash",
        line_color=COLORS["teal"],
        annotation_text="90% Support Threshold",
        annotation_position="top right",
    )
    fig.update_yaxes(autorange="reversed", title_text="Causal Control Subset")
    fig.update_xaxes(range=[0, 1.14], tickformat=".0%", title_text="Probability")
    return _apply_layout(
        fig,
        "Posterior Distribution Across All 16 Causal Subsets",
        height=500,
        margin=dict(l=185, r=36, t=68, b=48),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0.0, bgcolor="rgba(19,28,46,0.85)", bordercolor="#263452", borderwidth=1),
    )


def fig_inclusion_bars(inclusion: dict, prior_inclusion: dict | None = None) -> go.Figure:
    """Marginal causal inclusion probabilities formatted in percentages."""
    knobs = list(KNOBS)
    labels = [k.capitalize() for k in knobs]
    post_vals = [float(inclusion.get(k, 0.0)) for k in knobs]
    prior_vals = [float((prior_inclusion or {}).get(k, 0.5)) for k in knobs]
    cols = [COLORS["teal"] if v >= 0.90 else (COLORS["amber"] if v >= 0.25 else "#475569") for v in post_vals]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=post_vals,
            name="Posterior Inclusion",
            marker_color=cols,
            text=[f"{v * 100:.1f}%" for v in post_vals],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Posterior Inclusion: %{y:.1%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=prior_vals,
            name="Prior Inclusion",
            mode="markers",
            marker=dict(color=COLORS["blue"], size=10, symbol="diamond"),
            hovertemplate="<b>%{x}</b><br>Prior Inclusion: %{y:.1%}<extra></extra>",
        )
    )
    fig.add_hline(y=0.90, line_dash="dash", line_color=COLORS["teal"], annotation_text="90% High-Confidence Reference")
    fig.update_yaxes(range=[0, 1.15], tickformat=".0%", title_text="Marginal Inclusion P(knob in S)")
    return _apply_layout(
        fig,
        "Marginal Causal Inclusion Probabilities",
        height=390,
        margin=dict(l=58, r=28, t=68, b=46),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0.0, bgcolor="rgba(19,28,46,0.85)", bordercolor="#263452", borderwidth=1),
    )


def fig_entropy_progression(steps: list[dict]) -> go.Figure:
    """Posterior entropy progression with hover details and non-overlapping endpoint labels."""
    if not steps:
        return _apply_layout(go.Figure(), "Posterior Entropy Progression (No Discovery Trials)", height=320)
    xs = [0] + [int(s.get("step_index", i + 1)) for i, s in enumerate(steps)]
    hs = [float(steps[0].get("entropy_before", np.log(16)))] + [float(s.get("entropy_after", 0.0)) for s in steps]
    custom = [("Prior", 0.0, 0.0)] + [
        (f"{s['knob']} @ {s['dose']:.0%}", float(s["mean_benefit_ms"]), float(s["cost"]))
        for s in steps
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=hs,
            mode="lines+markers",
            line=dict(color=COLORS["teal"], width=2.6),
            marker=dict(size=8, color=COLORS["teal"]),
            name="Posterior Entropy (nats)",
            customdata=custom,
            hovertemplate=(
                "Step %{x}<br>"
                "Action: %{customdata[0]}<br>"
                "Mean Benefit: %{customdata[1]:+.2f} ms<br>"
                "Cost: %{customdata[2]:.2f}<br>"
                "Posterior Entropy: %{y:.3f} nats<extra></extra>"
            ),
        )
    )
    # Selective non-overlapping annotations only for Start and Final steps
    fig.add_annotation(
        x=xs[0],
        y=hs[0],
        text=f"Prior: {hs[0]:.2f} nats",
        showarrow=True,
        arrowhead=2,
        ax=28,
        ay=-24,
        font=dict(size=10, color=COLORS["blue"]),
        bgcolor="rgba(11,18,32,0.85)",
    )
    if len(xs) > 1:
        last_s = steps[-1]
        fig.add_annotation(
            x=xs[-1],
            y=hs[-1],
            text=f"Final: {hs[-1]:.2f} nats ({last_s['knob']})",
            showarrow=True,
            arrowhead=2,
            ax=-36,
            ay=-28,
            font=dict(size=10, color=COLORS["teal"]),
            bgcolor="rgba(11,18,32,0.85)",
        )
    fig.update_xaxes(title_text="Discovery Experiment Step", dtick=1, range=[-0.4, max(xs) + 0.5])
    fig.update_yaxes(title_text="Posterior Entropy (nats)", range=[-0.15, max(hs) + 0.45])
    return _apply_layout(
        fig,
        "Bayesian Posterior Entropy Progression (Hover for Trial Details)",
        height=390,
        margin=dict(l=58, r=32, t=58, b=48),
    )


def fig_causal_evidence_graph(ledger: dict) -> go.Figure:
    """Interactive restricted causal evidence graph (control-to-outcome total effects only)."""
    priors = ledger.get("priors_and_posteriors", {})
    inclusion = priors.get("posterior_inclusion", {})
    prior_incl = priors.get("prior_inclusion", {})
    effects = priors.get("expected_effects_ms", {})
    obs_summary = ledger.get("observation_summary", {})
    pressures_identical = bool(obs_summary.get("pressures_identical", False))

    pos = {
        "cache": (0.20, 0.84),
        "database": (0.20, 0.62),
        "workers": (0.20, 0.40),
        "logging": (0.20, 0.18),
        "outcome": (0.78, 0.51),
    }
    label_t = {"cache": 0.36, "database": 0.50, "workers": 0.62, "logging": 0.42}

    fig = go.Figure()
    for k in KNOBS:
        incl = float(inclusion.get(k, 0.0))
        p_incl = float(prior_incl.get(k, 0.5))
        eff = float(effects.get(k, 0.0))
        x0, y0 = pos[k]
        x1, y1 = pos["outcome"]
        if incl >= 0.90 and eff > 1.0:
            col, width, dash, tier = COLORS["teal"], 4.0, "solid", "Supported Total Intervention Effect"
        elif incl >= 0.25:
            col, width, dash, tier = COLORS["amber"], 2.4, "dot", "Uncertain Experimental Hypothesis"
        elif not pressures_identical and p_incl > 0.55:
            col, width, dash, tier = COLORS["blue"], 1.8, "dash", "Observational Association Only (Unconfirmed)"
        else:
            col, width, dash, tier = "#475569", 1.3, "dot", "Unsupported / Inactive"

        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(color=col, width=width, dash=dash),
                hoverinfo="text",
                text=f"{k.capitalize()} -> Latency Outcome | {tier} | P(incl)={incl:.1%}, E[benefit]={eff:+.1f} ms",
                showlegend=False,
            )
        )
        t_pos = label_t[k]
        lx = x0 + t_pos * (x1 - x0)
        ly = y0 + t_pos * (y1 - y0)
        fig.add_annotation(
            x=lx,
            y=ly,
            text=f"P={incl * 100:.0f}% | {eff:+.1f} ms",
            showarrow=False,
            font=dict(size=10, color="#f8fafc" if incl >= 0.25 else "#94a3b8"),
            bgcolor="rgba(11, 18, 32, 0.90)",
            bordercolor=col,
            borderwidth=1,
            borderpad=3,
        )

    # Distinct evidence-tier legend entries
    for lbl, col, dash in [
        ("Supported Total Effect (P>=90%)", COLORS["teal"], "solid"),
        ("Uncertain Hypothesis (25%-90%)", COLORS["amber"], "dot"),
        ("Obs. Association Only", COLORS["blue"], "dash"),
        ("Unsupported (<25%)", "#475569", "dot"),
    ]:
        fig.add_trace(
            go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=col, width=2.8, dash=dash), name=lbl)
        )

    node_x = [pos[k][0] for k in KNOBS] + [pos["outcome"][0]]
    node_y = [pos[k][1] for k in KNOBS] + [pos["outcome"][1]]
    node_txt = [f"<b>{k.capitalize()}</b>" for k in KNOBS] + ["<b>Latency &amp;<br>SLO Outcome</b>"]
    node_cols = [
        COLORS["teal"] if float(inclusion.get(k, 0.0)) >= 0.90 else (COLORS["amber"] if float(inclusion.get(k, 0.0)) >= 0.25 else "#334155")
        for k in KNOBS
    ] + [COLORS["blue"]]

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_txt,
            textposition=["middle left"] * 4 + ["middle right"],
            textfont=dict(size=12, color="#f8fafc"),
            marker=dict(size=20, color=node_cols, line=dict(width=1.5, color="#f8fafc")),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.update_xaxes(visible=False, range=[-0.08, 1.12])
    fig.update_yaxes(visible=False, range=[0.04, 0.98])
    return _apply_layout(
        fig,
        "Restricted Causal Evidence Graph (Control-to-Outcome Total Effects Only)",
        height=440,
        margin=dict(l=36, r=36, t=78, b=28),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0.0, bgcolor="rgba(19,28,46,0.85)", bordercolor="#263452", borderwidth=1),
    )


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

    fig_r = go.Figure()
    if pred:
        pd_x = [p["dose"] * 100.0 for p in pred]
        pd_y = [p["failure_rate"] for p in pred]
        ci_lo = [p["failure_rate_ci_95"][0] for p in pred]
        ci_hi = [p["failure_rate_ci_95"][1] for p in pred]
        ub_95 = [p["failure_rate_upper_95"] for p in pred]
        fig_r.add_trace(
            go.Scatter(
                x=pd_x + pd_x[::-1],
                y=ci_hi + ci_lo[::-1],
                fill="toself",
                fillcolor="rgba(56, 189, 248, 0.16)",
                line=dict(color="rgba(0,0,0,0)"),
                name="Predicted 95% Bootstrap CI",
            )
        )
        fig_r.add_trace(
            go.Scatter(
                x=pd_x,
                y=pd_y,
                mode="lines",
                name="Predicted Failure Risk",
                line=dict(color=COLORS["blue"], width=2.4),
                hovertemplate="Dose %{x:.0f}%<br>Predicted Risk: %{y:.1%}<extra></extra>",
            )
        )
        fig_r.add_trace(
            go.Scatter(
                x=pd_x,
                y=ub_95,
                mode="lines",
                name="Conservative 95% Upper Bound",
                line=dict(color=COLORS["amber"], width=1.6, dash="dot"),
            )
        )

    if obs:
        ox = [o["dose"] * 100.0 for o in obs]
        oy = [o["failure_rate"] for o in obs]
        err_hi = [o["failure_rate_ci_95"][1] - o["failure_rate"] for o in obs]
        err_lo = [o["failure_rate"] - o["failure_rate_ci_95"][0] for o in obs]
        fig_r.add_trace(
            go.Scatter(
                x=ox,
                y=oy,
                mode="markers",
                name="Observed Probe Batch (Wilson 95% CI)",
                marker=dict(color="#f8fafc", size=9, line=dict(width=1.5, color=COLORS["blue"])),
                error_y=dict(type="data", symmetric=False, array=err_hi, arrayminus=err_lo, color="#cbd5e1"),
                hovertemplate="Observed Probe @ %{x:.0f}%<br>Failure Rate: %{y:.1%}<extra></extra>",
            )
        )

    p07 = dr_report.get("prediction_07")
    if p07:
        fig_r.add_trace(
            go.Scatter(
                x=[7.0],
                y=[p07["failure_rate"]],
                mode="markers",
                name="Untested 7% Prediction",
                marker=dict(color=COLORS["amber"], size=11, symbol="diamond"),
                hovertemplate="Untested 7% Prediction<br>Failure Rate: %{y:.1%}<extra></extra>",
            )
        )

    knob_vals = [v for v in validation_records if v.get("knob") == knob]
    if knob_vals:
        vx = [v["dose"] * 100.0 for v in knob_vals]
        vy = [v["observed_failure_rate"] for v in knob_vals]
        v_cols = [COLORS["teal"] if v.get("passed_locked_validation") else COLORS["red"] for v in knob_vals]
        fig_r.add_trace(
            go.Scatter(
                x=vx,
                y=vy,
                mode="markers",
                name="Locked Independent Validation",
                marker=dict(color=v_cols, size=14, symbol="star", line=dict(width=1, color="#ffffff")),
                hovertemplate="Locked Validation @ %{x:.0f}%<br>Observed Risk: %{y:.1%}<extra></extra>",
            )
        )

    fig_r.add_hline(
        y=target_risk,
        line_dash="dash",
        line_color=COLORS["teal"],
        annotation_text=f"PREVENT Target ({target_risk:.0%})",
        annotation_position="top right",
    )
    fig_r.update_xaxes(title_text="Intervention Magnitude (%)")
    fig_r.update_yaxes(title_text="SLO Failure Probability (>150 ms)", range=[-0.02, 1.06], tickformat=".0%")
    _apply_layout(
        fig_r,
        f"Dose-Response Failure Risk Curve ({knob.capitalize()})",
        height=400,
        margin=dict(l=58, r=28, t=76, b=48),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0.0, bgcolor="rgba(19,28,46,0.85)", bordercolor="#263452", borderwidth=1),
    )

    fig_m = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.10,
        subplot_titles=("Paired Absolute Risk Reduction (pp)", "Predicted & Observed Mean Latency (ms)"),
    )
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
        fig_m.add_trace(
            go.Scatter(
                x=ox,
                y=[o.get("paired_risk_reduction", 0.0) * 100.0 for o in obs],
                mode="markers",
                name="Obs. Risk Reduction",
                marker=dict(color="#f8fafc", size=8),
            ),
            row=1,
            col=1,
        )
        fig_m.add_trace(
            go.Scatter(
                x=ox,
                y=[o["mean_latency_ms"] for o in obs],
                mode="markers",
                name="Obs. Mean Latency",
                marker=dict(color="#f8fafc", size=8),
            ),
            row=1,
            col=2,
        )

    fig_m.add_hline(y=min_mitigation * 100.0, line_dash="dash", line_color=COLORS["amber"], annotation_text="MITIGATE >=10 pp", row=1, col=1)
    fig_m.add_hline(y=SLO_MS, line_dash="dash", line_color=COLORS["red"], annotation_text="150 ms SLO", row=1, col=2)
    fig_m.update_xaxes(title_text="Magnitude (%)", row=1, col=1, gridcolor="#1e293b")
    fig_m.update_xaxes(title_text="Magnitude (%)", row=1, col=2, gridcolor="#1e293b")
    fig_m.update_yaxes(title_text="Risk Reduction (pp)", row=1, col=1, gridcolor="#1e293b")
    fig_m.update_yaxes(title_text="Latency (ms)", row=1, col=2, gridcolor="#1e293b")
    _apply_layout(
        fig_m,
        "",
        height=370,
        margin=dict(l=58, r=28, t=70, b=48),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="left", x=0.0, bgcolor="rgba(19,28,46,0.85)", bordercolor="#263452", borderwidth=1),
    )
    return fig_r, fig_m


def fig_drift_timeline(
    timeline: list[dict],
    cusum_threshold: float,
    *,
    shift_step: int | None = None,
    alarm_step: int | None = None,
) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.14,
        subplot_titles=(
            "Engine-Observed CUSUM Forecast Residual & Triggered Alarms",
            "Marginal Causal Inclusion Probabilities Across Drift Timeline",
        ),
    )
    steps = [int(r["step"]) for r in timeline]
    cusums = [float(r["cusum"]) for r in timeline]
    phases = [r.get("phase", "") for r in timeline]

    fig.add_trace(
        go.Scatter(
            x=steps,
            y=cusums,
            mode="lines+markers",
            name="CUSUM Statistic",
            line=dict(color=COLORS["amber"], width=2.4),
            customdata=phases,
            hovertemplate="Step %{x} (%{customdata})<br>CUSUM: %{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    alarm_rows = [r for r in timeline if r.get("alarm")]
    if alarm_rows:
        fig.add_trace(
            go.Scatter(
                x=[int(r["step"]) for r in alarm_rows],
                y=[float(r["cusum"]) for r in alarm_rows],
                mode="markers",
                name="Engine CUSUM Alarm",
                marker=dict(color=COLORS["teal"], size=13, symbol="star", line=dict(width=1.2, color="#ffffff")),
                hovertemplate="Engine Alarm at Step %{x}<br>CUSUM: %{y:.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )
    fig.add_hline(
        y=cusum_threshold,
        line_dash="dash",
        line_color=COLORS["red"],
        annotation_text=f"Alarm Threshold ({cusum_threshold})",
        annotation_position="top left",
        row=1,
        col=1,
    )

    p_cols = [COLORS["teal"], COLORS["blue"], COLORS["amber"], "#a78bfa"]
    for k, col in zip(KNOBS, p_cols):
        ys = [float(r["inclusion"].get(k, 0.0)) for r in timeline]
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=ys,
                mode="lines+markers",
                name=f"P({k})",
                line=dict(color=col, width=2),
                hovertemplate=f"{k.capitalize()} Step %{{x}}<br>Inclusion: %{{y:.1%}}<extra></extra>",
            ),
            row=2,
            col=1,
        )

    if shift_step is not None:
        fig.add_vline(
            x=shift_step - 0.5,
            line_dash="dash",
            line_color=COLORS["red"],
            annotation_text="Evaluator Shift (Hidden)",
            annotation_position="top right",
        )
    if alarm_step is not None:
        fig.add_vline(
            x=alarm_step,
            line_dash="dot",
            line_color=COLORS["teal"],
            annotation_text="Engine Alarm & Temper",
            annotation_position="bottom right",
        )

    fig.update_yaxes(title_text="CUSUM", row=1, col=1, gridcolor="#1e293b")
    fig.update_yaxes(title_text="Inclusion Prob.", range=[-0.03, 1.06], tickformat=".0%", row=2, col=1, gridcolor="#1e293b")
    fig.update_xaxes(title_text="Experiment Step", row=2, col=1, gridcolor="#1e293b")
    return _apply_layout(
        fig,
        "",
        height=510,
        margin=dict(l=58, r=28, t=72, b=48),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0.0, bgcolor="rgba(19,28,46,0.85)", bordercolor="#263452", borderwidth=1),
    )


def fig_budget_curves_plotly(df_budget: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if df_budget is None or df_budget.empty:
        return _apply_layout(fig, "Accuracy vs. Experiment Budget (Unavailable)", height=360)
    methods = [
        ("rootzero_active", COLORS["teal"], "solid"),
        ("random_selection", COLORS["slate"], "dot"),
        ("greedy_selection", COLORS["amber"], "dash"),
        ("ablation_no_obs_prior", COLORS["blue"], "dashdot"),
    ]
    for m, col, dash in methods:
        sub = df_budget[df_budget["method"] == m]
        if sub.empty:
            continue
        grp = sub.groupby("step")["exact_accuracy"].mean().reset_index()
        fig.add_trace(
            go.Scatter(
                x=grp["step"],
                y=grp["exact_accuracy"],
                mode="lines+markers",
                name=display_method_name(m),
                line=dict(color=col, width=2.4, dash=dash),
                hovertemplate=f"{display_method_name(m)}<br>Step %{{x}}: %{{y:.1%}}<extra></extra>",
            )
        )
    fig.update_xaxes(title_text="Discovery Experiments (Batches)", dtick=1)
    fig.update_yaxes(title_text="Exact Subset Accuracy", range=[0.0, 1.06], tickformat=".0%")
    return _apply_layout(
        fig,
        "Causal Subset Accuracy vs. Experiment Budget",
        height=400,
        margin=dict(l=58, r=28, t=76, b=48),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0.0, bgcolor="rgba(19,28,46,0.85)", bordercolor="#263452", borderwidth=1),
    )


def fig_v1_v2_decision_stacked(
    df_summary: pd.DataFrame,
    df_raw: pd.DataFrame | None = None,
    family: str = "ALL",
) -> go.Figure:
    """Stacked decision distribution accounting completely for every environment."""
    fig = go.Figure()
    acc = compute_complete_outcome_accounting(df_summary, df_raw, family=family)
    if acc.empty:
        return _apply_layout(fig, f"Decision & Validation Outcome Breakdown ({family}) — Unavailable", height=360)

    methods = acc["method_label"].tolist()
    traces = [
        ("validated_prevent", "Validated PREVENT", COLORS["teal"]),
        ("validated_mitigate", "Validated MITIGATE", COLORS["amber"]),
        ("uncertified_forced", "Forced / Uncertified (Unvalidated)", "#b45309"),
        ("incorrect_rec", "Incorrect Recommendation", COLORS["red"]),
        ("abstained", "Abstained (Safety Withheld)", "#475569"),
    ]
    if float(acc["unclassified"].max()) > 1e-6:
        traces.append(("unclassified", "Unclassified / Missing Fields", "#94a3b8"))

    for col_key, label, color in traces:
        vals = acc[col_key].tolist()
        fig.add_trace(
            go.Bar(
                x=methods,
                y=vals,
                name=label,
                marker_color=color,
                customdata=list(zip(acc["issued_recommendations"].fillna(np.nan), acc["total_accounted"])),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    f"{label}: %{{y:.1%}}<br>"
                    "Issued Rec. Rate: %{customdata[0]:.1%}<br>"
                    "Accounted Total: %{customdata[1]:.1%}<extra></extra>"
                ),
            )
        )

    fig.update_layout(barmode="stack")
    fig.update_xaxes(tickangle=-25)
    fig.update_yaxes(title_text="Share of Evaluated Environments", range=[0, 1.08], tickformat=".0%")
    return _apply_layout(
        fig,
        f"Complete Outcome Accounting Across Methods ({display_family_name(family)})",
        height=430,
        margin=dict(l=58, r=28, t=78, b=110),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0.0, bgcolor="rgba(19,28,46,0.85)", bordercolor="#263452", borderwidth=1),
    )


def fig_dose07_scatter_plotly(df_dose07: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if df_dose07 is None or df_dose07.empty:
        return _apply_layout(fig, "Untested 7% Dose Calibration (No Data)", height=360)
    sub = df_dose07[df_dose07["method"] == "rootzero_active"]
    if sub.empty:
        sub = df_dose07
    fam_cols = {"ordinary": COLORS["blue"], "twins": COLORS["teal"], "nonlinear": COLORS["red"]}
    for fam, col in fam_cols.items():
        fsub = sub[sub["family"] == fam]
        if fsub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=fsub["true_risk_07"],
                y=fsub["predicted_risk_07"],
                mode="markers",
                name=display_family_name(fam),
                marker=dict(color=col, size=8, opacity=0.8),
                hovertemplate=f"{display_family_name(fam)}<br>Observed: %{{x:.1%}}<br>Predicted: %{{y:.1%}}<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Ideal y = x", line=dict(color="#f8fafc", dash="dash", width=1.4))
    )
    emp_cov = float(sub["covered_95"].mean()) if "covered_95" in sub.columns else float("nan")
    title = "Predicted vs. Observed Failure Risk at Untested 7% Dose"
    if not pd.isna(emp_cov):
        title += f" (Empirical 95% PI Coverage: {emp_cov * 100:.1f}%)"
    fig.update_xaxes(title_text="True Observed Risk at 7% (200 replicas)", range=[-0.02, 1.03], tickformat=".0%")
    fig.update_yaxes(title_text="Predicted Risk at 7%", range=[-0.02, 1.03], tickformat=".0%")
    return _apply_layout(
        fig,
        title,
        height=400,
        margin=dict(l=58, r=28, t=76, b=48),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0.0, bgcolor="rgba(19,28,46,0.85)", bordercolor="#263452", borderwidth=1),
    )
