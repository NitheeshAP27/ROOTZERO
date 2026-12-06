"""Design system tokens, safe HTML badges/cards, and Plotly scientific theme."""
import html
import streamlit as st

COLORS = {
    "bg": "#0b1220",
    "panel": "#131c2e",
    "panel_alt": "#1a253c",
    "border": "#263452",
    "text": "#e2e8f0",
    "muted": "#94a3b8",
    "teal": "#14b8a6",
    "teal_soft": "rgba(20, 184, 166, 0.14)",
    "amber": "#f59e0b",
    "amber_soft": "rgba(245, 158, 11, 0.14)",
    "red": "#ef4444",
    "red_soft": "rgba(239, 68, 68, 0.14)",
    "blue": "#38bdf8",
    "slate": "#64748b",
}

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(19, 28, 46, 0.0)",
    plot_bgcolor="rgba(11, 18, 32, 0.72)",
    font=dict(family="Inter, Segoe UI, Arial, sans-serif", color="#e2e8f0", size=12),
    margin=dict(l=56, r=28, t=54, b=48),
    legend=dict(bgcolor="rgba(19, 28, 46, 0.85)", bordercolor="#263452", borderwidth=1),
    xaxis=dict(gridcolor="#1e293b", zerolinecolor="#334155"),
    yaxis=dict(gridcolor="#1e293b", zerolinecolor="#334155"),
)


def inject_minimal_styles() -> None:
    """Apply lightweight, stable styling for compact spacing, uniform cards, and badges."""
    st.markdown(
        """
        <style>
        .block-container,
        [data-testid="stMainBlockContainer"] {
            padding-top: 1.5rem !important;
            padding-bottom: 2.0rem !important;
        }
        h1 {
            font-size: 1.85rem !important;
            margin-top: 0 !important;
            margin-bottom: 0.25rem !important;
            line-height: 1.18 !important;
        }
        h2, h3 {
            margin-top: 0.85rem !important;
            margin-bottom: 0.4rem !important;
        }
        .rz-panel {
            background-color: #131c2e;
            border: 1px solid #263452;
            border-radius: 8px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.65rem;
        }
        .rz-kpi-card {
            min-height: 112px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        .rz-hero {
            background-color: #131c2e;
            border: 1px solid #263452;
            border-left: 4px solid #14b8a6;
            border-radius: 8px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 0.85rem;
        }
        .rz-brand-kicker {
            color: #2dd4bf;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.10em;
            text-transform: uppercase;
            margin-bottom: 0.3rem;
        }
        .rz-hero-headline {
            color: #f8fafc;
            font-size: 1.85rem;
            font-weight: 750;
            line-height: 1.18;
            margin: 0 0 0.35rem 0;
        }
        .rz-hero-tagline {
            color: #cbd5e1;
            font-size: 0.98rem;
            font-weight: 500;
            margin: 0;
        }
        .rz-workflow-step {
            background-color: #131c2e;
            border: 1px solid #263452;
            border-top: 3px solid #14b8a6;
            border-radius: 6px;
            padding: 0.65rem 0.75rem;
            min-height: 92px;
        }
        .rz-workflow-title {
            color: #f8fafc;
            font-size: 0.86rem;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }
        .rz-workflow-desc {
            color: #94a3b8;
            font-size: 0.77rem;
            line-height: 1.35;
        }
        .rz-kpi-label {
            color: #94a3b8;
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.18rem;
        }
        .rz-kpi-value {
            color: #f8fafc;
            font-size: 1.48rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .rz-kpi-sub {
            color: #94a3b8;
            font-size: 0.78rem;
            margin-top: 0.22rem;
            line-height: 1.3;
        }
        .rz-badge {
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 4px;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.04em;
        }
        .rz-badge-teal { background: rgba(20, 184, 166, 0.16); color: #2dd4bf; border: 1px solid #14b8a6; }
        .rz-badge-amber { background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid #f59e0b; }
        .rz-badge-red { background: rgba(239, 68, 68, 0.16); color: #f87171; border: 1px solid #ef4444; }
        .rz-badge-slate { background: rgba(100, 116, 139, 0.20); color: #cbd5e1; border: 1px solid #64748b; }
        .rz-badge-blue { background: rgba(56, 189, 248, 0.16); color: #7dd3fc; border: 1px solid #38bdf8; }
        .rz-subtitle { color: #94a3b8; font-size: 0.92rem; margin-top: -0.15rem; margin-bottom: 0.75rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "", accent: str = "teal") -> None:
    border_col = COLORS.get(accent, COLORS["teal"])
    st.markdown(
        f"""
        <div class="rz-panel rz-kpi-card" style="border-left: 3px solid {border_col};">
            <div class="rz-kpi-label">{html.escape(label)}</div>
            <div class="rz-kpi-value">{html.escape(value)}</div>
            <div class="rz-kpi-sub">{html.escape(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def decision_badge_html(category: str) -> str:
    cat = (category or "ABSTAIN").upper()
    cls = {
        "PREVENT": "rz-badge-teal",
        "MITIGATE": "rz-badge-amber",
        "ABSTAIN": "rz-badge-slate",
        "FORCED": "rz-badge-red",
        "SUPPORTED": "rz-badge-teal",
        "UNCERTAIN": "rz-badge-amber",
        "JOINT": "rz-badge-blue",
        "SINGLE": "rz-badge-slate",
    }.get(cat, "rz-badge-slate")
    return f'<span class="rz-badge {cls}">{html.escape(cat)}</span>'
