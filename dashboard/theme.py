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
    plot_bgcolor="rgba(11, 18, 32, 0.65)",
    font=dict(family="Inter, Segoe UI, Arial, sans-serif", color="#e2e8f0", size=12),
    margin=dict(l=52, r=24, t=44, b=46),
    legend=dict(bgcolor="rgba(19, 28, 46, 0.75)", bordercolor="#263452", borderwidth=1),
    xaxis=dict(gridcolor="#1e293b", zerolinecolor="#334155"),
    yaxis=dict(gridcolor="#1e293b", zerolinecolor="#334155"),
)


def inject_minimal_styles() -> None:
    """Apply lightweight, stable styling for scientific panels and badges."""
    st.markdown(
        """
        <style>
        .rz-panel {
            background-color: #131c2e;
            border: 1px solid #263452;
            border-radius: 8px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
        }
        .rz-kpi-label {
            color: #94a3b8;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.2rem;
        }
        .rz-kpi-value {
            color: #f8fafc;
            font-size: 1.55rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .rz-kpi-sub {
            color: #94a3b8;
            font-size: 0.80rem;
            margin-top: 0.25rem;
        }
        .rz-badge {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 4px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
        }
        .rz-badge-teal { background: rgba(20, 184, 166, 0.16); color: #2dd4bf; border: 1px solid #14b8a6; }
        .rz-badge-amber { background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid #f59e0b; }
        .rz-badge-red { background: rgba(239, 68, 68, 0.16); color: #f87171; border: 1px solid #ef4444; }
        .rz-badge-slate { background: rgba(100, 116, 139, 0.20); color: #cbd5e1; border: 1px solid #64748b; }
        .rz-subtitle { color: #94a3b8; font-size: 0.95rem; margin-top: -0.35rem; margin-bottom: 0.9rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "", accent: str = "teal") -> None:
    border_col = COLORS.get(accent, COLORS["teal"])
    st.markdown(
        f"""
        <div class="rz-panel" style="border-left: 3px solid {border_col};">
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
    }.get(cat, "rz-badge-slate")
    return f'<span class="rz-badge {cls}">{html.escape(cat)}</span>'
