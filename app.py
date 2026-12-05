"""ROOTZERO — Causal Intelligence Command Centre (Streamlit Entry Point)."""
import streamlit as st

from dashboard.pages import (
    render_causal_arena,
    render_drift_lab,
    render_evidence_ledger,
    render_intervention_studio,
    render_investigation_lab,
    render_overview,
    render_scientific_benchmark,
)
from dashboard.state import init_session_defaults
from dashboard.theme import inject_minimal_styles

PAGES = {
    "Overview": render_overview,
    "Causal Arena": render_causal_arena,
    "Causal Investigation Lab": render_investigation_lab,
    "Intervention Studio": render_intervention_studio,
    "Continuous Causal Drift Lab": render_drift_lab,
    "Scientific Benchmark": render_scientific_benchmark,
    "Evidence Ledger": render_evidence_ledger,
}


def main() -> None:
    st.set_page_config(
        page_title="ROOTZERO — Causal Intelligence Command Centre",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_minimal_styles()
    init_session_defaults()

    with st.sidebar:
        st.markdown("### ROOTZERO")
        st.caption("SNH-AI-01 | CausalTwin")
        page_names = list(PAGES.keys())
        cur_page = st.session_state.get("nav_page", "Overview")
        idx = page_names.index(cur_page) if cur_page in page_names else 0
        selected = st.radio("Navigation", page_names, index=idx, key="sidebar_nav_radio")
        st.session_state["nav_page"] = selected
        st.divider()

    PAGES[st.session_state["nav_page"]]()


if __name__ == "__main__":
    main()
