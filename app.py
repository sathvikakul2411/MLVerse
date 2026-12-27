"""MLVerse — ML Playground (Phase 1 Entry Point).

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from components.sidebar import render_sidebar
from pages import (
    classification,
    dataset_explorer,
    decision_boundary,
    feature_importance,
    feature_intelligence,
    home,
    preprocessing,
    upcoming,
)
from utils.constants import APP_NAME, APP_SUBTITLE, NAV_BY_ID, PALETTES


st.set_page_config(
    page_title=f"{APP_NAME} — {APP_SUBTITLE}",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_session_state() -> None:
    """Initialize core session state keys once per user session."""
    defaults = {
        "theme": "dark",
        "current_page": "home",
        "dataset": None,
        "dataset_id": None,
        "target_col": None,
        "selected_features": [],
        "experiments": [],
        "preprocessing_result": None,
        "preprocessing_config": None,
        "fi_selection_result": None,
        "fi_importance_result": None,
        "fi_comparison_result": None,
        "clf_result": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _inject_styles(theme: str) -> None:
    """Apply clean, responsive dark/light dashboard styling."""
    p = PALETTES.get(theme, PALETTES["dark"])
    st.markdown(
        f"""
        <style>
            .stApp {{
                background-color: {p['bg']};
                color: {p['text']};
            }}
            section[data-testid="stSidebar"] {{
                background-color: {p['surface']};
                border-right: 1px solid {p['border']};
            }}
            .mlv-brand {{
                display: flex;
                align-items: center;
                gap: 0.7rem;
                padding: 0.35rem 0 0.85rem 0;
            }}
            .mlv-brand-logo {{
                width: 2.35rem;
                height: 2.35rem;
                border-radius: 0.65rem;
                background: linear-gradient(135deg, {p['accent']}, #7c3aed);
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 1.25rem;
                color: #ffffff;
                flex-shrink: 0;
            }}
            .mlv-brand-name {{
                font-size: 1.15rem;
                font-weight: 700;
                line-height: 1.15;
                color: {p['text']};
            }}
            .mlv-brand-sub {{
                font-size: 0.72rem;
                color: {p['muted']};
                margin-top: 0.1rem;
            }}
            .mlv-active-ds {{
                background-color: {p['surface_alt']};
                border: 1px solid {p['border']};
                border-left: 3px solid {p['accent']};
                border-radius: 0.55rem;
                padding: 0.65rem 0.75rem;
                margin: 0.65rem 0 0.25rem 0;
            }}
            .mlv-active-ds-empty {{
                border-left-color: {p['muted']};
            }}
            .mlv-active-ds-label {{
                font-size: 0.62rem;
                font-weight: 700;
                letter-spacing: 0.08em;
                color: {p['muted']};
            }}
            .mlv-active-ds-name {{
                font-size: 0.88rem;
                font-weight: 600;
                color: {p['text']};
                margin: 0.15rem 0;
                word-break: break-word;
            }}
            .mlv-active-ds-meta {{
                font-size: 0.74rem;
                color: {p['muted']};
                line-height: 1.35;
            }}
            .mlv-nav-group {{
                font-size: 0.66rem;
                font-weight: 700;
                letter-spacing: 0.09em;
                text-transform: uppercase;
                color: {p['muted']};
                margin: 0.75rem 0 0.25rem 0.15rem;
            }}
            .mlv-page-header {{
                padding: 0.2rem 0 0.9rem 0;
                margin-bottom: 0.85rem;
                border-bottom: 1px solid {p['border']};
            }}
            .mlv-header-row {{
                display: flex;
                align-items: center;
                gap: 0.75rem;
                flex-wrap: wrap;
            }}
            .mlv-page-title {{
                margin: 0 !important;
                padding: 0 !important;
                font-size: 2rem !important;
                font-weight: 700 !important;
                color: {p['text']} !important;
            }}
            .mlv-page-subtitle {{
                margin: 0.35rem 0 0 0;
                color: {p['muted']};
                font-size: 0.98rem;
            }}
            .mlv-badge {{
                display: inline-block;
                padding: 0.2rem 0.65rem;
                border-radius: 999px;
                background-color: {p['surface_alt']};
                border: 1px solid {p['accent']};
                color: {p['accent']};
                font-size: 0.73rem;
                font-weight: 600;
                letter-spacing: 0.02em;
            }}
            .mlv-kpi-card {{
                background-color: {p['surface']};
                border: 1px solid {p['border']};
                border-radius: 0.75rem;
                padding: 0.95rem 1.05rem;
                margin-bottom: 0.5rem;
            }}
            .mlv-kpi-label {{
                font-size: 0.76rem;
                font-weight: 600;
                color: {p['muted']};
                text-transform: uppercase;
                letter-spacing: 0.04em;
            }}
            .mlv-kpi-value {{
                font-size: 1.65rem;
                font-weight: 700;
                color: {p['text']};
                margin-top: 0.15rem;
                line-height: 1.2;
            }}
            .mlv-kpi-cap {{
                font-size: 0.78rem;
                color: {p['muted']};
                margin-top: 0.2rem;
            }}
            .mlv-info-card {{
                background-color: {p['surface']};
                border: 1px solid {p['border']};
                border-radius: 0.75rem;
                padding: 0.95rem 1.05rem;
                margin-bottom: 0.5rem;
                min-height: 112px;
            }}
            .mlv-info-title {{
                font-size: 0.96rem;
                font-weight: 700;
                color: {p['text']};
                margin-bottom: 0.3rem;
            }}
            .mlv-info-body {{
                font-size: 0.86rem;
                color: {p['muted']};
                line-height: 1.45;
            }}
            .mlv-thin-hr {{
                border: none;
                border-top: 1px solid {p['border']};
                margin: 0.25rem 0 0.55rem 0;
            }}
            div[data-testid="stSidebar"] button {{
                text-align: left;
                justify-content: flex-start;
                font-size: 0.82rem;
                padding-top: 0.32rem;
                padding-bottom: 0.32rem;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Application main loop."""
    _init_session_state()
    # Inject initial styles and render sidebar (which may toggle theme)
    current_page = render_sidebar()
    _inject_styles(st.session_state.get("theme", "dark"))

    if current_page == "home":
        home.render()
    elif current_page == "dataset_explorer":
        dataset_explorer.render()
    elif current_page == "preprocessing":
        preprocessing.render()
    elif current_page == "classification":
        classification.render()
    elif current_page == "decision_boundary":
        decision_boundary.render()
    elif current_page == "feature_intelligence":
        feature_intelligence.render()
    elif current_page == "feature_importance":
        feature_importance.render()
    elif current_page in NAV_BY_ID:
        upcoming.render(current_page)
    else:
        st.error(f"Unknown route: {current_page}")


if __name__ == "__main__":
    main()
