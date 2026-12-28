"""MLVerse — ML Playground (v1.0.0 Release Entry Point).

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from components.metric_cards import render_app_header
from components.sidebar import render_sidebar
from pages import (
    classification,
    clustering,
    comparison,
    dataset_explorer,
    decision_boundary,
    dimensionality_reduction,
    ensemble,
    experiment_history,
    feature_importance,
    feature_intelligence,
    home,
    hyperparameter_analyzer,
    learning_center,
    model_export,
    overfitting_lab,
    preprocessing,
    recommendation,
    regression,
    regression_explorer,
    upcoming,
)
from utils.constants import APP_NAME, APP_SUBTITLE, NAV_BY_ID
from utils.theme import get_theme_css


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
        "reg_result": None,
        "reg_comparison": None,
        "reg_curr_curve": None,
        "reg_prev_curve": None,
        "clu_result": None,
        "dr_result": None,
        "ens_result": None,
        "hp_result": None,
        "cmp_result": None,
        "ovf_complex_res": None,
        "ovf_lc_res": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _inject_styles(theme: str) -> None:
    """Apply centralized, cohesive dark/light dashboard styling."""
    st.markdown(get_theme_css(theme), unsafe_allow_html=True)


def main() -> None:
    """Application main loop."""
    _init_session_state()
    # Render sidebar (which may toggle theme), then inject active theme CSS and app header
    current_page = render_sidebar()
    active_theme = st.session_state.get("theme", "dark")
    _inject_styles(active_theme)
    render_app_header(current_page, active_theme)

    if current_page == "home":
        home.render()
    elif current_page == "dataset_explorer":
        dataset_explorer.render()
    elif current_page == "preprocessing":
        preprocessing.render()
    elif current_page == "classification":
        classification.render()
    elif current_page == "regression":
        regression.render()
    elif current_page == "clustering":
        clustering.render()
    elif current_page == "dimensionality_reduction":
        dimensionality_reduction.render()
    elif current_page == "ensemble":
        ensemble.render()
    elif current_page == "hyperparameter_analyzer":
        hyperparameter_analyzer.render()
    elif current_page == "comparison":
        comparison.render()
    elif current_page == "overfitting_lab":
        overfitting_lab.render()
    elif current_page == "recommendation":
        recommendation.render()
    elif current_page == "experiment_history":
        experiment_history.render()
    elif current_page == "learning_center":
        learning_center.render()
    elif current_page == "model_export":
        model_export.render()
    elif current_page == "regression_explorer":
        regression_explorer.render()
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
