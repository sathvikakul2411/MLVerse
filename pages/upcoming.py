"""Clean placeholder view for modules scheduled in upcoming phases."""

from __future__ import annotations

import streamlit as st

from components.metric_cards import render_info_card, render_page_header
from utils.constants import NAV_BY_ID


PHASE_SUMMARIES = {
    2: "Preprocessing pipeline (imputation, encoding, scaling, split), algorithm-specific feature recommendations, automatic feature selection methods, and all 15 classification algorithms.",
    3: "Feature importance explorer (native + permutation), decision boundary visualization, and full classification evaluation (ROC/PR curves, confusion matrix).",
    4: "All 15 regression algorithms, regression curve explorer, residual analysis, and testing.",
    5: "Ensemble learning playground, clustering algorithms (K-Means, DBSCAN, Agglomerative, Hierarchical), and dimensionality reduction (PCA, t-SNE, Truncated SVD).",
    6: "Hyperparameter impact analyzer, algorithm comparison engine, overfitting & underfitting lab, and A/B/C feature selection experiments.",
    7: "Automatic algorithm recommendations, full ML Learning Center, experiment history, and joblib model export.",
}


def render(page_id: str) -> None:
    """Display an honest status page for an upcoming phase module."""
    item = NAV_BY_ID.get(page_id)
    if item is None:
        st.error(f"Unknown page identifier: '{page_id}'.")
        return

    phase = item["phase"]
    render_page_header(
        title=f"{item['icon']} {item['label']}",
        subtitle=f"Scheduled for Phase {phase} of the MLVerse development plan.",
        badge=f"Upcoming · Phase {phase}",
    )

    render_info_card(
        f"What will be delivered in Phase {phase}",
        PHASE_SUMMARIES.get(phase, "Planned platform module."),
        icon="🛠️",
    )

    st.info(
        "No placeholder metrics or fake charts are shown here. "
        "Return to **Dataset Explorer** or **Feature Intelligence Center** to explore your data in Phase 1."
    )

    if st.button("Back to Dataset Explorer", type="primary"):
        st.session_state["current_page"] = "dataset_explorer"
        st.rerun()
