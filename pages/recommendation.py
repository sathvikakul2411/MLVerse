"""Automatic Algorithm Recommendation page (Phase 7)."""

from __future__ import annotations

import streamlit as st

from components.metric_cards import render_info_card, render_kpi_row, render_page_header
from core.recommendation import recommend_algorithms


def render() -> None:
    """Render Algorithm Recommendation Engine page."""
    render_page_header(
        title="Algorithm Recommendation",
        subtitle="Inspect dataset characteristics and receive a technically justified shortlist of candidate algorithms — never claiming a universal winner.",
        badge="Learning & History",
    )

    ds = st.session_state.get("dataset")
    if ds is None:
        st.info("No active dataset loaded. Load a dataset in **Dataset Explorer** first.")
        if st.button("Go to Dataset Explorer", type="primary", key="rec_go_explorer"):
            st.session_state["current_page"] = "dataset_explorer"
            st.rerun()
        return

    df = ds.df
    dataset_key = st.session_state.get("dataset_id", "default_ds")
    target_col = st.session_state.get("target_col")
    if target_col not in df.columns:
        target_col = None

    c1, c2 = st.columns([1.4, 1.0])
    with c1:
        t_opts = ["— None (Clustering / Unsupervised) —"] + list(df.columns)
        t_idx = t_opts.index(target_col) if target_col in t_opts else 0
        chosen_t = st.selectbox("Target column (explicit)", options=t_opts, index=t_idx, key=f"rec_target_{dataset_key}")
        new_t = None if chosen_t.startswith("— None") else chosen_t
        if new_t != target_col:
            st.session_state["target_col"] = new_t
            st.rerun()

    override = c2.selectbox(
        "Task override",
        ["Auto-detect", "classification", "regression", "clustering"],
        key="rec_task_override",
    )
    task_override = None if override == "Auto-detect" else override

    rep = recommend_algorithms(df, target_col=target_col, task_override=task_override)

    render_kpi_row(
        [
            ("Task Type", rep.task_type.title(), f"{rep.n_classes} classes" if rep.n_classes else "Continuous / Unsupervised"),
            ("Dataset Size", f"{rep.n_rows:,} × {rep.n_features}", f"{rep.n_numeric} num · {rep.n_categorical} cat · {rep.n_boolean} bool"),
            ("Missing Cells", f"{rep.missing_pct:.2f}%", "Total across dataset"),
            ("Imbalance Ratio", f"{rep.imbalance_ratio:.2f}:1" if rep.imbalance_ratio else "N/A", "Negatives: " + ("Yes" if rep.has_negatives else "No")),
        ]
    )

    for note in rep.general_notes:
        st.info(note)

    st.markdown("### Recommended Shortlist")
    for s in rep.suggestions:
        render_info_card(
            f"{s.algorithm} — Heuristic Fit Score: {s.suitability_score}/100",
            f"<b>Why consider it:</b> {s.reason}<br/>"
            f"<b>Limitations:</b> {s.limitations}<br/>"
            f"<b>Scaling:</b> <code>{s.scaling_needed}</code>",
            icon="🧭",
        )

    c_go1, c_go2 = st.columns(2)
    if c_go1.button("Compare Recommended Models in Algorithm Comparison", type="primary", width="stretch", key="rec_go_cmp"):
        st.session_state["current_page"] = "comparison"
        st.rerun()
    if rep.task_type == "classification" and c_go2.button("Open Classification Playground", width="stretch", key="rec_go_clf"):
        st.session_state["current_page"] = "classification"
        st.rerun()
    elif rep.task_type == "regression" and c_go2.button("Open Regression Playground", width="stretch", key="rec_go_reg"):
        st.session_state["current_page"] = "regression"
        st.rerun()
    elif rep.task_type == "clustering" and c_go2.button("Open Clustering Playground", width="stretch", key="rec_go_clu"):
        st.session_state["current_page"] = "clustering"
        st.rerun()
