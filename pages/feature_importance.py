"""Dedicated Feature Importance Explorer page (Phase 3)."""

from __future__ import annotations

import streamlit as st

from components.metric_cards import render_page_header
from core.feature_selector import SUPPORTED_ALGORITHMS
from pages.feature_intelligence import render_importance_section
from utils.helpers import infer_task_type


def render() -> None:
    """Render standalone Feature Importance Explorer reusing Phase 3 core engine."""
    render_page_header(
        title="Feature Importance Explorer",
        subtitle="Inspect native linear coefficients, tree impurity importance, and held-out permutation importance mapped back to original columns.",
        badge="Analysis & Labs",
    )

    ds = st.session_state.get("dataset")
    if ds is None:
        st.info("No active dataset loaded. Please load a dataset in **Dataset Explorer** first.")
        if st.button("Go to Dataset Explorer", type="primary", key="imp_go_explorer"):
            st.session_state["current_page"] = "dataset_explorer"
            st.rerun()
        return

    df = ds.df
    target_col = st.session_state.get("target_col")
    if target_col not in df.columns:
        target_col = None

    if target_col is None:
        st.warning("Select a target column in **Dataset Explorer** or **Feature Intelligence Center** to compute feature importance.")
        if st.button("Open Feature Intelligence Center", type="primary", key="imp_go_fi"):
            st.session_state["current_page"] = "feature_intelligence"
            st.rerun()
        return

    inferred = infer_task_type(df[target_col])
    task_key = inferred if inferred in SUPPORTED_ALGORITHMS else "classification"
    selected_algo = st.selectbox(
        f"Algorithm ({task_key.title()})",
        options=SUPPORTED_ALGORITHMS[task_key],
        key="imp_page_algo",
    )

    selected_features = [
        c for c in st.session_state.get("selected_features", []) if c in df.columns and c != target_col
    ]
    if not selected_features:
        selected_features = [c for c in df.columns if c != target_col]
        st.caption("No manual feature subset saved yet — evaluating all non-target columns.")

    render_importance_section(
        df=df,
        target_col=target_col,
        selected_algo=selected_algo,
        selected_features=selected_features,
        theme=st.session_state.get("theme", "dark"),
    )
