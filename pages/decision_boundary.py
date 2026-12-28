"""Dedicated Decision Boundary Explorer page (Phase 4)."""

from __future__ import annotations

import streamlit as st

from components.metric_cards import render_page_header
from core.feature_analyzer import detect_column_type
from core.model_factory import ALL_CLASSIFIER_NAMES, is_xgboost_available
from core.preprocessing import PreprocessingConfig
from pages.classification import render_hyperparameter_controls
from visualization.classification_plots import build_decision_boundary_figure


def render() -> None:
    """Render standalone interactive 2D decision boundary explorer."""
    render_page_header(
        title="Decision Boundary Explorer",
        subtitle="Visualize decision regions, boundaries, and misclassified points across classification algorithms.",
        badge="Visual Explorer",
    )

    ds = st.session_state.get("dataset")
    if ds is None:
        st.info("No active dataset loaded. Load a classification dataset in **Dataset Explorer** first.")
        if st.button("Go to Dataset Explorer", type="primary", key="db_go_explorer"):
            st.session_state["current_page"] = "dataset_explorer"
            st.rerun()
        return

    df = ds.df
    target_col = st.session_state.get("target_col")
    if target_col not in df.columns:
        target_col = None

    if target_col is None:
        st.warning("Select a discrete target column in **Dataset Explorer** or **Classification Playground** first.")
        return

    xgb_ok = is_xgboost_available()
    available_algos = [a for a in ALL_CLASSIFIER_NAMES if (a != "XGBoost" or xgb_ok)]
    c1, c2, c3 = st.columns([1.4, 1.2, 1.0])
    algo = c1.selectbox("Classifier", options=available_algos, index=min(3, len(available_algos) - 1), key="db_algo")
    mode = c2.radio("Projection mode", ["Two Original Features", "PCA 2D Projection"], horizontal=True, key="db_mode")
    res_slider = int(c3.slider("Mesh resolution", 60, 200, 140, step=20, key="db_res"))

    selected_features = [c for c in st.session_state.get("selected_features", []) if c in df.columns and c != target_col]
    if not selected_features:
        selected_features = [c for c in df.columns if c != target_col]

    x_feat, y_feat = None, None
    if mode == "Two Original Features":
        num_cols = [c for c in selected_features if detect_column_type(df[c]) == "numerical"]
        if len(num_cols) < 2:
            st.warning("Need at least 2 numerical features. Switch to **PCA 2D Projection**.")
            return
        fx, fy = st.columns(2)
        x_feat = fx.selectbox("X-axis feature", options=num_cols, index=0, key="db_x")
        y_feat = fy.selectbox("Y-axis feature", options=num_cols, index=min(1, len(num_cols) - 1), key="db_y")

    with st.expander("Hyperparameters", expanded=True):
        params = render_hyperparameter_controls(algo, key_prefix="db")

    prep_cfg = st.session_state.get("preprocessing_config")
    if not isinstance(prep_cfg, PreprocessingConfig):
        prep_cfg = PreprocessingConfig()

    try:
        fig, info = build_decision_boundary_figure(
            df=df,
            selected_features=selected_features,
            target_col=target_col,
            algorithm=algo,
            params=params,
            prep_config=prep_cfg,
            mode="two_features" if mode == "Two Original Features" else "pca",
            x_feature=x_feat,
            y_feature=y_feat,
            grid_resolution=res_slider,
            theme=st.session_state.get("theme", "dark"),
        )
        st.plotly_chart(fig, width="stretch", key="db_page_chart_boundary")
        m1, m2, m3 = st.columns(3)
        m1.metric("2D Test Accuracy", f"{info['accuracy_2d']:.4f}")
        m2.metric("Misclassified Points", f"{info['misclassified']} / {info['n_test']}")
        m3.metric("Mode", "Exact 2D" if info["mode"] == "two_features" else "PCA 2D Projection")
        if info["mode"] == "pca":
            st.warning(info["note"])
        else:
            st.caption(info["note"])
    except Exception as exc:
        st.error(f"Could not build decision boundary: {exc}")
