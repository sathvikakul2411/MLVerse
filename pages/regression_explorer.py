"""Dedicated Regression Curve Explorer page (Phase 5)."""

from __future__ import annotations

import streamlit as st

from components.metric_cards import render_page_header
from core.feature_analyzer import detect_column_type
from core.model_factory import is_xgboost_available
from core.preprocessing import PreprocessingConfig
from core.regression_factory import ALL_REGRESSOR_NAMES
from pages.regression import render_regression_hyperparameters
from utils.theme import apply_plotly_theme
from visualization.regression_plots import build_regression_curve_figure


def render() -> None:
    """Render standalone 1D Regression Curve Explorer with previous vs current comparison."""
    render_page_header(
        title="Regression Curve Explorer",
        subtitle="Interactively fit 1D regression curves on a single numeric feature, adjust hyperparameters, and compare previous vs current runs.",
        badge="Visual Explorer",
    )

    ds = st.session_state.get("dataset")
    if ds is None:
        st.info("No active dataset loaded. Load a regression dataset in **Dataset Explorer** first.")
        if st.button("Go to Dataset Explorer", type="primary", key="re_go_explorer"):
            st.session_state["current_page"] = "dataset_explorer"
            st.rerun()
        return

    df = ds.df
    target_col = st.session_state.get("target_col")
    if target_col not in df.columns:
        target_col = None

    if target_col is None:
        st.warning("Select a numeric target column in **Dataset Explorer** or **Regression Playground** first.")
        return

    num_cols = [c for c in df.columns if c != target_col and detect_column_type(df[c]) == "numerical"]
    if not num_cols:
        st.warning("No numerical input feature available for a 1D regression curve.")
        return

    xgb_ok = is_xgboost_available()
    avail_algos = [a for a in ALL_REGRESSOR_NAMES if (a != "XGBoost Regressor" or xgb_ok)]
    c1, c2 = st.columns([1.4, 1.4])
    algo = c1.selectbox("Regression algorithm", options=avail_algos, index=1, key="re_algo")  # Polynomial default
    feat = c2.selectbox("Single input feature (X)", options=num_cols, index=0, key="re_feat")

    with st.expander("Hyperparameters", expanded=True):
        params = render_regression_hyperparameters(algo, key_prefix="re")

    prep_cfg = st.session_state.get("preprocessing_config")
    if not isinstance(prep_cfg, PreprocessingConfig):
        prep_cfg = PreprocessingConfig()

    if st.button("Fit & Plot Regression Curve", type="primary", key="btn_re_plot"):
        try:
            fig, info = build_regression_curve_figure(
                df=df,
                feature_col=feat,
                target_col=target_col,
                algorithm=algo,
                params=params,
                prep_config=prep_cfg,
                theme=st.session_state.get("theme", "dark"),
            )
            prev = st.session_state.get("reg_curr_curve")
            if prev is not None:
                st.session_state["reg_prev_curve"] = prev
            st.session_state["reg_curr_curve"] = (fig, info)
        except Exception as exc:
            st.error(f"Could not fit regression curve: {exc}")

    curr = st.session_state.get("reg_curr_curve")
    prev = st.session_state.get("reg_prev_curve")

    if curr is None:
        st.info("Click **Fit & Plot Regression Curve** to visualize an honest 1D fit.")
        return

    curr_fig, curr_info = curr
    active_theme = st.session_state.get("theme", "dark")
    st.plotly_chart(apply_plotly_theme(curr_fig, active_theme), width="stretch", key="re_chart_curr")
    m1, m2, m3 = st.columns(3)
    m1.metric("Current R²", f"{curr_info['r2_1d']:.4f}")
    m2.metric("Current RMSE", f"{curr_info['rmse_1d']:.4f}")
    m3.metric("Train / Test Rows", f"{curr_info['n_train']} / {curr_info['n_test']}")

    if prev is not None:
        prev_fig, prev_info = prev
        with st.expander(f"Compare with Previous Run ({prev_info['algorithm']} on `{prev_info['feature']}`)", expanded=False):
            c_p, c_c = st.columns(2)
            c_p.metric("Previous R²", f"{prev_info['r2_1d']:.4f}", f"RMSE: {prev_info['rmse_1d']:.4f}")
            c_c.metric(
                "Current R²",
                f"{curr_info['r2_1d']:.4f}",
                f"{curr_info['r2_1d'] - prev_info['r2_1d']:+.4f} vs prev",
            )
            st.plotly_chart(apply_plotly_theme(prev_fig, active_theme), width="stretch", key="re_chart_prev")
