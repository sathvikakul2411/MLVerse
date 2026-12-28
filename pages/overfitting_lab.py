"""Overfitting & Underfitting Lab page (Phase 7)."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from sklearn.datasets import make_moons, make_regression

from components.metric_cards import render_info_card, render_page_header
from core.model_analysis import run_hyperparameter_sweep, run_learning_curve_analysis
from core.preprocessing import PreprocessingConfig
from utils.helpers import infer_task_type
from visualization.learning_curves import plot_complexity_curve, plot_learning_curve


def _get_prep_config() -> PreprocessingConfig:
    saved = st.session_state.get("preprocessing_config")
    return saved if isinstance(saved, PreprocessingConfig) else PreprocessingConfig()


def render() -> None:
    """Render interactive Overfitting & Underfitting Lab."""
    render_page_header(
        title="Overfitting & Underfitting Lab",
        subtitle="Explore the bias-variance trade-off using real model complexity curves, noise controls, and leakage-free learning curves.",
        badge="Analysis & Labs",
    )

    render_info_card(
        "Bias-Variance Intuition",
        "• <b>Underfitting (High Bias):</b> Model is too simple — both train and validation scores stay low.<br/>"
        "• <b>Overfitting (High Variance):</b> Model memorizes training noise — train score is high, validation score drops.<br/>"
        "• <b>Regularization & Pruning:</b> Lowering <code>max_depth</code>, increasing <code>alpha</code>, or decreasing <code>C</code> controls complexity.",
        icon="📉",
    )

    source = st.radio(
        "Experiment data source",
        ["Active Workspace Dataset", "Synthetic Sandbox (Adjustable Noise & Size)"],
        horizontal=True,
        key="ovf_source",
    )

    if source.startswith("Synthetic"):
        s1, s2, s3 = st.columns(3)
        task = s1.selectbox("Task", ["classification", "regression"], format_func=str.title, key="ovf_syn_task")
        n_samp = int(s2.slider("Dataset size", 80, 600, 240, step=40, key="ovf_syn_n"))
        noise = float(s3.slider("Dataset noise", 0.05, 0.50, 0.25, step=0.05, key="ovf_syn_noise"))
        if task == "classification":
            X, y = make_moons(n_samples=n_samp, noise=noise, random_state=42)
            df = pd.DataFrame(X, columns=["x1", "x2"])
            df["target"] = y
        else:
            X, y = make_regression(n_samples=n_samp, n_features=4, n_informative=3, noise=noise * 80.0, random_state=42)
            df = pd.DataFrame(X, columns=["x1", "x2", "x3", "x4"])
            df["target"] = y
        target_col = "target"
        selected_features = [c for c in df.columns if c != target_col]
    else:
        ds = st.session_state.get("dataset")
        if ds is None:
            st.info("No active dataset loaded — switch to **Synthetic Sandbox** above or load data in **Dataset Explorer**.")
            return
        df = ds.df
        target_col = st.session_state.get("target_col")
        if target_col not in df.columns or target_col is None:
            st.warning("Select a target column in **Dataset Explorer** first, or switch to **Synthetic Sandbox**.")
            return
        inferred = infer_task_type(df[target_col])
        task = inferred if inferred in ("classification", "regression") else "classification"
        selected_features = [c for c in st.session_state.get("selected_features", []) if c in df.columns and c != target_col]
        if not selected_features:
            selected_features = [c for c in df.columns if c != target_col]

    theme = st.session_state.get("theme", "dark")
    tab_complex, tab_learn = st.tabs(["Model Complexity Curve", "Cross-Validated Learning Curve"])

    with tab_complex:
        algo = "Decision Tree" if task == "classification" else "Decision Tree Regressor"
        depths = st.multiselect(
            "Tree max_depth values",
            options=[1, 2, 3, 4, 5, 6, 8, 10, 14, 20],
            default=[1, 2, 3, 4, 6, 10, 14, 20],
            key=f"ovf_depths_{task}",
        )
        if st.button("Run Complexity Experiment", type="primary", key="btn_ovf_complex"):
            with st.spinner("Training Decision Trees across max_depth values..."):
                try:
                    res = run_hyperparameter_sweep(
                        df=df,
                        selected_features=selected_features,
                        target_col=target_col,
                        task=task,
                        algorithm=algo,
                        param_name="max_depth",
                        param_values=depths,
                        prep_config=_get_prep_config(),
                    )
                    st.session_state["ovf_complex_res"] = res
                except Exception as exc:
                    st.session_state["ovf_complex_res"] = None
                    st.error(f"Complexity experiment failed: {exc}")

        c_res = st.session_state.get("ovf_complex_res")
        if c_res is not None:
            st.plotly_chart(
                plot_complexity_curve(c_res.results_df, "max_depth", c_res.primary_metric, c_res.algorithm, theme=theme),
                width="stretch",
                key="ovf_chart_complexity",
            )
            st.dataframe(c_res.results_df, width="stretch", hide_index=True)

    with tab_learn:
        algo_opts = (
            ["Decision Tree", "Random Forest", "Logistic Regression", "K-Nearest Neighbors"]
            if task == "classification"
            else ["Decision Tree Regressor", "Random Forest Regressor", "Ridge Regression", "KNN Regressor"]
        )
        c1, c2, c3 = st.columns([1.4, 1.0, 1.0])
        lc_algo = c1.selectbox("Algorithm", options=algo_opts, key=f"ovf_lc_algo_{task}")
        max_d = int(c2.slider("max_depth (trees only)", 1, 20, 5, key="ovf_lc_depth"))
        cv_folds = int(c3.slider("CV folds", 2, 5, 3, key="ovf_lc_cv"))
        lc_params = {"max_depth": max_d} if "Tree" in lc_algo or "Forest" in lc_algo else None

        if st.button("Compute Learning Curve", type="primary", key="btn_ovf_lc"):
            with st.spinner(f"Computing {cv_folds}-fold leakage-free CV learning curve..."):
                try:
                    lc_res = run_learning_curve_analysis(
                        df=df,
                        selected_features=selected_features,
                        target_col=target_col,
                        task=task,
                        algorithm=lc_algo,
                        params=lc_params,
                        prep_config=_get_prep_config(),
                        cv_folds=cv_folds,
                    )
                    st.session_state["ovf_lc_res"] = lc_res
                except Exception as exc:
                    st.session_state["ovf_lc_res"] = None
                    st.error(f"Learning curve failed: {exc}")

        lc_res = st.session_state.get("ovf_lc_res")
        if lc_res is not None:
            for w in lc_res.warnings:
                st.warning(w)
            st.info(lc_res.diagnosis)
            st.plotly_chart(
                plot_learning_curve(lc_res.curve_df, lc_res.algorithm, lc_res.scoring_label, theme=theme),
                width="stretch",
                key="ovf_chart_learning",
            )
            st.dataframe(lc_res.curve_df, width="stretch", hide_index=True)
