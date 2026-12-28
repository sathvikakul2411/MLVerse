"""Unified Algorithm Comparison page (Phase 7) — Classification, Regression & Clustering."""

from __future__ import annotations

import streamlit as st

from components.metric_cards import render_page_header
from core.clustering import CLUSTERING_ALGORITHMS
from core.experiment_manager import log_experiment
from core.model_analysis import compare_models_unified
from core.model_factory import ALL_CLASSIFIER_NAMES, is_xgboost_available
from core.preprocessing import PreprocessingConfig
from core.regression_factory import ALL_REGRESSOR_NAMES
from utils.helpers import infer_task_type
from visualization.hyperparameter_plots import plot_unified_comparison


def _get_prep_config() -> PreprocessingConfig:
    saved = st.session_state.get("preprocessing_config")
    return saved if isinstance(saved, PreprocessingConfig) else PreprocessingConfig()


def render() -> None:
    """Render unified Algorithm Comparison Engine."""
    render_page_header(
        title="Algorithm Comparison",
        subtitle="Benchmark multiple classification, regression, or clustering algorithms under identical conditions and rank by your chosen metric.",
        badge="Analysis & Labs",
    )

    ds = st.session_state.get("dataset")
    if ds is None:
        st.info("No active dataset loaded. Load a dataset in **Dataset Explorer** first.")
        if st.button("Go to Dataset Explorer", type="primary", key="cmp_go_explorer"):
            st.session_state["current_page"] = "dataset_explorer"
            st.rerun()
        return

    df = ds.df
    dataset_key = st.session_state.get("dataset_id", "default_ds")
    target_col = st.session_state.get("target_col")
    if target_col not in df.columns:
        target_col = None

    inferred = infer_task_type(df[target_col]) if target_col else "clustering"
    def_idx = {"classification": 0, "regression": 1, "clustering": 2}.get(inferred, 0)

    c1, c2, c3 = st.columns([1.0, 1.3, 1.2])
    task = c1.selectbox("Task type", ["classification", "regression", "clustering"], index=def_idx, format_func=str.title, key="cmp_task")

    if task != "clustering":
        t_opts = ["— Select Target —"] + list(df.columns)
        t_idx = t_opts.index(target_col) if target_col in t_opts else 0
        chosen_t = c2.selectbox("Target column", options=t_opts, index=t_idx, key=f"cmp_target_{dataset_key}")
        new_t = None if chosen_t.startswith("— Select") else chosen_t
        if new_t != target_col:
            st.session_state["target_col"] = new_t
            st.session_state["cmp_result"] = None
            st.rerun()
    else:
        c2.info("Clustering runs strictly without target labels.")

    metric_opts = {
        "classification": ["Accuracy", "F1 (weighted)", "Precision", "Recall", "ROC-AUC", "Train Time (ms)"],
        "regression": ["R²", "RMSE", "MAE", "MSE", "Train Time (ms)"],
        "clustering": ["Silhouette", "Davies-Bouldin", "Calinski-Harabasz", "Train Time (ms)"],
    }[task]
    rank_metric = c3.selectbox("Rank models by", options=metric_opts, key=f"cmp_metric_{task}")

    xgb_ok = is_xgboost_available()
    if task == "classification":
        all_opts = [a for a in ALL_CLASSIFIER_NAMES if ("XGBoost" not in a or xgb_ok)]
        defaults = [a for a in ["Logistic Regression", "K-Nearest Neighbors", "Decision Tree", "Random Forest", "Gradient Boosting"] if a in all_opts]
    elif task == "regression":
        all_opts = [a for a in ALL_REGRESSOR_NAMES if ("XGBoost" not in a or xgb_ok)]
        defaults = [a for a in ["Linear Regression", "Ridge Regression", "Random Forest Regressor", "SVR", "Gradient Boosting Regressor"] if a in all_opts]
    else:
        all_opts = list(CLUSTERING_ALGORITHMS)
        defaults = ["K-Means", "DBSCAN", "Agglomerative Clustering"]

    chosen_algos = st.multiselect("Algorithms to compare", options=all_opts, default=defaults, key=f"cmp_algos_{task}")
    selected_features = [c for c in st.session_state.get("selected_features", []) if c in df.columns and c != target_col]
    if not selected_features:
        selected_features = [c for c in df.columns if c not in (target_col, "true_cluster_ref")]

    if st.button(f"⚖️ Run {task.title()} Comparison ({len(chosen_algos)} models)", type="primary", key="btn_run_cmp"):
        with st.spinner("Training selected algorithms under identical preprocessing & split..."):
            try:
                comp_df, warns = compare_models_unified(
                    df=df,
                    selected_features=selected_features,
                    target_col=target_col,
                    task=task,
                    algorithms=chosen_algos,
                    rank_metric=rank_metric,
                    prep_config=_get_prep_config(),
                )
                st.session_state["cmp_result"] = (task, rank_metric, comp_df, warns)
                if not comp_df.empty and rank_metric in comp_df.columns:
                    top = comp_df.iloc[0]
                    top_val = float(top[rank_metric]) if top[rank_metric] == top[rank_metric] else None
                    log_experiment(
                        st.session_state,
                        task=task,
                        dataset_name=ds.name,
                        algorithm=f"Comparison (Top: {top['Algorithm']})",
                        features=selected_features,
                        hyperparameters={"algorithms": len(chosen_algos), "rank_by": rank_metric},
                        metrics={rank_metric: top_val} if top_val is not None else {},
                        primary_metric=rank_metric,
                        primary_score=top_val,
                        train_time_ms=float(comp_df["Train Time (ms)"].sum()),
                    )
            except Exception as exc:
                st.session_state["cmp_result"] = None
                st.error(f"Comparison failed: {exc}")

    pack = st.session_state.get("cmp_result")
    if pack is None:
        return

    res_task, res_metric, comp_df, warns = pack
    for w in warns:
        st.warning(w)

    st.plotly_chart(
        plot_unified_comparison(comp_df, res_metric, res_task, theme=st.session_state.get("theme", "dark")),
        width="stretch",
        key="cmp_chart_ranking",
    )
    st.dataframe(comp_df, width="stretch", hide_index=True)
    st.caption("Different algorithms make different bias-variance and structural assumptions — rankings reflect this dataset and split only.")
