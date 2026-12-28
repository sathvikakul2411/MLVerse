"""Ensemble Learning Playground page (Phase 6)."""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from components.metric_cards import render_info_card, render_kpi_row, render_page_header
from core.ensemble import (
    BASE_CLF_OPTIONS,
    BASE_REG_OPTIONS,
    ENSEMBLE_CLF_NAMES,
    ENSEMBLE_CONCEPTS,
    ENSEMBLE_REG_NAMES,
    EnsembleComparisonResult,
    run_ensemble_experiment,
)
from core.model_factory import is_xgboost_available
from core.preprocessing import PreprocessingConfig
from utils.helpers import infer_task_type
from visualization.comparison_plots import plot_ensemble_comparison


def _get_prep_config() -> PreprocessingConfig:
    saved = st.session_state.get("preprocessing_config")
    return saved if isinstance(saved, PreprocessingConfig) else PreprocessingConfig()


def render() -> None:
    """Render the Phase 6 Ensemble Learning Playground."""
    render_page_header(
        title="Ensemble Learning Playground",
        subtitle="Configure Voting, Bagging, Boosting, and Stacking ensembles and benchmark them directly against their individual base estimators.",
        badge="Model Playground",
    )

    with st.expander("📚 Core Ensemble Concepts (Bagging, Boosting, Voting, Stacking)", expanded=False):
        c1, c2 = st.columns(2)
        items = list(ENSEMBLE_CONCEPTS.items())
        for i, (term, desc) in enumerate(items):
            (c1 if i % 2 == 0 else c2).markdown(f"**{term}:** {desc}")

    ds = st.session_state.get("dataset")
    if ds is None:
        st.info("No active dataset loaded. Load a dataset in **Dataset Explorer** first.")
        if st.button("Go to Dataset Explorer", type="primary", key="ens_go_explorer"):
            st.session_state["current_page"] = "dataset_explorer"
            st.rerun()
        return

    df = ds.df
    dataset_key = st.session_state.get("dataset_id", "default_ds")
    target_col = st.session_state.get("target_col")
    if target_col not in df.columns:
        target_col = None

    c_t, c_task, c_ens = st.columns([1.3, 0.9, 1.5])
    with c_t:
        t_opts = ["— Select Target —"] + list(df.columns)
        t_idx = t_opts.index(target_col) if target_col in t_opts else 0
        chosen_t = st.selectbox("Target column (explicit)", options=t_opts, index=t_idx, key=f"ens_target_{dataset_key}")
        new_t = None if chosen_t.startswith("— Select") else chosen_t
        if new_t != target_col:
            st.session_state["target_col"] = new_t
            st.session_state["selected_features"] = [c for c in st.session_state.get("selected_features", []) if c != new_t]
            st.session_state["ens_result"] = None
            st.rerun()

    inferred = infer_task_type(df[target_col]) if target_col else "classification"
    def_task_idx = 1 if inferred == "regression" else 0
    with c_task:
        task = st.selectbox("Task", ["classification", "regression"], index=def_task_idx, format_func=str.title, key="ens_task")

    xgb_ok = is_xgboost_available()
    ens_options = ENSEMBLE_CLF_NAMES if task == "classification" else ENSEMBLE_REG_NAMES
    with c_ens:
        ensemble_name = st.selectbox(
            "Ensemble strategy",
            options=ens_options,
            format_func=lambda n: f"{n} (optional — not installed)" if ("XGBoost" in n and not xgb_ok) else n,
            key=f"ens_algo_{task}",
        )

    is_xgb_missing = "XGBoost" in ensemble_name and not xgb_ok
    if is_xgb_missing:
        st.warning("Optional dependency **`xgboost`** is not installed. Run `pip install xgboost` or choose Gradient Boosting.")

    if target_col is None:
        st.info("Select a target column above to run an ensemble comparison experiment.")
        return

    selected_features = [c for c in st.session_state.get("selected_features", []) if c in df.columns and c != target_col]
    if not selected_features:
        selected_features = [c for c in df.columns if c != target_col]

    params: Dict[str, Any] = {}
    with st.expander("⚙️ Ensemble Configuration", expanded=True):
        if ensemble_name in ("Voting Classifier", "Voting Regressor"):
            b_opts = BASE_CLF_OPTIONS if task == "classification" else BASE_REG_OPTIONS
            b_def = ["Logistic Regression", "Decision Tree", "KNN"] if task == "classification" else ["Ridge Regression", "Decision Tree", "KNN"]
            params["base_models"] = st.multiselect("Base estimators (pick ≥ 2)", b_opts, default=b_def, key=f"ens_vote_{task}")
            if ensemble_name == "Voting Classifier":
                params["voting"] = st.radio("Voting mode", ["soft", "hard"], horizontal=True, key="ens_vote_mode")
        elif ensemble_name in ("Stacking Classifier", "Stacking Regressor"):
            b_opts = BASE_CLF_OPTIONS if task == "classification" else BASE_REG_OPTIONS
            b_def = ["Logistic Regression", "Decision Tree", "KNN"] if task == "classification" else ["Ridge Regression", "Decision Tree", "KNN"]
            c1, c2 = st.columns([2, 1])
            params["base_models"] = c1.multiselect("Base estimators (pick ≥ 2)", b_opts, default=b_def, key=f"ens_stack_{task}")
            params["cv"] = int(c2.slider("Internal CV folds", 2, 5, 3, key=f"ens_stack_cv_{task}"))
        elif ensemble_name in ("Bagging Classifier", "Bagging Regressor"):
            b_opts = ["Decision Tree", "KNN", "Logistic Regression"] if task == "classification" else ["Decision Tree", "KNN", "Ridge Regression"]
            c1, c2, c3 = st.columns(3)
            params["base_estimator"] = c1.selectbox("Base estimator", b_opts, key=f"ens_bag_b_{task}")
            params["n_estimators"] = int(c2.slider("n_estimators", 5, 100, 30, step=5, key=f"ens_bag_n_{task}"))
            params["max_samples"] = float(c3.slider("max_samples fraction", 0.3, 1.0, 0.8, step=0.05, key=f"ens_bag_ms_{task}"))
        else:
            c1, c2, c3 = st.columns(3)
            params["n_estimators"] = int(c1.slider("n_estimators", 10, 250, 80, step=10, key=f"ens_n_{task}"))
            if ensemble_name in ("AdaBoost", "Gradient Boosting", "AdaBoost Regressor", "Gradient Boosting Regressor", "XGBoost Classifier", "XGBoost Regressor"):
                params["learning_rate"] = float(c2.slider("learning_rate", 0.01, 1.5, 0.1, step=0.02, key=f"ens_lr_{task}"))
            if "AdaBoost" not in ensemble_name:
                params["max_depth"] = int(c3.slider("max_depth (0=unlimited)", 0, 25, 5 if "Forest" in ensemble_name or "Extra" in ensemble_name else 3, key=f"ens_d_{task}"))

    if st.button(f"🧩 Train & Compare {ensemble_name} vs Base Models", type="primary", disabled=is_xgb_missing, key="btn_run_ens"):
        with st.spinner("Training base estimators and ensemble on identical train/test split..."):
            try:
                res = run_ensemble_experiment(
                    df=df,
                    selected_features=selected_features,
                    target_col=target_col,
                    task=task,
                    ensemble_name=ensemble_name,
                    params=params,
                    prep_config=_get_prep_config(),
                )
                st.session_state["ens_result"] = res
                from core.experiment_manager import log_experiment

                log_experiment(
                    st.session_state,
                    task=f"ensemble ({res.task})",
                    dataset_name=ds.name,
                    algorithm=res.ensemble_name,
                    features=res.active_features,
                    hyperparameters=params,
                    metrics={res.primary_metric: res.ensemble_score},
                    primary_metric=res.primary_metric,
                    primary_score=res.ensemble_score,
                    train_time_ms=float(res.comparison_df.loc[res.comparison_df["Role"] == "Ensemble", "Train Time (ms)"].iloc[0]),
                )
            except Exception as exc:
                st.session_state["ens_result"] = None
                st.error(f"Ensemble experiment failed: {exc}")

    res: EnsembleComparisonResult | None = st.session_state.get("ens_result")
    if res is None:
        st.info("Configure your ensemble and click **Train & Compare** to benchmark against individual estimators.")
        return

    for w in res.warnings:
        st.warning(w)

    render_kpi_row(
        [
            (f"Ensemble {res.primary_metric}", f"{res.ensemble_score:.4f}", res.ensemble_name),
            (f"Best Base {res.primary_metric}", f"{res.best_single_score:.4f}" if res.best_single_score is not None else "N/A", "Strongest single estimator"),
            ("Ensemble Gain", f"{res.gain_vs_best_single:+.4f}" if res.gain_vs_best_single is not None else "N/A", "vs best single base"),
            ("Split Size", f"{res.n_train} / {res.n_test}", "Identical train/test split"),
        ]
    )

    theme = st.session_state.get("theme", "dark")
    st.plotly_chart(
        plot_ensemble_comparison(res.comparison_df, res.primary_metric, res.ensemble_name, theme=theme),
        width="stretch",
        key="ens_chart_comparison",
    )
    st.dataframe(res.comparison_df, width="stretch", hide_index=True)
    st.caption(
        "Ensembles do not always beat the strongest single model on every dataset or split — "
        "always verify with held-out metrics and weigh added latency/complexity."
    )
