"""Hyperparameter Impact Analyzer page (Phase 7)."""

from __future__ import annotations

import streamlit as st

from components.metric_cards import render_info_card, render_kpi_row, render_page_header
from core.experiment_manager import log_experiment
from core.model_analysis import HYPERPARAM_SWEEPS, HyperparamSweepResult, run_hyperparameter_sweep
from core.preprocessing import PreprocessingConfig
from utils.helpers import infer_task_type
from visualization.hyperparameter_plots import plot_hyperparam_impact


def _get_prep_config() -> PreprocessingConfig:
    saved = st.session_state.get("preprocessing_config")
    return saved if isinstance(saved, PreprocessingConfig) else PreprocessingConfig()


def render() -> None:
    """Render Hyperparameter Impact Analyzer."""
    render_page_header(
        title="Hyperparameter Impact Analyzer",
        subtitle="Sweep a single hyperparameter across real training runs with identical preprocessing and train/test splits.",
        badge="Analysis & Labs",
    )

    ds = st.session_state.get("dataset")
    if ds is None:
        st.info("No active dataset loaded. Load a dataset in **Dataset Explorer** first.")
        if st.button("Go to Dataset Explorer", type="primary", key="hp_go_explorer"):
            st.session_state["current_page"] = "dataset_explorer"
            st.rerun()
        return

    df = ds.df
    dataset_key = st.session_state.get("dataset_id", "default_ds")
    target_col = st.session_state.get("target_col")
    if target_col not in df.columns:
        target_col = None

    c_t, c_task, c_algo, c_param = st.columns([1.2, 0.9, 1.3, 1.2])
    with c_t:
        t_opts = ["— Select Target —"] + list(df.columns)
        t_idx = t_opts.index(target_col) if target_col in t_opts else 0
        chosen_t = st.selectbox("Target column", options=t_opts, index=t_idx, key=f"hp_target_{dataset_key}")
        new_t = None if chosen_t.startswith("— Select") else chosen_t
        if new_t != target_col:
            st.session_state["target_col"] = new_t
            st.session_state["selected_features"] = [c for c in st.session_state.get("selected_features", []) if c != new_t]
            st.session_state["hp_result"] = None
            st.rerun()

    inferred = infer_task_type(df[target_col]) if target_col else "classification"
    def_idx = 1 if inferred == "regression" else 0
    task = c_task.selectbox("Task", ["classification", "regression"], index=def_idx, format_func=str.title, key="hp_task")
    algo_opts = list(HYPERPARAM_SWEEPS[task].keys())
    algo = c_algo.selectbox("Algorithm", options=algo_opts, key=f"hp_algo_{task}")
    param_opts = list(HYPERPARAM_SWEEPS[task][algo].keys())
    param_name = c_param.selectbox("Hyperparameter", options=param_opts, key=f"hp_param_{algo}")

    meta = HYPERPARAM_SWEEPS[task][algo][param_name]
    default_vals = meta["values"]
    selected_vals = st.multiselect(
        "Values to train & evaluate (max 12)",
        options=default_vals,
        default=default_vals,
        key=f"hp_vals_{algo}_{param_name}",
    )

    if target_col is None:
        st.info("Select a target column above to run a hyperparameter sweep.")
        return

    selected_features = [c for c in st.session_state.get("selected_features", []) if c in df.columns and c != target_col]
    if not selected_features:
        selected_features = [c for c in df.columns if c != target_col]

    st.caption(f"**Parameter meaning:** {meta['desc']} Other settings and the train/test split remain fixed for a fair comparison.")

    if st.button(f"🎛️ Run Sweep ({len(selected_vals)} models)", type="primary", key="btn_run_hp"):
        with st.spinner(f"Training {len(selected_vals)} {algo} models on identical split..."):
            try:
                res = run_hyperparameter_sweep(
                    df=df,
                    selected_features=selected_features,
                    target_col=target_col,
                    task=task,
                    algorithm=algo,
                    param_name=param_name,
                    param_values=selected_vals,
                    prep_config=_get_prep_config(),
                )
                st.session_state["hp_result"] = res
                log_experiment(
                    st.session_state,
                    task=task,
                    dataset_name=ds.name,
                    algorithm=f"{algo} (HP Sweep)",
                    features=selected_features,
                    hyperparameters={param_name: str(res.best_value)},
                    metrics={res.primary_metric: res.best_test_score},
                    primary_metric=res.primary_metric,
                    primary_score=res.best_test_score,
                    train_time_ms=float(res.results_df["Train Time (ms)"].sum()),
                    notes=f"Best observed in sweep over {param_name}={selected_vals}",
                )
            except Exception as exc:
                st.session_state["hp_result"] = None
                st.error(f"Sweep failed: {exc}")

    res: HyperparamSweepResult | None = st.session_state.get("hp_result")
    if res is None:
        return

    for w in res.warnings:
        st.warning(w)

    render_kpi_row(
        [
            ("Algorithm", res.algorithm, res.param_name),
            ("Best Observed Value", str(res.best_value), "On this split only"),
            (f"Best Test {res.primary_metric}", f"{res.best_test_score:.4f}", "Held-out split"),
            ("Models Trained", str(len(res.results_df)), "Consistent split"),
        ]
    )

    st.plotly_chart(
        plot_hyperparam_impact(res.results_df, res.param_name, res.primary_metric, res.algorithm, theme=st.session_state.get("theme", "dark")),
        width="stretch",
        key="hp_chart_impact",
    )
    st.dataframe(res.results_df, width="stretch", hide_index=True)
    render_info_card(
        "Interpretation Note",
        "No single hyperparameter configuration is universally optimal across datasets or splits. "
        "Watch both the **Test Score** and the **Train–Test Gap** to avoid selecting an overfitted value.",
        icon="💡",
    )
