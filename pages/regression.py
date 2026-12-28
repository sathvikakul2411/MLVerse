"""Regression Playground page (Phase 5) — all 15 regression algorithms."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import streamlit as st

from components.metric_cards import render_info_card, render_kpi_row, render_page_header
from core.feature_analyzer import detect_column_type
from core.model_factory import is_xgboost_available
from core.preprocessing import PreprocessingConfig
from core.regression_evaluation import (
    RegressionEvalResult,
    compare_regression_models,
    evaluate_regression_model,
)
from core.regression_factory import ALL_REGRESSOR_NAMES, REGRESSION_REGISTRY
from visualization.feature_importance import plot_feature_importance_bar
from visualization.regression_plots import (
    build_regression_curve_figure,
    plot_actual_vs_predicted,
    plot_regression_comparison,
    plot_residual_distribution,
    plot_residuals,
)


def _get_prep_config() -> PreprocessingConfig:
    saved = st.session_state.get("preprocessing_config")
    return saved if isinstance(saved, PreprocessingConfig) else PreprocessingConfig()


def render_regression_hyperparameters(algorithm: str, key_prefix: str = "reg") -> Dict[str, Any]:
    """Render algorithm-specific hyperparameter widgets."""
    params: Dict[str, Any] = {}

    if algorithm == "Linear Regression":
        params["fit_intercept"] = bool(st.checkbox("fit_intercept", value=True, key=f"{key_prefix}_lin_int"))

    elif algorithm == "Polynomial Regression":
        c1, c2 = st.columns(2)
        params["degree"] = int(c1.slider("Polynomial degree", 1, 5, 2, key=f"{key_prefix}_poly_d"))
        params["include_bias"] = bool(c2.checkbox("include_bias", value=False, key=f"{key_prefix}_poly_b"))

    elif algorithm == "Ridge Regression":
        params["alpha"] = float(st.slider("L2 regularization alpha", 0.01, 50.0, 1.0, step=0.1, key=f"{key_prefix}_ridge_a"))

    elif algorithm == "Lasso Regression":
        c1, c2 = st.columns(2)
        params["alpha"] = float(c1.slider("L1 regularization alpha", 0.001, 20.0, 0.1, step=0.05, key=f"{key_prefix}_lasso_a"))
        params["max_iter"] = int(c2.slider("max_iter", 500, 10000, 5000, step=500, key=f"{key_prefix}_lasso_it"))

    elif algorithm == "ElasticNet":
        c1, c2 = st.columns(2)
        params["alpha"] = float(c1.slider("Regularization alpha", 0.001, 20.0, 0.1, step=0.05, key=f"{key_prefix}_en_a"))
        params["l1_ratio"] = float(c2.slider("l1_ratio (0=L2, 1=L1)", 0.0, 1.0, 0.5, step=0.05, key=f"{key_prefix}_en_l1"))

    elif algorithm == "KNN Regressor":
        c1, c2, c3 = st.columns(3)
        params["n_neighbors"] = int(c1.slider("n_neighbors (K)", 1, 25, 5, key=f"{key_prefix}_knnr_k"))
        params["weights"] = c2.selectbox("Weights", ["uniform", "distance"], key=f"{key_prefix}_knnr_w")
        params["metric"] = c3.selectbox("Metric", ["minkowski", "manhattan", "euclidean"], key=f"{key_prefix}_knnr_m")

    elif algorithm == "Decision Tree Regressor":
        c1, c2, c3 = st.columns(3)
        params["max_depth"] = int(c1.slider("max_depth (0 = unlimited)", 0, 30, 5, key=f"{key_prefix}_dtr_d"))
        params["criterion"] = c2.selectbox(
            "Criterion", ["squared_error", "absolute_error"], key=f"{key_prefix}_dtr_c"
        )
        params["min_samples_split"] = int(c3.slider("min_samples_split", 2, 20, 2, key=f"{key_prefix}_dtr_mss"))

    elif algorithm == "Random Forest Regressor":
        c1, c2, c3 = st.columns(3)
        params["n_estimators"] = int(c1.slider("n_estimators", 10, 300, 100, step=10, key=f"{key_prefix}_rfr_n"))
        params["max_depth"] = int(c2.slider("max_depth (0 = unlimited)", 0, 30, 12, key=f"{key_prefix}_rfr_d"))
        params["criterion"] = c3.selectbox(
            "Criterion", ["squared_error", "absolute_error"], key=f"{key_prefix}_rfr_c"
        )

    elif algorithm == "SVR":
        c1, c2, c3 = st.columns(3)
        params["C"] = float(c1.slider("Regularization C", 0.05, 50.0, 1.0, step=0.1, key=f"{key_prefix}_svr_c"))
        params["epsilon"] = float(c2.slider("epsilon tube", 0.01, 5.0, 0.1, step=0.05, key=f"{key_prefix}_svr_e"))
        params["kernel"] = c3.selectbox("Kernel", ["rbf", "linear", "poly", "sigmoid"], key=f"{key_prefix}_svr_k")

    elif algorithm == "Gradient Boosting Regressor":
        c1, c2, c3 = st.columns(3)
        params["n_estimators"] = int(c1.slider("n_estimators", 20, 300, 100, step=10, key=f"{key_prefix}_gbr_n"))
        params["learning_rate"] = float(c2.slider("learning_rate", 0.01, 1.0, 0.1, step=0.01, key=f"{key_prefix}_gbr_lr"))
        params["max_depth"] = int(c3.slider("max_depth", 1, 10, 3, key=f"{key_prefix}_gbr_d"))

    elif algorithm == "AdaBoost Regressor":
        c1, c2, c3 = st.columns(3)
        params["n_estimators"] = int(c1.slider("n_estimators", 10, 250, 50, step=10, key=f"{key_prefix}_adar_n"))
        params["learning_rate"] = float(c2.slider("learning_rate", 0.05, 2.0, 1.0, step=0.05, key=f"{key_prefix}_adar_lr"))
        params["loss"] = c3.selectbox("Loss", ["linear", "square", "exponential"], key=f"{key_prefix}_adar_l")

    elif algorithm == "Extra Trees Regressor":
        c1, c2 = st.columns(2)
        params["n_estimators"] = int(c1.slider("n_estimators", 10, 300, 100, step=10, key=f"{key_prefix}_etr_n"))
        params["max_depth"] = int(c2.slider("max_depth (0 = unlimited)", 0, 30, 12, key=f"{key_prefix}_etr_d"))

    elif algorithm == "Bagging Regressor":
        c1, c2, c3 = st.columns(3)
        params["base_estimator"] = c1.selectbox(
            "Base estimator",
            ["Decision Tree", "KNN", "Ridge Regression", "Linear Regression"],
            key=f"{key_prefix}_bagr_base",
        )
        params["n_estimators"] = int(c2.slider("n_estimators", 5, 100, 30, step=5, key=f"{key_prefix}_bagr_n"))
        params["max_samples"] = float(c3.slider("max_samples fraction", 0.3, 1.0, 0.8, step=0.05, key=f"{key_prefix}_bagr_ms"))

    elif algorithm == "Voting Regressor":
        params["base_models"] = st.multiselect(
            "Base estimators (pick ≥ 2)",
            ["Ridge Regression", "Linear Regression", "Random Forest", "SVR", "KNN", "Decision Tree"],
            default=["Ridge Regression", "Random Forest", "SVR"],
            key=f"{key_prefix}_vr_base",
        )

    elif algorithm == "XGBoost Regressor":
        c1, c2, c3 = st.columns(3)
        params["n_estimators"] = int(c1.slider("n_estimators", 20, 300, 100, step=10, key=f"{key_prefix}_xgbr_n"))
        params["learning_rate"] = float(c2.slider("learning_rate", 0.01, 0.5, 0.1, step=0.01, key=f"{key_prefix}_xgbr_lr"))
        params["max_depth"] = int(c3.slider("max_depth", 2, 12, 4, key=f"{key_prefix}_xgbr_d"))

    return params


def _render_education(algorithm: str) -> None:
    meta = REGRESSION_REGISTRY[algorithm]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**How it works:** {meta.how_it_works}")
        st.markdown(f"**When to use:** {meta.when_to_use}")
        st.markdown(f"**When to avoid:** {meta.when_to_avoid}")
        st.markdown(f"**Assumptions:** {meta.assumptions}")
    with c2:
        st.markdown("**Advantages:** " + ", ".join(meta.pros))
        st.markdown("**Disadvantages:** " + ", ".join(meta.cons))
        st.markdown("**Import & Python Example:**")
        st.code(f"{meta.import_stmt}\n\n{meta.example_code}", language="python")


def render() -> None:
    """Render the Phase 5 Regression Playground."""
    render_page_header(
        title="Regression Playground",
        subtitle="Train, tune, diagnose residuals, and compare all 15 regression algorithms inside a leakage-free Pipeline.",
        badge="Model Playground",
    )

    ds = st.session_state.get("dataset")
    if ds is None:
        st.info("No active dataset loaded. Load a regression dataset (e.g., Diabetes or Synthetic Regression) in **Dataset Explorer** first.")
        if st.button("Go to Dataset Explorer", type="primary", key="reg_go_explorer"):
            st.session_state["current_page"] = "dataset_explorer"
            st.rerun()
        return

    df = ds.df
    dataset_key = st.session_state.get("dataset_id", "default_ds")
    theme = st.session_state.get("theme", "dark")

    target_col = st.session_state.get("target_col")
    if target_col not in df.columns:
        target_col = None

    c_t, c_algo = st.columns([1.3, 1.7])
    with c_t:
        t_opts = ["— Select Target —"] + list(df.columns)
        t_idx = t_opts.index(target_col) if target_col in t_opts else 0
        chosen_t = st.selectbox("Target column (explicit, numeric)", options=t_opts, index=t_idx, key=f"reg_target_{dataset_key}")
        new_t = None if chosen_t.startswith("— Select") else chosen_t
        if new_t != target_col:
            st.session_state["target_col"] = new_t
            st.session_state["selected_features"] = [c for c in st.session_state.get("selected_features", []) if c != new_t]
            st.session_state["reg_result"] = None
            st.session_state["reg_comparison"] = None
            st.rerun()

    xgb_ok = is_xgboost_available()
    with c_algo:
        selected_algo = st.selectbox(
            "Regression algorithm (15 supported)",
            options=ALL_REGRESSOR_NAMES,
            format_func=lambda n: f"{n} (optional — not installed)" if (n == "XGBoost Regressor" and not xgb_ok) else n,
            index=7,  # default Random Forest Regressor
            key="reg_algo_select",
        )

    meta = REGRESSION_REGISTRY[selected_algo]
    render_info_card(
        selected_algo,
        f"{meta.short_desc}<br/>"
        f"<b>Recommended scaler:</b> <code>{meta.recommended_scaler}</code> · "
        f"<b>Scaling sensitive:</b> {'Yes' if meta.needs_scaling else 'No'} · "
        f"<b>Native importance:</b> {meta.native_importance}",
        icon="📈",
    )

    if selected_algo == "XGBoost Regressor" and not xgb_ok:
        st.warning(
            "Optional dependency **`xgboost`** is not installed in this environment. "
            "Install it with `pip install xgboost`, or use **Gradient Boosting Regressor** instead."
        )

    if target_col is None:
        st.info("Select a continuous numeric target column above to configure and train a regressor.")
        return

    selected_features = [c for c in st.session_state.get("selected_features", []) if c in df.columns and c != target_col]
    if not selected_features:
        selected_features = [c for c in df.columns if c != target_col]
        st.caption(f"No manual subset saved — using all {len(selected_features)} non-target columns.")
    else:
        st.caption(f"Using **{len(selected_features)}** selected feature(s) from your workspace configuration.")

    with st.expander("⚙️ Hyperparameters", expanded=True):
        params = render_regression_hyperparameters(selected_algo, key_prefix="reg")

    with st.expander("📖 Learn About This Algorithm & Python Code", expanded=False):
        _render_education(selected_algo)

    can_train = not (selected_algo == "XGBoost Regressor" and not xgb_ok)
    if st.button(f"🚀 Train & Evaluate {selected_algo}", type="primary", disabled=not can_train, key="btn_train_reg"):
        with st.spinner(f"Training {selected_algo} inside Scikit-learn Pipeline on X_train..."):
            try:
                res = evaluate_regression_model(
                    df=df,
                    selected_features=selected_features,
                    target_col=target_col,
                    algorithm=selected_algo,
                    params=params,
                    prep_config=_get_prep_config(),
                )
                st.session_state["reg_result"] = res
                from core.experiment_manager import log_experiment

                log_experiment(
                    st.session_state,
                    task="regression",
                    dataset_name=ds.name,
                    algorithm=res.algorithm,
                    features=res.active_original_features,
                    hyperparameters=res.params,
                    metrics={"R²": res.r2, "RMSE": res.rmse, "MAE": res.mae, "MSE": res.mse},
                    primary_metric="R²",
                    primary_score=res.r2,
                    train_time_ms=res.train_time_ms,
                )
            except Exception as exc:
                st.session_state["reg_result"] = None
                st.error(f"Training failed: {exc}")

    res: RegressionEvalResult | None = st.session_state.get("reg_result")
    tab_single, tab_compare = st.tabs(["📊 Single Model Evaluation", "⚖️ Compare Multiple Regressors"])

    with tab_single:
        if res is None:
            st.info("Configure hyperparameters and click **Train & Evaluate** to compute real regression metrics and plots.")
        else:
            for w in res.warnings:
                st.warning(w)
            if res.algorithm != selected_algo or set(res.feature_columns_in) != set(selected_features):
                st.info(
                    f"Showing results from the last trained model (**{res.algorithm}**). "
                    f"Click **Train & Evaluate {selected_algo}** to refresh."
                )

            render_kpi_row(
                [
                    ("R² Score", f"{res.r2:.4f}", f"{res.n_test} test samples"),
                    ("RMSE", f"{res.rmse:.4f}", f"MSE: {res.mse:.4f}"),
                    ("MAE", f"{res.mae:.4f}", "Mean absolute error"),
                    ("Timing", f"{res.train_time_ms:.1f} ms", f"Predict: {res.predict_time_ms:.2f} ms"),
                ]
            )

            t_avp, t_resid, t_curve, t_imp, t_pred = st.tabs(
                ["Actual vs Predicted", "Residual Diagnostics", "1D Regression Curve", "Feature Importance", "Predictions Table"]
            )

            with t_avp:
                st.plotly_chart(
                    plot_actual_vs_predicted(res.y_test, res.y_pred, res.algorithm, theme=theme),
                    width="stretch",
                    key="reg_chart_avp",
                )
                st.caption("Points closer to the dashed diagonal `y = x` line indicate lower prediction error.")

            with t_resid:
                c1, c2 = st.columns(2)
                with c1:
                    st.plotly_chart(
                        plot_residuals(res.y_pred, res.residuals, res.algorithm, theme=theme),
                        width="stretch",
                        key="reg_chart_resid",
                    )
                with c2:
                    st.plotly_chart(
                        plot_residual_distribution(res.residuals, res.algorithm, theme=theme),
                        width="stretch",
                        key="reg_chart_resid_dist",
                    )
                st.caption(
                    "Well-behaved models show residuals randomly scattered around 0 with roughly constant spread. "
                    "Curved patterns suggest nonlinearity; funnel shapes indicate heteroscedasticity."
                )

            with t_curve:
                num_feats = [c for c in res.active_original_features if detect_column_type(df[c]) == "numerical"]
                if len(res.active_original_features) > 1:
                    st.info(
                        f"Your trained model uses **{len(res.active_original_features)} features**. "
                        "MLVerse refuses to plot a misleading 2D line for a high-dimensional model. "
                        "Below you can fit an **honest 1D model** on one chosen numerical feature for visual intuition."
                    )
                if not num_feats:
                    st.warning("No numerical feature available for a 1D regression curve.")
                else:
                    curve_feat = st.selectbox("Numerical feature (1D curve)", options=num_feats, key="reg_curve_feat")
                    try:
                        fig_c, info_c = build_regression_curve_figure(
                            df=df,
                            feature_col=curve_feat,
                            target_col=target_col,
                            algorithm=res.algorithm,
                            params=res.params,
                            prep_config=_get_prep_config(),
                            theme=theme,
                        )
                        st.plotly_chart(fig_c, width="stretch", key="reg_chart_curve")
                        st.caption(
                            f"1D single-feature fit (`{curve_feat}` → `{target_col}`): "
                            f"Test R² = **{info_c['r2_1d']:.4f}**, RMSE = **{info_c['rmse_1d']:.4f}**."
                        )
                    except Exception as exc:
                        st.error(f"Could not render 1D regression curve: {exc}")

            with t_imp:
                if res.importance_df.empty:
                    st.info("Feature importance is unavailable for this run.")
                else:
                    st.markdown(f"#### {res.importance_method}")
                    st.plotly_chart(
                        plot_feature_importance_bar(
                            res.importance_df,
                            feature_col="Feature",
                            score_col="Importance",
                            title=f"{res.algorithm} — {res.importance_method}",
                            x_label="Importance",
                            theme=theme,
                        ),
                        width="stretch",
                        key="reg_chart_importance",
                    )
                    st.dataframe(res.importance_df, width="stretch", hide_index=True)
                    st.caption(f"{res.importance_note} Feature importance does **not** imply causation.")

            with t_pred:
                st.dataframe(res.predictions_df.head(100), width="stretch")

    with tab_compare:
        st.markdown("#### Compare Multiple Regression Algorithms (Identical Split)")
        avail_algos = [a for a in ALL_REGRESSOR_NAMES if (a != "XGBoost Regressor" or xgb_ok)]
        default_cmp = [a for a in ["Linear Regression", "Ridge Regression", "Random Forest Regressor", "SVR", "Gradient Boosting Regressor"] if a in avail_algos]
        chosen_algos = st.multiselect(
            "Select algorithms to benchmark",
            options=avail_algos,
            default=default_cmp,
            key="reg_compare_algos",
        )
        if st.button("Run Regression Comparison", type="primary", key="btn_run_reg_compare"):
            with st.spinner("Training selected regressors on identical train/test split..."):
                try:
                    comp_df, comp_warns = compare_regression_models(
                        df=df,
                        selected_features=selected_features,
                        target_col=target_col,
                        algorithms=chosen_algos,
                        prep_config=_get_prep_config(),
                    )
                    st.session_state["reg_comparison"] = (comp_df, comp_warns)
                except Exception as exc:
                    st.session_state["reg_comparison"] = None
                    st.error(f"Comparison failed: {exc}")

        comp_pack = st.session_state.get("reg_comparison")
        if comp_pack is not None:
            comp_df, comp_warns = comp_pack
            for w in comp_warns:
                st.warning(w)
            metric_choice = st.radio("Rank chart metric", ["R²", "RMSE", "MAE"], horizontal=True, key="reg_cmp_metric")
            st.plotly_chart(
                plot_regression_comparison(comp_df, metric=metric_choice, theme=theme),
                width="stretch",
                key="reg_chart_comparison",
            )
            st.dataframe(comp_df, width="stretch", hide_index=True)
