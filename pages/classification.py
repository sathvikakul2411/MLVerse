"""Classification Playground page (Phase 4) — all 15 classification algorithms."""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

from components.metric_cards import render_info_card, render_kpi_row, render_page_header
from core.evaluation import ClassificationEvalResult, evaluate_classification_model
from core.feature_analyzer import detect_column_type
from core.model_factory import ALL_CLASSIFIER_NAMES, CLASSIFICATION_REGISTRY, is_xgboost_available
from core.preprocessing import PreprocessingConfig
from visualization.classification_plots import (
    build_decision_boundary_figure,
    plot_confusion_matrix,
    plot_precision_recall_curves,
    plot_roc_curves,
)
from visualization.feature_importance import plot_feature_importance_bar


def _get_prep_config() -> PreprocessingConfig:
    saved = st.session_state.get("preprocessing_config")
    return saved if isinstance(saved, PreprocessingConfig) else PreprocessingConfig()


def render_hyperparameter_controls(algorithm: str, key_prefix: str = "clf") -> Dict[str, Any]:
    """Render clean algorithm-specific hyperparameter widgets."""
    params: Dict[str, Any] = {}

    if algorithm == "Logistic Regression":
        c1, c2 = st.columns(2)
        params["C"] = float(c1.slider("Regularization C (inverse strength)", 0.01, 20.0, 1.0, step=0.05, key=f"{key_prefix}_lr_c"))
        params["max_iter"] = int(c2.slider("Max iterations", 200, 3000, 1000, step=100, key=f"{key_prefix}_lr_iter"))

    elif algorithm == "K-Nearest Neighbors":
        c1, c2, c3 = st.columns(3)
        params["n_neighbors"] = int(c1.slider("n_neighbors (K)", 1, 25, 5, key=f"{key_prefix}_knn_k"))
        params["weights"] = c2.selectbox("Weights", ["uniform", "distance"], key=f"{key_prefix}_knn_w")
        params["metric"] = c3.selectbox("Distance metric", ["minkowski", "manhattan", "euclidean"], key=f"{key_prefix}_knn_m")

    elif algorithm == "Support Vector Machine":
        c1, c2, c3 = st.columns(3)
        params["C"] = float(c1.slider("Penalty C", 0.05, 20.0, 1.0, step=0.05, key=f"{key_prefix}_svm_c"))
        params["kernel"] = c2.selectbox("Kernel", ["rbf", "linear", "poly", "sigmoid"], key=f"{key_prefix}_svm_k")
        params["gamma"] = c3.selectbox("Gamma", ["scale", "auto"], key=f"{key_prefix}_svm_g")

    elif algorithm == "Decision Tree":
        c1, c2, c3 = st.columns(3)
        params["max_depth"] = int(c1.slider("max_depth (0 = unlimited)", 0, 30, 5, key=f"{key_prefix}_dt_d"))
        params["criterion"] = c2.selectbox("Criterion", ["gini", "entropy", "log_loss"], key=f"{key_prefix}_dt_c")
        params["min_samples_split"] = int(c3.slider("min_samples_split", 2, 20, 2, key=f"{key_prefix}_dt_mss"))

    elif algorithm == "Random Forest":
        c1, c2, c3 = st.columns(3)
        params["n_estimators"] = int(c1.slider("n_estimators (trees)", 10, 300, 100, step=10, key=f"{key_prefix}_rf_n"))
        params["max_depth"] = int(c2.slider("max_depth (0 = unlimited)", 0, 30, 10, key=f"{key_prefix}_rf_d"))
        params["criterion"] = c3.selectbox("Criterion", ["gini", "entropy", "log_loss"], key=f"{key_prefix}_rf_c")

    elif algorithm == "Gaussian Naive Bayes":
        params["var_smoothing"] = float(
            st.select_slider(
                "var_smoothing",
                options=[1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-4, 1e-2],
                value=1e-9,
                key=f"{key_prefix}_gnb_vs",
            )
        )

    elif algorithm == "Multinomial Naive Bayes":
        params["alpha"] = float(st.slider("Laplace smoothing alpha", 0.01, 5.0, 1.0, step=0.05, key=f"{key_prefix}_mnb_a"))

    elif algorithm == "Bernoulli Naive Bayes":
        c1, c2 = st.columns(2)
        params["alpha"] = float(c1.slider("Laplace smoothing alpha", 0.01, 5.0, 1.0, step=0.05, key=f"{key_prefix}_bnb_a"))
        params["binarize"] = float(c2.slider("Binarize threshold", -2.0, 2.0, 0.0, step=0.1, key=f"{key_prefix}_bnb_b"))

    elif algorithm == "Gradient Boosting":
        c1, c2, c3 = st.columns(3)
        params["n_estimators"] = int(c1.slider("n_estimators", 20, 300, 100, step=10, key=f"{key_prefix}_gb_n"))
        params["learning_rate"] = float(c2.slider("learning_rate", 0.01, 1.0, 0.1, step=0.01, key=f"{key_prefix}_gb_lr"))
        params["max_depth"] = int(c3.slider("max_depth", 1, 10, 3, key=f"{key_prefix}_gb_d"))

    elif algorithm == "AdaBoost":
        c1, c2 = st.columns(2)
        params["n_estimators"] = int(c1.slider("n_estimators", 10, 250, 50, step=10, key=f"{key_prefix}_ada_n"))
        params["learning_rate"] = float(c2.slider("learning_rate", 0.05, 2.0, 1.0, step=0.05, key=f"{key_prefix}_ada_lr"))

    elif algorithm == "Extra Trees":
        c1, c2, c3 = st.columns(3)
        params["n_estimators"] = int(c1.slider("n_estimators", 10, 300, 100, step=10, key=f"{key_prefix}_et_n"))
        params["max_depth"] = int(c2.slider("max_depth (0 = unlimited)", 0, 30, 12, key=f"{key_prefix}_et_d"))
        params["criterion"] = c3.selectbox("Criterion", ["gini", "entropy", "log_loss"], key=f"{key_prefix}_et_c")

    elif algorithm == "Bagging Classifier":
        c1, c2, c3 = st.columns(3)
        params["base_estimator"] = c1.selectbox(
            "Base estimator",
            ["Decision Tree", "KNN", "Logistic Regression", "Gaussian Naive Bayes"],
            key=f"{key_prefix}_bag_base",
        )
        params["n_estimators"] = int(c2.slider("n_estimators", 5, 100, 30, step=5, key=f"{key_prefix}_bag_n"))
        params["max_samples"] = float(c3.slider("max_samples fraction", 0.3, 1.0, 0.8, step=0.05, key=f"{key_prefix}_bag_ms"))

    elif algorithm == "Voting Classifier":
        c1, c2 = st.columns([2, 1])
        params["base_models"] = c1.multiselect(
            "Base estimators (pick ≥ 2)",
            ["Logistic Regression", "Random Forest", "SVM", "KNN", "Decision Tree", "Gaussian Naive Bayes"],
            default=["Logistic Regression", "Random Forest", "SVM"],
            key=f"{key_prefix}_vote_base",
        )
        params["voting"] = c2.radio("Voting strategy", ["soft", "hard"], horizontal=True, key=f"{key_prefix}_vote_type")

    elif algorithm == "Stacking Classifier":
        c1, c2 = st.columns([2, 1])
        params["base_models"] = c1.multiselect(
            "Base estimators (pick ≥ 2)",
            ["Logistic Regression", "Random Forest", "KNN", "SVM", "Decision Tree", "Gaussian Naive Bayes"],
            default=["Logistic Regression", "Random Forest", "KNN"],
            key=f"{key_prefix}_stack_base",
        )
        params["cv"] = int(c2.slider("Internal CV folds", 2, 5, 3, key=f"{key_prefix}_stack_cv"))

    elif algorithm == "XGBoost":
        c1, c2, c3 = st.columns(3)
        params["n_estimators"] = int(c1.slider("n_estimators", 20, 300, 100, step=10, key=f"{key_prefix}_xgb_n"))
        params["learning_rate"] = float(c2.slider("learning_rate", 0.01, 0.5, 0.1, step=0.01, key=f"{key_prefix}_xgb_lr"))
        params["max_depth"] = int(c3.slider("max_depth", 2, 12, 4, key=f"{key_prefix}_xgb_d"))

    return params


def _render_education_section(algorithm: str) -> None:
    meta = CLASSIFICATION_REGISTRY[algorithm]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**How it works:** {meta.how_it_works}")
        st.markdown(f"**When to use:** {meta.when_to_use}")
        st.markdown(f"**When to avoid:** {meta.when_to_avoid}")
        st.markdown(f"**Assumptions:** {meta.assumptions}")
    with c2:
        st.markdown("**Advantages:** " + ", ".join(meta.pros))
        st.markdown("**Disadvantages:** " + ", ".join(meta.cons))
        st.markdown("**Scikit-learn / Library Import & Example:**")
        st.code(f"{meta.import_stmt}\n\n{meta.example_code}", language="python")


def render() -> None:
    """Render the Phase 4 Classification Playground."""
    render_page_header(
        title="Classification Playground",
        subtitle="Train, tune, evaluate, and visualize all 15 classification algorithms inside a leakage-free Pipeline.",
        badge="Model Playground",
    )

    ds = st.session_state.get("dataset")
    if ds is None:
        st.info("No active dataset loaded. Load a dataset in **Dataset Explorer** first.")
        if st.button("Go to Dataset Explorer", type="primary", key="clf_go_explorer"):
            st.session_state["current_page"] = "dataset_explorer"
            st.rerun()
        return

    df = ds.df
    dataset_key = st.session_state.get("dataset_id", "default_ds")
    theme = st.session_state.get("theme", "dark")

    # Explicit target & feature check
    target_col = st.session_state.get("target_col")
    if target_col not in df.columns:
        target_col = None

    c_t, c_algo = st.columns([1.3, 1.7])
    with c_t:
        t_opts = ["— Select Target —"] + list(df.columns)
        t_idx = t_opts.index(target_col) if target_col in t_opts else 0
        chosen_t = st.selectbox("Target column (explicit)", options=t_opts, index=t_idx, key=f"clf_target_{dataset_key}")
        new_t = None if chosen_t.startswith("— Select") else chosen_t
        if new_t != target_col:
            st.session_state["target_col"] = new_t
            st.session_state["selected_features"] = [c for c in st.session_state.get("selected_features", []) if c != new_t]
            st.session_state["clf_result"] = None
            st.rerun()

    xgb_ok = is_xgboost_available()
    with c_algo:
        selected_algo = st.selectbox(
            "Classification algorithm (15 supported)",
            options=ALL_CLASSIFIER_NAMES,
            format_func=lambda name: f"{name} (optional — not installed)" if (name == "XGBoost" and not xgb_ok) else name,
            index=4,  # default Random Forest
            key="clf_algo_select",
        )

    meta = CLASSIFICATION_REGISTRY[selected_algo]
    render_info_card(
        f"{selected_algo}",
        f"{meta.short_desc}<br/>"
        f"<b>Recommended scaler:</b> <code>{meta.recommended_scaler}</code> · "
        f"<b>Scaling sensitive:</b> {'Yes' if meta.needs_scaling else 'No'} · "
        f"<b>Non-negative required:</b> {'Yes' if meta.requires_non_negative else 'No'}",
        icon="🎯",
    )

    if selected_algo == "XGBoost" and not xgb_ok:
        st.warning(
            "Optional dependency **`xgboost`** is not installed in this environment. "
            "Install it with `pip install xgboost`, or select **Gradient Boosting** as the built-in Scikit-learn alternative."
        )

    if target_col is None:
        st.info("Select a discrete target column above to configure and train a classifier.")
        return

    selected_features = [c for c in st.session_state.get("selected_features", []) if c in df.columns and c != target_col]
    if not selected_features:
        selected_features = [c for c in df.columns if c != target_col]
        st.caption(f"No manual subset saved — using all {len(selected_features)} non-target columns.")
    else:
        st.caption(f"Using **{len(selected_features)}** selected feature(s) from your workspace configuration.")

    with st.expander("⚙️ Hyperparameters", expanded=True):
        params = render_hyperparameter_controls(selected_algo, key_prefix="clf")

    with st.expander("📖 Learn About This Algorithm & Python Code", expanded=False):
        _render_education_section(selected_algo)

    can_train = not (selected_algo == "XGBoost" and not xgb_ok)
    if st.button(f"🚀 Train & Evaluate {selected_algo}", type="primary", disabled=not can_train, key="btn_train_clf"):
        with st.spinner(f"Training {selected_algo} inside Scikit-learn Pipeline on X_train..."):
            try:
                res = evaluate_classification_model(
                    df=df,
                    selected_features=selected_features,
                    target_col=target_col,
                    algorithm=selected_algo,
                    params=params,
                    prep_config=_get_prep_config(),
                )
                st.session_state["clf_result"] = res
                from core.experiment_manager import log_experiment

                log_experiment(
                    st.session_state,
                    task="classification",
                    dataset_name=ds.name,
                    algorithm=res.algorithm,
                    features=res.active_original_features,
                    hyperparameters=res.params,
                    metrics={"Accuracy": res.accuracy, "F1 (weighted)": res.f1_weighted, "Precision": res.precision_weighted, "Recall": res.recall_weighted},
                    primary_metric="Accuracy",
                    primary_score=res.accuracy,
                    train_time_ms=res.train_time_ms,
                )
            except Exception as exc:
                st.session_state["clf_result"] = None
                st.error(f"Training failed: {exc}")

    res: ClassificationEvalResult | None = st.session_state.get("clf_result")
    if res is None:
        st.info("Configure hyperparameters and click **Train & Evaluate** to generate real metrics and visualizations.")
        return

    for w in res.warnings:
        st.warning(w)

    if res.algorithm != selected_algo or set(res.feature_columns_in) != set(selected_features):
        st.info(
            f"Showing results from the last trained model (**{res.algorithm}**). "
            f"Click **Train & Evaluate {selected_algo}** to refresh with your current selection."
        )

    st.markdown("---")

    render_kpi_row(
        [
            ("Accuracy", f"{res.accuracy:.4f}", f"{res.n_test} test samples"),
            ("F1 Score (Weighted)", f"{res.f1_weighted:.4f}", f"Macro: {res.f1_macro:.4f}"),
            ("Precision / Recall", f"{res.precision_weighted:.3f} / {res.recall_weighted:.3f}", "Weighted averages"),
            ("ROC-AUC", f"{res.roc_auc:.4f}" if res.roc_auc is not None else "N/A", f"Train {res.train_time_ms:.1f} ms · Pred {res.predict_time_ms:.2f} ms"),
        ]
    )

    tab_metrics, tab_cm, tab_curves, tab_boundary, tab_imp = st.tabs(
        [
            "📋 Report & Predictions",
            "🔢 Confusion Matrix",
            "📈 ROC & Precision-Recall",
            "🗺️ Decision Boundary",
            "🏆 Feature Importance",
        ]
    )

    with tab_metrics:
        st.markdown("#### Classification Report (Held-Out Test Set)")
        st.dataframe(res.report_df, width="stretch", hide_index=True)
        st.caption(
            f"Model: **{res.algorithm}** · Task: **{'Binary' if res.is_binary else f'Multiclass ({len(res.class_labels)} classes)'}** · "
            f"Train rows: **{res.n_train}** · Test rows: **{res.n_test}** · Stratified: **{'Yes' if res.stratified_applied else 'No'}**"
        )
        st.markdown("#### Sample Predictions Preview")
        st.dataframe(res.predictions_df.head(50), width="stretch")

    with tab_cm:
        norm_cm = st.toggle("Normalize rows to percentages (%)", value=False, key="clf_cm_norm")
        st.plotly_chart(
            plot_confusion_matrix(res.cm, res.class_labels, normalize=norm_cm, theme=theme),
            width="stretch",
            key="clf_chart_cm",
        )
        st.caption("Diagonal cells represent correct predictions; off-diagonal cells reveal specific class confusions.")

    with tab_curves:
        if not res.roc_curves and not res.pr_curves:
            st.info(
                f"ROC and Precision-Recall curves are not available for **{res.algorithm}** with the current settings "
                "(e.g., Voting Classifier using hard voting does not expose `predict_proba`)."
            )
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(plot_roc_curves(res.roc_curves, res.roc_auc, theme=theme), width="stretch", key="clf_chart_roc")
            with c2:
                st.plotly_chart(plot_precision_recall_curves(res.pr_curves, theme=theme), width="stretch", key="clf_chart_pr")

    with tab_boundary:
        num_features = [c for c in res.active_original_features if detect_column_type(df[c]) == "numerical"]
        mode_choice = st.radio(
            "2D visualization mode",
            options=["Two Original Features", "PCA 2D Projection"],
            horizontal=True,
            key="clf_db_mode",
        )
        if mode_choice == "Two Original Features":
            if len(num_features) < 2:
                st.warning("Need at least 2 numerical features for direct 2D decision boundary plotting. Switch to PCA 2D Projection.")
            else:
                fx, fy = st.columns(2)
                x_feat = fx.selectbox("X feature", options=num_features, index=0, key="clf_db_x")
                y_feat = fy.selectbox("Y feature", options=num_features, index=min(1, len(num_features) - 1), key="clf_db_y")
                if x_feat == y_feat:
                    st.warning("Please pick two distinct features.")
                else:
                    try:
                        fig_db, info = build_decision_boundary_figure(
                            df=df,
                            selected_features=res.active_original_features,
                            target_col=target_col,
                            algorithm=res.algorithm,
                            params=res.params,
                            prep_config=_get_prep_config(),
                            mode="two_features",
                            x_feature=x_feat,
                            y_feature=y_feat,
                            theme=theme,
                        )
                        st.plotly_chart(fig_db, width="stretch", key="clf_chart_db_2d")
                        st.caption(
                            f"{info['note']} 2D Test Accuracy: **{info['accuracy_2d']:.4f}** "
                            f"({info['misclassified']} misclassified out of {info['n_test']})."
                        )
                    except Exception as exc:
                        st.error(f"Could not render decision boundary: {exc}")
        else:
            try:
                fig_db, info = build_decision_boundary_figure(
                    df=df,
                    selected_features=res.active_original_features,
                    target_col=target_col,
                    algorithm=res.algorithm,
                    params=res.params,
                    prep_config=_get_prep_config(),
                    mode="pca",
                    theme=theme,
                )
                st.plotly_chart(fig_db, width="stretch", key="clf_chart_db_pca")
                st.warning(info["note"])
            except Exception as exc:
                st.error(f"Could not render PCA decision boundary: {exc}")

    with tab_imp:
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
                key="clf_chart_importance",
            )
            st.dataframe(res.importance_df, width="stretch", hide_index=True)
            st.caption(f"{res.importance_note} Feature importance does **not** imply causation.")
