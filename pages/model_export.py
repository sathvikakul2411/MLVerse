"""Model Export Center page (Phase 8) — Joblib Pipeline, Predictions & Metadata Export."""

from __future__ import annotations

import streamlit as st

from components.metric_cards import render_info_card, render_page_header
from core.model_export import (
    SECURITY_WARNING,
    build_export_metadata,
    generate_reload_snippet,
    metadata_to_json_bytes,
    predictions_to_csv_bytes,
    serialize_pipeline_joblib,
)


def render() -> None:
    """Render Model Export Center for trained Classification, Regression, and Clustering outputs."""
    render_page_header(
        title="Model Export Center",
        subtitle="Download fitted Scikit-learn Pipelines (preprocessing + estimator), predictions, metrics, and configuration metadata.",
        badge="Learning & History",
    )

    st.warning(SECURITY_WARNING)

    clf_res = st.session_state.get("clf_result")
    reg_res = st.session_state.get("reg_result")
    clu_res = st.session_state.get("clu_result")
    ds = st.session_state.get("dataset")
    ds_name = ds.name if ds is not None else "unknown_dataset"

    options = []
    if clf_res is not None:
        options.append("Classification Model (Full Pipeline)")
    if reg_res is not None:
        options.append("Regression Model (Full Pipeline)")
    if clu_res is not None:
        options.append("Clustering Assignments & Summary (Data Only)")

    if not options:
        st.info(
            "No trained models are currently available to export. "
            "Train a model in **Classification Playground**, **Regression Playground**, or **Clustering Playground** first."
        )
        c1, c2 = st.columns(2)
        if c1.button("Open Classification Playground", type="primary", width="stretch", key="exp_go_clf"):
            st.session_state["current_page"] = "classification"
            st.rerun()
        if c2.button("Open Regression Playground", width="stretch", key="exp_go_reg"):
            st.session_state["current_page"] = "regression"
            st.rerun()
        return

    choice = st.selectbox("Select trained artifact to export", options=options, key="exp_choice")

    if choice.startswith("Classification"):
        safe_name = clf_res.algorithm.lower().replace(" ", "_")
        joblib_name = f"mlverse_clf_{safe_name}.joblib"
        pipeline_bytes = serialize_pipeline_joblib(clf_res.pipeline)
        pred_bytes = predictions_to_csv_bytes(clf_res.predictions_df)
        meta = build_export_metadata(
            task="classification",
            algorithm=clf_res.algorithm,
            dataset_name=ds_name,
            target_col=st.session_state.get("target_col"),
            features=clf_res.active_original_features,
            hyperparameters=clf_res.params,
            metrics={
                "accuracy": clf_res.accuracy,
                "precision_weighted": clf_res.precision_weighted,
                "recall_weighted": clf_res.recall_weighted,
                "f1_weighted": clf_res.f1_weighted,
                "f1_macro": clf_res.f1_macro,
                "roc_auc": clf_res.roc_auc,
                "train_time_ms": clf_res.train_time_ms,
                "predict_time_ms": clf_res.predict_time_ms,
            },
            extra={"class_labels": clf_res.class_labels},
        )
        meta_bytes = metadata_to_json_bytes(meta)

        render_info_card(
            f"Ready: {clf_res.algorithm} (Full Scikit-learn Pipeline)",
            f"Includes fitted <code>ColumnTransformer</code> preprocessing + classifier · "
            f"Accuracy: <b>{clf_res.accuracy:.4f}</b> · Features: <b>{len(clf_res.active_original_features)}</b> · "
            f"Size: <b>{len(pipeline_bytes) / 1024:.1f} KB</b>.",
            icon="📦",
        )
        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇️ Download Pipeline (.joblib)", pipeline_bytes, joblib_name, "application/octet-stream", width="stretch", key="dl_clf_joblib")
        d2.download_button("⬇️ Download Predictions (.csv)", pred_bytes, f"mlverse_clf_{safe_name}_predictions.csv", "text/csv", width="stretch", key="dl_clf_csv")
        d3.download_button("⬇️ Download Metadata (.json)", meta_bytes, f"mlverse_clf_{safe_name}_metadata.json", "application/json", width="stretch", key="dl_clf_json")

        st.markdown("#### Reload & Predict Example")
        st.code(generate_reload_snippet(joblib_name, clf_res.active_original_features, "classification"), language="python")

    elif choice.startswith("Regression"):
        safe_name = reg_res.algorithm.lower().replace(" ", "_")
        joblib_name = f"mlverse_reg_{safe_name}.joblib"
        pipeline_bytes = serialize_pipeline_joblib(reg_res.pipeline)
        pred_bytes = predictions_to_csv_bytes(reg_res.predictions_df)
        meta = build_export_metadata(
            task="regression",
            algorithm=reg_res.algorithm,
            dataset_name=ds_name,
            target_col=st.session_state.get("target_col"),
            features=reg_res.active_original_features,
            hyperparameters=reg_res.params,
            metrics={
                "r2": reg_res.r2,
                "rmse": reg_res.rmse,
                "mse": reg_res.mse,
                "mae": reg_res.mae,
                "train_time_ms": reg_res.train_time_ms,
                "predict_time_ms": reg_res.predict_time_ms,
            },
        )
        meta_bytes = metadata_to_json_bytes(meta)

        render_info_card(
            f"Ready: {reg_res.algorithm} (Full Scikit-learn Pipeline)",
            f"Includes fitted <code>ColumnTransformer</code> preprocessing + regressor · "
            f"R²: <b>{reg_res.r2:.4f}</b> · RMSE: <b>{reg_res.rmse:.4f}</b> · "
            f"Size: <b>{len(pipeline_bytes) / 1024:.1f} KB</b>.",
            icon="📦",
        )
        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇️ Download Pipeline (.joblib)", pipeline_bytes, joblib_name, "application/octet-stream", width="stretch", key="dl_reg_joblib")
        d2.download_button("⬇️ Download Predictions (.csv)", pred_bytes, f"mlverse_reg_{safe_name}_predictions.csv", "text/csv", width="stretch", key="dl_reg_csv")
        d3.download_button("⬇️ Download Metadata (.json)", meta_bytes, f"mlverse_reg_{safe_name}_metadata.json", "application/json", width="stretch", key="dl_reg_json")

        st.markdown("#### Reload & Predict Example")
        st.code(generate_reload_snippet(joblib_name, reg_res.active_original_features, "regression"), language="python")

    else:
        safe_name = clu_res.algorithm.lower().replace(" ", "_")
        pred_bytes = predictions_to_csv_bytes(clu_res.plot_df)
        meta = build_export_metadata(
            task="clustering",
            algorithm=clu_res.algorithm,
            dataset_name=ds_name,
            target_col=None,
            features=clu_res.active_features,
            hyperparameters=clu_res.params,
            metrics={
                "n_clusters": clu_res.n_clusters,
                "n_noise": clu_res.n_noise,
                "silhouette": clu_res.silhouette,
                "davies_bouldin": clu_res.davies_bouldin,
                "calinski_harabasz": clu_res.calinski_harabasz,
                "inertia": clu_res.inertia,
            },
        )
        meta_bytes = metadata_to_json_bytes(meta)

        render_info_card(
            f"Ready: {clu_res.algorithm} (Assignments & Internal Metrics)",
            f"Clusters: <b>{clu_res.n_clusters}</b> · Noise points: <b>{clu_res.n_noise}</b>.<br/>"
            + (
                "Includes fitted <code>ColumnTransformer</code> preprocessing + <code>KMeans</code> pipeline (supports `.predict()` on new data)."
                if clu_res.fitted_pipeline is not None
                else "Transductive algorithms (DBSCAN, Agglomerative, Hierarchical) do not support `.predict()` on unseen data, so assignments and metadata are exported as CSV/JSON."
            ),
            icon="🫧",
        )
        if clu_res.fitted_pipeline is not None:
            joblib_name = f"mlverse_clu_{safe_name}.joblib"
            pipeline_bytes = serialize_pipeline_joblib(clu_res.fitted_pipeline)
            d1, d2, d3 = st.columns(3)
            d1.download_button("⬇️ Download Pipeline (.joblib)", pipeline_bytes, joblib_name, "application/octet-stream", width="stretch", key="dl_clu_joblib")
            d2.download_button("⬇️ Download Assignments (.csv)", pred_bytes, f"mlverse_clu_{safe_name}_assignments.csv", "text/csv", width="stretch", key="dl_clu_csv")
            d3.download_button("⬇️ Download Metadata (.json)", meta_bytes, f"mlverse_clu_{safe_name}_metadata.json", "application/json", width="stretch", key="dl_clu_json")
            st.markdown("#### Reload & Predict Example")
            st.code(generate_reload_snippet(joblib_name, clu_res.active_features, "clustering"), language="python")
        else:
            d1, d2 = st.columns(2)
            d1.download_button("⬇️ Download Assignments (.csv)", pred_bytes, f"mlverse_clu_{safe_name}_assignments.csv", "text/csv", width="stretch", key="dl_clu_csv")
            d2.download_button("⬇️ Download Metadata (.json)", meta_bytes, f"mlverse_clu_{safe_name}_metadata.json", "application/json", width="stretch", key="dl_clu_json")
