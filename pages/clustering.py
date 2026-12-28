"""Clustering Playground page (Phase 6)."""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from components.metric_cards import render_info_card, render_kpi_row, render_page_header
from core.clustering import CLUSTERING_ALGORITHMS, CLUSTERING_INFO, ClusteringResult, run_clustering
from core.preprocessing import PreprocessingConfig
from visualization.clustering_plots import (
    plot_cluster_scatter,
    plot_cluster_sizes,
    plot_dendrogram,
    plot_elbow_and_silhouette,
)


def _get_prep_config() -> PreprocessingConfig:
    saved = st.session_state.get("preprocessing_config")
    return saved if isinstance(saved, PreprocessingConfig) else PreprocessingConfig()


def render() -> None:
    """Render the Phase 6 Clustering Playground."""
    render_page_header(
        title="Clustering Playground",
        subtitle="Discover natural structure using K-Means, DBSCAN, Agglomerative, and Hierarchical Clustering — strictly unsupervised.",
        badge="Model Playground",
    )

    ds = st.session_state.get("dataset")
    if ds is None:
        st.info("No active dataset loaded. Try **Make Blobs**, **Make Moons**, **Make Circles**, or your own CSV in **Dataset Explorer**.")
        if st.button("Go to Dataset Explorer", type="primary", key="clu_go_explorer"):
            st.session_state["current_page"] = "dataset_explorer"
            st.rerun()
        return

    df = ds.df
    target_col = st.session_state.get("target_col")
    if target_col not in df.columns:
        target_col = None

    default_feats = [c for c in st.session_state.get("selected_features", []) if c in df.columns and c != target_col]
    if not default_feats:
        # Exclude reference cluster label on synthetic clustering datasets by default
        default_feats = [c for c in df.columns if c not in (target_col, "true_cluster_ref")]

    c_algo, c_feats = st.columns([1.2, 2.0])
    algo = c_algo.selectbox("Clustering algorithm", options=CLUSTERING_ALGORITHMS, key="clu_algo_select")
    chosen_feats = c_feats.multiselect(
        "Input features (unsupervised)",
        options=[c for c in df.columns if c != target_col],
        default=default_feats,
        key="clu_feats_select",
        help="Target column is always excluded so clustering remains strictly unsupervised.",
    )

    info = CLUSTERING_INFO[algo]
    render_info_card(
        algo,
        f"{info['short']}<br/><b>Best for:</b> {info['when']} · <b>Avoid when:</b> {info['avoid']}",
        icon="🫧",
    )

    params: Dict[str, Any] = {}
    with st.expander("⚙️ Hyperparameters", expanded=True):
        if algo == "K-Means":
            p1, p2 = st.columns(2)
            params["n_clusters"] = int(p1.slider("n_clusters (k)", 2, 12, 3, key="clu_km_k"))
            params["max_iter"] = int(p2.slider("max_iter", 50, 500, 300, step=50, key="clu_km_iter"))
        elif algo == "DBSCAN":
            p1, p2 = st.columns(2)
            params["eps"] = float(p1.slider("eps (neighborhood radius)", 0.1, 3.0, 0.5, step=0.05, key="clu_db_eps"))
            params["min_samples"] = int(p2.slider("min_samples", 2, 20, 5, key="clu_db_min"))
        elif algo == "Agglomerative Clustering":
            p1, p2 = st.columns(2)
            params["n_clusters"] = int(p1.slider("n_clusters (k)", 2, 12, 3, key="clu_agg_k"))
            params["linkage"] = p2.selectbox("Linkage", ["ward", "complete", "average", "single"], key="clu_agg_link")
        elif algo == "Hierarchical Clustering":
            p1, p2 = st.columns(2)
            params["n_clusters"] = int(p1.slider("Cut tree at k clusters", 2, 12, 3, key="clu_hier_k"))
            params["method"] = p2.selectbox("Linkage method", ["ward", "complete", "average", "single"], key="clu_hier_meth")

    with st.expander("📖 How It Works & Python Example"):
        st.write(info["how"])
        st.code(info["code"], language="python")

    if st.button(f"🫧 Run {algo}", type="primary", key="btn_run_clustering"):
        with st.spinner(f"Running {algo}..."):
            try:
                res = run_clustering(
                    df=df,
                    selected_features=chosen_feats,
                    algorithm=algo,
                    params=params,
                    prep_config=_get_prep_config(),
                    target_col=target_col,
                )
                st.session_state["clu_result"] = res
                from core.experiment_manager import log_experiment

                log_experiment(
                    st.session_state,
                    task="clustering",
                    dataset_name=ds.name,
                    algorithm=res.algorithm,
                    features=res.active_features,
                    hyperparameters=res.params,
                    metrics={"Clusters": float(res.n_clusters), "Noise": float(res.n_noise)} | ({"Silhouette": res.silhouette} if res.silhouette is not None else {}),
                    primary_metric="Silhouette",
                    primary_score=res.silhouette,
                    train_time_ms=res.train_time_ms,
                )
            except Exception as exc:
                st.session_state["clu_result"] = None
                st.error(f"Clustering failed: {exc}")

    res: ClusteringResult | None = st.session_state.get("clu_result")
    if res is None:
        st.info("Select features, configure parameters, and click **Run** to discover clusters.")
        return

    for w in res.warnings:
        st.warning(w)

    theme = st.session_state.get("theme", "dark")
    render_kpi_row(
        [
            ("Clusters Found", str(res.n_clusters), f"Noise: {res.n_noise} ({res.noise_pct:.1f}%)"),
            ("Silhouette Score", f"{res.silhouette:.4f}" if res.silhouette is not None else "N/A", "Range [-1, 1]; higher = cleaner"),
            ("Davies-Bouldin", f"{res.davies_bouldin:.4f}" if res.davies_bouldin is not None else "N/A", "Lower = tighter separation"),
            ("Runtime", f"{res.train_time_ms:.1f} ms", f"Inertia: {res.inertia:.1f}" if res.inertia is not None else f"CH: {res.calinski_harabasz if res.calinski_harabasz is not None else 'N/A'}"),
        ]
    )
    st.caption("No supervised metrics (accuracy/F1) are shown because clustering operates strictly without ground-truth labels.")

    tabs = ["Cluster Scatter Plot", "Cluster Sizes"]
    if res.elbow_df is not None and not res.elbow_df.empty:
        tabs.append("Elbow & Silhouette Curve")
    if res.linkage_matrix is not None:
        tabs.append("Dendrogram")
    tabs.append("Assignments Table")

    tab_objs = st.tabs(tabs)
    t_idx = 0
    with tab_objs[t_idx]:
        title_suffix = " (PCA 2D Projection)" if res.used_pca_projection else ""
        st.plotly_chart(
            plot_cluster_scatter(
                res.plot_df,
                res.axis_labels,
                res.centroids_2d,
                title=f"{res.algorithm} — {res.n_clusters} Cluster(s){title_suffix}",
                theme=theme,
            ),
            width="stretch",
            key="clu_chart_scatter",
        )
        if res.n_noise > 0:
            st.caption(f"**Noise points (-1):** {res.n_noise} point(s) did not meet density criteria and were flagged as outliers rather than forced into a cluster.")
    t_idx += 1

    with tab_objs[t_idx]:
        st.plotly_chart(plot_cluster_sizes(res.cluster_sizes_df, theme=theme), width="stretch", key="clu_chart_sizes")
        st.dataframe(res.cluster_sizes_df, width="stretch", hide_index=True)
    t_idx += 1

    if res.elbow_df is not None and not res.elbow_df.empty:
        with tab_objs[t_idx]:
            st.plotly_chart(plot_elbow_and_silhouette(res.elbow_df, theme=theme), width="stretch", key="clu_chart_elbow")
            st.dataframe(res.elbow_df, width="stretch", hide_index=True)
        t_idx += 1

    if res.linkage_matrix is not None:
        with tab_objs[t_idx]:
            st.plotly_chart(plot_dendrogram(res.linkage_matrix, res.dendrogram_labels, theme=theme), width="stretch", key="clu_chart_dendrogram")
            st.caption("Large vertical gaps between horizontal merges suggest well-separated natural cluster counts.")
        t_idx += 1

    with tab_objs[t_idx]:
        st.dataframe(res.plot_df.head(100), width="stretch", hide_index=True)
