"""Dimensionality Reduction page (Phase 6): PCA, t-SNE, Truncated SVD."""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from components.metric_cards import render_info_card, render_kpi_row, render_page_header
from core.dimensionality_reduction import (
    DR_ALGORITHMS,
    DR_INFO,
    DRResult,
    run_dimensionality_reduction,
)
from core.preprocessing import PreprocessingConfig
from visualization.comparison_plots import plot_dr_projection, plot_explained_variance


def _get_prep_config() -> PreprocessingConfig:
    saved = st.session_state.get("preprocessing_config")
    return saved if isinstance(saved, PreprocessingConfig) else PreprocessingConfig()


def render() -> None:
    """Render the Phase 6 Dimensionality Reduction page."""
    render_page_header(
        title="Dimensionality Reduction",
        subtitle="Compress and visualize high-dimensional datasets with PCA, t-SNE, and Truncated SVD while quantifying information loss.",
        badge="Model Playground",
    )

    ds = st.session_state.get("dataset")
    if ds is None:
        st.info("No active dataset loaded. Load a dataset in **Dataset Explorer** first (try **Wine**, **Breast Cancer**, or **Digits**).")
        if st.button("Go to Dataset Explorer", type="primary", key="dr_go_explorer"):
            st.session_state["current_page"] = "dataset_explorer"
            st.rerun()
        return

    df = ds.df
    target_col = st.session_state.get("target_col")
    if target_col not in df.columns:
        target_col = None

    default_feats = [c for c in st.session_state.get("selected_features", []) if c in df.columns and c != target_col]
    if not default_feats:
        default_feats = [c for c in df.columns if c != target_col]

    c1, c2, c3 = st.columns([1.2, 0.9, 1.3])
    algo = c1.selectbox("Method", options=DR_ALGORITHMS, key="dr_algo_select")
    n_comp = int(c2.radio("Output dimensions", [2, 3], horizontal=True, key="dr_n_comp"))
    color_opts = ["None"] + list(df.columns)
    def_col_idx = color_opts.index(target_col) if target_col in color_opts else 0
    color_choice = c3.selectbox("Color points by (visual only)", options=color_opts, index=def_col_idx, key="dr_color_col")
    color_col = None if color_choice == "None" else color_choice

    chosen_feats = st.multiselect(
        "Input features to reduce",
        options=[c for c in df.columns if c != target_col],
        default=default_feats,
        key="dr_feats_select",
    )

    info = DR_INFO[algo]
    render_info_card(
        algo,
        f"{info['short']}<br/><b>Best for:</b> {info['when']} · <b>Avoid when:</b> {info['avoid']}",
        icon="🔬",
    )

    params: Dict[str, Any] = {}
    if algo == "t-SNE":
        with st.expander("⚙️ t-SNE Parameters", expanded=True):
            p1, p2, p3 = st.columns(3)
            params["perplexity"] = float(p1.slider("Perplexity", 5.0, 60.0, 30.0, step=1.0, key="dr_tsne_perp"))
            params["learning_rate"] = float(p2.slider("Learning rate", 10.0, 500.0, 200.0, step=10.0, key="dr_tsne_lr"))
            params["max_iter"] = int(p3.slider("Max iterations", 300, 1000, 500, step=50, key="dr_tsne_iter"))

    with st.expander("📖 How It Works & Python Example"):
        st.write(info["how"])
        st.code(info["code"], language="python")

    if st.button(f"🔬 Compute {algo} Projection", type="primary", key="btn_run_dr"):
        with st.spinner(f"Computing {n_comp}D {algo} projection..."):
            try:
                res = run_dimensionality_reduction(
                    df=df,
                    selected_features=chosen_feats,
                    algorithm=algo,
                    n_components=n_comp,
                    params=params,
                    prep_config=_get_prep_config(),
                    color_col=color_col,
                    target_col=target_col,
                )
                st.session_state["dr_result"] = res
            except Exception as exc:
                st.session_state["dr_result"] = None
                st.error(f"Dimensionality reduction failed: {exc}")

    res: DRResult | None = st.session_state.get("dr_result")
    if res is None:
        st.info("Configure options above and click **Compute Projection** to inspect the reduced space.")
        return

    for w in res.warnings:
        st.warning(w)

    theme = st.session_state.get("theme", "dark")
    render_kpi_row(
        [
            ("Features Reduced", f"{res.n_features_in} → {res.n_components}", f"{res.n_samples_used:,} rows"),
            ("Variance Retained", f"{res.total_explained_pct:.2f}%" if res.total_explained_pct is not None else "N/A", "Linear projection"),
            ("Information Loss", f"{res.information_loss_pct:.2f}%" if res.information_loss_pct is not None else "N/A", "Unretained variance"),
            ("Runtime", f"{res.train_time_ms:.1f} ms", f"KL div: {res.kl_divergence:.4f}" if res.kl_divergence is not None else res.algorithm),
        ]
    )

    tabs = [f"{res.n_components}D Projection"]
    if res.variance_df is not None:
        tabs.append("Explained Variance")
    if res.loadings_df is not None:
        tabs.append("Component Loadings")
    tabs.append("Projected Coordinates")

    tab_objs = st.tabs(tabs)
    t_idx = 0
    with tab_objs[t_idx]:
        st.plotly_chart(plot_dr_projection(res.projection_df, res.algorithm, theme=theme), width="stretch", key="dr_chart_proj")
        if res.information_loss_pct is not None and res.information_loss_pct > 25:
            st.caption(
                f"**Information loss note:** {res.information_loss_pct:.1f}% of original feature variance is NOT shown in this "
                f"{res.n_components}D view. Visually overlapping points may still be well-separated in higher dimensions."
            )
    t_idx += 1

    if res.variance_df is not None:
        with tab_objs[t_idx]:
            st.plotly_chart(plot_explained_variance(res.variance_df, res.algorithm, theme=theme), width="stretch", key="dr_chart_variance")
            st.dataframe(res.variance_df, width="stretch", hide_index=True)
        t_idx += 1

    if res.loadings_df is not None:
        with tab_objs[t_idx]:
            st.dataframe(res.loadings_df, width="stretch", hide_index=True)
            st.caption("Loadings show how strongly each preprocessed original feature contributes to each component.")
        t_idx += 1

    with tab_objs[t_idx]:
        st.dataframe(res.projection_df.head(100), width="stretch", hide_index=True)
