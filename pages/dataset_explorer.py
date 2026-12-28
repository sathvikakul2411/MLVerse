"""Dataset Explorer page: CSV upload, built-in datasets, overview, feature selection, and EDA."""

from __future__ import annotations

import hashlib

import streamlit as st

from components.dataset_components import render_column_summary_tables, render_dataset_preview
from components.feature_controls import render_target_and_feature_selector
from components.metric_cards import render_kpi_row, render_page_header
from core.data_loader import load_builtin_dataset, load_csv_stream
from core.feature_analyzer import analyze_dataset
from utils.constants import BUILTIN_DATASETS_INFO, CLASS_IMBALANCE_RATIO_THRESHOLD
from utils.helpers import infer_task_type
from visualization.eda_plots import (
    plot_boxplot,
    plot_categorical_distribution,
    plot_correlation_heatmap,
    plot_dtype_breakdown,
    plot_histogram,
    plot_missing_values,
    plot_scatter,
    plot_target_distribution,
)


def _set_active_dataset(ds, dataset_key: str) -> None:
    """Store a newly loaded dataset in session state without guessing a target."""
    st.session_state["dataset"] = ds
    st.session_state["dataset_id"] = dataset_key
    st.session_state["target_col"] = None
    st.session_state.pop("selected_features", None)
    st.session_state.pop("_features_dataset_key", None)
    st.session_state["preprocessing_result"] = None
    st.session_state["fi_selection_result"] = None
    st.session_state["fi_importance_result"] = None
    st.session_state["fi_comparison_result"] = None
    st.session_state["clf_result"] = None
    st.session_state["reg_result"] = None
    st.session_state["reg_comparison"] = None
    st.session_state["reg_curr_curve"] = None
    st.session_state["reg_prev_curve"] = None
    st.session_state["clu_result"] = None
    st.session_state["dr_result"] = None
    st.session_state["ens_result"] = None
    st.session_state["hp_result"] = None
    st.session_state["cmp_result"] = None
    st.session_state["ovf_complex_res"] = None
    st.session_state["ovf_lc_res"] = None


def _render_source_loader() -> None:
    """Render tabs to upload a CSV file or load a built-in dataset."""
    tab_upload, tab_builtin = st.tabs(["📤 Upload CSV File", "📦 Built-in & Sample Datasets"])

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Upload a CSV dataset",
            type=["csv"],
            accept_multiple_files=False,
            help="Supports comma, semicolon, tab, or auto-detected delimiters up to 50 MB.",
            key="csv_file_uploader",
        )
        delim_label = st.selectbox(
            "Delimiter",
            options=["Auto-detect", "Comma (,)", "Semicolon (;)", "Tab (\\t)", "Pipe (|)"],
            index=0,
            key="csv_delim_select",
        )
        delim_map = {
            "Auto-detect": None,
            "Comma (,)": ",",
            "Semicolon (;)": ";",
            "Tab (\\t)": "\t",
            "Pipe (|)": "|",
        }

        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            content_hash = hashlib.md5(raw_bytes).hexdigest()[:10]
            upload_key = f"upload_{uploaded_file.name}_{content_hash}_{delim_label}"

            if st.button("Load Uploaded CSV", type="primary", key="btn_load_csv") or (
                st.session_state.get("dataset_id") != upload_key
                and st.session_state.get("_last_auto_loaded") != upload_key
            ):
                with st.spinner("Validating and parsing CSV..."):
                    ds, errors = load_csv_stream(
                        uploaded_file,
                        filename=uploaded_file.name,
                        delimiter=delim_map[delim_label],
                    )
                if errors:
                    for err in errors:
                        st.error(err)
                elif ds is not None:
                    _set_active_dataset(ds, upload_key)
                    st.session_state["_last_auto_loaded"] = upload_key
                    st.success(f"Loaded **{ds.name}** ({ds.df.shape[0]:,} rows × {ds.df.shape[1]} columns).")
                    st.rerun()

    with tab_builtin:
        categories = sorted({item["category"] for item in BUILTIN_DATASETS_INFO})
        c_cat, c_ds = st.columns([1, 2])
        with c_cat:
            selected_cat = st.selectbox("Category", options=categories, key="builtin_cat_select")
        cat_items = [item for item in BUILTIN_DATASETS_INFO if item["category"] == selected_cat]
        with c_ds:
            selected_info = st.selectbox(
                "Dataset",
                options=cat_items,
                format_func=lambda x: f"{x['name']} — {x['description']}",
                key="builtin_ds_select",
            )

        ds_id = selected_info["id"]
        n_samples, n_features, n_classes, noise = 300, 6, 3, 0.15
        if ds_id in ("synthetic_clf", "synthetic_reg", "make_blobs", "make_moons", "make_circles"):
            p1, p2, p3, p4 = st.columns(4)
            n_samples = p1.slider("Samples", 50, 1500, 300, step=50, key=f"syn_n_{ds_id}")
            if ds_id in ("synthetic_clf", "synthetic_reg"):
                n_features = p2.slider("Features", 2, 20, 6, key=f"syn_f_{ds_id}")
            if ds_id in ("synthetic_clf", "make_blobs"):
                n_classes = p3.slider("Classes / Centers", 2, 6, 3, key=f"syn_c_{ds_id}")
            noise = p4.slider("Noise", 0.0, 0.5, 0.15, step=0.05, key=f"syn_noise_{ds_id}")

        if st.button("Load Selected Dataset", type="primary", key="btn_load_builtin"):
            with st.spinner(f"Loading {selected_info['name']}..."):
                ds, errors = load_builtin_dataset(
                    ds_id,
                    n_samples=n_samples,
                    n_features=n_features,
                    n_classes=n_classes,
                    noise=noise,
                )
            if errors:
                for err in errors:
                    st.error(err)
            elif ds is not None:
                ds_key = f"builtin_{ds_id}_{n_samples}_{n_features}_{n_classes}_{noise}"
                _set_active_dataset(ds, ds_key)
                st.success(f"Loaded **{ds.name}** ({ds.df.shape[0]:,} rows × {ds.df.shape[1]} columns).")
                st.rerun()


def _render_visualizations(df, profile, target_col, selected_features) -> None:
    """Render interactive EDA visualizations tab."""
    theme = st.session_state.get("theme", "dark")
    num_cols = [c for c in profile.numerical_cols if c in df.columns]
    cat_cols = [c for c in (profile.categorical_cols + profile.boolean_cols) if c in df.columns]

    tab_dist, tab_corr, tab_box, tab_target, tab_scatter, tab_miss = st.tabs(
        ["Distributions", "Correlation Heatmap", "Box Plots", "Target & Imbalance", "Scatter Explorer", "Missing Values"]
    )

    with tab_dist:
        st.markdown("#### Feature Distribution Explorer")
        all_vis_cols = num_cols + cat_cols
        if not all_vis_cols:
            st.info("No numerical or categorical columns available to plot.")
        else:
            c1, c2 = st.columns([2, 1])
            chosen_col = c1.selectbox("Select column to inspect", options=all_vis_cols, key="eda_dist_col")
            if chosen_col in num_cols:
                bins = c2.slider("Histogram bins", min_value=5, max_value=100, value=30, key="eda_dist_bins")
                color_opt = target_col if (target_col and target_col != chosen_col and df[target_col].nunique(dropna=True) <= 12) else None
                fig = plot_histogram(df, chosen_col, bins=bins, color_col=color_opt, theme=theme)
            else:
                fig = plot_categorical_distribution(df, chosen_col, theme=theme)
            st.plotly_chart(fig, width="stretch", key="eda_chart_dist")
            st.caption(
                "**Why inspect distributions?** Skewed features can benefit from scaling or transformation, "
                "while rare categories may need grouping or careful encoding."
            )

    with tab_corr:
        st.markdown("#### Numerical Correlation Heatmap")
        if len(num_cols) < 2:
            st.info("At least 2 numerical columns are required to compute a correlation heatmap.")
        else:
            method = st.radio(
                "Correlation method",
                options=["pearson", "spearman", "kendall"],
                horizontal=True,
                key="eda_corr_method",
            )
            fig = plot_correlation_heatmap(df, num_cols, method=method, theme=theme)
            if fig is not None:
                st.plotly_chart(fig, width="stretch", key="eda_chart_corr")
                st.caption(
                    "**Why check correlations?** Strongly correlated input features introduce multicollinearity "
                    "for linear models and can dilute feature importance in tree ensembles. "
                    "Use Pearson for linear relationships and Spearman for monotonic relationships."
                )
            else:
                st.info("Not enough varying numerical columns to compute correlations.")

    with tab_box:
        st.markdown("#### Spread & Outlier Inspection")
        if not num_cols:
            st.info("No numerical columns detected for box plots.")
        else:
            c1, c2 = st.columns([2, 1])
            box_col = c1.selectbox("Numerical feature", options=num_cols, key="eda_box_col")
            group_candidates = ["None"] + [c for c in cat_cols if 2 <= df[c].nunique(dropna=True) <= 10]
            if target_col and target_col in cat_cols and target_col not in group_candidates and 2 <= df[target_col].nunique(dropna=True) <= 10:
                group_candidates.append(target_col)
            grp = c2.selectbox("Group by (optional)", options=group_candidates, key="eda_box_group")
            group_col = None if grp == "None" else grp
            st.plotly_chart(plot_boxplot(df, box_col, group_col=group_col, theme=theme), width="stretch", key="eda_chart_box")
            st.caption(
                "**Why box plots matter?** Outlier points outside whiskers strongly impact distance-based models "
                "(KNN, SVM) and unregularized linear regression, making RobustScaler or inspection helpful."
            )

    with tab_target:
        st.markdown("#### Target Distribution & Class Imbalance Analysis")
        if target_col is None:
            st.info("Select a target column in the **Target & Feature Selection** section above to analyze target distribution.")
        else:
            task = infer_task_type(df[target_col])
            st.plotly_chart(plot_target_distribution(df, target_col, task, theme=theme), width="stretch", key="eda_chart_target")

            if task == "classification":
                vc = df[target_col].dropna().astype(str).value_counts()
                if len(vc) >= 2:
                    maj_count = int(vc.iloc[0])
                    min_count = int(vc.iloc[-1])
                    ratio = maj_count / max(min_count, 1)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Majority Class", f"{vc.index[0]} ({maj_count})")
                    c2.metric("Minority Class", f"{vc.index[-1]} ({min_count})")
                    c3.metric("Imbalance Ratio", f"{ratio:.2f} : 1")
                    if ratio >= CLASS_IMBALANCE_RATIO_THRESHOLD:
                        st.warning(
                            f"Class imbalance detected (ratio {ratio:.2f}:1). Accuracy alone can be misleading — "
                            "prefer stratified splitting, F1 score, precision/recall, or ROC-AUC."
                        )
                    else:
                        st.success("Classes appear reasonably balanced.")
            else:
                series_num = df[target_col].dropna()
                if not series_num.empty:
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Mean", f"{series_num.mean():.3f}")
                    c2.metric("Median", f"{series_num.median():.3f}")
                    c3.metric("Skewness", f"{series_num.skew():.3f}")

    with tab_scatter:
        st.markdown("#### 2D Scatter Explorer")
        if len(num_cols) < 2:
            st.info("At least 2 numerical columns are required for scatter plots.")
        else:
            c1, c2, c3 = st.columns(3)
            x_col = c1.selectbox("X-axis", options=num_cols, index=0, key="eda_scat_x")
            y_col = c2.selectbox("Y-axis", options=num_cols, index=min(1, len(num_cols) - 1), key="eda_scat_y")
            color_options = ["None"] + list(df.columns)
            default_color = color_options.index(target_col) if target_col in color_options else 0
            c_choice = c3.selectbox("Color by", options=color_options, index=default_color, key="eda_scat_c")
            color_col = None if c_choice == "None" else c_choice
            st.plotly_chart(plot_scatter(df, x_col, y_col, color_col=color_col, theme=theme), width="stretch", key="eda_chart_scatter")

    with tab_miss:
        st.markdown("#### Missing Value Profile")
        fig = plot_missing_values(df, theme=theme)
        if fig is None:
            st.success("This dataset has zero missing values!")
        else:
            st.plotly_chart(fig, width="stretch", key="eda_chart_missing")
            st.caption(
                "**Note:** Missing values must be imputed using statistics computed only on training data "
                "to prevent data leakage (implemented in Phase 2 Preprocessing Center)."
            )


def render() -> None:
    """Render the complete Phase 1 Dataset Explorer page."""
    render_page_header(
        title="Dataset Explorer",
        subtitle="Upload your own CSV or load a built-in dataset to inspect schema, quality, features, and visual patterns.",
        badge="Data & Features",
    )

    with st.expander("📂 Load or Switch Dataset", expanded=(st.session_state.get("dataset") is None)):
        _render_source_loader()

    ds = st.session_state.get("dataset")
    if ds is None:
        st.info("Load a CSV file or select a built-in dataset above to begin exploration.")
        return

    for warn in ds.warnings:
        st.warning(warn)

    df = ds.df
    dataset_key = st.session_state.get("dataset_id", "default_ds")
    current_target = st.session_state.get("target_col")
    if current_target not in df.columns:
        current_target = None

    profile = analyze_dataset(df, target_col=current_target)

    # KPI Overview
    render_kpi_row(
        [
            ("Rows", f"{profile.n_rows:,}", ds.category),
            ("Columns", f"{profile.n_cols}", f"{len(profile.numerical_cols)} num · {len(profile.categorical_cols)} cat"),
            ("Missing Cells", f"{profile.total_missing_cells:,}", f"{profile.total_missing_pct:.2f}% total"),
            ("Duplicate Rows", f"{profile.n_duplicates_rows:,}", "Exact matches"),
        ]
    )

    st.markdown("---")

    # Quick Visual + Detection Summary Row
    col_chart, col_flags = st.columns([1, 1.4])
    with col_chart:
        theme = st.session_state.get("theme", "dark")
        st.plotly_chart(
            plot_dtype_breakdown(
                len(profile.numerical_cols),
                len(profile.categorical_cols),
                len(profile.boolean_cols),
                len(profile.datetime_cols),
                len(profile.empty_cols),
                theme=theme,
            ),
            width="stretch",
            key="eda_chart_dtypes",
        )
    with col_flags:
        st.markdown("#### Automatic Quality Signals")
        signals = [
            ("Constant columns", profile.constant_cols, "Zero variance — provide no predictive signal."),
            ("Duplicate columns", [d[0] for d in profile.duplicate_cols], "Identical to another column."),
            ("Potential ID columns", profile.potential_id_cols, "High-uniqueness identifiers rarely generalize."),
            ("High-cardinality features", profile.high_cardinality_cols, "Many unique text values inflate encoding width."),
            ("Datetime columns", profile.datetime_cols, "Require feature extraction before modeling."),
            ("Potential leakage columns", profile.potential_leakage_cols, "Very strong target link — verify availability at inference time."),
        ]
        found_any = False
        for label, cols, note in signals:
            if cols:
                found_any = True
                st.warning(f"**{label}:** {', '.join(f'`{c}`' for c in cols)} — {note}")
        if not found_any:
            st.success("No major structural quality issues automatically detected!")

    st.markdown("---")

    main_tab_preview, main_tab_stats, main_tab_select, main_tab_viz = st.tabs(
        [
            "📋 Dataset Preview",
            "📐 Statistical Summary",
            "🎯 Target & Feature Selection",
            "📊 Data Visualizations",
        ]
    )

    with main_tab_preview:
        render_dataset_preview(df)

    with main_tab_stats:
        render_column_summary_tables(df, profile)

    with main_tab_select:
        target_col, selected_features = render_target_and_feature_selector(df, profile, dataset_key)

    with main_tab_viz:
        _render_visualizations(
            df,
            profile,
            st.session_state.get("target_col"),
            st.session_state.get("selected_features", []),
        )
