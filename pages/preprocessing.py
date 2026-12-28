"""Data Preprocessing Center (Phase 2).

Uses Scikit-learn ``Pipeline`` and ``ColumnTransformer`` fitted strictly on
the training split to prevent data leakage.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.metric_cards import render_info_card, render_kpi_row, render_page_header
from core.preprocessing import PreprocessingConfig, PreprocessingResult, run_preprocessing
from visualization.preprocessing_plots import (
    plot_before_after_distribution,
    plot_missing_before_after,
    plot_outlier_counts,
    plot_split_class_balance,
)


SCALER_LABELS = {
    "none": "No Scaling",
    "standard": "StandardScaler (mean=0, std=1)",
    "minmax": "MinMaxScaler ([0, 1] range)",
    "robust": "RobustScaler (median & IQR)",
}

ENCODER_LABELS = {
    "onehot": "OneHotEncoder (sparse=False, handle_unknown='ignore')",
    "ordinal": "OrdinalEncoder (handle_unknown=-1)",
}


def _render_pipeline_summary(res: PreprocessingResult) -> None:
    """Display educational summary of the fitted Pipeline & ColumnTransformer."""
    st.markdown("#### Fitted Scikit-learn Pipeline Structure")
    lines = ["ColumnTransformer("]
    if res.numeric_cols:
        steps = [f"SimpleImputer(strategy='{res.config.num_imputer}')"]
        if res.config.scaler == "standard":
            steps.append("StandardScaler()")
        elif res.config.scaler == "minmax":
            steps.append("MinMaxScaler()")
        elif res.config.scaler == "robust":
            steps.append("RobustScaler()")
        lines.append(f"    ('num', Pipeline([{' → '.join(steps)}]), {res.numeric_cols}),")
    if res.boolean_cols:
        lines.append(
            f"    ('bool', Pipeline([BoolToFloat → SimpleImputer(strategy='{res.config.bool_imputer}')]), {res.boolean_cols}),"
        )
    if res.categorical_cols:
        enc_desc = (
            f"OneHotEncoder(drop={'first' if res.config.onehot_drop_first else None}, handle_unknown='ignore')"
            if res.config.encoder == "onehot"
            else "OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)"
        )
        lines.append(
            f"    ('cat', Pipeline([SimpleImputer(strategy='{res.config.cat_imputer}') → {enc_desc}]), {res.categorical_cols}),"
        )
    lines.append(")  # Fitted strictly on X_train; X_test transformed without refitting")
    st.code("\n".join(lines), language="python")

    if res.skipped_cols:
        st.warning(
            "Skipped columns during transformation:\n"
            + "\n".join(f"- `{c}` — {reason}" for c, reason in res.skipped_cols)
        )


def _render_comparison_tabs(res: PreprocessingResult, theme: str) -> None:
    """Render before-and-after previews, distributions, stats, outliers, and split balance."""
    tab_overview, tab_dist, tab_stats, tab_tables, tab_outliers, tab_split = st.tabs(
        [
            "Before vs After Overview",
            "Scaling Comparison",
            "Summary Statistics",
            "Transformed Data Preview",
            "Outlier Inspection",
            "Train / Test Split & Balance",
        ]
    )

    with tab_overview:
        render_kpi_row(
            [
                ("Rows Before → After", f"{res.rows_before:,} → {res.rows_after_cleaning:,}", f"Duplicates removed: {res.duplicates_removed:,}"),
                ("Features In → Out", f"{len(res.feature_columns_in)} → {len(res.feature_names_out)}", f"Encoder: {res.config.encoder}"),
                ("Train Missing → After", f"{res.missing_before_train} → {res.missing_after_train}", f"{len(res.X_train_transformed):,} train rows"),
                ("Test Missing → After", f"{res.missing_before_test} → {res.missing_after_test}", f"{len(res.X_test_transformed):,} test rows"),
            ]
        )

        st.plotly_chart(
            plot_missing_before_after(
                res.missing_before_train,
                res.missing_after_train,
                res.missing_before_test,
                res.missing_after_test,
                theme=theme,
            ),
            width="stretch",
            key="prep_chart_missing",
        )

        col_map = pd.DataFrame(
            [
                {"Group": "Numerical", "Columns": ", ".join(res.numeric_cols) or "None", "Count": len(res.numeric_cols)},
                {"Group": "Boolean", "Columns": ", ".join(res.boolean_cols) or "None", "Count": len(res.boolean_cols)},
                {"Group": "Categorical", "Columns": ", ".join(res.categorical_cols) or "None", "Count": len(res.categorical_cols)},
                {"Group": "Skipped", "Columns": ", ".join(c for c, _ in res.skipped_cols) or "None", "Count": len(res.skipped_cols)},
            ]
        )
        st.dataframe(col_map, width="stretch", hide_index=True)

        _render_pipeline_summary(res)

    with tab_dist:
        if not res.numeric_cols:
            st.info("No numerical columns are present in the transformed dataset.")
        else:
            sel_num = st.selectbox(
                "Select numerical feature to compare before vs after",
                options=res.numeric_cols,
                key="prep_compare_num_col",
            )
            if sel_num in res.X_train_transformed.columns:
                fig = plot_before_after_distribution(
                    res.X_train_raw[sel_num],
                    res.X_train_transformed[sel_num],
                    feature_name=sel_num,
                    scaler_label=SCALER_LABELS[res.config.scaler],
                    theme=theme,
                )
                st.plotly_chart(fig, width="stretch", key="prep_chart_before_after")

                before_s = pd.to_numeric(res.X_train_raw[sel_num], errors="coerce")
                after_s = pd.to_numeric(res.X_train_transformed[sel_num], errors="coerce")
                stat_df = pd.DataFrame(
                    [
                        {
                            "Stage": "Before (X_train raw)",
                            "Missing": int(before_s.isna().sum()),
                            "Mean": round(float(before_s.mean()), 4),
                            "Std": round(float(before_s.std()), 4),
                            "Median": round(float(before_s.median()), 4),
                            "Min": round(float(before_s.min()), 4),
                            "Max": round(float(before_s.max()), 4),
                        },
                        {
                            "Stage": "After (X_train transformed)",
                            "Missing": int(after_s.isna().sum()),
                            "Mean": round(float(after_s.mean()), 4),
                            "Std": round(float(after_s.std()), 4),
                            "Median": round(float(after_s.median()), 4),
                            "Min": round(float(after_s.min()), 4),
                            "Max": round(float(after_s.max()), 4),
                        },
                    ]
                )
                st.dataframe(stat_df, width="stretch", hide_index=True)
                st.caption(
                    "Note: statistics shown above are computed **strictly on the training split** (`X_train`). "
                    "`X_test` is transformed using those same training statistics to prevent data leakage."
                )

    with tab_stats:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("##### Before: Raw Training Features (`X_train_raw`)")
            if res.numeric_cols:
                raw_desc = res.X_train_raw[res.numeric_cols].apply(pd.to_numeric, errors="coerce").describe().T
                st.dataframe(raw_desc.round(3), width="stretch")
            else:
                st.info("No numerical columns in raw training features.")
        with c2:
            st.markdown("##### After: Transformed Training Features (`X_train_transformed`)")
            tr_desc = res.X_train_transformed.describe().T
            st.dataframe(tr_desc.round(3), width="stretch")

    with tab_tables:
        t1, t2 = st.columns(2)
        with t1:
            st.markdown("##### Raw `X_train` (first 20 rows)")
            st.dataframe(res.X_train_raw.head(20), width="stretch")
        with t2:
            st.markdown("##### Transformed `X_train` (first 20 rows)")
            st.dataframe(res.X_train_transformed.head(20).round(4), width="stretch")

        with st.expander("Inspect Transformed `X_test` (first 20 rows)"):
            st.dataframe(res.X_test_transformed.head(20).round(4), width="stretch")

        with st.expander(f"All Transformed Feature Names ({len(res.feature_names_out)})"):
            st.write(", ".join(f"`{f}`" for f in res.feature_names_out))

    with tab_outliers:
        st.markdown("#### IQR Outlier Inspection (Training Split Only)")
        st.caption(
            "Outliers are computed strictly on `X_train` using Tukey's rule (`Q1 − 1.5×IQR` to `Q3 + 1.5×IQR`). "
            "No rows are automatically removed; inspect outliers to decide whether `RobustScaler` is appropriate."
        )
        if res.outlier_summary.empty:
            st.info("No numerical columns available for outlier inspection.")
        else:
            fig_out = plot_outlier_counts(res.outlier_summary, theme=theme)
            if fig_out is not None:
                st.plotly_chart(fig_out, width="stretch", key="prep_chart_outliers")
            st.dataframe(res.outlier_summary, width="stretch", hide_index=True)

    with tab_split:
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Train Rows", f"{len(res.X_train_raw):,}", f"{100 * (1 - res.config.test_size):.0f}% target")
        s2.metric("Test Rows", f"{len(res.X_test_raw):,}", f"{100 * res.config.test_size:.0f}% target")
        s3.metric("Random State", str(res.config.random_state))
        s4.metric("Stratified", "Yes" if res.stratified_applied else "No")

        if res.class_balance_df is not None:
            st.plotly_chart(plot_split_class_balance(res.class_balance_df, theme=theme), width="stretch", key="prep_chart_split_balance")
            st.dataframe(res.class_balance_df, width="stretch", hide_index=True)
        elif res.inferred_task == "regression" and res.y_train is not None and res.y_test is not None:
            reg_comp = pd.DataFrame(
                [
                    {"Split": "Train", "Count": len(res.y_train), "Mean": round(float(res.y_train.mean()), 3), "Std": round(float(res.y_train.std()), 3), "Median": round(float(res.y_train.median()), 3)},
                    {"Split": "Test", "Count": len(res.y_test), "Mean": round(float(res.y_test.mean()), 3), "Std": round(float(res.y_test.std()), 3), "Median": round(float(res.y_test.median()), 3)},
                ]
            )
            st.dataframe(reg_comp, width="stretch", hide_index=True)
        else:
            st.info("No target selected — split was performed on input features only.")


def render() -> None:
    """Render the Phase 2 Data Preprocessing Center page."""
    render_page_header(
        title="Data Preprocessing Center",
        subtitle="Build a leakage-free Scikit-learn Pipeline & ColumnTransformer fitted strictly on training data.",
        badge="Data & Features",
    )

    ds = st.session_state.get("dataset")
    if ds is None:
        st.info("No active dataset loaded. Load a CSV or built-in dataset in **Dataset Explorer** first.")
        if st.button("Go to Dataset Explorer", type="primary", key="prep_go_explorer"):
            st.session_state["current_page"] = "dataset_explorer"
            st.rerun()
        return

    df = ds.df
    target_col = st.session_state.get("target_col")
    if target_col not in df.columns:
        target_col = None

    selected_features = [c for c in st.session_state.get("selected_features", []) if c in df.columns and c != target_col]
    if not selected_features:
        # Fallback notice without silently altering user's saved selection state
        st.warning(
            "No input features are currently selected. Visit **Dataset Explorer → Target & Feature Selection** "
            "to choose your target and features, or use the quick button below to include all non-target columns."
        )
        if st.button("Use All Non-Target Columns Temporarily", key="prep_use_all_btn"):
            selected_all = [c for c in df.columns if c != target_col]
            st.session_state["selected_features"] = selected_all
            st.rerun()
        return

    theme = st.session_state.get("theme", "dark")

    # Quick active context banner
    n_dupes = int(df.duplicated().sum())
    n_missing = int(df[selected_features].isna().sum().sum())
    render_info_card(
        "Leakage-Free Guarantee",
        f"Active dataset: <b>{ds.name}</b> · Target: <b>{target_col or 'None (Unsupervised)'}</b> · "
        f"Selected features: <b>{len(selected_features)}</b> · Exact duplicates: <b>{n_dupes}</b> · "
        f"Missing feature cells: <b>{n_missing}</b>.<br/>"
        "All imputers, encoders, and scalers are fitted <b>only on <code>X_train</code></b> inside a reusable Scikit-learn "
        "<code>ColumnTransformer</code> / <code>Pipeline</code>.",
        icon="🛡️",
    )

    st.markdown("### Configure Preprocessing Pipeline")

    c_clean, c_imp, c_enc, c_split = st.columns(4)

    with c_clean:
        st.markdown("**1. Cleaning**")
        drop_duplicates = st.checkbox(
            f"Remove duplicate rows ({n_dupes} found)",
            value=False,
            key="prep_drop_dupes",
            help="Duplicates are removed before splitting so identical rows cannot leak between train and test.",
        )
        drop_missing_target = st.checkbox(
            "Drop rows with missing target",
            value=True,
            key="prep_drop_miss_target",
            disabled=(target_col is None),
        )

    with c_imp:
        st.markdown("**2. Missing Values**")
        num_imputer = st.selectbox(
            "Numerical imputer",
            options=["median", "mean", "most_frequent", "constant"],
            index=0,
            key="prep_num_imputer",
        )
        num_const = 0.0
        if num_imputer == "constant":
            num_const = float(st.number_input("Numeric fill value", value=0.0, key="prep_num_const"))

        cat_imputer = st.selectbox(
            "Categorical imputer",
            options=["most_frequent", "constant"],
            index=0,
            key="prep_cat_imputer",
        )
        cat_const = "Missing"
        if cat_imputer == "constant":
            cat_const = st.text_input("Category fill value", value="Missing", key="prep_cat_const")

        bool_imputer = st.selectbox(
            "Boolean imputer",
            options=["most_frequent", "constant"],
            index=0,
            key="prep_bool_imputer",
        )
        bool_const = 0
        if bool_imputer == "constant":
            bool_const = int(st.selectbox("Boolean fill value", options=[0, 1], index=0, key="prep_bool_const"))

    with c_enc:
        st.markdown("**3. Encoding & Scaling**")
        encoder = st.selectbox(
            "Categorical encoder",
            options=list(ENCODER_LABELS.keys()),
            format_func=lambda k: ENCODER_LABELS[k],
            index=0,
            key="prep_encoder",
        )
        onehot_drop_first = False
        onehot_max_cats = None
        if encoder == "onehot":
            onehot_drop_first = st.checkbox(
                "Drop first category (avoid collinearity)",
                value=False,
                key="prep_ohe_drop",
            )
            limit_cats = st.checkbox(
                "Limit max categories per column",
                value=False,
                key="prep_ohe_limit_flag",
            )
            if limit_cats:
                onehot_max_cats = int(st.number_input("Max categories", min_value=2, max_value=100, value=10, key="prep_ohe_max_cats"))

        scaler = st.selectbox(
            "Numerical scaler",
            options=list(SCALER_LABELS.keys()),
            format_func=lambda k: SCALER_LABELS[k],
            index=1,
            key="prep_scaler",
        )

    with c_split:
        st.markdown("**4. Train / Test Split**")
        test_size = st.slider(
            "Test set size",
            min_value=0.10,
            max_value=0.45,
            value=0.20,
            step=0.05,
            key="prep_test_size",
        )
        random_state = int(
            st.number_input(
                "Random state (seed)",
                min_value=0,
                max_value=99999,
                value=42,
                step=1,
                key="prep_random_state",
            )
        )
        stratify = st.checkbox(
            "Stratify split (classification)",
            value=True,
            key="prep_stratify",
            disabled=(target_col is None),
        )

    config = PreprocessingConfig(
        drop_duplicates=drop_duplicates,
        drop_missing_target=drop_missing_target,
        num_imputer=num_imputer,
        num_constant_value=num_const,
        cat_imputer=cat_imputer,
        cat_constant_value=cat_const,
        bool_imputer=bool_imputer,
        bool_constant_value=bool_const,
        scaler=scaler,
        encoder=encoder,
        onehot_drop_first=onehot_drop_first,
        onehot_max_categories=onehot_max_cats,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    if st.button("⚙️ Run Preprocessing Pipeline", type="primary", key="btn_run_preprocessing"):
        with st.spinner("Splitting data and fitting preprocessing pipeline on training split..."):
            try:
                result = run_preprocessing(
                    df=df,
                    selected_features=selected_features,
                    target_col=target_col,
                    config=config,
                )
                st.session_state["preprocessing_result"] = result
                st.session_state["preprocessing_config"] = config
                st.success(
                    f"Pipeline fitted cleanly on {len(result.X_train_raw):,} training rows! "
                    f"Output features: {len(result.feature_names_out)}."
                )
            except Exception as exc:
                st.error(f"Preprocessing error: {exc}")

    res: PreprocessingResult | None = st.session_state.get("preprocessing_result")
    if res is None:
        st.info("Configure your options above and click **Run Preprocessing Pipeline** to inspect before-and-after results.")
        return

    # Notice if dataset/target/features changed since last run
    if (
        res.target_col != target_col
        or set(res.feature_columns_in) != set(selected_features)
    ):
        st.warning(
            "Your active target or selected features have changed since the last run. "
            "Click **Run Preprocessing Pipeline** to refresh the outputs."
        )

    for warn in res.warnings:
        st.warning(warn)

    st.markdown("---")
    _render_comparison_tabs(res, theme=theme)
