"""Feature Intelligence Center (Phase 3).

Provides:
1. Algorithm-specific feature recommendations with technical rationale
2. Interactive manual feature selection (Select All, Select None, Search, Restore Recommendations)
3. Leakage-free Filter, Wrapper, and Embedded feature selection methods
4. Model-dependent feature importance mapped back to original columns
5. Fair A/B/C comparison (All vs Recommended vs User-Selected) on identical splits
"""

from __future__ import annotations

from typing import List, Optional

import pandas as pd
import streamlit as st

from components.metric_cards import render_info_card, render_kpi_row, render_page_header
from core.feature_analyzer import analyze_dataset
from core.feature_importance import (
    FeatureImportanceResult,
    SubsetComparisonResult,
    compare_feature_subsets,
    compute_feature_importance,
)
from core.feature_selector import (
    SUPPORTED_ALGORITHMS,
    AlgorithmFeatureReport,
    FeatureSelectionResult,
    recommend_features_for_algorithm,
    run_feature_selection,
)
from core.preprocessing import PreprocessingConfig
from utils.helpers import infer_task_type
from visualization.feature_importance import (
    plot_feature_importance_bar,
    plot_rfecv_curve,
    plot_selection_scores,
    plot_subset_comparison,
)


SELECTION_METHOD_OPTIONS = {
    "variance_threshold": "Filter — VarianceThreshold (Unsupervised)",
    "correlation": "Filter — Correlation Pruning & Target Association",
    "mutual_info": "Filter — Mutual Information",
    "anova_f": "Filter — ANOVA F-test",
    "chi2": "Filter — Chi-Square (non-negative classification only)",
    "rfe": "Wrapper — Recursive Feature Elimination (RFE)",
    "rfecv": "Wrapper — Cross-Validated RFE (RFECV)",
    "l1_selection": "Embedded — L1 Regularization (SelectFromModel)",
    "tree_selection": "Embedded — Tree Importance (Random Forest)",
}


def _get_base_prep_config() -> PreprocessingConfig:
    saved = st.session_state.get("preprocessing_config")
    if isinstance(saved, PreprocessingConfig):
        return saved
    return PreprocessingConfig()


def _sync_manual_selection(dataset_key: str, eligible: List[str], new_selected: List[str]) -> None:
    """Update shared selected_features and keep every checkbox widget key synchronized."""
    chosen_set = set(new_selected) & set(eligible)
    st.session_state["selected_features"] = [c for c in eligible if c in chosen_set]
    st.session_state["_features_dataset_key"] = dataset_key
    for col in eligible:
        st.session_state[f"feat_chk_{dataset_key}_{col}"] = col in chosen_set
        st.session_state[f"fi_chk_{dataset_key}_{col}"] = col in chosen_set


def _render_recommendations_tab(
    dataset_key: str,
    target_col: Optional[str],
    selected_algo: str,
    report: AlgorithmFeatureReport,
) -> List[str]:
    """Render algorithm guidance, Recommended/Neutral/Excluded table, and manual selection."""
    render_info_card(
        f"Why {selected_algo} Needs Specific Feature Care",
        f"{report.summary}<br/>"
        f"<b>Recommended scaler:</b> <code>{report.recommended_scaler}</code> · "
        f"<b>Native importance method:</b> {report.importance_type}",
        icon="🧠",
    )

    for w in report.warnings:
        st.warning(w)

    render_kpi_row(
        [
            ("Recommended", str(len(report.recommended_features)), "Strong candidates to keep"),
            ("Neutral / Review", str(len(report.neutral_features)), "Inspect trade-offs carefully"),
            ("Excluded", str(len(report.excluded_features)), "Structural or assumption issues"),
            ("Collinear Pairs", str(len(report.collinear_pairs)), "|r| ≥ 0.85 numeric pairs"),
        ]
    )

    if report.collinear_pairs:
        with st.expander(f"Inspect strongly correlated pairs ({len(report.collinear_pairs)})"):
            pair_df = pd.DataFrame(report.collinear_pairs, columns=["Feature A", "Feature B", "|r|"])
            st.dataframe(pair_df, width="stretch", hide_index=True)

    st.markdown("#### Interactive Feature Selection")
    st.caption(
        "Check/uncheck exact features for downstream modeling. **User-selected features are never silently removed.**"
    )

    eligible = [r.feature for r in report.recommendations]
    if "selected_features" not in st.session_state or st.session_state.get("_features_dataset_key") != dataset_key:
        initial = list(report.recommended_features) if report.recommended_features else list(eligible)
        _sync_manual_selection(dataset_key, eligible, initial)

    # Ensure checkbox keys stay synchronized with shared selected_features (e.g. if changed in Dataset Explorer)
    current_set = set(st.session_state.get("selected_features", []))
    for feat in eligible:
        wkey = f"fi_chk_{dataset_key}_{feat}"
        if wkey not in st.session_state:
            st.session_state[wkey] = feat in current_set

    b1, b2, b3, b4 = st.columns([3, 1.05, 1.1, 1.7])
    search_q = b1.text_input(
        "Search features",
        value="",
        placeholder="Search feature name...",
        key=f"fi_search_{dataset_key}",
        label_visibility="collapsed",
    ).strip().lower()

    if b2.button("Select All", width="stretch", key=f"fi_sel_all_{dataset_key}"):
        _sync_manual_selection(dataset_key, eligible, list(eligible))
        st.rerun()
    if b3.button("Select None", width="stretch", key=f"fi_sel_none_{dataset_key}"):
        _sync_manual_selection(dataset_key, eligible, [])
        st.rerun()
    if b4.button("Restore Recommendations", width="stretch", key=f"fi_restore_rec_{dataset_key}"):
        _sync_manual_selection(dataset_key, eligible, list(report.recommended_features))
        st.rerun()

    visible = [r for r in report.recommendations if not search_q or search_q in r.feature.lower()]
    if not visible:
        st.warning("No features match your search filter.")
    else:
        hdr = st.columns([0.45, 1.85, 0.95, 0.85, 0.75, 1.45, 1.2, 2.8])
        hdr[0].markdown("**Use**")
        hdr[1].markdown("**Feature**")
        hdr[2].markdown("**Type**")
        hdr[3].markdown("**Missing**")
        hdr[4].markdown("**Unique**")
        hdr[5].markdown("**Target Relation**")
        hdr[6].markdown("**Status**")
        hdr[7].markdown("**Algorithm-Specific Rationale**")
        st.markdown('<hr class="mlv-thin-hr"/>', unsafe_allow_html=True)

        visible_set = {r.feature for r in visible}
        selected_visible: List[str] = []
        for r in visible:
            cols = st.columns([0.45, 1.85, 0.95, 0.85, 0.75, 1.45, 1.2, 2.8])
            wkey = f"fi_chk_{dataset_key}_{r.feature}"
            checked = cols[0].checkbox(f"Select {r.feature}", key=wkey, label_visibility="collapsed")
            if checked:
                selected_visible.append(r.feature)
            st.session_state[f"feat_chk_{dataset_key}_{r.feature}"] = checked

            badge = {
                "Recommended": "🟢 Recommended",
                "Neutral": "🟡 Neutral",
                "Excluded": "🔴 Excluded",
            }.get(r.status, r.status)

            cols[1].markdown(f"`{r.feature}`")
            cols[2].write(r.detected_type.title())
            cols[3].write(f"{r.missing_pct:.1f}%")
            cols[4].write(str(r.unique_count))
            cols[5].write(r.target_relationship)
            cols[6].write(badge)
            cols[7].caption(r.reason)

        hidden_kept = [c for c in st.session_state.get("selected_features", []) if c not in visible_set and c in eligible]
        st.session_state["selected_features"] = [c for c in eligible if c in set(selected_visible + hidden_kept)]

    selected_now = [c for c in st.session_state.get("selected_features", []) if c in eligible]
    excluded_now = [c for c in eligible if c not in selected_now]

    s1, s2, s3 = st.columns(3)
    s1.metric("User-Selected Features", f"{len(selected_now)} / {len(eligible)}")
    s2.metric("Currently Excluded", len(excluded_now))
    s3.metric("Target Column", target_col if target_col else "None")

    return selected_now


def _render_auto_selector_tab(
    df: pd.DataFrame,
    dataset_key: str,
    target_col: Optional[str],
    eligible_features: List[str],
    theme: str,
) -> None:
    """Render Filter, Wrapper, and Embedded automatic feature selection tab."""
    st.markdown("#### Leakage-Free Automatic Feature Selection")
    st.caption(
        "Every method fits strictly on the **training split (`X_train`)** inside a Scikit-learn `Pipeline`. "
        "Do not assume top-ranked individual features always form the best joint subset."
    )

    c1, c2 = st.columns([2.2, 1.8])
    method = c1.selectbox(
        "Selection method",
        options=list(SELECTION_METHOD_OPTIONS.keys()),
        format_func=lambda k: SELECTION_METHOD_OPTIONS[k],
        key="fi_sel_method",
    )

    var_thresh = 0.0
    corr_thresh = 0.85
    top_k = max(1, min(5, len(eligible_features)))

    with c2:
        if method == "variance_threshold":
            var_thresh = float(st.number_input("Variance threshold", min_value=0.0, max_value=100.0, value=0.0, step=0.05, key="fi_var_thresh"))
        elif method == "correlation":
            corr_thresh = float(st.slider("Max pairwise |r| threshold", min_value=0.50, max_value=0.99, value=0.85, step=0.01, key="fi_corr_thresh"))
        elif method in ("mutual_info", "anova_f", "chi2", "rfe"):
            top_k = int(st.slider("Top K transformed features", min_value=1, max_value=max(1, min(30, len(eligible_features) * 2)), value=top_k, key="fi_top_k"))
        else:
            st.info("Subset size is determined automatically on `X_train` via CV or regularization/median threshold.")

    input_scope = st.radio(
        "Features to evaluate",
        options=["All eligible (non-target) features", "Current user-selected features"],
        horizontal=True,
        key="fi_sel_scope",
    )
    eval_features = eligible_features if input_scope.startswith("All") else [
        c for c in st.session_state.get("selected_features", []) if c in eligible_features
    ]

    if st.button("Run Feature Selection on X_train", type="primary", key="fi_run_selector"):
        with st.spinner(f"Running {SELECTION_METHOD_OPTIONS[method]} strictly on X_train..."):
            try:
                sel_res = run_feature_selection(
                    df=df,
                    selected_features=eval_features,
                    target_col=target_col,
                    method=method,  # type: ignore[arg-type]
                    prep_config=_get_base_prep_config(),
                    variance_threshold=var_thresh,
                    corr_threshold=corr_thresh,
                    top_k=top_k,
                )
                st.session_state["fi_selection_result"] = sel_res
            except Exception as exc:
                st.session_state["fi_selection_result"] = None
                st.error(str(exc))

    sel_res: FeatureSelectionResult | None = st.session_state.get("fi_selection_result")
    if sel_res is None:
        return

    for w in sel_res.warnings:
        st.warning(w)

    st.success(
        f"**{sel_res.method_family} — {sel_res.method}**: retained **{len(sel_res.selected_original_features)}** "
        f"original feature(s), dropped **{len(sel_res.dropped_original_features)}**."
    )
    st.caption(sel_res.explanation)

    if sel_res.selected_original_features:
        if st.button("Apply These Selected Features to My Manual Selection", key="fi_apply_selector_feats"):
            _sync_manual_selection(dataset_key, eligible_features, sel_res.selected_original_features)
            st.success("Applied selector results to your active manual feature selection!")
            st.rerun()

    st.plotly_chart(
        plot_selection_scores(
            sel_res.transformed_scores_df,
            feature_col="Transformed Feature",
            score_col="Score",
            method_name=sel_res.method,
            theme=theme,
        ),
        width="stretch",
        key="fi_chart_selector_scores",
    )

    if sel_res.cv_scores:
        st.plotly_chart(plot_rfecv_curve(sel_res.cv_scores, theme=theme), width="stretch", key="fi_chart_rfecv")

    t1, t2 = st.tabs(["Mapped to Original Columns", "Transformed Feature Scores"])
    with t1:
        st.dataframe(sel_res.original_summary_df, width="stretch", hide_index=True)
    with t2:
        st.dataframe(sel_res.transformed_scores_df, width="stretch", hide_index=True)


def render_importance_section(
    df: pd.DataFrame,
    target_col: Optional[str],
    selected_algo: str,
    selected_features: List[str],
    theme: str,
) -> None:
    """Reusable Feature Importance UI used in both Feature Intelligence and Feature Importance Explorer."""
    if target_col is None:
        st.info("Select a target column first to compute model-dependent feature importance.")
        return

    render_info_card(
        "Important Interpretation Caveats",
        "• <b>Feature importance does NOT imply causation.</b> It measures predictive reliance under one specific model and split.<br/>"
        "• <b>Different methods yield different rankings</b> (coefficients vs impurity reduction vs permutation drop).<br/>"
        "• <b>Correlated features can split or distort importance</b> across partners.<br/>"
        "• <b>Impurity-based tree importance can be biased</b> toward high-cardinality or continuous features.",
        icon="⚠️",
    )

    include_perm = st.checkbox(
        "Also compute held-out Permutation Importance (when native importance exists)",
        value=True,
        key="fi_include_perm",
    )
    if st.button(f"Compute Actual Feature Importance ({selected_algo})", type="primary", key="fi_run_importance"):
        with st.spinner(f"Fitting {selected_algo} inside Pipeline on X_train and computing importance..."):
            try:
                imp_res = compute_feature_importance(
                    df=df,
                    selected_features=selected_features,
                    target_col=target_col,
                    algorithm=selected_algo,
                    prep_config=_get_base_prep_config(),
                    include_permutation=include_perm,
                )
                st.session_state["fi_importance_result"] = imp_res
            except Exception as exc:
                st.session_state["fi_importance_result"] = None
                st.error(str(exc))

    imp_res: FeatureImportanceResult | None = st.session_state.get("fi_importance_result")
    if imp_res is None:
        return

    for w in imp_res.warnings:
        st.warning(w)

    render_kpi_row(
        [
            ("Algorithm", imp_res.algorithm, imp_res.task_type.title()),
            ("Method Used", imp_res.method_used.split(" (")[0], imp_res.method_used),
            (imp_res.model_score_label, f"{imp_res.model_score_value:.4f}", "Held-out test split"),
            ("Active / Excluded", f"{len(imp_res.selected_features)} / {len(imp_res.excluded_features)}", "Original columns"),
        ]
    )
    st.caption(imp_res.explanation)

    st.plotly_chart(
        plot_feature_importance_bar(
            imp_res.original_importance_df,
            feature_col="Feature",
            score_col="Importance",
            title=f"{imp_res.algorithm} — {imp_res.method_used} (Mapped to Original Columns)",
            x_label="Importance",
            theme=theme,
        ),
        width="stretch",
        key="fi_chart_importance_orig",
    )

    tabs = ["Original Columns Ranking"]
    if imp_res.transformed_importance_df is not None:
        tabs.append("Transformed Features (Encoded)")
    if imp_res.permutation_df is not None and imp_res.transformed_importance_df is not None:
        tabs.append("Permutation Importance (Test Set)")

    tab_objs = st.tabs(tabs)
    with tab_objs[0]:
        st.dataframe(imp_res.original_importance_df, width="stretch", hide_index=True)
        if imp_res.excluded_features:
            st.caption(f"Excluded columns: {', '.join(f'`{c}`' for c in imp_res.excluded_features)}")

    idx = 1
    if imp_res.transformed_importance_df is not None:
        with tab_objs[idx]:
            st.dataframe(imp_res.transformed_importance_df, width="stretch", hide_index=True)
        idx += 1
    if imp_res.permutation_df is not None and imp_res.transformed_importance_df is not None:
        with tab_objs[idx]:
            st.plotly_chart(
                plot_feature_importance_bar(
                    imp_res.permutation_df,
                    feature_col="Feature",
                    score_col="Importance",
                    title=f"{imp_res.algorithm} — Permutation Importance (Held-Out Test Set)",
                    x_label="Mean Score Drop",
                    theme=theme,
                ),
                width="stretch",
                key="fi_chart_importance_perm",
            )
            st.dataframe(imp_res.permutation_df, width="stretch", hide_index=True)


def _render_abc_experiment_tab(
    df: pd.DataFrame,
    target_col: Optional[str],
    selected_algo: str,
    all_features: List[str],
    recommended_features: List[str],
    user_selected_features: List[str],
    theme: str,
) -> None:
    """Render fair A/B/C comparison experiment tab."""
    st.markdown("#### Feature Selection Comparison Experiment (A vs B vs C)")
    st.caption(
        "Compares **A: All Eligible Features**, **B: Algorithm-Recommended Features**, and "
        "**C: User-Selected Features** using the **exact same train/test split and preprocessing pipeline**."
    )

    if target_col is None:
        st.info("Select a target column first to run the A/B/C comparison experiment.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("A: All Eligible", len(all_features))
    c2.metric("B: Recommended", len(recommended_features))
    c3.metric("C: User-Selected", len(user_selected_features))

    if st.button(f"Run A/B/C Comparison ({selected_algo})", type="primary", key="fi_run_abc"):
        with st.spinner("Training three models on identical train/test split..."):
            try:
                comp_res = compare_feature_subsets(
                    df=df,
                    target_col=target_col,
                    all_features=all_features,
                    recommended_features=recommended_features,
                    user_selected_features=user_selected_features,
                    algorithm=selected_algo,
                    prep_config=_get_base_prep_config(),
                )
                st.session_state["fi_comparison_result"] = comp_res
            except Exception as exc:
                st.session_state["fi_comparison_result"] = None
                st.error(str(exc))

    comp_res: SubsetComparisonResult | None = st.session_state.get("fi_comparison_result")
    if comp_res is None:
        return

    for w in comp_res.warnings:
        st.warning(w)

    st.plotly_chart(
        plot_subset_comparison(comp_res.comparison_df, comp_res.primary_metric, theme=theme),
        width="stretch",
        key="fi_chart_abc_comparison",
    )
    st.dataframe(comp_res.comparison_df, width="stretch", hide_index=True)
    st.caption(
        "Remember: fewer features can reduce overfitting and training time even if test score stays similar. "
        "Results apply to this dataset, split, and algorithm — not universally."
    )


def render() -> None:
    """Render the complete Phase 3 Feature Intelligence Center."""
    render_page_header(
        title="Feature Intelligence Center",
        subtitle=(
            "Algorithm-specific feature recommendations, leakage-free Filter/Wrapper/Embedded selection, "
            "model-dependent importance, and A/B/C comparison experiments."
        ),
        badge="Data & Features",
    )

    ds = st.session_state.get("dataset")
    if ds is None:
        st.info("No active dataset loaded. Load a CSV or built-in dataset in **Dataset Explorer** first.")
        if st.button("Go to Dataset Explorer", type="primary", key="fi_go_explorer"):
            st.session_state["current_page"] = "dataset_explorer"
            st.rerun()
        return

    df = ds.df
    dataset_key = st.session_state.get("dataset_id", "default_ds")
    theme = st.session_state.get("theme", "dark")

    # Explicit target selector banner
    target_col = st.session_state.get("target_col")
    if target_col not in df.columns:
        target_col = None

    c_t, c_task, c_algo = st.columns([1.5, 1.0, 1.5])
    with c_t:
        target_options = ["— None (Unsupervised) —"] + list(df.columns)
        t_idx = target_options.index(target_col) if target_col in target_options else 0
        chosen_t = st.selectbox("Target column (explicit)", options=target_options, index=t_idx, key=f"fi_target_{dataset_key}")
        new_target = None if chosen_t.startswith("— None") else chosen_t
        if new_target != target_col:
            st.session_state["target_col"] = new_target
            st.session_state["selected_features"] = [c for c in st.session_state.get("selected_features", []) if c != new_target]
            st.session_state["fi_selection_result"] = None
            st.session_state["fi_importance_result"] = None
            st.session_state["fi_comparison_result"] = None
            st.rerun()

    inferred_task = infer_task_type(df[target_col]) if target_col else "classification"
    default_task = inferred_task if inferred_task in SUPPORTED_ALGORITHMS else "classification"

    with c_task:
        task_options = ["classification", "regression"]
        sel_task = st.selectbox(
            "Task type",
            options=task_options,
            index=task_options.index(default_task),
            format_func=lambda t: t.title(),
            key="fi_task_select",
        )

    with c_algo:
        algo_options = SUPPORTED_ALGORITHMS[sel_task]
        selected_algo = st.selectbox(
            "Target algorithm (for recommendations & importance)",
            options=algo_options,
            index=0,
            key=f"fi_algo_{sel_task}",
        )

    profile = analyze_dataset(df, target_col=target_col)
    report = recommend_features_for_algorithm(df, profile, selected_algo, target_col=target_col)
    eligible_features = [c for c in df.columns if c != target_col]

    tab_rec, tab_auto, tab_imp, tab_abc = st.tabs(
        [
            "🎯 Recommendations & Manual Selection",
            "🧪 Filter / Wrapper / Embedded Methods",
            "🏆 Feature Importance",
            "⚖️ A/B/C Feature Experiment",
        ]
    )

    with tab_rec:
        selected_now = _render_recommendations_tab(dataset_key, target_col, selected_algo, report)

    with tab_auto:
        _render_auto_selector_tab(df, dataset_key, target_col, eligible_features, theme)

    with tab_imp:
        render_importance_section(df, target_col, selected_algo, selected_now, theme)

    with tab_abc:
        _render_abc_experiment_tab(
            df,
            target_col,
            selected_algo,
            eligible_features,
            report.recommended_features,
            selected_now,
            theme,
        )
