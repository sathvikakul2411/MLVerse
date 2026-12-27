"""Interactive target column and manual feature selection controls.

Design guarantees:
- Never silently assumes the last column is the target.
- Never silently removes user-selected features.
- Allows search, individual checkboxes, select all, deselect all, and restore clean defaults.
"""

from __future__ import annotations

from typing import List, Optional

import pandas as pd
import streamlit as st

from core.feature_analyzer import DatasetProfile
from core.validation import validate_target_and_features
from utils.helpers import infer_task_type


NO_TARGET_OPTION = "— None (Unsupervised / Exploration only) —"


def render_target_and_feature_selector(
    df: pd.DataFrame,
    profile: DatasetProfile,
    dataset_key: str,
) -> tuple[Optional[str], List[str]]:
    """Render explicit target selection and interactive per-feature checkbox table."""
    all_cols = list(df.columns)
    current_target = st.session_state.get("target_col")
    if current_target not in all_cols:
        current_target = None

    st.markdown("#### 1. Select Target Column (Explicit)")
    st.caption(
        "MLVerse never assumes the last column is your target. Choose explicitly, or leave unset for exploration and clustering."
    )

    options = [NO_TARGET_OPTION] + all_cols
    default_idx = options.index(current_target) if current_target in options else 0

    col_sel, col_info = st.columns([2, 2])
    with col_sel:
        chosen = st.selectbox(
            "Target column",
            options=options,
            index=default_idx,
            key=f"target_select_{dataset_key}",
            help="The column you want supervised machine learning models to predict.",
        )
    new_target: Optional[str] = None if chosen == NO_TARGET_OPTION else chosen

    # If target changed, exclude it from selected_features (prevent leakage)
    if new_target != current_target:
        st.session_state["target_col"] = new_target
        prev_selected = st.session_state.get("selected_features", [])
        if prev_selected:
            updated = [c for c in prev_selected if c != new_target and c in all_cols]
            st.session_state["selected_features"] = updated
        # Sync widget keys for checkboxes
        if new_target is not None:
            st.session_state[f"feat_chk_{dataset_key}_{new_target}"] = False
        st.rerun()

    with col_info:
        if new_target is not None:
            inferred = infer_task_type(df[new_target])
            n_unique = int(df[new_target].nunique(dropna=True))
            st.info(
                f"**Inferred Task:** `{inferred.title()}` · "
                f"**Unique target values:** `{n_unique}`"
            )
        else:
            st.info("No target selected. All columns are available for exploration or unsupervised analysis.")

    # Candidate features exclude the explicitly selected target
    eligible_features = [c for c in all_cols if c != new_target]

    # Initialize selected_features once per dataset load (never override user changes)
    if "selected_features" not in st.session_state or st.session_state.get("_features_dataset_key") != dataset_key:
        recommended_defaults = [
            cp.name
            for cp in profile.column_profiles
            if cp.name != new_target and cp.recommendation_status != "Exclude"
        ]
        if not recommended_defaults:
            recommended_defaults = list(eligible_features)
        st.session_state["selected_features"] = recommended_defaults
        st.session_state["_features_dataset_key"] = dataset_key
        for feat in eligible_features:
            st.session_state[f"feat_chk_{dataset_key}_{feat}"] = feat in recommended_defaults

    # Ensure every eligible feature has a synced checkbox key
    current_selected_set = set(st.session_state.get("selected_features", []))
    for feat in eligible_features:
        chk_key = f"feat_chk_{dataset_key}_{feat}"
        if chk_key not in st.session_state:
            st.session_state[chk_key] = feat in current_selected_set

    st.markdown("#### 2. Manual Feature Selection")
    st.caption(
        "Use the checkboxes below to control exact input features. User-selected features are never silently dropped."
    )

    # Search and bulk action buttons
    b1, b2, b3, b4 = st.columns([3, 1.1, 1.1, 1.5])
    with b1:
        search_term = st.text_input(
            "Search features",
            value="",
            placeholder="Filter by column name...",
            key=f"feat_search_{dataset_key}",
            label_visibility="collapsed",
        ).strip().lower()

    with b2:
        if st.button("Select All", width="stretch", key=f"btn_sel_all_{dataset_key}"):
            st.session_state["selected_features"] = list(eligible_features)
            for feat in eligible_features:
                st.session_state[f"feat_chk_{dataset_key}_{feat}"] = True
            st.rerun()

    with b3:
        if st.button("Clear All", width="stretch", key=f"btn_clr_all_{dataset_key}"):
            st.session_state["selected_features"] = []
            for feat in eligible_features:
                st.session_state[f"feat_chk_{dataset_key}_{feat}"] = False
            st.rerun()

    with b4:
        if st.button("Restore Clean Defaults", width="stretch", key=f"btn_rst_def_{dataset_key}"):
            defaults = [
                cp.name
                for cp in profile.column_profiles
                if cp.name != new_target and cp.recommendation_status != "Exclude"
            ]
            st.session_state["selected_features"] = defaults
            for feat in eligible_features:
                st.session_state[f"feat_chk_{dataset_key}_{feat}"] = feat in defaults
            st.rerun()

    profile_map = {cp.name: cp for cp in profile.column_profiles}
    visible_features = [f for f in eligible_features if not search_term or search_term in f.lower()]

    if not visible_features:
        st.warning("No features match your search filter.")
    else:
        # Column headers
        hdr = st.columns([0.5, 2.0, 1.1, 0.9, 0.8, 1.5, 1.1, 2.5])
        hdr[0].markdown("**Use**")
        hdr[1].markdown("**Feature**")
        hdr[2].markdown("**Type**")
        hdr[3].markdown("**Missing**")
        hdr[4].markdown("**Unique**")
        hdr[5].markdown("**Target Relation**")
        hdr[6].markdown("**Status**")
        hdr[7].markdown("**Detection Note**")

        st.markdown('<hr class="mlv-thin-hr"/>', unsafe_allow_html=True)

        selected_after: List[str] = []
        visible_set = set(visible_features)

        for feat in visible_features:
            cp = profile_map[feat]
            cols = st.columns([0.5, 2.0, 1.1, 0.9, 0.8, 1.5, 1.1, 2.5])
            chk_key = f"feat_chk_{dataset_key}_{feat}"
            checked = cols[0].checkbox(
                f"Select {feat}",
                key=chk_key,
                label_visibility="collapsed",
            )
            if checked:
                selected_after.append(feat)

            status_badge = {
                "Include": "🟢 Include",
                "Review": "🟡 Review",
                "Exclude": "🔴 Exclude",
                "Target": "🎯 Target",
            }.get(cp.recommendation_status, cp.recommendation_status)

            cols[1].markdown(f"`{feat}`")
            cols[2].write(cp.detected_type.title())
            cols[3].write(f"{cp.missing_pct:.1f}%")
            cols[4].write(f"{cp.unique_count}")
            cols[5].write(cp.target_relationship)
            cols[6].write(status_badge)
            cols[7].caption(cp.explanation)

        # Preserve selection state for features hidden by search filter
        hidden_selected = [f for f in st.session_state.get("selected_features", []) if f not in visible_set and f in eligible_features]
        st.session_state["selected_features"] = [f for f in eligible_features if f in set(selected_after + hidden_selected)]

    final_selected = st.session_state.get("selected_features", [])
    excluded = [f for f in eligible_features if f not in final_selected]

    # Validation & clear summary
    val_result = validate_target_and_features(df, new_target, final_selected)
    for err in val_result.errors:
        st.error(err)
    for warn in val_result.warnings:
        st.warning(warn)

    s1, s2, s3 = st.columns(3)
    s1.metric("Selected Features", f"{len(final_selected)} / {len(eligible_features)}")
    s2.metric("Excluded Features", len(excluded))
    s3.metric("Target Column", new_target if new_target else "None")

    if excluded:
        with st.expander(f"View excluded features ({len(excluded)})"):
            st.write(", ".join(f"`{c}`" for c in excluded))

    return new_target, final_selected
