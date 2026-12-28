"""Home Dashboard page for MLVerse."""

from __future__ import annotations

import streamlit as st

from components.metric_cards import render_info_card, render_kpi_row, render_page_header
from utils.constants import (
    ALGORITHM_CATALOG,
    APP_TAGLINE,
    BUILTIN_DATASETS_INFO,
    NAVIGATION_ITEMS,
)
from utils.helpers import is_package_available


def render() -> None:
    """Render the welcome dashboard with platform overview and quick actions."""
    render_page_header(
        title="Welcome to MLVerse",
        subtitle=APP_TAGLINE,
        badge="v1.0.0 Release",
    )

    total_algos = sum(len(v) for v in ALGORITHM_CATALOG.values())
    active_pages = sum(1 for item in NAVIGATION_ITEMS if item["available"])
    experiments = st.session_state.get("experiments", [])
    xgb_status = "Installed" if is_package_available("xgboost") else "Optional (not installed)"

    render_kpi_row(
        [
            ("Algorithm Entries", f"{total_algos}", "Across 5 ML categories"),
            ("Built-in Datasets", f"{len(BUILTIN_DATASETS_INFO)}", "Classification, Regression, Clustering & CSV"),
            ("Active Modules", f"{active_pages} / {len(NAVIGATION_ITEMS)}", "All 8 phases implemented"),
            ("Experiments Logged", f"{len(experiments)}", "Tracked in session history"),
        ]
    )

    st.markdown("### Quick Start")
    q1, q2, q3 = st.columns(3)
    with q1:
        render_info_card(
            "1. Load a Dataset",
            "Upload your own CSV file or choose from 12 built-in datasets including a mixed-type real-world sample.",
            icon="🗂️",
        )
        if st.button("Open Dataset Explorer", key="home_go_explorer", width="stretch", type="primary"):
            st.session_state["current_page"] = "dataset_explorer"
            st.rerun()

    with q2:
        render_info_card(
            "2. Inspect Features",
            "Automatically detect numeric, categorical, boolean, datetime, constant, duplicate, ID, and leakage-risk columns.",
            icon="🧠",
        )
        if st.button("Open Feature Intelligence", key="home_go_features", width="stretch"):
            st.session_state["current_page"] = "feature_intelligence"
            st.rerun()

    with q3:
        render_info_card(
            "3. Understand & Visualize",
            "Explore distributions, missing values, correlations, scatter plots, and explicit target/feature selections.",
            icon="📊",
        )
        if st.button("Load Sample Mixed CSV", key="home_load_sample", width="stretch"):
            from core.data_loader import load_builtin_dataset

            ds, errs = load_builtin_dataset("sample_customers")
            if errs:
                st.error("; ".join(errs))
            elif ds is not None:
                st.session_state["dataset"] = ds
                st.session_state["dataset_id"] = "sample_customers_v1"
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
                st.session_state["current_page"] = "dataset_explorer"
                st.rerun()

    st.markdown("---")

    col_left, col_right = st.columns([1.1, 1])

    with col_left:
        st.markdown("### Algorithm Categories (Platform Roadmap)")
        for category, algos in ALGORITHM_CATALOG.items():
            with st.expander(f"{category} ({len(algos)} algorithms)", expanded=(category == "Classification")):
                st.write(", ".join(f"`{a}`" for a in algos))
        st.caption(f"Optional dependency status — XGBoost: **{xgb_status}**.")

    with col_right:
        st.markdown("### Available Built-in Datasets")
        grouped: dict[str, list[dict[str, str]]] = {}
        for info in BUILTIN_DATASETS_INFO:
            grouped.setdefault(info["category"], []).append(info)

        for cat, items in grouped.items():
            with st.expander(f"{cat} ({len(items)})", expanded=(cat in ("Classification", "Sample Real-World"))):
                for item in items:
                    st.markdown(f"**{item['name']}** — {item['description']}")

    st.markdown("---")
    st.markdown("### Recent Experiments & Learning Resources")
    c_exp, c_res = st.columns(2)
    with c_exp:
        if not experiments:
            st.info(
                "No model training experiments have been logged yet in this session. "
                "Train a model in **Classification**, **Regression**, **Clustering**, **Ensemble Learning**, "
                "**Hyperparameter Analyzer**, or **Algorithm Comparison** to log results automatically."
            )
        else:
            from core.experiment_manager import experiments_to_dataframe

            st.dataframe(experiments_to_dataframe(experiments[-5:]), width="stretch", hide_index=True)
    with c_res:
        render_info_card(
            "ML Best Practice: Always Inspect Before Modeling",
            "Before picking an algorithm, verify what each column actually represents. "
            "ID columns inflate overfitting, constant columns add zero information, and target leakage creates "
            "deceptively high scores that fail in production. Explore every algorithm in the **ML Learning Center**.",
            icon="📚",
        )
