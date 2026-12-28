"""ML Learning Center page (Phase 8)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.metric_cards import render_info_card, render_page_header
from core.learning_content import (
    SELECTION_GUIDE_ROWS,
    get_algorithm_guide,
    get_all_learning_categories,
)


def render() -> None:
    """Render comprehensive ML Learning Center aligned with actual MLVerse implementations."""
    render_page_header(
        title="ML Learning Center",
        subtitle="Understand how every implemented algorithm works, its math intuition, assumptions, pitfalls, and real Scikit-learn code.",
        badge="Learning & History",
    )

    tab_algo, tab_guide = st.tabs(["📚 Algorithm Encyclopedia", "🧭 Practical Algorithm Selection Guide"])

    with tab_algo:
        categories = get_all_learning_categories()
        c1, c2 = st.columns([1.2, 1.8])
        cat = c1.selectbox("Category", options=list(categories.keys()), key="lc_cat_select")
        algo_name = c2.selectbox("Algorithm / Concept", options=categories[cat], key=f"lc_algo_{cat}")

        guide = get_algorithm_guide(cat, algo_name)
        render_info_card(
            f"{guide['name']} ({cat})",
            str(guide["summary"]),
            icon="📖",
        )

        left, right = st.columns(2)
        with left:
            st.markdown(f"**How it works**\n\n{guide['how_it_works']}")
            if guide["math"]:
                st.markdown(f"**Mathematical intuition**\n\n{guide['math']}")
            st.markdown(f"**When to use**\n\n{guide['when_to_use']}")
            st.markdown(f"**When to avoid**\n\n{guide['when_to_avoid']}")
            st.markdown(f"**Real-world use cases**\n\n{guide['real_world']}")

        with right:
            st.markdown(f"**Assumptions**\n\n{guide['assumptions']}")
            st.markdown(f"**Recommended scaling:** `{guide['scaling']}`")
            st.markdown("**Advantages**\n" + "\n".join(f"- {p}" for p in guide["pros"]))
            st.markdown("**Disadvantages / Limitations**\n" + "\n".join(f"- {c}" for c in guide["cons"]))
            st.warning(f"**Common mistake:** {guide['common_mistake']}")
            st.info(f"**Visualization tip:** {guide['viz_tip']}")

        st.markdown("#### Scikit-learn / Library Example")
        st.code(str(guide["code"]), language="python")

    with tab_guide:
        st.markdown("#### Practical Algorithm Selection Guide")
        st.caption(
            "Use this guide as a disciplined starting point — never assume one model wins every dataset. "
            "Always benchmark candidates inside **Algorithm Comparison** on identical splits."
        )
        st.dataframe(pd.DataFrame(SELECTION_GUIDE_ROWS), width="stretch", hide_index=True)

        render_info_card(
            "Recommended Experimentation Workflow",
            "1. Inspect schema, missingness, duplicates, and class balance in **Dataset Explorer**.<br/>"
            "2. Configure leakage-free imputation, encoding, scaling, and split in **Data Preprocessing Center**.<br/>"
            "3. Prune noisy/ID/constant columns in **Feature Intelligence Center**.<br/>"
            "4. Run a fast baseline (Logistic Regression / Ridge / K-Means) before complex ensembles.<br/>"
            "5. Compare candidates fairly, check learning curves for overfitting, then export the best Pipeline.",
            icon="🚀",
        )
