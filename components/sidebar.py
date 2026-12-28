"""Clean grouped sidebar navigation and active workspace status."""

from __future__ import annotations

import streamlit as st

from utils.constants import (
    APP_NAME,
    APP_SUBTITLE,
    APP_VERSION,
    NAVIGATION_ITEMS,
    NAV_BY_ID,
)


def render_sidebar() -> str:
    """Render sidebar branding, theme toggle, dataset pill, and grouped navigation."""
    with st.sidebar:
        st.markdown(
            f"""
            <div class="mlv-brand">
                <div class="mlv-brand-logo">⚡</div>
                <div>
                    <div class="mlv-brand-name">{APP_NAME}</div>
                    <div class="mlv-brand-sub">{APP_SUBTITLE} · {APP_VERSION}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Theme switcher
        current_theme = st.session_state.get("theme", "dark")
        is_light = st.toggle(
            "☀️ Light Theme" if current_theme == "light" else "🌙 Dark Theme (switch to Light)",
            value=(current_theme == "light"),
            key="theme_toggle_widget",
        )
        st.session_state["theme"] = "light" if is_light else "dark"

        # Active dataset status card
        active_ds = st.session_state.get("dataset")
        if active_ds is not None:
            target = st.session_state.get("target_col")
            n_feats = len(st.session_state.get("selected_features", []))
            st.markdown(
                f"""
                <div class="mlv-active-ds">
                    <div class="mlv-active-ds-label">ACTIVE DATASET</div>
                    <div class="mlv-active-ds-name">{active_ds.name}</div>
                    <div class="mlv-active-ds-meta">
                        {active_ds.df.shape[0]:,} rows × {active_ds.df.shape[1]} cols<br/>
                        Target: <b>{target if target else "Not selected"}</b> · Features: <b>{n_feats}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="mlv-active-ds mlv-active-ds-empty">
                    <div class="mlv-active-ds-label">ACTIVE DATASET</div>
                    <div class="mlv-active-ds-meta">No dataset loaded yet.<br/>Open <b>Dataset Explorer</b> to begin.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # Grouped navigation
        groups: list[str] = []
        for item in NAVIGATION_ITEMS:
            if item["group"] not in groups:
                groups.append(item["group"])

        current_page = st.session_state.get("current_page", "home")
        if current_page not in NAV_BY_ID:
            current_page = "home"
            st.session_state["current_page"] = current_page

        for group in groups:
            st.markdown(f'<div class="mlv-nav-group">{group}</div>', unsafe_allow_html=True)
            for item in NAVIGATION_ITEMS:
                if item["group"] != group:
                    continue
                is_active = item["id"] == current_page
                suffix = "" if item["available"] else f" (P{item['phase']})"
                btn_label = f"{item['icon']}  {item['label']}{suffix}"
                if st.button(
                    btn_label,
                    key=f"nav_{item['id']}",
                    width="stretch",
                    type="primary" if is_active else "secondary",
                ):
                    st.session_state["current_page"] = item["id"]
                    st.rerun()

        st.markdown("---")
        st.caption(f"{APP_NAME} v{APP_VERSION} · All 19 workspace modules active.")

    return st.session_state.get("current_page", "home")
