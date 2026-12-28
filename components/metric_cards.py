"""Reusable metric cards, status badges, app header, and styled headers for MLVerse."""

from __future__ import annotations

import html
from typing import List, Optional, Tuple

import streamlit as st

from utils.constants import APP_NAME, APP_VERSION, NAV_BY_ID


def render_app_header(current_page: str, theme: str = "dark") -> None:
    """Render a compact, theme-aware SaaS top bar with branding, route breadcrumb, and status pills."""
    nav_item = NAV_BY_ID.get(current_page)
    route_label = f"{nav_item['icon']} {nav_item['label']}" if nav_item else current_page
    group_label = nav_item["group"] if nav_item else "Workspace"

    active_ds = st.session_state.get("dataset")
    if active_ds is not None:
        ds_text = f"📊 {html.escape(str(active_ds.name))} ({active_ds.df.shape[0]:,}×{active_ds.df.shape[1]})"
    else:
        ds_text = "No dataset loaded"

    theme_pill = "🌙 Dark" if theme != "light" else "☀️ Light"
    st.markdown(
        f"""
        <div class="mlv-topbar">
            <div class="mlv-topbar-left">
                <span class="mlv-topbar-dot"></span>
                <span class="mlv-topbar-brand">{html.escape(APP_NAME)}</span>
                <span class="mlv-topbar-sep">/</span>
                <span class="mlv-topbar-route">{html.escape(group_label)} · {html.escape(route_label)}</span>
            </div>
            <div class="mlv-topbar-right">
                <span class="mlv-pill">{ds_text}</span>
                <span class="mlv-pill">{theme_pill}</span>
                <span class="mlv-pill mlv-pill-accent">v{html.escape(APP_VERSION)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, badge: Optional[str] = None) -> None:
    """Render a consistent, polished section header."""
    badge_html = f'<span class="mlv-badge">{badge}</span>' if badge else ""
    st.markdown(
        f"""
        <div class="mlv-page-header">
            <div class="mlv-header-row">
                <h1 class="mlv-page-title">{title}</h1>
                {badge_html}
            </div>
            <p class="mlv-page-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(metrics: List[Tuple[str, str, Optional[str]]]) -> None:
    """Render a horizontal row of styled KPI cards: (label, value, caption)."""
    cols = st.columns(len(metrics))
    for col, (label, value, caption) in zip(cols, metrics):
        cap_html = f'<div class="mlv-kpi-cap">{caption}</div>' if caption else ""
        col.markdown(
            f"""
            <div class="mlv-kpi-card">
                <div class="mlv-kpi-label">{label}</div>
                <div class="mlv-kpi-value">{value}</div>
                {cap_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_info_card(title: str, body: str, icon: str = "💡") -> None:
    """Render a clean educational/informational callout card."""
    st.markdown(
        f"""
        <div class="mlv-info-card">
            <div class="mlv-info-title">{icon} {title}</div>
            <div class="mlv-info-body">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
