"""Reusable metric cards, status badges, and styled headers for MLVerse."""

from __future__ import annotations

from typing import List, Optional, Tuple

import streamlit as st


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
