"""Centralized UI/UX design system for MLVerse (Dark & Light themes + Plotly styling).

Design-only module: contains ZERO machine learning logic, data handling, or metrics.
All colors come from the single-source-of-truth ``PALETTES`` dictionary in ``utils.constants``.
"""

from __future__ import annotations

from typing import Any, Dict

import plotly.graph_objects as go

from utils.constants import PALETTES


def get_palette(theme: str = "dark") -> Dict[str, Any]:
    """Return the validated design token palette for the requested theme."""
    return PALETTES.get(theme, PALETTES["dark"])


def apply_plotly_theme(fig: go.Figure, theme: str = "dark") -> go.Figure:
    """Apply consistent, theme-aware SaaS styling to any Plotly figure.

    Only updates visual layout properties (colors, typography, gridlines, legend, hoverlabel).
    Never alters traces, underlying data, calculations, or axis semantics.
    """
    p = get_palette(theme)
    is_dark = theme != "light"

    axis_style = dict(
        gridcolor=p["grid"],
        linecolor=p["border"],
        zerolinecolor=p["border_strong"],
        tickfont=dict(color=p["muted"], size=11),
        title_font=dict(color=p["text_secondary"], size=12),
    )

    fig.update_layout(
        template=p["plotly_template"],
        paper_bgcolor=p["plotly_paper"],
        plot_bgcolor=p["plotly_plot"],
        colorway=p["plotly_colorway"],
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
            color=p["text"],
            size=12,
        ),
        title=dict(
            font=dict(color=p["text"], size=15),
            x=0.02,
            xanchor="left",
        ),
        hoverlabel=dict(
            bgcolor=p["plotly_hover_bg"],
            bordercolor=p["plotly_hover_border"],
            font=dict(
                family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
                color=p["text"],
                size=12,
            ),
        ),
        legend=dict(
            font=dict(color=p["text_secondary"], size=11),
            bgcolor="rgba(0,0,0,0)",
            bordercolor="rgba(0,0,0,0)",
        ),
    )

    # Style all 2D cartesian axes present in figure (including subplots & secondary axes)
    layout_dict = fig.to_plotly_json().get("layout", {})
    axis_updates: Dict[str, Any] = {}
    for key in layout_dict:
        if key.startswith("xaxis") or key.startswith("yaxis"):
            axis_updates[key] = axis_style
    if axis_updates:
        fig.update_layout(**axis_updates)

    # Style 3D scene if present (e.g., 3D PCA / t-SNE / SVD projections)
    if "scene" in layout_dict:
        scene_axis = dict(
            backgroundcolor=p["plotly_plot"],
            gridcolor=p["grid"],
            linecolor=p["border"],
            zerolinecolor=p["border_strong"],
            tickfont=dict(color=p["muted"], size=10),
            title_font=dict(color=p["text_secondary"], size=11),
        )
        fig.update_layout(
            scene=dict(
                bgcolor=p["plotly_paper"],
                xaxis=scene_axis,
                yaxis=scene_axis,
                zaxis=scene_axis,
            )
        )

    # Ensure colorbar & annotation text contrast nicely in both themes
    if "annotations" in layout_dict:
        for ann in fig.layout.annotations:
            ann.font = dict(color=p["text_secondary"], size=ann.font.size or 13)

    # Subtle contour/heatmap font contrast polish
    for trace in fig.data:
        if getattr(trace, "type", None) == "pie":
            trace.textfont = dict(color=p["text"] if not is_dark else "#f8fafc", size=12)

    return fig


def get_theme_css(theme: str = "dark") -> str:
    """Build the complete, cohesive CSS stylesheet for the active MLVerse theme.

    Covers:
    - Root design tokens & native browser color-scheme
    - Streamlit header, toolbar, decoration strip, status widget & sidebar collapse buttons
    - Main app canvas & responsive container spacing
    - Sidebar branding, active dataset card, theme toggle, grouped navigation & active states
    - Typography, headings, labels & captions (preserving Material Symbol icon fonts)
    - BaseWeb inputs, textareas, selects, dropdown popovers, listboxes, multiselect tags
    - Buttons (primary gradient, secondary elevated, download, focus states)
    - Tabs, expanders, alerts (success/info/warning/error), forms, sliders, checkboxes, radios
    - Metric cards, HTML tables, dataframe containers, code blocks, Plotly chart frames
    - Custom MLVerse SaaS components (topbar, page header, KPI cards, info cards, badges)
    - Custom scrollbars & responsive breakpoints
    """
    p = get_palette(theme)
    color_scheme = "light" if theme == "light" else "dark"
    is_light = theme == "light"

    # Secondary text contrast for subtle overlays
    active_nav_bg = p["accent_soft"] if is_light else "rgba(99, 102, 241, 0.22)"
    active_nav_text = p["accent"] if is_light else "#ffffff"
    topbar_bg = p["surface_elevated"]
    tab_hover_bg = p["surface_alt"]

    return f"""
    <style>
        /* =========================================================
         * 1. DESIGN SYSTEM TOKENS
         * ========================================================= */
        :root, .stApp {{
            color-scheme: {color_scheme};
            --mlv-bg: {p['bg']};
            --mlv-surface: {p['surface']};
            --mlv-surface-elevated: {p['surface_elevated']};
            --mlv-surface-alt: {p['surface_alt']};
            --mlv-surface-header: {p['surface_header']};
            --mlv-input-bg: {p['input_bg']};
            --mlv-border: {p['border']};
            --mlv-border-strong: {p['border_strong']};
            --mlv-text: {p['text']};
            --mlv-text-secondary: {p['text_secondary']};
            --mlv-muted: {p['muted']};
            --mlv-accent: {p['accent']};
            --mlv-accent-hover: {p['accent_hover']};
            --mlv-accent-grad-end: {p['accent_grad_end']};
            --mlv-accent-soft: {p['accent_soft']};
            --mlv-accent-glow: {p['accent_glow']};
            --mlv-success: {p['accent_secondary']};
            --mlv-warning: {p['warning']};
            --mlv-danger: {p['danger']};
            --mlv-info: {p['info']};
            --mlv-success-bg: {p['success_bg']};
            --mlv-warning-bg: {p['warning_bg']};
            --mlv-danger-bg: {p['danger_bg']};
            --mlv-info-bg: {p['info_bg']};
            --mlv-code-bg: {p['code_bg']};
            --mlv-shadow: {p['shadow']};
            --mlv-shadow-sm: {p['shadow_sm']};
            --mlv-radius-sm: 6px;
            --mlv-radius-md: 10px;
            --mlv-radius-lg: 14px;
            --mlv-radius-pill: 999px;
            --mlv-font-sans: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, sans-serif;
            --mlv-font-mono: 'JetBrains Mono', 'Fira Code', 'Cascadia Code', ui-monospace, SFMono-Regular, Menlo, monospace;
            --mlv-transition: 150ms cubic-bezier(0.4, 0, 0.2, 1);
        }}

        /* =========================================================
         * 2. GLOBAL APP SHELL & STREAMLIT CHROME (HEADER / TOOLBAR)
         * ========================================================= */
        html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            background-color: var(--mlv-bg) !important;
            color: var(--mlv-text) !important;
        }}

        [data-testid="stMain"] {{
            overflow-x: clip;
        }}

        /* Subtle branded accent strip across very top edge */
        [data-testid="stDecoration"] {{
            background: linear-gradient(90deg, var(--mlv-accent), var(--mlv-accent-grad-end), var(--mlv-accent)) !important;
            height: 2px !important;
        }}

        /* Completely eliminate bright default white Streamlit header in dark mode */
        header[data-testid="stHeader"] {{
            background-color: var(--mlv-surface-header) !important;
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border-bottom: 1px solid var(--mlv-border) !important;
            color: var(--mlv-text) !important;
        }}

        header[data-testid="stHeader"] *,
        [data-testid="stToolbar"] button,
        [data-testid="stToolbar"] a,
        [data-testid="stToolbar"] svg,
        [data-testid="stMainMenu"] button,
        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="collapsedControl"] button,
        [data-testid="stExpandSidebarButton"] button {{
            color: var(--mlv-text-secondary) !important;
            fill: var(--mlv-text-secondary) !important;
        }}

        [data-testid="stToolbar"] button:hover,
        [data-testid="stMainMenu"] button:hover,
        [data-testid="stSidebarCollapseButton"] button:hover,
        [data-testid="collapsedControl"] button:hover,
        [data-testid="stExpandSidebarButton"] button:hover {{
            background-color: var(--mlv-surface-alt) !important;
            color: var(--mlv-text) !important;
            border-radius: var(--mlv-radius-sm) !important;
        }}

        [data-testid="stStatusWidget"],
        [data-testid="stStatusWidget"] * {{
            color: var(--mlv-muted) !important;
        }}

        /* Clean main content spacing */
        .block-container,
        [data-testid="stMainBlockContainer"] {{
            padding-top: 4.1rem !important;
            padding-bottom: 3rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            max-width: 1520px !important;
        }}

        /* =========================================================
         * 3. TYPOGRAPHY (SAFE: NEVER OVERRIDES MATERIAL ICON SPANS)
         * ========================================================= */
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 {{
            font-family: var(--mlv-font-sans) !important;
            color: var(--mlv-text) !important;
            letter-spacing: -0.015em;
        }}

        .stApp h2 {{
            font-size: 1.45rem !important;
            font-weight: 700 !important;
            margin-top: 1.1rem !important;
        }}

        .stApp h3 {{
            font-size: 1.18rem !important;
            font-weight: 650 !important;
            margin-top: 0.9rem !important;
        }}

        .stApp h4 {{
            font-size: 1.02rem !important;
            font-weight: 650 !important;
            color: var(--mlv-text) !important;
        }}

        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label,
        label[data-baseweb="checkbox"] span,
        label[data-baseweb="radio"] span {{
            font-family: var(--mlv-font-sans);
            color: var(--mlv-text-secondary);
        }}

        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] {{
            font-weight: 500 !important;
            font-size: 0.87rem !important;
            color: var(--mlv-text) !important;
        }}

        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p,
        .stCaption {{
            color: var(--mlv-muted) !important;
            font-size: 0.81rem !important;
        }}

        hr {{
            border-color: var(--mlv-border) !important;
            opacity: 1 !important;
            margin: 1.1rem 0 !important;
        }}

        /* Inline code & code blocks */
        [data-testid="stMarkdownContainer"] code {{
            background-color: var(--mlv-surface-alt) !important;
            color: var(--mlv-accent-hover) !important;
            border: 1px solid var(--mlv-border);
            border-radius: 5px;
            padding: 0.1rem 0.36rem;
            font-family: var(--mlv-font-mono) !important;
            font-size: 0.84em;
        }}

        [data-testid="stCodeBlock"],
        [data-testid="stCodeBlock"] pre,
        pre {{
            background-color: var(--mlv-code-bg) !important;
            border: 1px solid var(--mlv-border) !important;
            border-radius: var(--mlv-radius-md) !important;
            color: var(--mlv-text) !important;
            font-family: var(--mlv-font-mono) !important;
        }}

        /* =========================================================
         * 4. SIDEBAR REDESIGN
         * ========================================================= */
        section[data-testid="stSidebar"] {{
            background-color: var(--mlv-surface) !important;
            border-right: 1px solid var(--mlv-border) !important;
        }}

        section[data-testid="stSidebar"] > div:first-child {{
            background-color: var(--mlv-surface) !important;
            padding-top: 0.65rem !important;
        }}

        section[data-testid="stSidebar"] hr {{
            border-color: var(--mlv-border) !important;
            margin: 0.7rem 0 !important;
        }}

        section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {{
            padding-bottom: 0.25rem !important;
        }}

        /* Brand card in sidebar */
        .mlv-brand {{
            display: flex;
            align-items: center;
            gap: 0.72rem;
            padding: 0.4rem 0.2rem 0.8rem 0.2rem;
        }}

        .mlv-brand-logo {{
            width: 2.5rem;
            height: 2.5rem;
            border-radius: 11px;
            background: linear-gradient(135deg, var(--mlv-accent), var(--mlv-accent-grad-end));
            box-shadow: 0 4px 14px var(--mlv-accent-glow);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.28rem;
            color: #ffffff;
            flex-shrink: 0;
        }}

        .mlv-brand-name {{
            font-family: var(--mlv-font-sans);
            font-size: 1.15rem;
            font-weight: 800;
            line-height: 1.15;
            letter-spacing: -0.02em;
            color: var(--mlv-text);
        }}

        .mlv-brand-sub {{
            font-family: var(--mlv-font-sans);
            font-size: 0.72rem;
            font-weight: 500;
            color: var(--mlv-muted);
            margin-top: 0.14rem;
        }}

        /* Active dataset pill in sidebar */
        .mlv-active-ds {{
            background-color: var(--mlv-surface-elevated);
            border: 1px solid var(--mlv-border);
            border-left: 3px solid var(--mlv-accent);
            border-radius: var(--mlv-radius-md);
            padding: 0.7rem 0.82rem;
            margin: 0.65rem 0 0.25rem 0;
            box-shadow: var(--mlv-shadow-sm);
        }}

        .mlv-active-ds-empty {{
            border-left-color: var(--mlv-muted);
        }}

        .mlv-active-ds-label {{
            font-size: 0.62rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            color: var(--mlv-muted);
            text-transform: uppercase;
        }}

        .mlv-active-ds-name {{
            font-size: 0.88rem;
            font-weight: 700;
            color: var(--mlv-text);
            margin: 0.2rem 0 0.15rem 0;
            word-break: break-word;
        }}

        .mlv-active-ds-meta {{
            font-size: 0.74rem;
            color: var(--mlv-text-secondary);
            line-height: 1.42;
        }}

        .mlv-nav-group {{
            font-family: var(--mlv-font-sans);
            font-size: 0.65rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: var(--mlv-muted);
            margin: 0.85rem 0 0.28rem 0.35rem;
        }}

        /* Sidebar navigation buttons */
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button {{
            text-align: left !important;
            justify-content: flex-start !important;
            font-family: var(--mlv-font-sans) !important;
            font-size: 0.825rem !important;
            font-weight: 500 !important;
            padding: 0.42rem 0.68rem !important;
            border-radius: var(--mlv-radius-sm) !important;
            min-height: 2.15rem !important;
            margin-bottom: 0.08rem !important;
            transition: background-color var(--mlv-transition), border-color var(--mlv-transition), color var(--mlv-transition), transform var(--mlv-transition) !important;
        }}

        /* Inactive nav button */
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="secondary"],
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button[data-testid="stBaseButton-secondary"],
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button[data-testid="baseButton-secondary"] {{
            background: transparent !important;
            border: 1px solid transparent !important;
            color: var(--mlv-text-secondary) !important;
            box-shadow: none !important;
        }}

        section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="secondary"]:hover,
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button[data-testid="stBaseButton-secondary"]:hover,
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button[data-testid="baseButton-secondary"]:hover {{
            background-color: var(--mlv-surface-alt) !important;
            border-color: var(--mlv-border) !important;
            color: var(--mlv-text) !important;
            transform: translateX(2px);
        }}

        /* Active nav button */
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="primary"],
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button[data-testid="stBaseButton-primary"],
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button[data-testid="baseButton-primary"] {{
            background: {active_nav_bg} !important;
            border: 1px solid var(--mlv-accent) !important;
            border-left: 3px solid var(--mlv-accent) !important;
            color: {active_nav_text} !important;
            font-weight: 650 !important;
            box-shadow: 0 2px 10px var(--mlv-accent-glow) !important;
        }}

        /* =========================================================
         * 5. CUSTOM SAAS HEADER, PAGE HEADER, KPI & INFO CARDS
         * ========================================================= */
        .mlv-topbar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            flex-wrap: wrap;
            background-color: {topbar_bg};
            border: 1px solid var(--mlv-border);
            border-radius: var(--mlv-radius-md);
            padding: 0.55rem 0.95rem;
            margin-bottom: 1.05rem;
            box-shadow: var(--mlv-shadow-sm);
        }}

        .mlv-topbar-left {{
            display: flex;
            align-items: center;
            gap: 0.58rem;
            min-width: 0;
        }}

        .mlv-topbar-dot {{
            width: 0.55rem;
            height: 0.55rem;
            border-radius: 50%;
            background: linear-gradient(135deg, var(--mlv-accent), var(--mlv-accent-grad-end));
            box-shadow: 0 0 0 3px var(--mlv-accent-soft);
            flex-shrink: 0;
        }}

        .mlv-topbar-brand {{
            font-family: var(--mlv-font-sans);
            font-size: 0.88rem;
            font-weight: 800;
            color: var(--mlv-text);
            letter-spacing: -0.01em;
        }}

        .mlv-topbar-sep {{
            color: var(--mlv-muted);
            font-size: 0.8rem;
        }}

        .mlv-topbar-route {{
            font-family: var(--mlv-font-sans);
            font-size: 0.83rem;
            font-weight: 600;
            color: var(--mlv-text-secondary);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}

        .mlv-topbar-right {{
            display: flex;
            align-items: center;
            gap: 0.45rem;
            flex-wrap: wrap;
        }}

        .mlv-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            padding: 0.18rem 0.58rem;
            border-radius: var(--mlv-radius-pill);
            background-color: var(--mlv-surface-alt);
            border: 1px solid var(--mlv-border);
            color: var(--mlv-text-secondary);
            font-family: var(--mlv-font-sans);
            font-size: 0.72rem;
            font-weight: 600;
            white-space: nowrap;
        }}

        .mlv-pill-accent {{
            background-color: var(--mlv-accent-soft);
            border-color: var(--mlv-accent);
            color: var(--mlv-accent-hover);
        }}

        .mlv-page-header {{
            padding: 0.15rem 0 0.95rem 0;
            margin-bottom: 1.05rem;
            border-bottom: 1px solid var(--mlv-border);
        }}

        .mlv-header-row {{
            display: flex;
            align-items: center;
            gap: 0.75rem;
            flex-wrap: wrap;
        }}

        .mlv-page-title {{
            margin: 0 !important;
            padding: 0 !important;
            font-family: var(--mlv-font-sans) !important;
            font-size: 1.92rem !important;
            font-weight: 800 !important;
            line-height: 1.2 !important;
            letter-spacing: -0.025em !important;
            color: var(--mlv-text) !important;
        }}

        .mlv-page-subtitle {{
            margin: 0.38rem 0 0 0;
            font-family: var(--mlv-font-sans);
            color: var(--mlv-muted);
            font-size: 0.95rem;
            line-height: 1.48;
            max-width: 78ch;
        }}

        .mlv-badge {{
            display: inline-flex;
            align-items: center;
            padding: 0.22rem 0.7rem;
            border-radius: var(--mlv-radius-pill);
            background-color: var(--mlv-accent-soft);
            border: 1px solid var(--mlv-accent);
            color: var(--mlv-accent-hover);
            font-family: var(--mlv-font-sans);
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            white-space: nowrap;
        }}

        .mlv-kpi-card {{
            background-color: var(--mlv-surface-elevated);
            border: 1px solid var(--mlv-border);
            border-radius: var(--mlv-radius-lg);
            padding: 1rem 1.12rem;
            margin-bottom: 0.6rem;
            box-shadow: var(--mlv-shadow-sm);
            transition: border-color var(--mlv-transition), transform var(--mlv-transition), box-shadow var(--mlv-transition);
            position: relative;
            overflow: hidden;
        }}

        .mlv-kpi-card::before {{
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 2px;
            background: linear-gradient(90deg, var(--mlv-accent), var(--mlv-accent-grad-end));
            opacity: 0.75;
        }}

        .mlv-kpi-card:hover {{
            border-color: var(--mlv-border-strong);
            transform: translateY(-1px);
            box-shadow: var(--mlv-shadow);
        }}

        .mlv-kpi-label {{
            font-family: var(--mlv-font-sans);
            font-size: 0.72rem;
            font-weight: 700;
            color: var(--mlv-muted);
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }}

        .mlv-kpi-value {{
            font-family: var(--mlv-font-sans);
            font-size: 1.62rem;
            font-weight: 800;
            color: var(--mlv-text);
            margin-top: 0.22rem;
            line-height: 1.2;
            letter-spacing: -0.02em;
        }}

        .mlv-kpi-cap {{
            font-family: var(--mlv-font-sans);
            font-size: 0.77rem;
            color: var(--mlv-muted);
            margin-top: 0.25rem;
            line-height: 1.35;
        }}

        .mlv-info-card {{
            background-color: var(--mlv-surface-elevated);
            border: 1px solid var(--mlv-border);
            border-radius: var(--mlv-radius-lg);
            padding: 1rem 1.15rem;
            margin-bottom: 0.65rem;
            min-height: 112px;
            box-shadow: var(--mlv-shadow-sm);
            transition: border-color var(--mlv-transition), box-shadow var(--mlv-transition);
        }}

        .mlv-info-card:hover {{
            border-color: var(--mlv-border-strong);
            box-shadow: var(--mlv-shadow);
        }}

        .mlv-info-title {{
            font-family: var(--mlv-font-sans);
            font-size: 0.96rem;
            font-weight: 700;
            color: var(--mlv-text);
            margin-bottom: 0.35rem;
        }}

        .mlv-info-body {{
            font-family: var(--mlv-font-sans);
            font-size: 0.86rem;
            color: var(--mlv-text-secondary);
            line-height: 1.5;
        }}

        .mlv-thin-hr {{
            border: none;
            border-top: 1px solid var(--mlv-border);
            margin: 0.3rem 0 0.6rem 0;
        }}

        /* =========================================================
         * 6. BUTTONS (MAIN CONTENT & DOWNLOAD)
         * ========================================================= */
        .stMain div[data-testid="stButton"] > button,
        .stMain div[data-testid="stFormSubmitButton"] > button,
        .stMain div[data-testid="stDownloadButton"] > button {{
            font-family: var(--mlv-font-sans) !important;
            font-size: 0.87rem !important;
            font-weight: 600 !important;
            border-radius: var(--mlv-radius-md) !important;
            padding: 0.48rem 1rem !important;
            min-height: 2.35rem !important;
            transition: all var(--mlv-transition) !important;
        }}

        .stMain button[kind="primary"],
        .stMain button[data-testid="stBaseButton-primary"],
        .stMain button[data-testid="baseButton-primary"],
        .stMain button[data-testid="stBaseButton-primaryFormSubmit"] {{
            background: linear-gradient(135deg, var(--mlv-accent), var(--mlv-accent-grad-end)) !important;
            color: #ffffff !important;
            border: 1px solid transparent !important;
            box-shadow: 0 3px 12px var(--mlv-accent-glow) !important;
        }}

        .stMain button[kind="primary"]:hover,
        .stMain button[data-testid="stBaseButton-primary"]:hover,
        .stMain button[data-testid="baseButton-primary"]:hover,
        .stMain button[data-testid="stBaseButton-primaryFormSubmit"]:hover {{
            filter: brightness(1.08);
            transform: translateY(-1px);
            box-shadow: 0 6px 18px var(--mlv-accent-glow) !important;
        }}

        .stMain button[kind="secondary"],
        .stMain button[data-testid="stBaseButton-secondary"],
        .stMain button[data-testid="baseButton-secondary"],
        .stMain div[data-testid="stDownloadButton"] > button {{
            background-color: var(--mlv-surface-elevated) !important;
            color: var(--mlv-text) !important;
            border: 1px solid var(--mlv-border-strong) !important;
            box-shadow: var(--mlv-shadow-sm) !important;
        }}

        .stMain button[kind="secondary"]:hover,
        .stMain button[data-testid="stBaseButton-secondary"]:hover,
        .stMain button[data-testid="baseButton-secondary"]:hover,
        .stMain div[data-testid="stDownloadButton"] > button:hover {{
            background-color: var(--mlv-surface-alt) !important;
            border-color: var(--mlv-accent) !important;
            color: var(--mlv-text) !important;
        }}

        .stApp button:focus-visible,
        .stApp input:focus-visible,
        .stApp textarea:focus-visible,
        .stApp select:focus-visible {{
            outline: none !important;
            box-shadow: 0 0 0 3px var(--mlv-accent-glow) !important;
        }}

        .stApp button:disabled {{
            opacity: 0.5 !important;
            cursor: not-allowed !important;
            transform: none !important;
        }}

        /* =========================================================
         * 7. INPUTS, SELECTS, DROPDOWNS & POPOVERS (BASEWEB)
         * ========================================================= */
        .stApp input,
        .stApp textarea {{
            background-color: var(--mlv-input-bg) !important;
            color: var(--mlv-text) !important;
            caret-color: var(--mlv-accent) !important;
            font-family: var(--mlv-font-sans) !important;
        }}

        .stApp input::placeholder,
        .stApp textarea::placeholder {{
            color: var(--mlv-muted) !important;
            opacity: 1 !important;
        }}

        [data-baseweb="input"],
        [data-baseweb="base-input"],
        [data-baseweb="textarea"] {{
            background-color: var(--mlv-input-bg) !important;
            border-color: var(--mlv-border) !important;
            border-radius: var(--mlv-radius-sm) !important;
            color: var(--mlv-text) !important;
        }}

        [data-baseweb="input"]:hover,
        [data-baseweb="textarea"]:hover,
        [data-baseweb="select"] > div:hover {{
            border-color: var(--mlv-border-strong) !important;
        }}

        [data-baseweb="input"]:focus-within,
        [data-baseweb="textarea"]:focus-within,
        [data-baseweb="select"]:focus-within > div {{
            border-color: var(--mlv-accent) !important;
            box-shadow: 0 0 0 2px var(--mlv-accent-glow) !important;
        }}

        /* Number input +/- buttons */
        [data-testid="stNumberInputStepDown"],
        [data-testid="stNumberInputStepUp"] {{
            background-color: var(--mlv-surface-alt) !important;
            color: var(--mlv-text-secondary) !important;
            border-color: var(--mlv-border) !important;
        }}

        [data-testid="stNumberInputStepDown"]:hover,
        [data-testid="stNumberInputStepUp"]:hover {{
            background-color: var(--mlv-accent-soft) !important;
            color: var(--mlv-text) !important;
        }}

        /* Select & Multiselect controls */
        [data-baseweb="select"] > div {{
            background-color: var(--mlv-input-bg) !important;
            border: 1px solid var(--mlv-border) !important;
            border-radius: var(--mlv-radius-sm) !important;
            color: var(--mlv-text) !important;
        }}

        [data-baseweb="select"] span,
        [data-baseweb="select"] div {{
            color: var(--mlv-text) !important;
        }}

        [data-baseweb="select"] svg {{
            fill: var(--mlv-muted) !important;
            color: var(--mlv-muted) !important;
        }}

        /* Multiselect chips */
        [data-baseweb="tag"] {{
            background-color: var(--mlv-accent-soft) !important;
            border: 1px solid var(--mlv-accent) !important;
            color: var(--mlv-text) !important;
            border-radius: var(--mlv-radius-pill) !important;
        }}

        [data-baseweb="tag"] span {{
            color: var(--mlv-text) !important;
            font-weight: 600 !important;
        }}

        [data-baseweb="tag"] svg {{
            fill: var(--mlv-text-secondary) !important;
        }}

        /* Popovers, dropdown menus & option lists (portals rendered at body root!) */
        [data-baseweb="popover"],
        [data-baseweb="popover"] > div,
        [data-baseweb="menu"],
        ul[role="listbox"],
        div[data-baseweb="select"] ul {{
            background-color: var(--mlv-surface-elevated) !important;
            border-color: var(--mlv-border) !important;
            color: var(--mlv-text) !important;
            border-radius: var(--mlv-radius-md) !important;
            box-shadow: var(--mlv-shadow) !important;
        }}

        li[role="option"],
        [data-baseweb="menu"] li,
        [data-baseweb="menu"] [role="menuitem"] {{
            background-color: transparent !important;
            color: var(--mlv-text-secondary) !important;
            font-family: var(--mlv-font-sans) !important;
            font-size: 0.87rem !important;
        }}

        li[role="option"]:hover,
        li[role="option"][aria-selected="true"],
        [data-baseweb="menu"] li:hover,
        [data-baseweb="menu"] [role="menuitem"]:hover {{
            background-color: var(--mlv-accent-soft) !important;
            color: var(--mlv-text) !important;
        }}

        /* File uploader dropzone */
        [data-testid="stFileUploader"] section,
        [data-testid="stFileUploaderDropzone"] {{
            background-color: var(--mlv-surface-elevated) !important;
            border: 1.5px dashed var(--mlv-border-strong) !important;
            border-radius: var(--mlv-radius-lg) !important;
            color: var(--mlv-text) !important;
            transition: border-color var(--mlv-transition), background-color var(--mlv-transition);
        }}

        [data-testid="stFileUploaderDropzone"]:hover {{
            border-color: var(--mlv-accent) !important;
            background-color: var(--mlv-accent-soft) !important;
        }}

        [data-testid="stFileUploaderDropzone"] * {{
            color: var(--mlv-text-secondary) !important;
        }}

        [data-testid="stFileUploaderDropzone"] button {{
            background-color: var(--mlv-surface-alt) !important;
            border: 1px solid var(--mlv-border-strong) !important;
            color: var(--mlv-text) !important;
            border-radius: var(--mlv-radius-sm) !important;
        }}

        /* Slider ticks & label values */
        [data-testid="stSlider"] [data-testid="stTickBarMin"],
        [data-testid="stSlider"] [data-testid="stTickBarMax"],
        [data-testid="stSliderThumbValue"] {{
            color: var(--mlv-muted) !important;
            font-size: 0.78rem !important;
        }}

        /* Forms container */
        [data-testid="stForm"] {{
            background-color: var(--mlv-surface-elevated) !important;
            border: 1px solid var(--mlv-border) !important;
            border-radius: var(--mlv-radius-lg) !important;
            padding: 1.15rem !important;
            box-shadow: var(--mlv-shadow-sm) !important;
        }}

        /* Tooltips */
        [data-baseweb="tooltip"],
        [data-testid="stTooltipContent"],
        [data-testid="stTooltipContent"] > div {{
            background-color: var(--mlv-surface-elevated) !important;
            color: var(--mlv-text) !important;
            border: 1px solid var(--mlv-border-strong) !important;
            border-radius: var(--mlv-radius-sm) !important;
            box-shadow: var(--mlv-shadow) !important;
        }}

        /* =========================================================
         * 8. TABS & EXPANDERS
         * ========================================================= */
        [data-baseweb="tab-list"] {{
            gap: 0.25rem !important;
            border-bottom: 1px solid var(--mlv-border) !important;
            padding-bottom: 0 !important;
            margin-bottom: 0.85rem !important;
            overflow-x: auto;
        }}

        [data-baseweb="tab"] {{
            background-color: transparent !important;
            color: var(--mlv-muted) !important;
            font-family: var(--mlv-font-sans) !important;
            font-size: 0.87rem !important;
            font-weight: 600 !important;
            padding: 0.55rem 0.9rem !important;
            border-radius: var(--mlv-radius-sm) var(--mlv-radius-sm) 0 0 !important;
            transition: color var(--mlv-transition), background-color var(--mlv-transition) !important;
            white-space: nowrap;
        }}

        [data-baseweb="tab"]:hover {{
            color: var(--mlv-text) !important;
            background-color: {tab_hover_bg} !important;
        }}

        button[role="tab"][aria-selected="true"] {{
            color: var(--mlv-accent-hover) !important;
            background-color: var(--mlv-accent-soft) !important;
        }}

        [data-baseweb="tab-highlight"] {{
            background-color: var(--mlv-accent) !important;
            height: 2px !important;
        }}

        [data-testid="stExpander"] {{
            background-color: var(--mlv-surface-elevated) !important;
            border: 1px solid var(--mlv-border) !important;
            border-radius: var(--mlv-radius-md) !important;
            overflow: hidden;
            margin-bottom: 0.55rem !important;
            box-shadow: var(--mlv-shadow-sm);
            transition: border-color var(--mlv-transition);
        }}

        [data-testid="stExpander"]:hover {{
            border-color: var(--mlv-border-strong) !important;
        }}

        [data-testid="stExpander"] details {{
            background-color: var(--mlv-surface-elevated) !important;
            border: none !important;
        }}

        [data-testid="stExpander"] summary {{
            background-color: var(--mlv-surface-elevated) !important;
            color: var(--mlv-text) !important;
            font-family: var(--mlv-font-sans) !important;
            font-weight: 600 !important;
            font-size: 0.9rem !important;
            padding: 0.68rem 0.95rem !important;
        }}

        [data-testid="stExpander"] summary:hover {{
            background-color: var(--mlv-surface-alt) !important;
        }}

        [data-testid="stExpanderDetails"] {{
            padding: 0.35rem 0.95rem 0.85rem 0.95rem !important;
            border-top: 1px solid var(--mlv-border) !important;
            background-color: var(--mlv-surface-elevated) !important;
        }}

        /* =========================================================
         * 9. METRICS, ALERTS, TABLES, DATAFRAMES & CHARTS
         * ========================================================= */
        [data-testid="stMetric"] {{
            background-color: var(--mlv-surface-elevated) !important;
            border: 1px solid var(--mlv-border) !important;
            border-radius: var(--mlv-radius-md) !important;
            padding: 0.85rem 1rem !important;
            box-shadow: var(--mlv-shadow-sm) !important;
        }}

        [data-testid="stMetricLabel"] p,
        [data-testid="stMetricLabel"] {{
            color: var(--mlv-muted) !important;
            font-size: 0.78rem !important;
            font-weight: 650 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.04em !important;
        }}

        [data-testid="stMetricValue"] {{
            color: var(--mlv-text) !important;
            font-weight: 800 !important;
            font-size: 1.48rem !important;
        }}

        /* Alerts (semantic tints via modern :has()) */
        [data-testid="stAlert"] > div,
        [data-testid="stAlertContainer"] {{
            background-color: var(--mlv-surface-elevated) !important;
            border: 1px solid var(--mlv-border) !important;
            border-left: 3.5px solid var(--mlv-info) !important;
            border-radius: var(--mlv-radius-md) !important;
            color: var(--mlv-text) !important;
            box-shadow: var(--mlv-shadow-sm) !important;
        }}

        [data-testid="stAlert"] p,
        [data-testid="stAlert"] li,
        [data-testid="stAlert"] span {{
            color: var(--mlv-text) !important;
        }}

        [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) > div,
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {{
            background-color: var(--mlv-info-bg) !important;
            border-left-color: var(--mlv-info) !important;
        }}

        [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) > div,
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{
            background-color: var(--mlv-success-bg) !important;
            border-left-color: var(--mlv-success) !important;
        }}

        [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) > div,
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {{
            background-color: var(--mlv-warning-bg) !important;
            border-left-color: var(--mlv-warning) !important;
        }}

        [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) > div,
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {{
            background-color: var(--mlv-danger-bg) !important;
            border-left-color: var(--mlv-danger) !important;
        }}

        /* DataFrame container framing */
        [data-testid="stDataFrame"] {{
            border: 1px solid var(--mlv-border) !important;
            border-radius: var(--mlv-radius-md) !important;
            overflow: hidden !important;
            box-shadow: var(--mlv-shadow-sm) !important;
        }}

        /* Static HTML tables */
        [data-testid="stTable"] table,
        [data-testid="stMarkdownContainer"] table {{
            width: 100%;
            border-collapse: separate;
            border-spacing: 0;
            background-color: var(--mlv-surface-elevated);
            border: 1px solid var(--mlv-border);
            border-radius: var(--mlv-radius-md);
            overflow: hidden;
            font-size: 0.86rem;
        }}

        [data-testid="stTable"] thead th,
        [data-testid="stMarkdownContainer"] thead th {{
            background-color: var(--mlv-surface-alt) !important;
            color: var(--mlv-text) !important;
            font-weight: 700 !important;
            padding: 0.58rem 0.78rem !important;
            border-bottom: 1px solid var(--mlv-border) !important;
            text-align: left;
        }}

        [data-testid="stTable"] tbody td,
        [data-testid="stMarkdownContainer"] tbody td {{
            color: var(--mlv-text-secondary) !important;
            padding: 0.5rem 0.78rem !important;
            border-bottom: 1px solid var(--mlv-border) !important;
        }}

        [data-testid="stTable"] tbody tr:hover,
        [data-testid="stMarkdownContainer"] tbody tr:hover {{
            background-color: var(--mlv-surface-alt) !important;
        }}

        /* Plotly chart card container */
        [data-testid="stPlotlyChart"] {{
            background-color: {p['plotly_paper']} !important;
            border: 1px solid var(--mlv-border) !important;
            border-radius: var(--mlv-radius-lg) !important;
            padding: 0.4rem !important;
            box-shadow: var(--mlv-shadow-sm) !important;
            overflow: hidden !important;
            margin-bottom: 0.65rem !important;
        }}

        /* Plotly modebar theme-matching icons */
        .js-plotly-plot .plotly .modebar-btn path {{
            fill: {p['muted']} !important;
        }}
        .js-plotly-plot .plotly .modebar-btn:hover path {{
            fill: {p['text']} !important;
        }}

        /* =========================================================
         * 10. SCROLLBARS
         * ========================================================= */
        ::-webkit-scrollbar {{
            width: 8px;
            height: 8px;
        }}
        ::-webkit-scrollbar-track {{
            background: {p['scrollbar_track']};
        }}
        ::-webkit-scrollbar-thumb {{
            background: {p['scrollbar_thumb']};
            border-radius: 999px;
        }}
        ::-webkit-scrollbar-thumb:hover {{
            background: {p['border_strong']};
        }}

        /* =========================================================
         * 11. RESPONSIVE LAYOUT (SMALLER LAPTOPS & TABLETS)
         * ========================================================= */
        @media (max-width: 1200px) {{
            .block-container,
            [data-testid="stMainBlockContainer"] {{
                padding-left: 1.25rem !important;
                padding-right: 1.25rem !important;
            }}
            .mlv-page-title {{
                font-size: 1.62rem !important;
            }}
            .mlv-kpi-value {{
                font-size: 1.38rem !important;
            }}
        }}

        @media (max-width: 768px) {{
            .block-container,
            [data-testid="stMainBlockContainer"] {{
                padding-left: 0.85rem !important;
                padding-right: 0.85rem !important;
                padding-top: 3.8rem !important;
            }}
            .mlv-topbar {{
                padding: 0.5rem 0.72rem;
            }}
            .mlv-page-title {{
                font-size: 1.4rem !important;
            }}
        }}
    </style>
    """
