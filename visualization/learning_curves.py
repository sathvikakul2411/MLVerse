"""Plotly visualizations for Overfitting & Underfitting Lab (Phase 7)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from utils.constants import PALETTES
from utils.theme import apply_plotly_theme


def _template(theme: str) -> str:
    return PALETTES.get(theme, PALETTES["dark"])["plotly_template"]


def _accent(theme: str) -> str:
    return PALETTES.get(theme, PALETTES["dark"])["accent"]


def _secondary(theme: str) -> str:
    return PALETTES.get(theme, PALETTES["dark"])["accent_secondary"]


def plot_learning_curve(
    curve_df: pd.DataFrame,
    algorithm: str,
    scoring_label: str,
    theme: str = "dark",
) -> go.Figure:
    """Plot cross-validated Train vs Validation learning curves with ±1 std bands."""
    fig = go.Figure()
    xs = curve_df["Train Size"]

    # Training band
    fig.add_trace(
        go.Scatter(
            x=list(xs) + list(xs[::-1]),
            y=list(curve_df["Train Mean"] + curve_df["Train Std"]) + list((curve_df["Train Mean"] - curve_df["Train Std"])[::-1]),
            fill="toself",
            fillcolor="rgba(79, 140, 255, 0.16)",
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    # Validation band
    fig.add_trace(
        go.Scatter(
            x=list(xs) + list(xs[::-1]),
            y=list(curve_df["Validation Mean"] + curve_df["Validation Std"]) + list((curve_df["Validation Mean"] - curve_df["Validation Std"])[::-1]),
            fill="toself",
            fillcolor="rgba(34, 197, 94, 0.16)",
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=curve_df["Train Mean"],
            mode="lines+markers",
            name="Training Score (CV mean)",
            line=dict(color=_accent(theme), width=2.5),
            marker=dict(size=7),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=curve_df["Validation Mean"],
            mode="lines+markers",
            name="Validation Score (CV mean)",
            line=dict(color=_secondary(theme), width=2.5),
            marker=dict(size=7),
        )
    )
    fig.update_layout(
        title=f"Learning Curve — {algorithm} (Leakage-Free CV Pipeline)",
        template=_template(theme),
        xaxis_title="Training Set Size (samples)",
        yaxis_title=scoring_label,
        height=430,
        margin=dict(l=20, r=20, t=55, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return apply_plotly_theme(fig, theme)


def plot_complexity_curve(
    results_df: pd.DataFrame,
    param_name: str,
    scoring_label: str,
    algorithm: str,
    theme: str = "dark",
) -> go.Figure:
    """Classic bias-variance curve: Train vs Test score across increasing model complexity."""
    xs = results_df[param_name].astype(str)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=results_df["Train Score"],
            mode="lines+markers",
            name="Train Score",
            line=dict(color=_accent(theme), width=2.5, dash="dot"),
            marker=dict(size=8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=results_df["Test Score"],
            mode="lines+markers",
            name="Test Score",
            line=dict(color=_secondary(theme), width=2.8),
            marker=dict(size=8),
        )
    )
    fig.update_layout(
        title=f"Model Complexity Curve — {algorithm} ({param_name})",
        template=_template(theme),
        xaxis_title=f"Complexity Parameter ({param_name})",
        yaxis_title=scoring_label,
        height=420,
        margin=dict(l=20, r=20, t=55, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return apply_plotly_theme(fig, theme)
