"""Plotly visualizations for Dimensionality Reduction & Ensemble Comparison (Phase 6)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from utils.constants import PALETTES
from utils.theme import apply_plotly_theme


def _template(theme: str) -> str:
    return PALETTES.get(theme, PALETTES["dark"])["plotly_template"]


def _accent(theme: str) -> str:
    return PALETTES.get(theme, PALETTES["dark"])["accent"]


def _secondary(theme: str) -> str:
    return PALETTES.get(theme, PALETTES["dark"])["accent_secondary"]


def _muted(theme: str) -> str:
    return PALETTES.get(theme, PALETTES["dark"])["muted"]


def plot_dr_projection(proj_df: pd.DataFrame, algorithm: str, theme: str = "dark") -> go.Figure:
    """Interactive 2D or 3D scatter projection for PCA, t-SNE, or Truncated SVD."""
    coord_cols = [c for c in proj_df.columns if c != "Color"]
    has_color = "Color" in proj_df.columns

    if len(coord_cols) >= 3:
        fig = px.scatter_3d(
            proj_df,
            x=coord_cols[0],
            y=coord_cols[1],
            z=coord_cols[2],
            color="Color" if has_color else None,
            opacity=0.82,
            title=f"{algorithm} — 3D Projection",
            template=_template(theme),
        )
        fig.update_layout(height=540, margin=dict(l=10, r=10, t=50, b=10))
        return apply_plotly_theme(fig, theme)

    fig = px.scatter(
        proj_df,
        x=coord_cols[0],
        y=coord_cols[1],
        color="Color" if has_color else None,
        opacity=0.82,
        title=f"{algorithm} — 2D Projection",
        template=_template(theme),
    )
    fig.update_layout(height=490, margin=dict(l=20, r=20, t=50, b=30))
    return apply_plotly_theme(fig, theme)


def plot_explained_variance(variance_df: pd.DataFrame, algorithm: str, theme: str = "dark") -> go.Figure:
    """Scree bar chart + cumulative explained variance curve."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=variance_df["Component"],
            y=variance_df["Variance Ratio (%)"],
            name="Individual (%)",
            marker_color=_accent(theme),
            text=variance_df["Variance Ratio (%)"].apply(lambda v: f"{v:.1f}%"),
            textposition="outside",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=variance_df["Component"],
            y=variance_df["Cumulative (%)"],
            name="Cumulative (%)",
            mode="lines+markers",
            line=dict(color=_secondary(theme), width=2.5),
            marker=dict(size=7),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        title=f"{algorithm} — Explained & Cumulative Variance",
        template=_template(theme),
        height=390,
        margin=dict(l=20, r=20, t=55, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="Individual Variance (%)", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative Variance (%)", range=[0, 105], secondary_y=True)
    return apply_plotly_theme(fig, theme)


def plot_ensemble_comparison(comp_df: pd.DataFrame, primary_metric: str, ensemble_name: str, theme: str = "dark") -> go.Figure:
    """Bar chart highlighting the ensemble model versus its individual base estimators."""
    plot_df = comp_df.sort_values(primary_metric, ascending=True)
    colors = [
        _secondary(theme) if role == "Ensemble" else _muted(theme)
        for role in plot_df["Role"]
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=plot_df[primary_metric],
                y=plot_df["Model"],
                orientation="h",
                marker_color=colors,
                text=plot_df.apply(lambda r: f"{float(r[primary_metric]):.4f} ({r['Role']})", axis=1),
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title=f"{ensemble_name} vs Individual Base Estimators ({primary_metric})",
        template=_template(theme),
        xaxis_title=primary_metric,
        yaxis_title="",
        height=max(320, 44 * len(plot_df) + 120),
        margin=dict(l=20, r=90, t=55, b=30),
    )
    return apply_plotly_theme(fig, theme)
