"""Plotly visualizations for Phase 3 Feature Intelligence & Feature Importance."""

from __future__ import annotations

from typing import List

import pandas as pd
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


def plot_feature_importance_bar(
    imp_df: pd.DataFrame,
    feature_col: str = "Feature",
    score_col: str = "Importance",
    title: str = "Feature Importance Ranking",
    x_label: str = "Importance Score",
    top_n: int = 20,
    theme: str = "dark",
) -> go.Figure:
    """Horizontal bar chart of actual feature importance scores."""
    plot_df = imp_df.sort_values(score_col, ascending=False).head(top_n).sort_values(score_col, ascending=True)
    fig = go.Figure(
        data=[
            go.Bar(
                x=plot_df[score_col],
                y=plot_df[feature_col],
                orientation="h",
                marker_color=_accent(theme),
                text=plot_df[score_col].apply(lambda v: f"{float(v):.4f}"),
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Score: %{x:.5f}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=title,
        template=_template(theme),
        xaxis_title=x_label,
        yaxis_title="",
        height=max(320, 34 * len(plot_df) + 120),
        margin=dict(l=20, r=40, t=50, b=30),
    )
    return apply_plotly_theme(fig, theme)


def plot_selection_scores(
    scores_df: pd.DataFrame,
    feature_col: str,
    score_col: str,
    method_name: str,
    top_n: int = 25,
    theme: str = "dark",
) -> go.Figure:
    """Horizontal bar chart highlighting selected vs dropped features from a selector."""
    plot_df = scores_df.sort_values(score_col, ascending=False).head(top_n).sort_values(score_col, ascending=True)
    colors = [_secondary(theme) if bool(sel) else _muted(theme) for sel in plot_df["Selected"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=plot_df[score_col],
                y=plot_df[feature_col],
                orientation="h",
                marker_color=colors,
                text=plot_df.apply(
                    lambda r: f"{float(r[score_col]):.4f} ({'Kept' if r['Selected'] else 'Dropped'})",
                    axis=1,
                ),
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title=f"{method_name} — Feature Scores (Green = Kept, Gray = Dropped)",
        template=_template(theme),
        xaxis_title="Selection Score",
        yaxis_title="",
        height=max(340, 32 * len(plot_df) + 120),
        margin=dict(l=20, r=80, t=50, b=30),
    )
    return apply_plotly_theme(fig, theme)


def plot_rfecv_curve(cv_scores: List[float], theme: str = "dark") -> go.Figure:
    """Plot cross-validation score versus number of features kept in RFECV."""
    n_feats = list(range(1, len(cv_scores) + 1))
    fig = go.Figure(
        data=[
            go.Scatter(
                x=n_feats,
                y=cv_scores,
                mode="lines+markers",
                line=dict(color=_accent(theme), width=2.5),
                marker=dict(size=7),
                hovertemplate="Features: %{x}<br>CV Score: %{y:.4f}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="RFECV: Cross-Validation Score vs Number of Features",
        template=_template(theme),
        xaxis_title="Number of Selected Features",
        yaxis_title="Mean CV Score",
        height=340,
        margin=dict(l=20, r=20, t=50, b=30),
    )
    return apply_plotly_theme(fig, theme)


def plot_subset_comparison(
    comparison_df: pd.DataFrame,
    primary_metric: str,
    theme: str = "dark",
) -> go.Figure:
    """Dual subplot comparing A/B/C experiments on primary metric and input feature count."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(f"{primary_metric} Comparison (Same Split)", "Input Feature Count"),
    )
    labels = comparison_df["Experiment"]
    scores = comparison_df[primary_metric]
    counts = comparison_df["Input Features"]

    fig.add_trace(
        go.Bar(
            x=labels,
            y=scores,
            marker_color=[_muted(theme), _accent(theme), _secondary(theme)][: len(labels)],
            text=[f"{float(v):.4f}" for v in scores],
            textposition="outside",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=counts,
            marker_color=[_muted(theme), _accent(theme), _secondary(theme)][: len(labels)],
            text=[str(int(v)) for v in counts],
            textposition="outside",
        ),
        row=1,
        col=2,
    )
    fig.update_layout(
        title="Feature Selection Experiment — All vs Recommended vs User-Selected",
        template=_template(theme),
        showlegend=False,
        height=380,
        margin=dict(l=20, r=20, t=60, b=40),
    )
    fig.update_yaxes(title_text=primary_metric, row=1, col=1)
    fig.update_yaxes(title_text="Features", row=1, col=2)
    return apply_plotly_theme(fig, theme)
