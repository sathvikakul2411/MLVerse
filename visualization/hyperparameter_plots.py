"""Plotly visualizations for Hyperparameter Impact Analyzer & Algorithm Comparison (Phase 7)."""

from __future__ import annotations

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


def _warning(theme: str) -> str:
    return PALETTES.get(theme, PALETTES["dark"])["warning"]


def plot_hyperparam_impact(
    results_df: pd.DataFrame,
    param_name: str,
    primary_metric: str,
    algorithm: str,
    theme: str = "dark",
) -> go.Figure:
    """Dual subplot showing Train/Test score and Training Time across hyperparameter values."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(f"Train vs Test {primary_metric}", "Training Time (ms)"),
    )
    xs = results_df[param_name].astype(str)

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=results_df["Train Score"],
            mode="lines+markers",
            name="Train Score",
            line=dict(color=_accent(theme), width=2.4, dash="dot"),
            marker=dict(size=7),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=results_df["Test Score"],
            mode="lines+markers",
            name="Test Score",
            line=dict(color=_secondary(theme), width=2.8),
            marker=dict(size=8),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=xs,
            y=results_df["Train Time (ms)"],
            name="Train Time (ms)",
            marker_color=_warning(theme),
            text=results_df["Train Time (ms)"].apply(lambda v: f"{float(v):.1f}"),
            textposition="outside",
        ),
        row=1,
        col=2,
    )
    fig.update_layout(
        title=f"Hyperparameter Impact — {algorithm}: {param_name}",
        template=_template(theme),
        height=400,
        margin=dict(l=20, r=20, t=55, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="right", x=1),
    )
    fig.update_xaxes(title_text=param_name)
    fig.update_yaxes(title_text=primary_metric, row=1, col=1)
    fig.update_yaxes(title_text="ms", row=1, col=2)
    return apply_plotly_theme(fig, theme)


def plot_unified_comparison(
    comp_df: pd.DataFrame,
    rank_metric: str,
    task: str,
    theme: str = "dark",
) -> go.Figure:
    """Horizontal bar chart comparing algorithms by the chosen ranking metric."""
    valid_df = comp_df.dropna(subset=[rank_metric]).copy()
    if valid_df.empty:
        return apply_plotly_theme(
            go.Figure().update_layout(title=f"No valid values for {rank_metric}", template=_template(theme)),
            theme,
        )
    lower_is_better = rank_metric in ("RMSE", "MAE", "MSE", "Davies-Bouldin", "Train Time (ms)", "Predict Time (ms)")
    plot_df = valid_df.sort_values(rank_metric, ascending=lower_is_better).iloc[::-1]

    fig = go.Figure(
        data=[
            go.Bar(
                x=plot_df[rank_metric],
                y=plot_df["Algorithm"],
                orientation="h",
                marker_color=_accent(theme),
                text=plot_df[rank_metric].apply(lambda v: f"{float(v):.4f}"),
                textposition="outside",
            )
        ]
    )
    direction = "lower is better" if lower_is_better else "higher is better"
    fig.update_layout(
        title=f"{task.title()} Algorithm Comparison — {rank_metric} ({direction})",
        template=_template(theme),
        xaxis_title=rank_metric,
        yaxis_title="",
        height=max(320, 40 * len(plot_df) + 120),
        margin=dict(l=20, r=60, t=55, b=30),
    )
    return apply_plotly_theme(fig, theme)
