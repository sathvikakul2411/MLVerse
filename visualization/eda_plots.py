"""Interactive Plotly EDA visualizations for MLVerse."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.constants import PALETTES
from utils.theme import apply_plotly_theme


def _template(theme: str) -> str:
    return PALETTES.get(theme, PALETTES["dark"])["plotly_template"]


def _accent(theme: str) -> str:
    return PALETTES.get(theme, PALETTES["dark"])["accent"]


def plot_missing_values(df: pd.DataFrame, theme: str = "dark") -> Optional[go.Figure]:
    """Horizontal bar chart of missing value percentages per column."""
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=True)
    if missing.empty:
        return None
    missing_pct = (missing / len(df) * 100.0).round(2)
    plot_df = pd.DataFrame({"Column": missing.index, "Missing Count": missing.values, "Missing %": missing_pct.values})

    fig = px.bar(
        plot_df,
        x="Missing %",
        y="Column",
        orientation="h",
        text=plot_df.apply(lambda r: f"{r['Missing %']:.1f}% ({int(r['Missing Count'])})", axis=1),
        color="Missing %",
        color_continuous_scale="OrRd",
        title="Missing Values by Column",
        template=_template(theme),
    )
    fig.update_layout(
        margin=dict(l=20, r=20, t=50, b=20),
        coloraxis_showscale=False,
        xaxis_title="Missing (%)",
        yaxis_title="",
        height=max(300, 42 * len(plot_df) + 120),
    )
    fig.update_traces(textposition="outside")
    return apply_plotly_theme(fig, theme)


def plot_correlation_heatmap(
    df: pd.DataFrame,
    numeric_cols: List[str],
    method: str = "pearson",
    theme: str = "dark",
) -> Optional[go.Figure]:
    """Interactive correlation heatmap for selected numerical features."""
    valid_cols = [c for c in numeric_cols if c in df.columns and df[c].nunique(dropna=True) > 1]
    if len(valid_cols) < 2:
        return None
    # Limit to 25 columns to keep chart readable
    display_cols = valid_cols[:25]
    corr = df[display_cols].apply(pd.to_numeric, errors="coerce").corr(method=method)

    show_text = len(display_cols) <= 14
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            zmin=-1,
            zmax=1,
            colorscale="RdBu_r",
            text=np.round(corr.values, 2) if show_text else None,
            texttemplate="%{text}" if show_text else None,
            hovertemplate="<b>%{x}</b> vs <b>%{y}</b><br>Correlation: %{z:.3f}<extra></extra>",
        )
    )
    title_suffix = " (first 25 numeric cols)" if len(valid_cols) > 25 else ""
    fig.update_layout(
        title=f"{method.title()} Correlation Heatmap{title_suffix}",
        template=_template(theme),
        height=max(420, min(760, 40 * len(display_cols) + 150)),
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis_tickangle=-45,
    )
    return apply_plotly_theme(fig, theme)


def plot_histogram(
    df: pd.DataFrame,
    column: str,
    bins: int = 30,
    color_col: Optional[str] = None,
    theme: str = "dark",
) -> go.Figure:
    """Interactive histogram with optional target/category coloring."""
    kwargs = dict(
        data_frame=df,
        x=column,
        nbins=bins,
        marginal="box",
        title=f"Distribution of {column}",
        template=_template(theme),
        opacity=0.85,
    )
    if color_col and color_col in df.columns and color_col != column and df[color_col].nunique(dropna=True) <= 12:
        kwargs["color"] = color_col
    else:
        kwargs["color_discrete_sequence"] = [_accent(theme)]
    fig = px.histogram(**kwargs)
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20), height=420, bargap=0.05)
    return apply_plotly_theme(fig, theme)


def plot_boxplot(
    df: pd.DataFrame,
    column: str,
    group_col: Optional[str] = None,
    theme: str = "dark",
) -> go.Figure:
    """Interactive box plot for spread and outlier inspection."""
    kwargs = dict(
        data_frame=df,
        y=column,
        points="outliers",
        title=f"Box Plot of {column}" + (f" grouped by {group_col}" if group_col else ""),
        template=_template(theme),
    )
    if group_col and group_col in df.columns and group_col != column and df[group_col].nunique(dropna=True) <= 12:
        kwargs["x"] = group_col
        kwargs["color"] = group_col
    else:
        kwargs["color_discrete_sequence"] = [_accent(theme)]
    fig = px.box(**kwargs)
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20), height=400, showlegend=False)
    return apply_plotly_theme(fig, theme)


def plot_categorical_distribution(
    df: pd.DataFrame,
    column: str,
    top_n: int = 20,
    theme: str = "dark",
) -> go.Figure:
    """Bar chart of value counts for a categorical or boolean column."""
    counts = df[column].astype("object").fillna("<Missing>").astype(str).value_counts().head(top_n)
    plot_df = pd.DataFrame({"Category": counts.index, "Count": counts.values})
    plot_df["Percent"] = (plot_df["Count"] / len(df) * 100.0).round(2)

    fig = px.bar(
        plot_df,
        x="Category",
        y="Count",
        text=plot_df.apply(lambda r: f"{int(r['Count'])} ({r['Percent']:.1f}%)", axis=1),
        color="Count",
        color_continuous_scale="Blues",
        title=f"Category Counts for {column}" + (f" (Top {top_n})" if df[column].nunique(dropna=True) > top_n else ""),
        template=_template(theme),
    )
    fig.update_layout(
        margin=dict(l=20, r=20, t=50, b=20),
        coloraxis_showscale=False,
        xaxis_tickangle=-35,
        height=400,
    )
    fig.update_traces(textposition="outside")
    return apply_plotly_theme(fig, theme)


def plot_target_distribution(
    df: pd.DataFrame,
    target_col: str,
    task_type: str,
    theme: str = "dark",
) -> go.Figure:
    """Visualize target distribution tailored to inferred classification vs regression task."""
    if task_type == "classification":
        return plot_categorical_distribution(df, target_col, top_n=25, theme=theme)
    return plot_histogram(df, target_col, bins=30, theme=theme)


def plot_scatter(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: Optional[str] = None,
    theme: str = "dark",
) -> go.Figure:
    """Interactive 2D scatter plot for feature exploration."""
    sample_df = df if len(df) <= 3000 else df.sample(3000, random_state=42)
    kwargs = dict(
        data_frame=sample_df,
        x=x_col,
        y=y_col,
        opacity=0.8,
        title=f"{y_col} vs {x_col}" + (" (3,000-row sample)" if len(df) > 3000 else ""),
        template=_template(theme),
    )
    if color_col and color_col in sample_df.columns:
        kwargs["color"] = color_col
    else:
        kwargs["color_discrete_sequence"] = [_accent(theme)]
    fig = px.scatter(**kwargs)
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20), height=440)
    return apply_plotly_theme(fig, theme)


def plot_dtype_breakdown(
    n_numeric: int,
    n_categorical: int,
    n_boolean: int,
    n_datetime: int,
    n_empty: int,
    theme: str = "dark",
) -> go.Figure:
    """Compact donut chart of automatically detected column semantic types."""
    labels = ["Numerical", "Categorical", "Boolean", "Datetime", "Empty"]
    values = [n_numeric, n_categorical, n_boolean, n_datetime, n_empty]
    filtered = [(l, v) for l, v in zip(labels, values) if v > 0]
    if not filtered:
        filtered = [("None", 1)]
    f_labels, f_values = zip(*filtered)

    fig = go.Figure(
        data=[
            go.Pie(
                labels=f_labels,
                values=f_values,
                hole=0.58,
                textinfo="label+value",
                hovertemplate="<b>%{label}</b>: %{value} column(s) (%{percent})<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="Detected Feature Types",
        template=_template(theme),
        height=320,
        margin=dict(l=15, r=15, t=45, b=15),
        showlegend=False,
    )
    return apply_plotly_theme(fig, theme)
