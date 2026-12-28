"""Plotly visualizations for Phase 6 Clustering Playground."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import dendrogram

from utils.constants import PALETTES
from utils.theme import apply_plotly_theme


def _template(theme: str) -> str:
    return PALETTES.get(theme, PALETTES["dark"])["plotly_template"]


def _accent(theme: str) -> str:
    return PALETTES.get(theme, PALETTES["dark"])["accent"]


def _secondary(theme: str) -> str:
    return PALETTES.get(theme, PALETTES["dark"])["accent_secondary"]


def plot_cluster_scatter(
    plot_df: pd.DataFrame,
    axis_labels: Tuple[str, str],
    centroids_2d: Optional[np.ndarray],
    title: str,
    theme: str = "dark",
) -> go.Figure:
    """Interactive cluster scatter plot with optional centroid overlays."""
    fig = px.scatter(
        plot_df,
        x="x",
        y="y",
        color="Cluster",
        hover_data=["Sample Index"],
        title=title,
        template=_template(theme),
        opacity=0.82,
    )
    if centroids_2d is not None and len(centroids_2d) > 0:
        fig.add_trace(
            go.Scatter(
                x=centroids_2d[:, 0],
                y=centroids_2d[:, 1],
                mode="markers",
                name="Centroids",
                marker=dict(
                    symbol="x",
                    size=14,
                    color="#ef4444",
                    line=dict(width=2, color="#0f172a" if theme == "light" else "#ffffff"),
                ),
            )
        )
    fig.update_layout(
        xaxis_title=axis_labels[0],
        yaxis_title=axis_labels[1],
        height=490,
        margin=dict(l=20, r=20, t=55, b=30),
    )
    return apply_plotly_theme(fig, theme)


def plot_elbow_and_silhouette(elbow_df: pd.DataFrame, theme: str = "dark") -> go.Figure:
    """Dual subplot showing K-Means inertia (elbow) and silhouette score across k."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Elbow Method (Inertia vs k)", "Silhouette Score vs k"),
    )
    fig.add_trace(
        go.Scatter(
            x=elbow_df["k"],
            y=elbow_df["Inertia"],
            mode="lines+markers",
            line=dict(color=_accent(theme), width=2.5),
            marker=dict(size=7),
            name="Inertia",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=elbow_df["k"],
            y=elbow_df["Silhouette"],
            mode="lines+markers",
            line=dict(color=_secondary(theme), width=2.5),
            marker=dict(size=7),
            name="Silhouette",
        ),
        row=1,
        col=2,
    )
    fig.update_layout(
        title="Choosing Number of Clusters (k)",
        template=_template(theme),
        showlegend=False,
        height=360,
        margin=dict(l=20, r=20, t=55, b=30),
    )
    fig.update_xaxes(title_text="k", dtick=1)
    fig.update_yaxes(title_text="Inertia (WCSS)", row=1, col=1)
    fig.update_yaxes(title_text="Silhouette Score", row=1, col=2)
    return apply_plotly_theme(fig, theme)


def plot_dendrogram(
    linkage_matrix: np.ndarray,
    labels: Optional[List[str]] = None,
    theme: str = "dark",
) -> go.Figure:
    """Interactive Plotly dendrogram built directly from SciPy linkage output."""
    ddata = dendrogram(
        linkage_matrix,
        labels=labels,
        no_plot=True,
        truncate_mode="lastp" if len(linkage_matrix) > 60 else None,
        p=40,
    )
    fig = go.Figure()
    accent = _accent(theme)
    for xs, ys in zip(ddata["icoord"], ddata["dcoord"]):
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line=dict(color=accent, width=1.6),
                hoverinfo="y",
                showlegend=False,
            )
        )
    fig.update_layout(
        title="Hierarchical Clustering Dendrogram (Merge Distances)",
        template=_template(theme),
        xaxis=dict(title="Sample / Merged Cluster Leaf", showticklabels=False),
        yaxis=dict(title="Linkage Distance"),
        height=430,
        margin=dict(l=20, r=20, t=55, b=30),
    )
    return apply_plotly_theme(fig, theme)


def plot_cluster_sizes(cluster_sizes_df: pd.DataFrame, theme: str = "dark") -> go.Figure:
    """Bar chart of sample counts per cluster (including Noise if present)."""
    fig = px.bar(
        cluster_sizes_df,
        x="Cluster",
        y="Count",
        text=cluster_sizes_df.apply(lambda r: f"{int(r['Count'])} ({r['Percent']:.1f}%)", axis=1),
        color="Cluster",
        title="Cluster Assignment Sizes",
        template=_template(theme),
    )
    fig.update_layout(height=340, margin=dict(l=20, r=20, t=50, b=30), showlegend=False)
    fig.update_traces(textposition="outside")
    return apply_plotly_theme(fig, theme)
