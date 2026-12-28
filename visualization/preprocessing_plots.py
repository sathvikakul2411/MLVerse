"""Plotly visualizations for before-and-after preprocessing comparisons."""

from __future__ import annotations

from typing import Optional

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


def plot_before_after_distribution(
    before_series: pd.Series,
    after_series: pd.Series,
    feature_name: str,
    scaler_label: str,
    theme: str = "dark",
) -> go.Figure:
    """Side-by-side histograms comparing a numerical feature before and after preprocessing."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(f"Before: {feature_name} (X_train raw)", f"After: {feature_name} ({scaler_label})"),
    )
    b_clean = pd.to_numeric(before_series, errors="coerce").dropna()
    a_clean = pd.to_numeric(after_series, errors="coerce").dropna()

    fig.add_trace(
        go.Histogram(x=b_clean, name="Before", marker_color=_accent(theme), opacity=0.85, nbinsx=25),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Histogram(x=a_clean, name="After", marker_color=_secondary(theme), opacity=0.85, nbinsx=25),
        row=1,
        col=2,
    )
    fig.update_layout(
        title=f"Distribution Comparison — {feature_name} (Training Split Only)",
        template=_template(theme),
        showlegend=False,
        height=380,
        margin=dict(l=20, r=20, t=60, b=30),
    )
    fig.update_xaxes(title_text="Raw Value", row=1, col=1)
    fig.update_xaxes(title_text="Transformed Value", row=1, col=2)
    fig.update_yaxes(title_text="Count", row=1, col=1)
    return apply_plotly_theme(fig, theme)


def plot_missing_before_after(
    missing_before_train: int,
    missing_after_train: int,
    missing_before_test: int,
    missing_after_test: int,
    theme: str = "dark",
) -> go.Figure:
    """Grouped bar chart verifying missing values dropped to zero after pipeline transformation."""
    fig = go.Figure(
        data=[
            go.Bar(
                name="Before Preprocessing",
                x=["Train Set", "Test Set"],
                y=[missing_before_train, missing_before_test],
                marker_color=PALETTES.get(theme, PALETTES["dark"])["warning"],
                text=[missing_before_train, missing_before_test],
                textposition="outside",
            ),
            go.Bar(
                name="After Preprocessing",
                x=["Train Set", "Test Set"],
                y=[missing_after_train, missing_after_test],
                marker_color=_secondary(theme),
                text=[missing_after_train, missing_after_test],
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(
        barmode="group",
        title="Missing Cells: Before vs After Pipeline",
        template=_template(theme),
        height=340,
        margin=dict(l=20, r=20, t=50, b=20),
        yaxis_title="Missing Cells",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return apply_plotly_theme(fig, theme)


def plot_split_class_balance(
    class_balance_df: pd.DataFrame,
    theme: str = "dark",
) -> go.Figure:
    """Compare class percentages across Full, Train, and Test sets to verify stratification."""
    fig = go.Figure()
    for col, label, color in [
        ("Full %", "Full Dataset", "#64748b"),
        ("Train %", "Train Split", _accent(theme)),
        ("Test %", "Test Split", _secondary(theme)),
    ]:
        fig.add_trace(
            go.Bar(
                name=label,
                x=class_balance_df["Class"],
                y=class_balance_df[col],
                marker_color=color,
                text=class_balance_df[col].apply(lambda v: f"{v:.1f}%"),
                textposition="outside",
            )
        )
    fig.update_layout(
        barmode="group",
        title="Class Balance Across Splits (%)",
        template=_template(theme),
        yaxis_title="Share (%)",
        xaxis_title="Class",
        height=360,
        margin=dict(l=20, r=20, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return apply_plotly_theme(fig, theme)


def plot_outlier_counts(outlier_summary_df: pd.DataFrame, theme: str = "dark") -> Optional[go.Figure]:
    """Horizontal bar chart of IQR outlier counts per numerical feature (training split)."""
    if outlier_summary_df.empty:
        return None
    df_sorted = outlier_summary_df.sort_values("Outlier Count", ascending=True)
    fig = go.Figure(
        data=[
            go.Bar(
                x=df_sorted["Outlier Count"],
                y=df_sorted["Feature"],
                orientation="h",
                marker_color=PALETTES.get(theme, PALETTES["dark"])["warning"],
                text=df_sorted.apply(lambda r: f"{int(r['Outlier Count'])} ({r['Outlier %']:.1f}%)", axis=1),
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="IQR Outliers Detected in Training Split",
        template=_template(theme),
        xaxis_title="Outlier Count",
        yaxis_title="",
        height=max(300, 38 * len(df_sorted) + 120),
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return apply_plotly_theme(fig, theme)
