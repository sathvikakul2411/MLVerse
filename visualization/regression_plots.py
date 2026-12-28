"""Plotly visualizations for Phase 5 Regression Playground & Curve Explorer."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from core.feature_analyzer import detect_column_type
from core.preprocessing import PreprocessingConfig, build_preprocessor
from core.regression_factory import REGRESSION_REGISTRY, build_regressor
from utils.constants import PALETTES, RANDOM_STATE
from utils.theme import apply_plotly_theme


def _template(theme: str) -> str:
    return PALETTES.get(theme, PALETTES["dark"])["plotly_template"]


def _accent(theme: str) -> str:
    return PALETTES.get(theme, PALETTES["dark"])["accent"]


def _secondary(theme: str) -> str:
    return PALETTES.get(theme, PALETTES["dark"])["accent_secondary"]


def _warning(theme: str) -> str:
    return PALETTES.get(theme, PALETTES["dark"])["warning"]


def plot_actual_vs_predicted(y_test: np.ndarray, y_pred: np.ndarray, algorithm: str, theme: str = "dark") -> go.Figure:
    """Scatter plot of actual vs predicted values with ideal y = x reference diagonal."""
    lo = float(min(np.min(y_test), np.min(y_pred)))
    hi = float(max(np.max(y_test), np.max(y_pred)))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_test,
            y=y_pred,
            mode="markers",
            name="Test Predictions",
            marker=dict(color=_accent(theme), size=7, opacity=0.8),
            hovertemplate="Actual: %{x:.3f}<br>Predicted: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="Ideal Fit (y = x)",
            line=dict(color=_secondary(theme), dash="dash", width=2),
        )
    )
    fig.update_layout(
        title=f"Actual vs Predicted — {algorithm}",
        template=_template(theme),
        xaxis_title="Actual Target Value",
        yaxis_title="Predicted Target Value",
        height=420,
        margin=dict(l=20, r=20, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return apply_plotly_theme(fig, theme)


def plot_residuals(y_pred: np.ndarray, residuals: np.ndarray, algorithm: str, theme: str = "dark") -> go.Figure:
    """Residual scatter plot (Actual − Predicted vs Predicted) with y = 0 reference line."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_pred,
            y=residuals,
            mode="markers",
            name="Residuals",
            marker=dict(color=_warning(theme), size=7, opacity=0.8),
            hovertemplate="Predicted: %{x:.3f}<br>Residual: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color=_secondary(theme), line_width=2)
    fig.update_layout(
        title=f"Residual Plot — {algorithm}",
        template=_template(theme),
        xaxis_title="Predicted Value",
        yaxis_title="Residual (Actual − Predicted)",
        height=400,
        margin=dict(l=20, r=20, t=50, b=30),
    )
    return apply_plotly_theme(fig, theme)


def plot_residual_distribution(residuals: np.ndarray, algorithm: str, theme: str = "dark") -> go.Figure:
    """Histogram + mean marker of residual errors to inspect bias and normality."""
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=residuals,
            nbinsx=30,
            marker_color=_accent(theme),
            opacity=0.85,
            name="Residuals",
        )
    )
    fig.add_vline(x=0, line_dash="dash", line_color=_secondary(theme), line_width=2, annotation_text="0")
    fig.update_layout(
        title=f"Residual Distribution — {algorithm}",
        template=_template(theme),
        xaxis_title="Residual (Actual − Predicted)",
        yaxis_title="Frequency",
        height=400,
        margin=dict(l=20, r=20, t=50, b=30),
        showlegend=False,
    )
    return apply_plotly_theme(fig, theme)


def build_regression_curve_figure(
    df: pd.DataFrame,
    feature_col: str,
    target_col: str,
    algorithm: str,
    params: Optional[Dict[str, Any]] = None,
    prep_config: Optional[PreprocessingConfig] = None,
    random_state: int = RANDOM_STATE,
    theme: str = "dark",
) -> Tuple[go.Figure, Dict[str, Any]]:
    """Build an honest 1D regression curve for a single numerical input feature.

    Does NOT generate misleading 2D curves for high-dimensional multi-feature models.
    """
    if algorithm not in REGRESSION_REGISTRY:
        raise ValueError(f"Unsupported regressor: '{algorithm}'.")
    if feature_col not in df.columns or target_col not in df.columns:
        raise ValueError("Selected feature or target column does not exist.")
    if feature_col == target_col:
        raise ValueError("Feature and target must be distinct columns.")
    if detect_column_type(df[feature_col]) != "numerical":
        raise ValueError(
            f"Feature '{feature_col}' is not numerical. 1D regression curves require a single numerical feature."
        )

    work = df[[feature_col, target_col]].copy()
    work[feature_col] = pd.to_numeric(work[feature_col], errors="coerce")
    work[target_col] = pd.to_numeric(work[target_col], errors="coerce")
    work = work.dropna().reset_index(drop=True)
    if len(work) < 8:
        raise ValueError("At least 8 non-missing observations are required to fit a regression curve.")

    base_cfg = prep_config or PreprocessingConfig(random_state=random_state)
    meta = REGRESSION_REGISTRY[algorithm]
    eff_cfg = PreprocessingConfig(
        num_imputer=base_cfg.num_imputer,
        scaler="standard" if (meta.needs_scaling and base_cfg.scaler == "none") else base_cfg.scaler,
        test_size=base_cfg.test_size,
        random_state=random_state,
        stratify=False,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        work[[feature_col]],
        work[target_col].to_numpy(dtype=np.float64),
        test_size=eff_cfg.test_size,
        random_state=random_state,
    )

    eff_params = dict(params or {})
    if algorithm == "KNN Regressor":
        eff_params["n_neighbors"] = min(int(eff_params.get("n_neighbors", 5)), len(X_train))

    prep = build_preprocessor([feature_col], [], [], eff_cfg)
    est = build_regressor(algorithm, params=eff_params, random_state=random_state)
    pipe = Pipeline([("preprocess", prep), ("model", est)])
    pipe.fit(X_train, y_train)

    y_pred_test = np.asarray(pipe.predict(X_test), dtype=np.float64)
    r2_1d = float(r2_score(y_test, y_pred_test))
    rmse_1d = float(np.sqrt(mean_squared_error(y_test, y_pred_test)))

    x_min = float(work[feature_col].min())
    x_max = float(work[feature_col].max())
    x_grid = np.linspace(x_min, x_max, 240)
    grid_df = pd.DataFrame({feature_col: x_grid})
    y_curve = np.asarray(pipe.predict(grid_df), dtype=np.float64)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=X_train[feature_col],
            y=y_train,
            mode="markers",
            name="Train observations",
            marker=dict(color=_accent(theme), size=7, opacity=0.65),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=X_test[feature_col],
            y=y_test,
            mode="markers",
            name="Test observations",
            marker=dict(color=_secondary(theme), size=8, symbol="diamond", line=dict(width=1, color="#0f172a" if theme == "light" else "#ffffff")),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_grid,
            y=y_curve,
            mode="lines",
            name=f"{algorithm} Fit",
            line=dict(color=_warning(theme), width=3),
        )
    )
    fig.update_layout(
        title=f"1D Regression Curve — {algorithm} ({feature_col} → {target_col})",
        template=_template(theme),
        xaxis_title=feature_col,
        yaxis_title=target_col,
        height=460,
        margin=dict(l=20, r=20, t=55, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    info = {
        "algorithm": algorithm,
        "feature": feature_col,
        "r2_1d": round(r2_1d, 4),
        "rmse_1d": round(rmse_1d, 4),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "params": eff_params,
    }
    return apply_plotly_theme(fig, theme), info


def plot_regression_comparison(comp_df: pd.DataFrame, metric: str = "R²", theme: str = "dark") -> go.Figure:
    """Horizontal bar chart comparing multiple regression models on the chosen metric."""
    ascending = metric != "R²"
    plot_df = comp_df.sort_values(metric, ascending=not ascending)
    fig = go.Figure(
        data=[
            go.Bar(
                x=plot_df[metric],
                y=plot_df["Algorithm"],
                orientation="h",
                marker_color=_accent(theme),
                text=plot_df[metric].apply(lambda v: f"{float(v):.4f}"),
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title=f"Regression Model Comparison — {metric} (Identical Train/Test Split)",
        template=_template(theme),
        xaxis_title=metric,
        yaxis_title="",
        height=max(320, 38 * len(plot_df) + 120),
        margin=dict(l=20, r=50, t=50, b=30),
    )
    return apply_plotly_theme(fig, theme)
