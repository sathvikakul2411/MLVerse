"""Plotly visualizations for Phase 4 Classification Playground & Decision Boundary Explorer."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from core.evaluation import CurveEntry
from core.feature_analyzer import detect_column_type
from core.model_factory import CLASSIFICATION_REGISTRY, build_classifier
from core.preprocessing import PreprocessingConfig, build_preprocessor
from utils.constants import PALETTES, RANDOM_STATE
from utils.helpers import infer_task_type
from utils.theme import apply_plotly_theme


def _template(theme: str) -> str:
    return PALETTES.get(theme, PALETTES["dark"])["plotly_template"]


def plot_confusion_matrix(
    cm: np.ndarray,
    class_labels: List[str],
    normalize: bool = False,
    theme: str = "dark",
) -> go.Figure:
    """Interactive confusion matrix heatmap supporting counts or row-normalized %."""
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        z = np.divide(cm.astype(float), np.where(row_sums == 0, 1, row_sums)) * 100.0
        text = [[f"{z[i, j]:.1f}%<br>({int(cm[i, j])})" for j in range(cm.shape[1])] for i in range(cm.shape[0])]
        title = "Confusion Matrix (Row-Normalized %)"
        color_bar_title = "Recall %"
    else:
        z = cm.astype(float)
        text = [[str(int(cm[i, j])) for j in range(cm.shape[1])] for i in range(cm.shape[0])]
        title = "Confusion Matrix (Sample Counts)"
        color_bar_title = "Count"

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=[f"Pred: {c}" for c in class_labels],
            y=[f"True: {c}" for c in class_labels],
            text=text,
            texttemplate="%{text}",
            colorscale="Blues",
            colorbar=dict(title=color_bar_title),
            hovertemplate="%{y}<br>%{x}<br>Value: %{z:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        template=_template(theme),
        yaxis=dict(autorange="reversed"),
        height=max(360, 56 * len(class_labels) + 180),
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return apply_plotly_theme(fig, theme)


def plot_roc_curves(roc_curves: List[CurveEntry], overall_auc: Optional[float], theme: str = "dark") -> go.Figure:
    """Plot binary or multiclass One-vs-Rest ROC curves."""
    fig = go.Figure()
    for entry in roc_curves:
        fig.add_trace(
            go.Scatter(
                x=entry.x,
                y=entry.y,
                mode="lines",
                name=f"{entry.label} (AUC = {entry.score:.3f})",
                line=dict(width=2.4),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline (AUC = 0.500)",
            line=dict(dash="dash", color="#94a3b8", width=1.5),
        )
    )
    suffix = f" (Macro AUC = {overall_auc:.3f})" if overall_auc is not None else ""
    fig.update_layout(
        title=f"ROC Curve{suffix}",
        template=_template(theme),
        xaxis_title="False Positive Rate (1 − Specificity)",
        yaxis_title="True Positive Rate (Recall)",
        height=400,
        margin=dict(l=20, r=20, t=50, b=30),
        legend=dict(orientation="h", yanchor="top", y=-0.2),
    )
    return apply_plotly_theme(fig, theme)


def plot_precision_recall_curves(pr_curves: List[CurveEntry], theme: str = "dark") -> go.Figure:
    """Plot binary or multiclass One-vs-Rest Precision-Recall curves."""
    fig = go.Figure()
    for entry in pr_curves:
        fig.add_trace(
            go.Scatter(
                x=entry.x,
                y=entry.y,
                mode="lines",
                name=f"{entry.label} (AP = {entry.score:.3f})",
                line=dict(width=2.4),
            )
        )
    fig.update_layout(
        title="Precision-Recall Curve",
        template=_template(theme),
        xaxis_title="Recall",
        yaxis_title="Precision",
        height=400,
        margin=dict(l=20, r=20, t=50, b=30),
        legend=dict(orientation="h", yanchor="top", y=-0.2),
    )
    return apply_plotly_theme(fig, theme)


def build_decision_boundary_figure(
    df: pd.DataFrame,
    selected_features: List[str],
    target_col: str,
    algorithm: str,
    params: Optional[Dict[str, Any]] = None,
    prep_config: Optional[PreprocessingConfig] = None,
    mode: str = "two_features",  # "two_features" | "pca"
    x_feature: Optional[str] = None,
    y_feature: Optional[str] = None,
    grid_resolution: int = 160,
    random_state: int = RANDOM_STATE,
    theme: str = "dark",
) -> Tuple[go.Figure, Dict[str, Any]]:
    """Train the chosen classifier in a 2D space and render decision regions + misclassified points.

    Modes:
    - ``two_features``: Uses exactly two original numeric features (honest 2D boundary).
    - ``pca``: Projects preprocessed features into PCA 2D space (clearly labeled as projection!).
    """
    if algorithm not in CLASSIFICATION_REGISTRY:
        raise ValueError(f"Unsupported classifier: '{algorithm}'.")
    meta = CLASSIFICATION_REGISTRY[algorithm]
    base_cfg = prep_config or PreprocessingConfig(random_state=random_state)

    work_df = df.dropna(subset=[target_col]).copy()
    if base_cfg.drop_duplicates:
        work_df = work_df.drop_duplicates(keep="first").reset_index(drop=True)
    if len(work_df) < 10:
        raise ValueError("At least 10 rows are required to visualize a decision boundary.")

    if infer_task_type(work_df[target_col]) == "regression":
        raise ValueError(
            f"Target column '{target_col}' appears to be continuous/regression. "
            "Decision boundary plots require a discrete classification target."
        )

    le = LabelEncoder()
    y_enc = le.fit_transform(work_df[target_col].astype(str))
    class_labels = [str(c) for c in le.classes_]
    n_classes = len(class_labels)
    if n_classes < 2:
        raise ValueError("Classification decision boundaries require at least 2 target classes.")

    # Use sensible scaling
    scaler = "minmax" if meta.requires_non_negative else ("standard" if (meta.needs_scaling or mode == "pca") else base_cfg.scaler)
    eff_cfg = PreprocessingConfig(
        drop_duplicates=False,
        num_imputer=base_cfg.num_imputer,
        cat_imputer=base_cfg.cat_imputer,
        bool_imputer=base_cfg.bool_imputer,
        scaler=scaler,
        encoder=base_cfg.encoder,
        test_size=base_cfg.test_size,
        random_state=random_state,
        stratify=base_cfg.stratify,
    )

    vc = pd.Series(y_enc).value_counts()
    n_test = int(np.ceil(len(work_df) * eff_cfg.test_size))
    stratify_arg = (
        y_enc
        if (eff_cfg.stratify and int(vc.min()) >= 2 and n_test >= n_classes and (len(work_df) - n_test) >= n_classes)
        else None
    )

    if mode == "two_features":
        if not x_feature or not y_feature or x_feature == y_feature:
            raise ValueError("Select two distinct numerical features for decision boundary plotting.")
        for col in (x_feature, y_feature):
            if col not in work_df.columns or detect_column_type(work_df[col]) != "numerical":
                raise ValueError(f"Feature '{col}' must be numerical for 2D decision boundary plotting.")
        X_raw = work_df[[x_feature, y_feature]].copy()
        X_tr_raw, X_te_raw, y_train, y_test = train_test_split(
            X_raw, y_enc, test_size=eff_cfg.test_size, random_state=random_state, stratify=stratify_arg
        )
        # Preprocess (impute + scale) strictly on X_train
        prep = build_preprocessor([x_feature, y_feature], [], [], eff_cfg)
        X_tr_2d = prep.fit_transform(X_tr_raw)
        X_te_2d = prep.transform(X_te_raw)
        x_label = f"{x_feature}" + (f" ({scaler})" if scaler != "none" else "")
        y_label = f"{y_feature}" + (f" ({scaler})" if scaler != "none" else "")
        title = f"{algorithm} — Decision Boundary ({x_feature} vs {y_feature})"
        explained_note = "Exact 2D feature space model trained on the two selected features."
    else:
        valid_cols = [c for c in selected_features if c in work_df.columns and c != target_col]
        if len(valid_cols) < 2:
            raise ValueError("PCA 2D projection requires at least 2 selected input features.")
        X_raw = work_df[valid_cols].copy()
        X_tr_raw, X_te_raw, y_train, y_test = train_test_split(
            X_raw, y_enc, test_size=eff_cfg.test_size, random_state=random_state, stratify=stratify_arg
        )
        num_c = [c for c in valid_cols if detect_column_type(X_tr_raw[c]) == "numerical"]
        bool_c = [c for c in valid_cols if detect_column_type(X_tr_raw[c]) == "boolean"]
        cat_c = [c for c in valid_cols if detect_column_type(X_tr_raw[c]) == "categorical"]
        if not (num_c or bool_c or cat_c):
            raise ValueError("No usable features remain for PCA 2D projection.")
        prep = build_preprocessor(num_c, cat_c, bool_c, eff_cfg)
        X_tr_proc = prep.fit_transform(X_tr_raw)
        X_te_proc = prep.transform(X_te_raw)
        if X_tr_proc.shape[1] < 2:
            raise ValueError("Need at least 2 transformed dimensions for PCA 2D projection.")
        pca = PCA(n_components=2, random_state=random_state)
        X_tr_2d = pca.fit_transform(X_tr_proc)
        X_te_2d = pca.transform(X_te_proc)
        # MultinomialNB requires non-negative features after PCA
        if meta.requires_non_negative:
            mins = X_tr_2d.min(axis=0)
            X_tr_2d = X_tr_2d - mins
            X_te_2d = np.clip(X_te_2d - mins, 0.0, None)
        ev = pca.explained_variance_ratio_ * 100.0
        x_label = f"PCA Component 1 ({ev[0]:.1f}% var)"
        y_label = f"PCA Component 2 ({ev[1]:.1f}% var)"
        title = f"{algorithm} — PCA 2D Projection Decision Boundary (NOT Full Feature Space)"
        explained_note = (
            f"PCA 2D projection retains {ev.sum():.1f}% of training variance "
            f"(PC1: {ev[0]:.1f}%, PC2: {ev[1]:.1f}%). This does NOT represent the complete original feature space."
        )

    min_train_cls = int(pd.Series(y_train).value_counts().min())
    eff_params = dict(params or {})
    if algorithm == "K-Nearest Neighbors":
        eff_params["n_neighbors"] = min(int(eff_params.get("n_neighbors", 5)), len(X_tr_2d))

    clf = build_classifier(algorithm, params=eff_params, random_state=random_state, min_class_count=min_train_cls)
    clf.fit(X_tr_2d, y_train)

    y_pred_te = clf.predict(X_te_2d)
    acc_2d = float((y_pred_te == y_test).mean())
    n_mis = int((y_pred_te != y_test).sum())

    # Build meshgrid
    all_2d = np.vstack([X_tr_2d, X_te_2d])
    x_min, x_max = float(all_2d[:, 0].min()), float(all_2d[:, 0].max())
    y_min, y_max = float(all_2d[:, 1].min()), float(all_2d[:, 1].max())
    x_pad = max((x_max - x_min) * 0.12, 0.5)
    y_pad = max((y_max - y_min) * 0.12, 0.5)

    x_low = max(0.0, x_min - x_pad) if meta.requires_non_negative else (x_min - x_pad)
    x_high = x_max + x_pad
    y_low = max(0.0, y_min - y_pad) if meta.requires_non_negative else (y_min - y_pad)
    y_high = y_max + y_pad

    res = max(60, min(220, int(grid_resolution)))
    x_axis_vals = np.linspace(x_low, x_high, res)
    y_axis_vals = np.linspace(y_low, y_high, res)
    xx, yy = np.meshgrid(x_axis_vals, y_axis_vals)
    grid_pts = np.c_[xx.ravel(), yy.ravel()]
    Z = clf.predict(grid_pts).reshape(xx.shape)

    # Distinct palette for up to 10 classes
    colors = ["#4f8cff", "#f97316", "#22c55e", "#e879f9", "#facc15", "#06b6d4", "#fb7185", "#a3e635", "#818cf8", "#fbbf24"]
    colorscale = []
    if n_classes == 1:
        colorscale = [[0.0, colors[0]], [1.0, colors[0]]]
    else:
        for i in range(n_classes):
            c = colors[i % len(colors)]
            colorscale.append([i / max(n_classes - 1, 1), c])

    fig = go.Figure()
    fig.add_trace(
        go.Contour(
            x=x_axis_vals,
            y=y_axis_vals,
            z=Z,
            showscale=False,
            opacity=0.28,
            colorscale=colorscale,
            contours=dict(coloring="fill", showlines=True),
            line=dict(color="rgba(15,23,42,0.35)" if theme == "light" else "rgba(255,255,255,0.45)", width=1.2),
            hoverinfo="skip",
        )
    )

    # Plot training & test points per class
    for idx, cls_name in enumerate(class_labels):
        c = colors[idx % len(colors)]
        tr_mask = y_train == idx
        if tr_mask.any():
            fig.add_trace(
                go.Scatter(
                    x=X_tr_2d[tr_mask, 0],
                    y=X_tr_2d[tr_mask, 1],
                    mode="markers",
                    name=f"{cls_name} (train)",
                    marker=dict(color=c, size=7, opacity=0.72, line=dict(width=0.6, color="#0f172a")),
                )
            )
        te_mask = (y_test == idx) & (y_pred_te == idx)
        if te_mask.any():
            fig.add_trace(
                go.Scatter(
                    x=X_te_2d[te_mask, 0],
                    y=X_te_2d[te_mask, 1],
                    mode="markers",
                    name=f"{cls_name} (test ok)",
                    marker=dict(color=c, size=9, symbol="diamond", line=dict(width=1.2, color="#0f172a" if theme == "light" else "#ffffff")),
                )
            )

    mis_mask = y_pred_te != y_test
    if mis_mask.any():
        fig.add_trace(
            go.Scatter(
                x=X_te_2d[mis_mask, 0],
                y=X_te_2d[mis_mask, 1],
                mode="markers",
                name=f"Misclassified ({n_mis})",
                marker=dict(color="#ef4444", size=12, symbol="x", line=dict(width=2, color="#ef4444")),
            )
        )

    fig.update_layout(
        title=title,
        template=_template(theme),
        xaxis_title=x_label,
        yaxis_title=y_label,
        height=520,
        margin=dict(l=20, r=20, t=55, b=30),
        legend=dict(orientation="h", yanchor="top", y=-0.16),
    )

    info = {
        "mode": mode,
        "accuracy_2d": round(acc_2d, 4),
        "misclassified": n_mis,
        "n_test": len(y_test),
        "note": explained_note,
    }
    return apply_plotly_theme(fig, theme), info
