"""Automatic Algorithm Recommendation Engine (Phase 7).

Inspects real dataset characteristics (size, feature types, missingness,
negative values, target type, class count, and imbalance ratio) and returns
a technically justified shortlist without ever claiming a universally best model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from core.feature_analyzer import analyze_dataset
from utils.constants import CLASS_IMBALANCE_RATIO_THRESHOLD
from utils.helpers import infer_task_type


@dataclass
class AlgorithmSuggestion:
    """Single recommended algorithm with transparent rationale and trade-offs."""

    algorithm: str
    suitability_score: int  # relative heuristic priority 1-100 (NOT predicted accuracy!)
    reason: str
    limitations: str
    scaling_needed: str


@dataclass
class RecommendationReport:
    """Full dataset diagnostics and shortlisted algorithm recommendations."""

    task_type: str
    n_rows: int
    n_features: int
    n_numeric: int
    n_categorical: int
    n_boolean: int
    missing_pct: float
    n_classes: Optional[int]
    imbalance_ratio: Optional[float]
    has_negatives: bool
    suggestions: List[AlgorithmSuggestion]
    general_notes: List[str] = field(default_factory=list)


def recommend_algorithms(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    task_override: Optional[str] = None,
) -> RecommendationReport:
    """Analyze dataset characteristics and return a ranked shortlist of suitable algorithms."""
    if df is None or df.empty:
        raise ValueError("Cannot generate recommendations for an empty dataset.")

    profile = analyze_dataset(df, target_col=target_col)
    n_rows = profile.n_rows
    feature_cols = [c for c in df.columns if c != target_col]
    n_features = len(feature_cols)

    n_num = len([c for c in profile.numerical_cols if c != target_col])
    n_cat = len([c for c in profile.categorical_cols if c != target_col])
    n_bool = len([c for c in profile.boolean_cols if c != target_col])
    missing_pct = profile.total_missing_pct

    num_non_target = [c for c in profile.numerical_cols if c != target_col]
    has_negatives = False
    if num_non_target:
        vals = df[num_non_target].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        if np.isfinite(vals).any() and float(np.nanmin(vals)) < 0:
            has_negatives = True

    # Determine task
    if task_override in ("classification", "regression", "clustering"):
        task = task_override
    elif target_col and target_col in df.columns:
        inferred = infer_task_type(df[target_col])
        task = inferred if inferred in ("classification", "regression") else "classification"
    else:
        task = "clustering"

    n_classes: Optional[int] = None
    imbalance_ratio: Optional[float] = None
    notes: List[str] = []

    if task == "classification" and target_col and target_col in df.columns:
        vc = df[target_col].dropna().astype(str).value_counts()
        n_classes = int(len(vc))
        if len(vc) >= 2:
            imbalance_ratio = round(float(vc.iloc[0]) / max(int(vc.iloc[-1]), 1), 2)
            if imbalance_ratio >= CLASS_IMBALANCE_RATIO_THRESHOLD:
                notes.append(
                    f"Class imbalance detected ({imbalance_ratio:.2f}:1). Prefer stratified splitting and evaluate with F1/ROC-AUC rather than accuracy alone."
                )

    if missing_pct > 0:
        notes.append(f"Dataset contains {missing_pct:.2f}% missing cells — apply training-only imputation inside the preprocessing pipeline.")
    if n_cat > 0:
        notes.append(f"Contains {n_cat} categorical feature(s) — use OneHotEncoder or OrdinalEncoder inside ColumnTransformer.")
    if profile.constant_cols or profile.potential_id_cols:
        notes.append("Exclude detected constant or ID-like columns before training to reduce noise and overfitting.")

    suggestions: List[AlgorithmSuggestion] = []

    if task == "classification":
        # Random Forest
        rf_score = 92 if n_rows >= 50 else 80
        suggestions.append(
            AlgorithmSuggestion(
                algorithm="Random Forest",
                suitability_score=rf_score,
                reason="Strong general-purpose baseline for tabular classification; handles mixed numerical/categorical features, nonlinear interactions, and outliers without scaling.",
                limitations="Less interpretable than a single tree; larger memory footprint; impurity importance can favor high-cardinality features.",
                scaling_needed="Not required",
            )
        )
        # Logistic Regression
        lr_score = 88 if n_features >= 5 or n_rows < 200 else 82
        suggestions.append(
            AlgorithmSuggestion(
                algorithm="Logistic Regression",
                suitability_score=lr_score,
                reason="Fast, interpretable linear baseline with calibrated probabilities; ideal when feature count is large relative to row count.",
                limitations="Assumes linear log-odds boundaries; sensitive to unscaled features and multicollinearity.",
                scaling_needed="StandardScaler recommended",
            )
        )
        # Gradient Boosting
        if n_rows >= 80:
            suggestions.append(
                AlgorithmSuggestion(
                    algorithm="Gradient Boosting",
                    suitability_score=90,
                    reason="Often achieves high accuracy on structured tabular datasets by sequentially correcting residual errors.",
                    limitations="Slower sequential training; sensitive to overfitting if learning_rate or max_depth are set too high.",
                    scaling_needed="Not required",
                )
            )
        # SVM
        if n_rows <= 2500:
            suggestions.append(
                AlgorithmSuggestion(
                    algorithm="Support Vector Machine",
                    suitability_score=83 if n_cat == 0 else 74,
                    reason="Effective on small-to-medium datasets with clear margins or high feature-to-sample ratios (RBF kernel).",
                    limitations="Scales poorly beyond a few thousand rows; requires careful scaling and C/gamma tuning.",
                    scaling_needed="StandardScaler required",
                )
            )
        # KNN
        if n_rows <= 2000 and n_features <= 25:
            suggestions.append(
                AlgorithmSuggestion(
                    algorithm="K-Nearest Neighbors",
                    suitability_score=76 if n_num > n_cat else 65,
                    reason="Simple non-parametric baseline capturing local similarity when dimensionality is modest.",
                    limitations="Suffers from curse of dimensionality, noisy irrelevant features, and slow inference on large datasets.",
                    scaling_needed="StandardScaler required",
                )
            )
        # Gaussian NB
        if n_num > 0 and n_rows < 500:
            suggestions.append(
                AlgorithmSuggestion(
                    algorithm="Gaussian Naive Bayes",
                    suitability_score=75,
                    reason="Extremely fast probabilistic baseline that performs surprisingly well on small continuous datasets.",
                    limitations="Assumes feature independence and Gaussian class distributions.",
                    scaling_needed="Not required",
                )
            )
        # Multinomial NB only when non-negative
        if not has_negatives:
            suggestions.append(
                AlgorithmSuggestion(
                    algorithm="Multinomial Naive Bayes",
                    suitability_score=68,
                    reason="All numerical features appear non-negative, making MultinomialNB technically valid for frequency-like data.",
                    limitations="Best suited for count/TF-IDF data rather than arbitrary continuous measurements.",
                    scaling_needed="Must stay non-negative (or MinMaxScaler)",
                )
            )
        else:
            notes.append("Multinomial Naive Bayes was not prioritized because negative values exist (requires non-negative inputs or MinMaxScaler).")

    elif task == "regression":
        suggestions.append(
            AlgorithmSuggestion(
                algorithm="Ridge Regression",
                suitability_score=88,
                reason="Stable, fast L2-regularized linear baseline that handles multicollinearity better than unregularized OLS.",
                limitations="Cannot capture nonlinear feature interactions without polynomial expansion.",
                scaling_needed="StandardScaler required",
            )
        )
        suggestions.append(
            AlgorithmSuggestion(
                algorithm="Random Forest Regressor",
                suitability_score=91,
                reason="Versatile nonlinear tabular regressor robust to outliers and mixed feature types without scaling.",
                limitations="Cannot extrapolate trends beyond the minimum/maximum target values seen during training.",
                scaling_needed="Not required",
            )
        )
        if n_rows >= 80:
            suggestions.append(
                AlgorithmSuggestion(
                    algorithm="Gradient Boosting Regressor",
                    suitability_score=90,
                    reason="Captures complex nonlinear patterns on structured regression data via sequential boosting.",
                    limitations="Requires tuning learning_rate/max_depth to avoid overfitting noisy targets.",
                    scaling_needed="Not required",
                )
            )
        if n_features >= 8:
            suggestions.append(
                AlgorithmSuggestion(
                    algorithm="ElasticNet",
                    suitability_score=82,
                    reason="Combines L1 sparsity and L2 stability — helpful when multiple features may be redundant or correlated.",
                    limitations="Assumes additive linearity and adds two regularization hyperparameters.",
                    scaling_needed="StandardScaler required",
                )
            )
        if n_rows <= 2000:
            suggestions.append(
                AlgorithmSuggestion(
                    algorithm="SVR",
                    suitability_score=77,
                    reason="Effective smooth nonlinear kernel regressor on small-to-medium scaled datasets.",
                    limitations="Slow on large datasets and sensitive to C/epsilon choices.",
                    scaling_needed="StandardScaler required",
                )
            )
        if n_features <= 5 and n_rows >= 30:
            suggestions.append(
                AlgorithmSuggestion(
                    algorithm="Polynomial Regression",
                    suitability_score=74,
                    reason="Low feature count allows safe degree-2 polynomial terms to capture smooth curves.",
                    limitations="High degrees overfit quickly and extrapolate poorly.",
                    scaling_needed="StandardScaler required",
                )
            )
    else:  # clustering
        suggestions.append(
            AlgorithmSuggestion(
                algorithm="K-Means",
                suitability_score=88,
                reason="Fast, scalable centroid-based baseline for exploring spherical clusters across scaled features (pair with Elbow/Silhouette).",
                limitations="Assumes roughly spherical, equal-variance clusters and requires choosing k upfront.",
                scaling_needed="StandardScaler required",
            )
        )
        suggestions.append(
            AlgorithmSuggestion(
                algorithm="DBSCAN",
                suitability_score=84,
                reason="Discovers arbitrary non-convex cluster shapes and flags sparse outliers as noise (-1) without pre-specifying k.",
                limitations="Sensitive to eps/min_samples and struggles when clusters have very different densities.",
                scaling_needed="StandardScaler required",
            )
        )
        if n_rows <= 1000:
            suggestions.append(
                AlgorithmSuggestion(
                    algorithm="Hierarchical Clustering",
                    suitability_score=80,
                    reason="Produces an interpretable dendrogram revealing nested cluster relationships and natural cut heights.",
                    limitations="Higher memory/compute cost on large datasets (subsampled above 150 rows for readability).",
                    scaling_needed="StandardScaler required",
                )
            )

    suggestions.sort(key=lambda s: s.suitability_score, reverse=True)
    notes.append(
        "These suggestions are heuristic starting points — no algorithm is universally best. Always benchmark multiple candidates on identical splits."
    )

    return RecommendationReport(
        task_type=task,
        n_rows=n_rows,
        n_features=n_features,
        n_numeric=n_num,
        n_categorical=n_cat,
        n_boolean=n_bool,
        missing_pct=missing_pct,
        n_classes=n_classes,
        imbalance_ratio=imbalance_ratio,
        has_negatives=has_negatives,
        suggestions=suggestions,
        general_notes=notes,
    )
