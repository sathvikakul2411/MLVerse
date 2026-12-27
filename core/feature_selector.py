"""Phase 3 Feature Intelligence Engine:
- Algorithm-specific feature recommendations with technical rationale
- Leakage-free Filter, Wrapper, and Embedded feature selection methods
- Accurate mapping from transformed feature names back to original columns
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import (
    RFE,
    RFECV,
    SelectFromModel,
    SelectKBest,
    VarianceThreshold,
    chi2,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from core.feature_analyzer import ColumnProfile, DatasetProfile, analyze_dataset, detect_column_type
from core.preprocessing import PreprocessingConfig, build_preprocessor
from utils.constants import RANDOM_STATE
from utils.helpers import infer_task_type


SelectionMethod = Literal[
    "variance_threshold",
    "correlation",
    "mutual_info",
    "anova_f",
    "chi2",
    "rfe",
    "rfecv",
    "l1_selection",
    "tree_selection",
]

SUPPORTED_ALGORITHMS: Dict[str, List[str]] = {
    "classification": [
        "Random Forest",
        "Logistic Regression",
        "KNN",
        "SVM",
        "Decision Tree",
        "Gaussian Naive Bayes",
        "Multinomial Naive Bayes",
    ],
    "regression": [
        "Random Forest Regressor",
        "Linear Regression",
        "Ridge Regression",
        "Lasso Regression",
        "KNN Regressor",
        "SVR",
        "Decision Tree Regressor",
    ],
}

ALGORITHM_GUIDANCE: Dict[str, Dict[str, Any]] = {
    "Random Forest": {
        "task": "classification",
        "needs_scaling": False,
        "sensitive_to_noise": False,
        "sensitive_to_collinearity": False,
        "requires_non_negative": False,
        "importance_type": "Impurity-based (Gini) + optional Permutation",
        "summary": (
            "Captures nonlinear relationships and feature interactions naturally. Generally does not require "
            "feature scaling and is robust to outliers, though impurity importance can favor high-cardinality features."
        ),
        "recommended_scaler": "none",
    },
    "Logistic Regression": {
        "task": "classification",
        "needs_scaling": True,
        "sensitive_to_noise": True,
        "sensitive_to_collinearity": True,
        "requires_non_negative": False,
        "importance_type": "Linear Coefficients (|coef_|)",
        "summary": (
            "Benefits strongly from feature scaling and proper categorical encoding. Sensitive to multicollinearity "
            "among numerical features; L1/L2 regularization helps stabilize correlated coefficients."
        ),
        "recommended_scaler": "standard",
    },
    "KNN": {
        "task": "classification",
        "needs_scaling": True,
        "sensitive_to_noise": True,
        "sensitive_to_collinearity": False,
        "requires_non_negative": False,
        "importance_type": "Permutation Importance (held-out test set)",
        "summary": (
            "Distance-based learner highly sensitive to feature scaling and irrelevant/high-dimensional features. "
            "Pruning noisy columns directly improves Euclidean/Manhattan neighbor quality."
        ),
        "recommended_scaler": "standard",
    },
    "SVM": {
        "task": "classification",
        "needs_scaling": True,
        "sensitive_to_noise": True,
        "sensitive_to_collinearity": False,
        "requires_non_negative": False,
        "importance_type": "Permutation Importance (held-out test set)",
        "summary": (
            "Kernel margins depend heavily on feature scaling and representation. Scaling numerical features "
            "and avoiding bloated high-cardinality encodings improves margin separation and speed."
        ),
        "recommended_scaler": "standard",
    },
    "Decision Tree": {
        "task": "classification",
        "needs_scaling": False,
        "sensitive_to_noise": True,
        "sensitive_to_collinearity": False,
        "requires_non_negative": False,
        "importance_type": "Impurity-based (Gini) + optional Permutation",
        "summary": (
            "Scale-invariant and interpretable, capturing nonlinear splits. Single trees overfit easily on "
            "ID-like, high-cardinality, or noisy features unless pruned."
        ),
        "recommended_scaler": "none",
    },
    "Gaussian Naive Bayes": {
        "task": "classification",
        "needs_scaling": False,
        "sensitive_to_noise": True,
        "sensitive_to_collinearity": True,
        "requires_non_negative": False,
        "importance_type": "Permutation Importance (held-out test set)",
        "summary": (
            "Assumes conditionally independent continuous features following Gaussian distributions within each class. "
            "Strongly correlated features double-count evidence."
        ),
        "recommended_scaler": "none",
    },
    "Multinomial Naive Bayes": {
        "task": "classification",
        "needs_scaling": False,
        "sensitive_to_noise": True,
        "sensitive_to_collinearity": True,
        "requires_non_negative": True,
        "importance_type": "Permutation Importance (held-out test set)",
        "summary": (
            "Requires strictly NON-NEGATIVE feature values (e.g., counts, frequencies, or MinMax-scaled values). "
            "Negative inputs will fail or require exclusion/rescaling."
        ),
        "recommended_scaler": "minmax",
    },
    "Random Forest Regressor": {
        "task": "regression",
        "needs_scaling": False,
        "sensitive_to_noise": False,
        "sensitive_to_collinearity": False,
        "requires_non_negative": False,
        "importance_type": "Impurity-based (MSE reduction) + optional Permutation",
        "summary": (
            "Captures nonlinear regression patterns and interactions without scaling. "
            "Can be biased toward high-cardinality features in impurity-based rankings."
        ),
        "recommended_scaler": "none",
    },
    "Linear Regression": {
        "task": "regression",
        "needs_scaling": True,
        "sensitive_to_noise": True,
        "sensitive_to_collinearity": True,
        "requires_non_negative": False,
        "importance_type": "Linear Coefficients (|coef_|)",
        "summary": (
            "Assumes additive linear relationships. Sensitive to multicollinearity, outliers, and unscaled features "
            "when comparing coefficient magnitudes."
        ),
        "recommended_scaler": "standard",
    },
    "Ridge Regression": {
        "task": "regression",
        "needs_scaling": True,
        "sensitive_to_noise": True,
        "sensitive_to_collinearity": False,
        "requires_non_negative": False,
        "importance_type": "Linear Coefficients (|coef_|)",
        "summary": (
            "L2-regularized linear model requiring feature scaling so penalties apply fairly. "
            "Handles multicollinearity much better than unregularized Linear Regression."
        ),
        "recommended_scaler": "standard",
    },
    "Lasso Regression": {
        "task": "regression",
        "needs_scaling": True,
        "sensitive_to_noise": True,
        "sensitive_to_collinearity": True,
        "requires_non_negative": False,
        "importance_type": "Sparse Linear Coefficients (|coef_|)",
        "summary": (
            "L1-regularized linear model that shrinks weak feature coefficients to exact zero. "
            "Requires scaling; with highly correlated features, it often picks one arbitrarily."
        ),
        "recommended_scaler": "standard",
    },
    "KNN Regressor": {
        "task": "regression",
        "needs_scaling": True,
        "sensitive_to_noise": True,
        "sensitive_to_collinearity": False,
        "requires_non_negative": False,
        "importance_type": "Permutation Importance (held-out test set)",
        "summary": (
            "Predicts by averaging nearby training targets. Requires feature scaling and benefits strongly from "
            "removing irrelevant or high-dimensional features."
        ),
        "recommended_scaler": "standard",
    },
    "SVR": {
        "task": "regression",
        "needs_scaling": True,
        "sensitive_to_noise": True,
        "sensitive_to_collinearity": False,
        "requires_non_negative": False,
        "importance_type": "Permutation Importance (held-out test set)",
        "summary": (
            "Support Vector Regression relies on kernel distances and strongly requires numerical scaling. "
            "Trimming irrelevant columns helps prevent over-smoothing and speeds up training."
        ),
        "recommended_scaler": "standard",
    },
    "Decision Tree Regressor": {
        "task": "regression",
        "needs_scaling": False,
        "sensitive_to_noise": True,
        "sensitive_to_collinearity": False,
        "requires_non_negative": False,
        "importance_type": "Impurity-based (MSE reduction) + optional Permutation",
        "summary": (
            "Scale-invariant nonlinear regressor prone to overfitting on noisy, constant, or ID-like columns."
        ),
        "recommended_scaler": "none",
    },
}


@dataclass
class FeatureRecommendation:
    """Algorithm-specific recommendation for one input column."""

    feature: str
    detected_type: str
    missing_pct: float
    unique_count: int
    target_relationship: str
    status: Literal["Recommended", "Neutral", "Excluded"]
    reason: str


@dataclass
class AlgorithmFeatureReport:
    """Full algorithm-specific feature intelligence summary."""

    algorithm: str
    task_type: str
    summary: str
    recommended_scaler: str
    importance_type: str
    recommendations: List[FeatureRecommendation]
    recommended_features: List[str]
    neutral_features: List[str]
    excluded_features: List[str]
    collinear_pairs: List[Tuple[str, str, float]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "Feature": r.feature,
                    "Type": r.detected_type.title(),
                    "Missing %": r.missing_pct,
                    "Unique": r.unique_count,
                    "Target Relationship": r.target_relationship,
                    "Recommendation": r.status,
                    "Why": r.reason,
                }
                for r in self.recommendations
            ]
        )


def map_transformed_to_original(transformed_name: str, original_cols: List[str]) -> str:
    """Map a ColumnTransformer output feature name back to its original dataset column.

    Handles ``num__``, ``cat__``, ``bool__`` prefixes and OneHotEncoder suffixes
    (e.g. ``cat__membership_tier_Gold`` -> ``membership_tier``) using longest-prefix matching.
    """
    name = str(transformed_name)
    for prefix in ("num__", "cat__", "bool__"):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break

    if name in original_cols:
        return name

    # Sort longest first so 'income_band' matches before 'income'
    for col in sorted(original_cols, key=len, reverse=True):
        if name.startswith(f"{col}_"):
            return col

    return name


def _find_collinear_pairs(
    df: pd.DataFrame,
    numeric_cols: List[str],
    threshold: float = 0.85,
) -> List[Tuple[str, str, float]]:
    """Find strongly correlated pairs among numerical features."""
    valid = [c for c in numeric_cols if c in df.columns and df[c].nunique(dropna=True) > 1]
    if len(valid) < 2:
        return []
    corr = df[valid].apply(pd.to_numeric, errors="coerce").corr().abs()
    pairs: List[Tuple[str, str, float]] = []
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            val = float(corr.iloc[i, j])
            if np.isfinite(val) and val >= threshold:
                pairs.append((valid[i], valid[j], round(val, 3)))
    return sorted(pairs, key=lambda t: t[2], reverse=True)


def recommend_features_for_algorithm(
    df: pd.DataFrame,
    profile: Optional[DatasetProfile],
    algorithm: str,
    target_col: Optional[str] = None,
) -> AlgorithmFeatureReport:
    """Generate technically justified Recommended / Neutral / Excluded decisions."""
    if algorithm not in ALGORITHM_GUIDANCE:
        raise ValueError(f"Unsupported algorithm for feature recommendations: '{algorithm}'.")

    guidance = ALGORITHM_GUIDANCE[algorithm]
    if profile is None:
        profile = analyze_dataset(df, target_col=target_col)

    effective_target = target_col if (target_col and target_col in df.columns) else profile.target_col
    task_type = guidance["task"]
    warnings: List[str] = []

    if effective_target and infer_task_type(df[effective_target]) not in (task_type, "unknown"):
        warnings.append(
            f"Selected algorithm '{algorithm}' is for {task_type}, but target '{effective_target}' looks like "
            f"{infer_task_type(df[effective_target])}."
        )

    num_non_target = [c for c in profile.numerical_cols if c != effective_target]
    collinear_pairs = _find_collinear_pairs(df, num_non_target, threshold=0.85)
    collinear_cols = set()
    collinear_partner: Dict[str, Tuple[str, float]] = {}
    for a, b, val in collinear_pairs:
        # Keep the first alphabetically unless one has stronger missing rate
        a_miss = float(df[a].isna().mean())
        b_miss = float(df[b].isna().mean())
        drop_c, keep_c = (b, a) if b_miss >= a_miss else (a, b)
        collinear_cols.add(drop_c)
        collinear_partner[drop_c] = (keep_c, val)

    recommendations: List[FeatureRecommendation] = []
    rec_list: List[str] = []
    neu_list: List[str] = []
    exc_list: List[str] = []

    for cp in profile.column_profiles:
        if cp.name == effective_target:
            continue

        reasons: List[str] = []
        status: Literal["Recommended", "Neutral", "Excluded"] = "Recommended"

        # 1. Universal structural exclusions
        if cp.detected_type == "empty":
            status = "Excluded"
            reasons.append("Column is completely empty (100% missing) and carries no signal.")
        elif cp.is_constant:
            status = "Excluded"
            reasons.append("Constant column (zero variance) cannot distinguish targets for any algorithm.")
        elif cp.is_duplicate_of is not None:
            status = "Excluded"
            reasons.append(f"Exact duplicate of '{cp.is_duplicate_of}'; adds redundancy with zero new information.")
        elif cp.is_potential_id:
            status = "Excluded"
            reasons.append(f"Likely identifier column ({cp.unique_count} unique values); encourages memorization/overfitting.")
        elif cp.detected_type == "datetime":
            status = "Excluded"
            reasons.append("Raw datetime string requires engineered components (year/month/elapsed days) before modeling.")

        # 2. Algorithm-specific checks (only if not already Excluded)
        if status != "Excluded":
            # MultinomialNB non-negativity requirement
            if guidance["requires_non_negative"] and cp.detected_type == "numerical":
                s_num = pd.to_numeric(df[cp.name], errors="coerce").dropna()
                if not s_num.empty and float(s_num.min()) < 0:
                    status = "Excluded"
                    reasons.append(
                        f"Contains negative values (min={float(s_num.min()):.2f}). "
                        f"{algorithm} requires non-negative inputs (exclude or apply MinMaxScaler)."
                    )

            # High missing values
            if status != "Excluded" and cp.missing_pct >= 40:
                status = "Neutral"
                reasons.append(f"High missing rate ({cp.missing_pct:.1f}%); impute carefully or verify signal before keeping.")
            elif status != "Excluded" and cp.missing_pct > 0:
                reasons.append(f"{cp.missing_pct:.1f}% missing — requires training-only imputation.")

            # High-cardinality categoricals
            if status != "Excluded" and cp.is_high_cardinality:
                if guidance["sensitive_to_noise"] or guidance["needs_scaling"]:
                    status = "Neutral"
                    reasons.append(
                        f"High-cardinality categorical ({cp.unique_count} unique values); "
                        "OneHotEncoding can explode dimensions and hurt distance/linear generalization."
                    )
                else:
                    status = "Neutral"
                    reasons.append(
                        f"High-cardinality categorical ({cp.unique_count} unique values); "
                        "tree impurity importance may over-weight it."
                    )

            # Multicollinearity
            if status != "Excluded" and cp.name in collinear_cols:
                partner, r_val = collinear_partner[cp.name]
                if guidance["sensitive_to_collinearity"]:
                    status = "Neutral"
                    reasons.append(
                        f"Strongly correlated with '{partner}' (|r|={r_val:.2f}). "
                        f"{algorithm} can be distorted by multicollinearity; consider keeping one."
                    )
                else:
                    reasons.append(
                        f"Correlated with '{partner}' (|r|={r_val:.2f}); {algorithm} tolerates this, "
                        "though importance scores may split across both features."
                    )

            # Potential leakage warning
            if status != "Excluded" and cp.is_potential_leakage:
                status = "Neutral"
                reasons.append(
                    "Suspiciously strong link or name match to target — verify no future/target leakage before keeping."
                )

            # Scaling / noise positive guidance
            if status == "Recommended":
                if guidance["needs_scaling"] and cp.detected_type == "numerical":
                    reasons.append(f"Useful numerical feature; apply {guidance['recommended_scaler']} scaling for {algorithm}.")
                elif not guidance["needs_scaling"] and cp.detected_type == "numerical":
                    reasons.append(f"Informative numerical feature; {algorithm} does not require scaling.")
                elif cp.detected_type == "boolean":
                    reasons.append("Clean binary flag compatible with encoding/imputation.")
                elif cp.detected_type == "categorical":
                    reasons.append(f"Manageable categorical ({cp.unique_count} levels); encode via OneHot/Ordinal.")

            if not reasons:
                reasons.append(f"Eligible {cp.detected_type} feature with no detected issues for {algorithm}.")

        if status == "Recommended":
            rec_list.append(cp.name)
        elif status == "Neutral":
            neu_list.append(cp.name)
        else:
            exc_list.append(cp.name)

        recommendations.append(
            FeatureRecommendation(
                feature=cp.name,
                detected_type=cp.detected_type,
                missing_pct=cp.missing_pct,
                unique_count=cp.unique_count,
                target_relationship=cp.target_relationship,
                status=status,
                reason=" ".join(reasons),
            )
        )

    if collinear_pairs and guidance["sensitive_to_collinearity"]:
        warnings.append(
            f"Detected {len(collinear_pairs)} strongly correlated numerical pair(s) (|r| ≥ 0.85). "
            f"{algorithm} is sensitive to multicollinearity."
        )

    if guidance["requires_non_negative"] and any(
        r.status == "Excluded" and "negative" in r.reason.lower() for r in recommendations
    ):
        warnings.append(
            f"{algorithm} requires strictly non-negative features. Negative columns were flagged as Excluded."
        )

    return AlgorithmFeatureReport(
        algorithm=algorithm,
        task_type=task_type,
        summary=guidance["summary"],
        recommended_scaler=guidance["recommended_scaler"],
        importance_type=guidance["importance_type"],
        recommendations=recommendations,
        recommended_features=rec_list,
        neutral_features=neu_list,
        excluded_features=exc_list,
        collinear_pairs=collinear_pairs,
        warnings=warnings,
    )


@dataclass
class FeatureSelectionResult:
    """Output of a leakage-free automatic feature selection method."""

    method: str
    method_family: str  # "Filter" | "Wrapper" | "Embedded"
    task_type: str
    selected_original_features: List[str]
    dropped_original_features: List[str]
    transformed_scores_df: pd.DataFrame
    original_summary_df: pd.DataFrame
    explanation: str
    cv_scores: Optional[List[float]] = None
    warnings: List[str] = field(default_factory=list)


def _prepare_train_split(
    df: pd.DataFrame,
    selected_features: List[str],
    target_col: Optional[str],
    prep_config: PreprocessingConfig,
) -> Tuple[pd.DataFrame, Optional[pd.Series], List[str], List[str], List[str], List[str], str, List[str]]:
    """Split cleanly and classify column types strictly using X_train (no leakage)."""
    warnings: List[str] = []
    valid_features = [c for c in selected_features if c in df.columns and c != target_col]
    if not valid_features:
        raise ValueError("Select at least one non-target input feature.")

    work_df = df.copy()
    if prep_config.drop_duplicates:
        work_df = work_df.drop_duplicates(keep="first").reset_index(drop=True)

    task_type = "unsupervised"
    y = None
    if target_col is not None:
        if target_col not in work_df.columns:
            raise ValueError(f"Target column '{target_col}' not found.")
        n_miss_t = int(work_df[target_col].isna().sum())
        if n_miss_t > 0:
            work_df = work_df.dropna(subset=[target_col]).reset_index(drop=True)
            warnings.append(f"Dropped {n_miss_t} row(s) with missing target values before splitting.")
        y = work_df[target_col].copy()
        task_type = infer_task_type(y)

    if len(work_df) < 6:
        raise ValueError("At least 6 usable rows are required for feature selection.")

    X = work_df[valid_features].copy()

    stratify_arg = None
    if prep_config.stratify and y is not None and task_type == "classification":
        vc = y.value_counts(dropna=True)
        n_test_est = int(np.ceil(len(work_df) * prep_config.test_size))
        if len(vc) >= 2 and int(vc.min()) >= 2 and n_test_est >= len(vc) and (len(work_df) - n_test_est) >= len(vc):
            stratify_arg = y

    if y is not None:
        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=prep_config.test_size, random_state=prep_config.random_state, stratify=stratify_arg
        )
    else:
        X_train, _ = train_test_split(X, test_size=prep_config.test_size, random_state=prep_config.random_state)
        y_train = None

    num_cols, cat_cols, bool_cols, skipped_cols = [], [], [], []
    for col in valid_features:
        ct = detect_column_type(X_train[col])
        if ct == "numerical":
            num_cols.append(col)
        elif ct == "boolean":
            bool_cols.append(col)
        elif ct == "categorical":
            cat_cols.append(col)
        else:
            skipped_cols.append(col)
            warnings.append(f"Skipped '{col}' ({ct}) during feature selection.")

    if not (num_cols or cat_cols or bool_cols):
        raise ValueError("No usable numerical, boolean, or categorical features remain.")

    return X_train, y_train, num_cols, cat_cols, bool_cols, skipped_cols, task_type, warnings


def run_feature_selection(
    df: pd.DataFrame,
    selected_features: List[str],
    target_col: Optional[str],
    method: SelectionMethod,
    prep_config: Optional[PreprocessingConfig] = None,
    variance_threshold: float = 0.0,
    corr_threshold: float = 0.85,
    top_k: int = 5,
    random_state: int = RANDOM_STATE,
) -> FeatureSelectionResult:
    """Execute a leakage-free Filter, Wrapper, or Embedded selection method inside a Pipeline."""
    cfg = prep_config or PreprocessingConfig(random_state=random_state)
    X_train, y_train, num_cols, cat_cols, bool_cols, skipped_cols, task_type, warnings = _prepare_train_split(
        df, selected_features, target_col, cfg
    )
    active_orig_cols = num_cols + bool_cols + cat_cols

    # Supervised methods require a target column
    if method != "variance_threshold" and (target_col is None or y_train is None or task_type == "unknown"):
        raise ValueError(f"Method '{method}' is supervised and requires a valid target column.")

    # Chi-square strictly requires classification target and non-negative inputs
    if method == "chi2":
        if task_type != "classification":
            raise ValueError(
                "Chi-Square (chi2) requires a classification (discrete) target. "
                "For regression targets, use Mutual Information or ANOVA F-test (f_regression)."
            )
        # Ensure scaler does not introduce negative numbers for chi2!
        raw_num_check = X_train[num_cols].apply(pd.to_numeric, errors="coerce") if num_cols else pd.DataFrame()
        if not raw_num_check.empty and float(np.nanmin(raw_num_check.to_numpy(dtype=float))) < 0:
            raise ValueError(
                "Chi-Square (chi2) assumption violated: negative values detected in numerical feature(s). "
                "Exclude negative columns, apply MinMaxScaler, or use ANOVA F-test / Mutual Information instead."
            )
        cfg = PreprocessingConfig(
            drop_duplicates=cfg.drop_duplicates,
            num_imputer=cfg.num_imputer,
            num_constant_value=max(0.0, cfg.num_constant_value),
            cat_imputer=cfg.cat_imputer,
            cat_constant_value=cfg.cat_constant_value,
            bool_imputer=cfg.bool_imputer,
            bool_constant_value=max(0, cfg.bool_constant_value),
            scaler="none",  # preserve non-negative scale for chi2
            encoder="onehot",
            test_size=cfg.test_size,
            random_state=cfg.random_state,
            stratify=cfg.stratify,
        )

    # Encode correlation pruning separately (numeric collinearity + target correlation)
    if method == "correlation":
        if not num_cols:
            raise ValueError("Correlation selection requires at least one numerical feature.")
        num_df = X_train[num_cols].apply(pd.to_numeric, errors="coerce")
        num_df = num_df.fillna(num_df.median(numeric_only=True))
        # Drop constant numeric cols first
        varying = [c for c in num_cols if num_df[c].nunique() > 1]
        if not varying:
            raise ValueError("All numerical columns are constant in the training split.")
        corr_matrix = num_df[varying].corr().abs()
        upper_drop: set[str] = set()
        for i in range(len(varying)):
            for j in range(i + 1, len(varying)):
                if float(corr_matrix.iloc[i, j]) >= corr_threshold:
                    upper_drop.add(varying[j])

        # Compute target relevance score on training split
        scores_map: Dict[str, float] = {}
        for col in varying:
            if task_type == "regression":
                t_num = pd.to_numeric(y_train, errors="coerce")
                c_val = float(num_df[col].corr(t_num))
                scores_map[col] = abs(c_val) if np.isfinite(c_val) else 0.0
            else:
                # Eta-squared on training split
                vals = num_df[col]
                overall = float(vals.mean())
                total_ss = float(((vals - overall) ** 2).sum())
                if total_ss == 0:
                    scores_map[col] = 0.0
                else:
                    temp = pd.DataFrame({"f": vals, "y": y_train.astype(str)})
                    bet_ss = sum(len(g) * (float(g["f"].mean()) - overall) ** 2 for _, g in temp.groupby("y"))
                    scores_map[col] = float(max(0.0, min(1.0, bet_ss / total_ss)))

        selected_orig = [c for c in varying if c not in upper_drop]
        # Keep non-numeric cols marked clearly as not evaluated by Pearson correlation
        dropped_orig = [c for c in varying if c in upper_drop] + [c for c in active_orig_cols if c not in varying]
        t_rows = [
            {
                "Transformed Feature": c,
                "Original Feature": c,
                "Score": round(scores_map[c], 4),
                "Selected": c not in upper_drop,
                "Note": f"Dropped: |r| ≥ {corr_threshold:.2f} with another feature" if c in upper_drop else "Kept",
            }
            for c in varying
        ]
        t_df = pd.DataFrame(t_rows).sort_values("Score", ascending=False).reset_index(drop=True)
        o_df = t_df.rename(columns={"Score": "Target Assoc. Score"})[["Original Feature", "Target Assoc. Score", "Selected", "Note"]]
        return FeatureSelectionResult(
            method="Correlation Filter",
            method_family="Filter",
            task_type=task_type,
            selected_original_features=selected_orig,
            dropped_original_features=dropped_orig,
            transformed_scores_df=t_df,
            original_summary_df=o_df,
            explanation=(
                f"Removes redundant numerical features with pairwise |r| ≥ {corr_threshold:.2f} on X_train "
                "and ranks remaining numerical features by target association (|Pearson r| or η²)."
            ),
            warnings=warnings + (
                ["Non-numerical columns were excluded from Pearson correlation evaluation."]
                if len(active_orig_cols) > len(varying)
                else []
            ),
        )

    # L1 regularization (saga / Lasso) requires scaled features for fair penalty & convergence
    if method == "l1_selection" and cfg.scaler == "none":
        cfg = PreprocessingConfig(
            drop_duplicates=cfg.drop_duplicates,
            num_imputer=cfg.num_imputer,
            num_constant_value=cfg.num_constant_value,
            cat_imputer=cfg.cat_imputer,
            cat_constant_value=cfg.cat_constant_value,
            bool_imputer=cfg.bool_imputer,
            bool_constant_value=cfg.bool_constant_value,
            scaler="standard",
            encoder=cfg.encoder,
            onehot_drop_first=cfg.onehot_drop_first,
            onehot_max_categories=cfg.onehot_max_categories,
            test_size=cfg.test_size,
            random_state=cfg.random_state,
            stratify=cfg.stratify,
        )
        warnings.append("Applied StandardScaler automatically for L1-based selection so regularization penalizes features fairly.")

    # Build preprocessor strictly fitted on X_train inside Pipeline
    preprocessor = build_preprocessor(num_cols, cat_cols, bool_cols, cfg)
    X_tr_check = preprocessor.fit_transform(X_train)
    n_transformed = X_tr_check.shape[1]
    k_safe = max(1, min(int(top_k), n_transformed))

    # Build selector estimator & metadata
    cv_scores: Optional[List[float]] = None
    explanation = ""
    family = "Filter"
    display_name = method

    if method == "variance_threshold":
        family, display_name = "Filter", "VarianceThreshold"
        selector = VarianceThreshold(threshold=float(variance_threshold))
        explanation = (
            f"Unsupervised filter removing transformed features with variance ≤ {variance_threshold:.4f} on X_train."
        )
    elif method == "mutual_info":
        family, display_name = "Filter", "Mutual Information"
        score_fn = (
            (lambda X, y: mutual_info_classif(X, y, random_state=random_state))
            if task_type == "classification"
            else (lambda X, y: mutual_info_regression(X, y, random_state=random_state))
        )
        selector = SelectKBest(score_func=score_fn, k=k_safe)
        explanation = (
            f"Captures linear and nonlinear statistical dependency between each feature and '{target_col}' on X_train."
        )
    elif method == "anova_f":
        family, display_name = "Filter", "ANOVA F-test"
        score_fn = f_classif if task_type == "classification" else f_regression
        selector = SelectKBest(score_func=score_fn, k=k_safe)
        explanation = (
            "Measures linear/mean-difference variance ratio (F-statistic) between each feature and target on X_train."
        )
    elif method == "chi2":
        family, display_name = "Filter", "Chi-Square (chi2)"
        selector = SelectKBest(score_func=chi2, k=k_safe)
        explanation = (
            "Tests statistical independence between non-negative transformed features and a discrete class target on X_train."
        )
    elif method == "rfe":
        family, display_name = "Wrapper", "Recursive Feature Elimination (RFE)"
        est = (
            LogisticRegression(max_iter=1000, random_state=random_state)
            if task_type == "classification"
            else Ridge(alpha=1.0)
        )
        selector = RFE(estimator=est, n_features_to_select=k_safe)
        explanation = (
            f"Iteratively fits a linear estimator on X_train, removing weakest features until {k_safe} remain."
        )
    elif method == "rfecv":
        family, display_name = "Wrapper", "RFECV (Cross-Validated RFE)"
        if task_type == "classification":
            min_cls = int(y_train.value_counts().min())
            if min_cls < 2:
                raise ValueError("RFECV requires at least 2 samples per class in the training split.")
            n_splits = max(2, min(5, min_cls))
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            est = LogisticRegression(max_iter=1000, random_state=random_state)
            scoring = "accuracy"
        else:
            if len(X_train) < 6:
                raise ValueError("RFECV requires at least 6 training rows for regression.")
            n_splits = max(2, min(5, len(X_train) // 3))
            cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            est = Ridge(alpha=1.0)
            scoring = "r2"
        selector = RFECV(estimator=est, step=1, cv=cv, scoring=scoring, min_features_to_select=1)
        explanation = (
            f"Runs {n_splits}-fold cross-validated RFE on X_train optimizing {scoring} to choose the feature subset size."
        )
    elif method == "l1_selection":
        family, display_name = "Embedded", "L1-Based Selection (SelectFromModel)"
        if task_type == "classification":
            est = LogisticRegression(l1_ratio=1.0, solver="saga", C=1.0, max_iter=3000, random_state=random_state)
        else:
            est = Lasso(alpha=0.1, max_iter=5000, random_state=random_state)
        selector = SelectFromModel(estimator=est)
        explanation = (
            "Uses L1 regularization (saga / Lasso) inside training to shrink uninformative feature coefficients to exact zero."
        )
    elif method == "tree_selection":
        family, display_name = "Embedded", "Tree-Based Selection (Random Forest)"
        if task_type == "classification":
            est = RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1)
        else:
            est = RandomForestRegressor(n_estimators=100, random_state=random_state, n_jobs=-1)
        selector = SelectFromModel(estimator=est, threshold="median")
        explanation = (
            "Trains a Random Forest strictly on X_train and retains features with impurity importance ≥ median."
        )
    else:
        raise ValueError(f"Unknown feature selection method: '{method}'.")

    # Fit complete Pipeline strictly on X_train
    fresh_prep = build_preprocessor(num_cols, cat_cols, bool_cols, cfg)
    pipe = Pipeline([("preprocess", fresh_prep), ("selector", selector)])
    if target_col is None or method == "variance_threshold":
        pipe.fit(X_train)
    else:
        pipe.fit(X_train, y_train)

    fitted_prep = pipe.named_steps["preprocess"]
    fitted_sel = pipe.named_steps["selector"]

    raw_names = [str(n) for n in fitted_prep.get_feature_names_out()]
    clean_names = [
        n.split("__", 1)[1] if "__" in n else n
        for n in raw_names
    ]
    orig_mapped = [map_transformed_to_original(n, active_orig_cols) for n in raw_names]
    support = np.asarray(fitted_sel.get_support(), dtype=bool)

    # Extract actual scores cleanly per selector type
    scores = np.zeros(len(clean_names), dtype=float)
    if method == "variance_threshold":
        scores = np.nan_to_num(fitted_sel.variances_, nan=0.0)
    elif method in ("mutual_info", "anova_f", "chi2"):
        scores = np.nan_to_num(fitted_sel.scores_, nan=0.0)
    elif method in ("rfe", "rfecv"):
        # Rank 1 is best -> convert to intuitive descending score 1/rank
        ranks = np.asarray(fitted_sel.ranking_, dtype=float)
        scores = np.where(ranks > 0, 1.0 / ranks, 0.0)
        if method == "rfecv" and hasattr(fitted_sel, "cv_results_"):
            cv_scores = [round(float(v), 4) for v in fitted_sel.cv_results_["mean_test_score"]]
    elif method in ("l1_selection", "tree_selection"):
        sub_est = fitted_sel.estimator_
        if hasattr(sub_est, "coef_"):
            coef = np.asarray(sub_est.coef_, dtype=float)
            scores = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
        elif hasattr(sub_est, "feature_importances_"):
            scores = np.asarray(sub_est.feature_importances_, dtype=float)

    t_df = pd.DataFrame(
        {
            "Transformed Feature": clean_names,
            "Original Feature": orig_mapped,
            "Score": np.round(scores, 4),
            "Selected": support,
        }
    ).sort_values(["Selected", "Score"], ascending=[False, False]).reset_index(drop=True)

    # Aggregate back to original columns (selected if ANY transformed feature from that column was kept)
    orig_agg = (
        t_df.groupby("Original Feature", as_index=False)
        .agg(
            Aggregated_Score=("Score", "max" if method in ("rfe", "rfecv") else "sum"),
            Selected_Subfeatures=("Selected", "sum"),
            Total_Subfeatures=("Selected", "count"),
            Selected=("Selected", "any"),
        )
        .rename(
            columns={
                "Aggregated_Score": "Score",
                "Selected_Subfeatures": "Kept Sub-features",
                "Total_Subfeatures": "Total Sub-features",
            }
        )
        .sort_values(["Selected", "Score"], ascending=[False, False])
        .reset_index(drop=True)
    )
    orig_agg["Score"] = orig_agg["Score"].round(4)

    selected_orig = orig_agg.loc[orig_agg["Selected"], "Original Feature"].tolist()
    dropped_orig = [c for c in active_orig_cols if c not in selected_orig] + skipped_cols

    if not selected_orig:
        warnings.append(
            "This selector retained 0 features with the current threshold/regularization. "
            "Relax the threshold or choose another method."
        )

    return FeatureSelectionResult(
        method=display_name,
        method_family=family,
        task_type=task_type,
        selected_original_features=selected_orig,
        dropped_original_features=dropped_orig,
        transformed_scores_df=t_df,
        original_summary_df=orig_agg,
        explanation=explanation,
        cv_scores=cv_scores,
        warnings=warnings,
    )
