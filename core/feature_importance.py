"""Phase 3 Model-Dependent Feature Importance & A/B/C Subset Comparison Engine.

Strictly uses real Scikit-learn estimators wrapped inside ``Pipeline`` objects
fitted ONLY on ``X_train``. Maps transformed feature names back to original
dataset columns accurately.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from core.feature_analyzer import detect_column_type
from core.feature_selector import ALGORITHM_GUIDANCE, map_transformed_to_original
from core.preprocessing import PreprocessingConfig, build_preprocessor
from utils.constants import RANDOM_STATE
from utils.helpers import infer_task_type


def _build_estimator(algorithm: str, random_state: int = RANDOM_STATE) -> Any:
    """Create a sensible default Scikit-learn estimator for importance & comparison."""
    mapping: Dict[str, Any] = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(kernel="rbf", random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "Gaussian Naive Bayes": GaussianNB(),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=random_state, n_jobs=-1),
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.1, max_iter=5000, random_state=random_state),
        "KNN Regressor": KNeighborsRegressor(n_neighbors=5),
        "SVR": SVR(kernel="rbf"),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=random_state),
    }
    if algorithm not in mapping:
        raise ValueError(f"Unsupported algorithm: '{algorithm}'.")
    return mapping[algorithm]


def _classify_columns(X_train: pd.DataFrame, features: List[str]) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Split columns by semantic type strictly on X_train."""
    num_cols, cat_cols, bool_cols, skipped_cols = [], [], [], []
    for col in features:
        ct = detect_column_type(X_train[col])
        if ct == "numerical":
            num_cols.append(col)
        elif ct == "boolean":
            bool_cols.append(col)
        elif ct == "categorical":
            cat_cols.append(col)
        else:
            skipped_cols.append(col)
    return num_cols, cat_cols, bool_cols, skipped_cols


def _effective_prep_config(algorithm: str, base_cfg: PreprocessingConfig) -> PreprocessingConfig:
    """Apply safe algorithm-appropriate scaling when user asks for model comparison/importance."""
    guidance = ALGORITHM_GUIDANCE[algorithm]
    scaler = base_cfg.scaler
    if guidance["requires_non_negative"]:
        scaler = "minmax"
    elif guidance["needs_scaling"] and scaler == "none":
        scaler = "standard"
    return PreprocessingConfig(
        drop_duplicates=base_cfg.drop_duplicates,
        drop_missing_target=True,
        num_imputer=base_cfg.num_imputer,
        num_constant_value=max(0.0, base_cfg.num_constant_value) if guidance["requires_non_negative"] else base_cfg.num_constant_value,
        cat_imputer=base_cfg.cat_imputer,
        cat_constant_value=base_cfg.cat_constant_value,
        bool_imputer=base_cfg.bool_imputer,
        bool_constant_value=max(0, base_cfg.bool_constant_value) if guidance["requires_non_negative"] else base_cfg.bool_constant_value,
        scaler=scaler,
        encoder=base_cfg.encoder,
        onehot_drop_first=base_cfg.onehot_drop_first,
        onehot_max_categories=base_cfg.onehot_max_categories,
        test_size=base_cfg.test_size,
        random_state=base_cfg.random_state,
        stratify=base_cfg.stratify,
    )


@dataclass
class FeatureImportanceResult:
    """Actual feature importance computed from a trained Pipeline."""

    algorithm: str
    task_type: str
    method_used: str  # "Linear Coefficients" | "Impurity-Based (Tree)" | "Permutation Importance (Test Set)"
    original_importance_df: pd.DataFrame
    transformed_importance_df: Optional[pd.DataFrame]
    permutation_df: Optional[pd.DataFrame]
    selected_features: List[str]
    excluded_features: List[str]
    model_score_label: str
    model_score_value: float
    explanation: str
    warnings: List[str] = field(default_factory=list)


def compute_feature_importance(
    df: pd.DataFrame,
    selected_features: List[str],
    target_col: str,
    algorithm: str,
    prep_config: Optional[PreprocessingConfig] = None,
    include_permutation: bool = True,
    n_repeats: int = 8,
    random_state: int = RANDOM_STATE,
) -> FeatureImportanceResult:
    """Train algorithm inside Pipeline on X_train and compute native and/or permutation importance."""
    if algorithm not in ALGORITHM_GUIDANCE:
        raise ValueError(f"Unsupported algorithm: '{algorithm}'.")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' does not exist.")

    guidance = ALGORITHM_GUIDANCE[algorithm]
    task_type = guidance["task"]
    base_cfg = prep_config or PreprocessingConfig(random_state=random_state)
    eff_cfg = _effective_prep_config(algorithm, base_cfg)

    valid_features = [c for c in selected_features if c in df.columns and c != target_col]
    if not valid_features:
        raise ValueError("Select at least one input feature to compute feature importance.")
    excluded_features = [c for c in df.columns if c != target_col and c not in valid_features]

    work_df = df.copy()
    warnings: List[str] = []
    if eff_cfg.drop_duplicates:
        work_df = work_df.drop_duplicates(keep="first").reset_index(drop=True)
    n_miss_t = int(work_df[target_col].isna().sum())
    if n_miss_t > 0:
        work_df = work_df.dropna(subset=[target_col]).reset_index(drop=True)
        warnings.append(f"Dropped {n_miss_t} row(s) with missing target values.")

    if len(work_df) < 8:
        raise ValueError("At least 8 usable rows are required to split and compute feature importance.")

    inferred = infer_task_type(work_df[target_col])
    if inferred != task_type and inferred != "unknown":
        raise ValueError(
            f"Algorithm '{algorithm}' is for {task_type}, but target '{target_col}' appears to be {inferred}."
        )

    X = work_df[valid_features].copy()
    y = work_df[target_col].copy()

    stratify_arg = None
    if eff_cfg.stratify and task_type == "classification":
        vc = y.value_counts()
        n_test = int(np.ceil(len(work_df) * eff_cfg.test_size))
        if len(vc) >= 2 and int(vc.min()) >= 2 and n_test >= len(vc) and (len(work_df) - n_test) >= len(vc):
            stratify_arg = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=eff_cfg.test_size, random_state=random_state, stratify=stratify_arg
    )

    num_cols, cat_cols, bool_cols, skipped_cols = _classify_columns(X_train, valid_features)
    for sc in skipped_cols:
        warnings.append(f"Skipped non-transformable column '{sc}' (empty or datetime).")
    active_orig = num_cols + bool_cols + cat_cols
    if not active_orig:
        raise ValueError("No usable numerical, boolean, or categorical features remain in X_train.")

    if guidance["requires_non_negative"] and base_cfg.scaler != "minmax":
        warnings.append(f"Applied MinMaxScaler automatically so '{algorithm}' receives non-negative inputs.")
    elif guidance["needs_scaling"] and base_cfg.scaler == "none":
        warnings.append(f"Applied StandardScaler automatically because '{algorithm}' is scale-sensitive.")

    preprocessor = build_preprocessor(num_cols, cat_cols, bool_cols, eff_cfg)
    estimator = _build_estimator(algorithm, random_state=random_state)
    pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    if task_type == "classification":
        score_label = "Test Accuracy"
        score_val = float(accuracy_score(y_test, y_pred))
    else:
        score_label = "Test R²"
        score_val = float(r2_score(y_test, y_pred))

    fitted_prep = pipe.named_steps["preprocess"]
    fitted_model = pipe.named_steps["model"]
    raw_names = [str(n) for n in fitted_prep.get_feature_names_out()]
    clean_names = [n.split("__", 1)[1] if "__" in n else n for n in raw_names]
    orig_mapped = [map_transformed_to_original(n, active_orig) for n in raw_names]

    transformed_df: Optional[pd.DataFrame] = None
    orig_imp_df: pd.DataFrame
    perm_df: Optional[pd.DataFrame] = None

    # Helper: permutation importance directly on raw X_test columns (no OHE split distortion!)
    def _compute_perm() -> pd.DataFrame:
        scoring = "accuracy" if task_type == "classification" else "r2"
        perm = permutation_importance(
            pipe,
            X_test[active_orig],
            y_test,
            scoring=scoring,
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=-1,
        )
        return (
            pd.DataFrame(
                {
                    "Feature": active_orig,
                    "Importance": np.round(perm.importances_mean, 5),
                    "Std": np.round(perm.importances_std, 5),
                }
            )
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )

    if hasattr(fitted_model, "coef_"):
        method_used = "Linear Coefficients (|coef_|)"
        coef = np.asarray(fitted_model.coef_, dtype=float)
        if coef.ndim > 1:
            mag = np.mean(np.abs(coef), axis=0)
            signed = np.mean(coef, axis=0)
        else:
            mag = np.abs(coef)
            signed = coef
        transformed_df = (
            pd.DataFrame(
                {
                    "Transformed Feature": clean_names,
                    "Original Feature": orig_mapped,
                    "Importance": np.round(mag, 5),
                    "Signed Coef": np.round(signed, 5),
                }
            )
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )
        orig_imp_df = (
            transformed_df.groupby("Original Feature", as_index=False)["Importance"]
            .sum()
            .rename(columns={"Original Feature": "Feature"})
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )
        orig_imp_df["Importance"] = orig_imp_df["Importance"].round(5)
        explanation = (
            "Computed from absolute linear model coefficients (|coef_|) fitted on scaled training features. "
            "For one-hot encoded categorical columns, sub-feature magnitudes are summed back to the original column. "
            "For multiclass models, magnitudes are averaged across classes."
        )
        if include_permutation:
            perm_df = _compute_perm()

    elif hasattr(fitted_model, "feature_importances_"):
        method_used = "Impurity-Based Importance (Tree)"
        imps = np.asarray(fitted_model.feature_importances_, dtype=float)
        transformed_df = (
            pd.DataFrame(
                {
                    "Transformed Feature": clean_names,
                    "Original Feature": orig_mapped,
                    "Importance": np.round(imps, 5),
                }
            )
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )
        orig_imp_df = (
            transformed_df.groupby("Original Feature", as_index=False)["Importance"]
            .sum()
            .rename(columns={"Original Feature": "Feature"})
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )
        orig_imp_df["Importance"] = orig_imp_df["Importance"].round(5)
        explanation = (
            "Computed from total reduction in split impurity (Gini or MSE) averaged across tree nodes on X_train. "
            "One-hot sub-feature importances are summed back to the original column. "
            "Impurity importance can be biased toward high-cardinality or continuous features."
        )
        if include_permutation:
            perm_df = _compute_perm()

    else:
        method_used = "Permutation Importance (Held-Out Test Set)"
        perm_df = _compute_perm()
        orig_imp_df = perm_df.copy()
        explanation = (
            f"'{algorithm}' does not expose native feature importance scores. "
            "Permutation importance measures the average drop in held-out test score when each original column "
            "is randomly shuffled (preserving exact original feature grouping across encodings)."
        )

    return FeatureImportanceResult(
        algorithm=algorithm,
        task_type=task_type,
        method_used=method_used,
        original_importance_df=orig_imp_df,
        transformed_importance_df=transformed_df,
        permutation_df=perm_df,
        selected_features=active_orig,
        excluded_features=excluded_features,
        model_score_label=score_label,
        model_score_value=round(score_val, 4),
        explanation=explanation,
        warnings=warnings,
    )


@dataclass
class SubsetComparisonResult:
    """Results from fair A/B/C comparison on identical train/test split indices."""

    algorithm: str
    task_type: str
    primary_metric: str
    comparison_df: pd.DataFrame
    warnings: List[str] = field(default_factory=list)


def compare_feature_subsets(
    df: pd.DataFrame,
    target_col: str,
    all_features: List[str],
    recommended_features: List[str],
    user_selected_features: List[str],
    algorithm: str,
    prep_config: Optional[PreprocessingConfig] = None,
    random_state: int = RANDOM_STATE,
) -> SubsetComparisonResult:
    """Compare All vs Recommended vs User-Selected features on the exact same train/test split."""
    if algorithm not in ALGORITHM_GUIDANCE:
        raise ValueError(f"Unsupported algorithm: '{algorithm}'.")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")

    task_type = ALGORITHM_GUIDANCE[algorithm]["task"]
    base_cfg = prep_config or PreprocessingConfig(random_state=random_state)
    eff_cfg = _effective_prep_config(algorithm, base_cfg)

    work_df = df.copy()
    warnings: List[str] = []
    if eff_cfg.drop_duplicates:
        work_df = work_df.drop_duplicates(keep="first").reset_index(drop=True)
    n_miss_t = int(work_df[target_col].isna().sum())
    if n_miss_t > 0:
        work_df = work_df.dropna(subset=[target_col]).reset_index(drop=True)
        warnings.append(f"Dropped {n_miss_t} row(s) with missing target values before splitting.")

    if len(work_df) < 8:
        raise ValueError("At least 8 usable rows are required for A/B/C comparison.")

    inferred = infer_task_type(work_df[target_col])
    if inferred != task_type and inferred != "unknown":
        raise ValueError(f"Algorithm '{algorithm}' ({task_type}) does not match inferred target task ({inferred}).")

    y = work_df[target_col].copy()
    stratify_arg = None
    if eff_cfg.stratify and task_type == "classification":
        vc = y.value_counts()
        n_test = int(np.ceil(len(work_df) * eff_cfg.test_size))
        if len(vc) >= 2 and int(vc.min()) >= 2 and n_test >= len(vc) and (len(work_df) - n_test) >= len(vc):
            stratify_arg = y

    train_idx, test_idx = train_test_split(
        work_df.index.to_numpy(),
        test_size=eff_cfg.test_size,
        random_state=random_state,
        stratify=stratify_arg,
    )
    train_df = work_df.loc[train_idx]
    test_df = work_df.loc[test_idx]
    y_train = train_df[target_col]
    y_test = test_df[target_col]

    experiments = [
        ("A: All Eligible Features", [c for c in all_features if c in work_df.columns and c != target_col]),
        ("B: Recommended Features", [c for c in recommended_features if c in work_df.columns and c != target_col]),
        ("C: User-Selected Features", [c for c in user_selected_features if c in work_df.columns and c != target_col]),
    ]

    primary_metric = "Accuracy" if task_type == "classification" else "R²"
    rows: List[Dict[str, Any]] = []
    baseline_primary: Optional[float] = None

    for label, cols in experiments:
        if not cols:
            warnings.append(f"{label} skipped: 0 features selected.")
            continue

        num_cols, cat_cols, bool_cols, skipped_cols = _classify_columns(train_df, cols)
        usable = num_cols + bool_cols + cat_cols
        if not usable:
            warnings.append(f"{label} skipped: no transformable features (only empty/datetime).")
            continue

        prep = build_preprocessor(num_cols, cat_cols, bool_cols, eff_cfg)
        est = _build_estimator(algorithm, random_state=random_state)
        pipe = Pipeline([("preprocess", prep), ("model", est)])

        t0 = time.perf_counter()
        pipe.fit(train_df[usable], y_train)
        train_ms = (time.perf_counter() - t0) * 1000.0
        y_pred = pipe.predict(test_df[usable])
        n_trans = len(pipe.named_steps["preprocess"].get_feature_names_out())

        if task_type == "classification":
            acc = float(accuracy_score(y_test, y_pred))
            prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
            rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
            f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
            if baseline_primary is None:
                baseline_primary = acc
            rows.append(
                {
                    "Experiment": label,
                    "Input Features": len(usable),
                    "Transformed Features": n_trans,
                    "Accuracy": round(acc, 4),
                    "F1 (weighted)": round(f1, 4),
                    "Precision": round(prec, 4),
                    "Recall": round(rec, 4),
                    "Delta vs A": round(acc - baseline_primary, 4),
                    "Train Time (ms)": round(train_ms, 2),
                }
            )
        else:
            r2 = float(r2_score(y_test, y_pred))
            rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
            mae = float(mean_absolute_error(y_test, y_pred))
            if baseline_primary is None:
                baseline_primary = r2
            rows.append(
                {
                    "Experiment": label,
                    "Input Features": len(usable),
                    "Transformed Features": n_trans,
                    "R²": round(r2, 4),
                    "RMSE": round(rmse, 4),
                    "MAE": round(mae, 4),
                    "Delta vs A": round(r2 - baseline_primary, 4),
                    "Train Time (ms)": round(train_ms, 2),
                }
            )

    if not rows:
        raise ValueError("None of the three feature subsets could be trained.")

    return SubsetComparisonResult(
        algorithm=algorithm,
        task_type=task_type,
        primary_metric=primary_metric,
        comparison_df=pd.DataFrame(rows),
        warnings=warnings,
    )
