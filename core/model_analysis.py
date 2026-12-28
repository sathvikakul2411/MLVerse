"""Phase 7 Model Analysis Engines:
- Hyperparameter Impact Analyzer (consistent split & fixed baseline settings)
- Unified Algorithm Comparison (Classification, Regression, Clustering)
- Overfitting & Underfitting Lab (complexity curves & leakage-free learning curves)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from core.clustering import CLUSTERING_ALGORITHMS, run_clustering
from core.evaluation import evaluate_classification_model
from core.feature_analyzer import detect_column_type
from core.model_factory import ALL_CLASSIFIER_NAMES, build_classifier, is_xgboost_available
from core.preprocessing import PreprocessingConfig, build_preprocessor
from core.regression_evaluation import evaluate_regression_model
from core.regression_factory import ALL_REGRESSOR_NAMES, build_regressor
from utils.constants import RANDOM_STATE
from utils.helpers import infer_task_type


# Clean, fast, informative sweep presets per algorithm
HYPERPARAM_SWEEPS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "classification": {
        "Random Forest": {
            "n_estimators": {"values": [10, 25, 50, 100, 150, 200], "desc": "Number of trees in the forest."},
            "max_depth": {"values": [1, 2, 3, 5, 8, 12, 20], "desc": "Maximum tree depth controlling complexity."},
        },
        "Decision Tree": {
            "max_depth": {"values": [1, 2, 3, 4, 6, 10, 15], "desc": "Maximum split depth (bias-variance dial)."},
            "min_samples_split": {"values": [2, 4, 8, 12, 20], "desc": "Minimum samples needed to split an internal node."},
        },
        "Logistic Regression": {
            "C": {"values": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0], "desc": "Inverse regularization strength (larger C = less penalty)."},
        },
        "K-Nearest Neighbors": {
            "n_neighbors": {"values": [1, 3, 5, 7, 11, 15, 21], "desc": "Neighborhood size K (smaller K = higher variance)."},
        },
        "Support Vector Machine": {
            "C": {"values": [0.05, 0.1, 0.5, 1.0, 5.0, 10.0], "desc": "Margin violation penalty C."},
        },
        "Gradient Boosting": {
            "n_estimators": {"values": [20, 50, 100, 150, 200], "desc": "Number of sequential boosting rounds."},
            "learning_rate": {"values": [0.01, 0.05, 0.1, 0.2, 0.5], "desc": "Step size shrinkage per tree."},
        },
    },
    "regression": {
        "Random Forest Regressor": {
            "n_estimators": {"values": [10, 25, 50, 100, 150, 200], "desc": "Number of trees in the forest."},
            "max_depth": {"values": [1, 2, 4, 6, 10, 15, 20], "desc": "Maximum tree depth."},
        },
        "Decision Tree Regressor": {
            "max_depth": {"values": [1, 2, 3, 4, 6, 10, 15], "desc": "Maximum depth controlling step-function flexibility."},
        },
        "Ridge Regression": {
            "alpha": {"values": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0], "desc": "L2 regularization strength."},
        },
        "Lasso Regression": {
            "alpha": {"values": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0], "desc": "L1 sparsity penalty."},
        },
        "KNN Regressor": {
            "n_neighbors": {"values": [1, 3, 5, 7, 11, 15, 21], "desc": "Neighborhood size K."},
        },
        "SVR": {
            "C": {"values": [0.1, 0.5, 1.0, 5.0, 10.0, 25.0], "desc": "Error penalty C."},
        },
        "Gradient Boosting Regressor": {
            "n_estimators": {"values": [20, 50, 100, 150, 200], "desc": "Number of boosting stages."},
            "learning_rate": {"values": [0.01, 0.05, 0.1, 0.2, 0.4], "desc": "Shrinkage per stage."},
        },
    },
}


@dataclass
class HyperparamSweepResult:
    task: str
    algorithm: str
    param_name: str
    primary_metric: str
    best_value: Any
    best_test_score: float
    results_df: pd.DataFrame
    description: str
    warnings: List[str] = field(default_factory=list)


def _prepare_supervised_split(
    df: pd.DataFrame,
    selected_features: List[str],
    target_col: str,
    task: str,
    prep_config: Optional[PreprocessingConfig],
    random_state: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, List[str], List[str], List[str], PreprocessingConfig, List[str]]:
    valid = [c for c in selected_features if c in df.columns and c != target_col]
    if not valid:
        raise ValueError("Select at least one non-target input feature.")
    base = prep_config or PreprocessingConfig(random_state=random_state)
    work = df.copy()
    warnings: List[str] = []
    if base.drop_duplicates:
        work = work.drop_duplicates(keep="first").reset_index(drop=True)

    if task == "regression":
        y_num = pd.to_numeric(work[target_col], errors="coerce")
        if y_num.notna().sum() == 0:
            raise ValueError(f"Target '{target_col}' is not numeric for regression.")
        work["_t_tmp"] = y_num
        work = work.dropna(subset=["_t_tmp"]).reset_index(drop=True)
        y = work["_t_tmp"].to_numpy(dtype=np.float64)
        strat = None
    else:
        work = work.dropna(subset=[target_col]).reset_index(drop=True)
        if infer_task_type(work[target_col]) == "regression":
            raise ValueError(f"Target '{target_col}' appears continuous/regression. Switch task to Regression.")
        le = LabelEncoder()
        y = le.fit_transform(work[target_col].astype(str))
        if len(le.classes_) < 2:
            raise ValueError("Classification requires ≥ 2 classes.")
        vc = pd.Series(y).value_counts()
        n_test = int(np.ceil(len(work) * base.test_size))
        strat = y if (base.stratify and int(vc.min()) >= 2 and n_test >= len(le.classes_) and (len(work) - n_test) >= len(le.classes_)) else None

    if len(work) < 10:
        raise ValueError("At least 10 usable rows are required for this analysis.")

    X_tr, X_te, y_tr, y_te = train_test_split(work[valid], y, test_size=base.test_size, random_state=random_state, stratify=strat)
    num_c, cat_c, bool_c = [], [], []
    for col in valid:
        ct = detect_column_type(X_tr[col])
        if ct == "numerical":
            num_c.append(col)
        elif ct == "boolean":
            bool_c.append(col)
        elif ct == "categorical":
            cat_c.append(col)
        else:
            warnings.append(f"Skipped column '{col}' ({ct}).")
    if not (num_c or cat_c or bool_c):
        raise ValueError("No usable numerical, boolean, or categorical features remain.")

    eff = PreprocessingConfig(
        num_imputer=base.num_imputer,
        num_constant_value=base.num_constant_value,
        cat_imputer=base.cat_imputer,
        cat_constant_value=base.cat_constant_value,
        bool_imputer=base.bool_imputer,
        bool_constant_value=base.bool_constant_value,
        scaler="standard" if base.scaler == "none" else base.scaler,
        encoder=base.encoder,
    )
    return X_tr, X_te, y_tr, y_te, num_c, cat_c, bool_c, eff, warnings


def run_hyperparameter_sweep(
    df: pd.DataFrame,
    selected_features: List[str],
    target_col: str,
    task: str,
    algorithm: str,
    param_name: str,
    param_values: List[Any],
    prep_config: Optional[PreprocessingConfig] = None,
    random_state: int = RANDOM_STATE,
) -> HyperparamSweepResult:
    """Train separate models on the exact same split across a hyperparameter range."""
    if not param_values:
        raise ValueError("Provide at least one hyperparameter value.")
    capped_values = param_values[:12]  # protect UI runtime

    X_tr, X_te, y_tr, y_te, num_c, cat_c, bool_c, eff, warnings = _prepare_supervised_split(
        df, selected_features, target_col, task, prep_config, random_state
    )
    if len(param_values) > 12:
        warnings.append("Capped sweep to first 12 values to keep runtime responsive.")

    active = num_c + bool_c + cat_c
    rows: List[Dict[str, Any]] = []
    primary = "Accuracy" if task == "classification" else "R²"
    min_cls = int(pd.Series(y_tr).value_counts().min()) if task == "classification" else 5

    for raw_val in capped_values:
        val = raw_val
        if param_name == "n_neighbors" and int(val) > len(X_tr):
            warnings.append(f"Skipped n_neighbors={val} (> {len(X_tr)} training rows).")
            continue
        p = {param_name: val}
        prep = build_preprocessor(num_c, cat_c, bool_c, eff)
        est = (
            build_classifier(algorithm, params=p, random_state=random_state, min_class_count=min_cls)
            if task == "classification"
            else build_regressor(algorithm, params=p, random_state=random_state)
        )
        pipe = Pipeline([("preprocess", prep), ("model", est)])

        t0 = time.perf_counter()
        pipe.fit(X_tr[active], y_tr)
        train_ms = (time.perf_counter() - t0) * 1000.0
        y_pred_tr = pipe.predict(X_tr[active])
        y_pred_te = pipe.predict(X_te[active])

        if task == "classification":
            tr_score = float(accuracy_score(y_tr, y_pred_tr))
            te_score = float(accuracy_score(y_te, y_pred_te))
            f1 = float(f1_score(y_te, y_pred_te, average="weighted", zero_division=0))
            rows.append(
                {
                    param_name: val,
                    "Train Score": round(tr_score, 4),
                    "Test Score": round(te_score, 4),
                    "F1 (weighted)": round(f1, 4),
                    "Gap (Train - Test)": round(tr_score - te_score, 4),
                    "Train Time (ms)": round(train_ms, 2),
                }
            )
        else:
            tr_score = float(r2_score(y_tr, y_pred_tr))
            te_score = float(r2_score(y_te, y_pred_te))
            rmse = float(np.sqrt(mean_squared_error(y_te, y_pred_te)))
            rows.append(
                {
                    param_name: val,
                    "Train Score": round(tr_score, 4),
                    "Test Score": round(te_score, 4),
                    "RMSE": round(rmse, 4),
                    "Gap (Train - Test)": round(tr_score - te_score, 4),
                    "Train Time (ms)": round(train_ms, 2),
                }
            )

    if not rows:
        raise ValueError("No valid hyperparameter configurations could be evaluated on this dataset.")

    res_df = pd.DataFrame(rows)
    best_row = res_df.loc[res_df["Test Score"].idxmax()]
    desc = HYPERPARAM_SWEEPS.get(task, {}).get(algorithm, {}).get(param_name, {}).get("desc", f"Sweep over {param_name}.")

    return HyperparamSweepResult(
        task=task,
        algorithm=algorithm,
        param_name=param_name,
        primary_metric=primary,
        best_value=best_row[param_name],
        best_test_score=float(best_row["Test Score"]),
        results_df=res_df,
        description=desc,
        warnings=warnings,
    )


def compare_models_unified(
    df: pd.DataFrame,
    selected_features: List[str],
    target_col: Optional[str],
    task: str,
    algorithms: List[str],
    rank_metric: str,
    prep_config: Optional[PreprocessingConfig] = None,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, List[str]]:
    """Compare classification, regression, or clustering algorithms under identical conditions."""
    if not algorithms:
        raise ValueError("Select at least one algorithm to compare.")
    cfg = prep_config or PreprocessingConfig(random_state=random_state)
    warnings: List[str] = []
    rows: List[Dict[str, Any]] = []

    for algo in algorithms:
        if "XGBoost" in algo and not is_xgboost_available():
            warnings.append(f"Skipped '{algo}': optional dependency 'xgboost' is not installed.")
            continue
        try:
            if task == "classification":
                if target_col is None:
                    raise ValueError("Classification comparison requires a target column.")
                r = evaluate_classification_model(
                    df, selected_features, target_col, algo, prep_config=cfg, random_state=random_state, compute_importance=False
                )
                rows.append(
                    {
                        "Algorithm": algo,
                        "Accuracy": r.accuracy,
                        "F1 (weighted)": r.f1_weighted,
                        "Precision": r.precision_weighted,
                        "Recall": r.recall_weighted,
                        "ROC-AUC": r.roc_auc if r.roc_auc is not None else np.nan,
                        "Train Time (ms)": r.train_time_ms,
                        "Predict Time (ms)": r.predict_time_ms,
                    }
                )
            elif task == "regression":
                if target_col is None:
                    raise ValueError("Regression comparison requires a numeric target column.")
                r = evaluate_regression_model(
                    df, selected_features, target_col, algo, prep_config=cfg, random_state=random_state, compute_importance=False
                )
                rows.append(
                    {
                        "Algorithm": algo,
                        "R²": r.r2,
                        "RMSE": r.rmse,
                        "MAE": r.mae,
                        "MSE": r.mse,
                        "Train Time (ms)": r.train_time_ms,
                        "Predict Time (ms)": r.predict_time_ms,
                    }
                )
            else:  # clustering
                r = run_clustering(
                    df, selected_features, algo,
                    params={"n_clusters": 3, "eps": 0.5, "min_samples": 5},
                    prep_config=cfg,
                    target_col=target_col,
                    compute_elbow=False,
                    random_state=random_state,
                )
                rows.append(
                    {
                        "Algorithm": algo,
                        "Clusters": r.n_clusters,
                        "Noise Points": r.n_noise,
                        "Silhouette": r.silhouette if r.silhouette is not None else np.nan,
                        "Davies-Bouldin": r.davies_bouldin if r.davies_bouldin is not None else np.nan,
                        "Calinski-Harabasz": r.calinski_harabasz if r.calinski_harabasz is not None else np.nan,
                        "Train Time (ms)": r.train_time_ms,
                    }
                )
        except Exception as exc:
            warnings.append(f"Skipped '{algo}': {exc}")

    if not rows:
        raise ValueError("None of the selected algorithms could be executed on this dataset.")

    comp_df = pd.DataFrame(rows)
    lower_is_better = rank_metric in ("RMSE", "MAE", "MSE", "Davies-Bouldin", "Train Time (ms)", "Predict Time (ms)")
    if rank_metric in comp_df.columns:
        comp_df = comp_df.sort_values(rank_metric, ascending=lower_is_better, na_position="last").reset_index(drop=True)
    comp_df.insert(0, "Rank", range(1, len(comp_df) + 1))
    return comp_df, warnings


@dataclass
class LearningCurveResult:
    algorithm: str
    task: str
    scoring_label: str
    curve_df: pd.DataFrame
    diagnosis: str
    warnings: List[str] = field(default_factory=list)


def run_learning_curve_analysis(
    df: pd.DataFrame,
    selected_features: List[str],
    target_col: str,
    task: str,
    algorithm: str,
    params: Optional[Dict[str, Any]] = None,
    prep_config: Optional[PreprocessingConfig] = None,
    cv_folds: int = 3,
    random_state: int = RANDOM_STATE,
) -> LearningCurveResult:
    """Compute real leakage-free CV learning curves via sklearn.model_selection.learning_curve."""
    valid = [c for c in selected_features if c in df.columns and c != target_col]
    if not valid:
        raise ValueError("Select at least one input feature.")
    base = prep_config or PreprocessingConfig(random_state=random_state)
    work = df.copy()
    warnings: List[str] = []
    if base.drop_duplicates:
        work = work.drop_duplicates(keep="first").reset_index(drop=True)

    if task == "regression":
        y_num = pd.to_numeric(work[target_col], errors="coerce")
        work["_t_tmp"] = y_num
        work = work.dropna(subset=["_t_tmp"]).reset_index(drop=True)
        y = work["_t_tmp"].to_numpy(dtype=np.float64)
        n_splits = max(2, min(cv_folds, len(work) // 4))
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        scoring, scoring_label = "r2", "R² Score"
        min_cls = 5
    else:
        work = work.dropna(subset=[target_col]).reset_index(drop=True)
        le = LabelEncoder()
        y = le.fit_transform(work[target_col].astype(str))
        if len(le.classes_) < 2:
            raise ValueError("Classification requires ≥ 2 target classes.")
        min_cls = int(pd.Series(y).value_counts().min())
        if min_cls < 2:
            raise ValueError("Learning curves require at least 2 samples per class.")
        n_splits = max(2, min(cv_folds, min_cls))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        scoring, scoring_label = "accuracy", "Accuracy"

    if len(work) < 12:
        raise ValueError("At least 12 rows are required for cross-validated learning curves.")

    num_c, cat_c, bool_c = [], [], []
    for col in valid:
        ct = detect_column_type(work[col])
        if ct == "numerical":
            num_c.append(col)
        elif ct == "boolean":
            bool_c.append(col)
        elif ct == "categorical":
            cat_c.append(col)
        else:
            warnings.append(f"Skipped column '{col}' ({ct}).")
    active = num_c + bool_c + cat_c
    if not active:
        raise ValueError("No usable numerical, boolean, or categorical features remain.")

    eff_cfg = PreprocessingConfig(
        num_imputer=base.num_imputer,
        cat_imputer=base.cat_imputer,
        bool_imputer=base.bool_imputer,
        scaler="standard" if base.scaler == "none" else base.scaler,
        encoder=base.encoder,
    )
    prep = build_preprocessor(num_c, cat_c, bool_c, eff_cfg)
    est = (
        build_classifier(algorithm, params=params, random_state=random_state, min_class_count=min_cls)
        if task == "classification"
        else build_regressor(algorithm, params=params, random_state=random_state)
    )
    pipe = Pipeline([("preprocess", prep), ("model", est)])

    sizes, train_scores, val_scores = learning_curve(
        pipe,
        work[active],
        y,
        train_sizes=np.linspace(0.2, 1.0, 6),
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )

    tr_mean = np.nanmean(train_scores, axis=1)
    tr_std = np.nanstd(train_scores, axis=1)
    va_mean = np.nanmean(val_scores, axis=1)
    va_std = np.nanstd(val_scores, axis=1)

    curve_df = pd.DataFrame(
        {
            "Train Size": sizes.astype(int),
            "Train Mean": np.round(tr_mean, 4),
            "Train Std": np.round(tr_std, 4),
            "Validation Mean": np.round(va_mean, 4),
            "Validation Std": np.round(va_std, 4),
            "Gap": np.round(tr_mean - va_mean, 4),
        }
    )

    final_tr = float(tr_mean[-1])
    final_va = float(va_mean[-1])
    gap = final_tr - final_va
    if final_tr < 0.70 and final_va < 0.70:
        diagnosis = (
            "Possible **Underfitting (High Bias)**: Both training and validation scores are relatively low. "
            "Try increasing model complexity (e.g., deeper tree, nonlinear kernel) or adding informative features."
        )
    elif gap >= 0.12:
        diagnosis = (
            f"Possible **Overfitting (High Variance)**: Training score ({final_tr:.3f}) noticeably exceeds "
            f"validation score ({final_va:.3f}), gap = {gap:.3f}. Try stronger regularization, lower max_depth, "
            "fewer features, or more training data."
        )
    else:
        diagnosis = (
            f"Reasonably **Balanced Fit**: Training ({final_tr:.3f}) and validation ({final_va:.3f}) scores "
            f"are close (gap = {gap:.3f})."
        )

    return LearningCurveResult(
        algorithm=algorithm,
        task=task,
        scoring_label=scoring_label,
        curve_df=curve_df,
        diagnosis=diagnosis,
        warnings=warnings,
    )
