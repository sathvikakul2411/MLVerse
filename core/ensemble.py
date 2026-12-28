"""Ensemble Learning Engine (Phase 6) — Classification & Regression.

Compares individual base estimators directly against the chosen ensemble
on the exact same train/test split inside leakage-free Scikit-learn Pipelines.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    BaggingClassifier,
    BaggingRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from core.feature_analyzer import detect_column_type
from core.model_factory import is_xgboost_available
from core.preprocessing import PreprocessingConfig, build_preprocessor
from utils.constants import RANDOM_STATE
from utils.helpers import infer_task_type


ENSEMBLE_CONCEPTS: Dict[str, str] = {
    "Bagging": "Bootstrap Aggregating trains independent copies of a base learner on random row samples drawn with replacement, reducing variance by averaging/voting.",
    "Boosting": "Trains weak learners sequentially so each new model focuses on correcting the errors or residual gradients left by previous models, reducing bias.",
    "Voting": "Combines predictions from heterogeneous model families trained independently on the same data.",
    "Hard Voting": "Each classifier votes for a discrete class label; the majority class wins (no probability estimates).",
    "Soft Voting": "Averages predicted class probabilities across models and chooses the highest mean probability (requires predict_proba).",
    "Stacking": "Uses out-of-fold predictions from diverse base estimators as inputs to a meta-learner (Logistic Regression / Ridge).",
    "Bootstrap Sampling": "Sampling n rows from the training set WITH replacement (~63.2% unique rows per tree), leaving out-of-bag rows untouched.",
    "Feature Sampling": "Selecting a random subset of features at each split (e.g., Random Forest / Extra Trees) to decorrelate trees and cut variance.",
}

ENSEMBLE_CLF_NAMES = [
    "Voting Classifier",
    "Bagging Classifier",
    "Random Forest",
    "Extra Trees",
    "AdaBoost",
    "Gradient Boosting",
    "Stacking Classifier",
    "XGBoost Classifier",
]

ENSEMBLE_REG_NAMES = [
    "Voting Regressor",
    "Bagging Regressor",
    "Random Forest Regressor",
    "Extra Trees Regressor",
    "AdaBoost Regressor",
    "Gradient Boosting Regressor",
    "Stacking Regressor",
    "XGBoost Regressor",
]

BASE_CLF_OPTIONS = ["Logistic Regression", "Decision Tree", "KNN", "Gaussian Naive Bayes", "SVM"]
BASE_REG_OPTIONS = ["Ridge Regression", "Decision Tree", "KNN", "SVR"]


@dataclass
class EnsembleComparisonResult:
    """Verified comparison between ensemble model and its individual base estimators."""

    task: str  # "classification" | "regression"
    ensemble_name: str
    primary_metric: str
    ensemble_score: float
    best_single_score: Optional[float]
    gain_vs_best_single: Optional[float]
    comparison_df: pd.DataFrame
    n_train: int
    n_test: int
    active_features: List[str]
    skipped_cols: List[str]
    warnings: List[str] = field(default_factory=list)


def _make_base_clf(name: str, random_state: int) -> Any:
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=1000, random_state=random_state)
    if name == "Decision Tree":
        return DecisionTreeClassifier(max_depth=6, random_state=random_state)
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=5)
    if name == "Gaussian Naive Bayes":
        return GaussianNB()
    if name == "SVM":
        return SVC(kernel="rbf", probability=True, random_state=random_state)
    return DecisionTreeClassifier(max_depth=6, random_state=random_state)


def _make_base_reg(name: str, random_state: int) -> Any:
    if name == "Ridge Regression":
        return Ridge(alpha=1.0)
    if name == "Decision Tree":
        return DecisionTreeRegressor(max_depth=6, random_state=random_state)
    if name == "KNN":
        return KNeighborsRegressor(n_neighbors=5)
    if name == "SVR":
        return SVR(kernel="rbf")
    return DecisionTreeRegressor(max_depth=6, random_state=random_state)


def _build_ensemble_and_bases(
    task: str,
    ensemble_name: str,
    params: Dict[str, Any],
    random_state: int,
    min_class_count: int = 5,
) -> tuple[Any, List[tuple[str, Any]]]:
    n_est = int(params.get("n_estimators", 50))
    lr = float(params.get("learning_rate", 0.1))
    max_d = int(params.get("max_depth", 5))
    max_d_opt = None if max_d <= 0 else max_d

    if task == "classification":
        base_names = list(params.get("base_models", ["Logistic Regression", "Decision Tree", "KNN"]))
        if ensemble_name == "Voting Classifier":
            if len(base_names) < 2:
                raise ValueError("Voting Classifier requires at least 2 base estimators.")
            pairs = [(n, _make_base_clf(n, random_state)) for n in base_names]
            est_list = [(f"b{i}", m) for i, (_, m) in enumerate(pairs)]
            return VotingClassifier(estimators=est_list, voting=str(params.get("voting", "soft"))), pairs

        if ensemble_name == "Stacking Classifier":
            if len(base_names) < 2:
                raise ValueError("Stacking Classifier requires at least 2 base estimators.")
            if min_class_count < 2:
                raise ValueError("Stacking Classifier requires at least 2 samples per class in training split.")
            cv_k = max(2, min(int(params.get("cv", 3)), min_class_count))
            pairs = [(n, _make_base_clf(n, random_state)) for n in base_names]
            est_list = [(f"b{i}", m) for i, (_, m) in enumerate(pairs)]
            return StackingClassifier(estimators=est_list, final_estimator=LogisticRegression(max_iter=1000, random_state=random_state), cv=cv_k, n_jobs=-1), pairs

        if ensemble_name == "Bagging Classifier":
            b_name = str(params.get("base_estimator", "Decision Tree"))
            base = _make_base_clf(b_name, random_state)
            return BaggingClassifier(estimator=base, n_estimators=n_est, max_samples=float(params.get("max_samples", 0.8)), random_state=random_state, n_jobs=-1), [(f"Single {b_name}", _make_base_clf(b_name, random_state))]

        if ensemble_name == "Random Forest":
            return RandomForestClassifier(n_estimators=n_est, max_depth=max_d_opt, random_state=random_state, n_jobs=-1), [("Single Decision Tree", DecisionTreeClassifier(max_depth=max_d_opt, random_state=random_state))]

        if ensemble_name == "Extra Trees":
            return ExtraTreesClassifier(n_estimators=n_est, max_depth=max_d_opt, random_state=random_state, n_jobs=-1), [("Single Decision Tree", DecisionTreeClassifier(max_depth=max_d_opt, random_state=random_state))]

        if ensemble_name == "AdaBoost":
            return AdaBoostClassifier(n_estimators=n_est, learning_rate=lr, random_state=random_state), [("Single Stump (depth=1)", DecisionTreeClassifier(max_depth=1, random_state=random_state))]

        if ensemble_name == "Gradient Boosting":
            return GradientBoostingClassifier(n_estimators=n_est, learning_rate=lr, max_depth=max(1, min(8, max_d)), random_state=random_state), [("Single Shallow Tree", DecisionTreeClassifier(max_depth=max(1, min(8, max_d)), random_state=random_state))]

        if ensemble_name == "XGBoost Classifier":
            if not is_xgboost_available():
                raise ImportError("Optional package 'xgboost' is not installed. Run `pip install xgboost`.")
            from xgboost import XGBClassifier

            return XGBClassifier(n_estimators=n_est, learning_rate=lr, max_depth=max(1, min(10, max_d)), random_state=random_state, eval_metric="logloss"), [("Single Tree", DecisionTreeClassifier(max_depth=max(1, min(10, max_d)), random_state=random_state))]

    else:
        base_names = list(params.get("base_models", ["Ridge Regression", "Decision Tree", "KNN"]))
        if ensemble_name == "Voting Regressor":
            if len(base_names) < 2:
                raise ValueError("Voting Regressor requires at least 2 base estimators.")
            pairs = [(n, _make_base_reg(n, random_state)) for n in base_names]
            est_list = [(f"b{i}", m) for i, (_, m) in enumerate(pairs)]
            return VotingRegressor(estimators=est_list), pairs

        if ensemble_name == "Stacking Regressor":
            if len(base_names) < 2:
                raise ValueError("Stacking Regressor requires at least 2 base estimators.")
            cv_k = max(2, min(int(params.get("cv", 3)), 5))
            pairs = [(n, _make_base_reg(n, random_state)) for n in base_names]
            est_list = [(f"b{i}", m) for i, (_, m) in enumerate(pairs)]
            return StackingRegressor(estimators=est_list, final_estimator=Ridge(alpha=1.0), cv=cv_k, n_jobs=-1), pairs

        if ensemble_name == "Bagging Regressor":
            b_name = str(params.get("base_estimator", "Decision Tree"))
            base = _make_base_reg(b_name, random_state)
            return BaggingRegressor(estimator=base, n_estimators=n_est, max_samples=float(params.get("max_samples", 0.8)), random_state=random_state, n_jobs=-1), [(f"Single {b_name}", _make_base_reg(b_name, random_state))]

        if ensemble_name == "Random Forest Regressor":
            return RandomForestRegressor(n_estimators=n_est, max_depth=max_d_opt, random_state=random_state, n_jobs=-1), [("Single Decision Tree", DecisionTreeRegressor(max_depth=max_d_opt, random_state=random_state))]

        if ensemble_name == "Extra Trees Regressor":
            return ExtraTreesRegressor(n_estimators=n_est, max_depth=max_d_opt, random_state=random_state, n_jobs=-1), [("Single Decision Tree", DecisionTreeRegressor(max_depth=max_d_opt, random_state=random_state))]

        if ensemble_name == "AdaBoost Regressor":
            return AdaBoostRegressor(n_estimators=n_est, learning_rate=lr, random_state=random_state), [("Single Shallow Tree", DecisionTreeRegressor(max_depth=3, random_state=random_state))]

        if ensemble_name == "Gradient Boosting Regressor":
            return GradientBoostingRegressor(n_estimators=n_est, learning_rate=lr, max_depth=max(1, min(8, max_d)), random_state=random_state), [("Single Shallow Tree", DecisionTreeRegressor(max_depth=max(1, min(8, max_d)), random_state=random_state))]

        if ensemble_name == "XGBoost Regressor":
            if not is_xgboost_available():
                raise ImportError("Optional package 'xgboost' is not installed. Run `pip install xgboost`.")
            from xgboost import XGBRegressor

            return XGBRegressor(n_estimators=n_est, learning_rate=lr, max_depth=max(1, min(10, max_d)), random_state=random_state), [("Single Tree", DecisionTreeRegressor(max_depth=max(1, min(10, max_d)), random_state=random_state))]

    raise ValueError(f"Unsupported ensemble '{ensemble_name}' for task '{task}'.")


def run_ensemble_experiment(
    df: pd.DataFrame,
    selected_features: List[str],
    target_col: str,
    task: str,
    ensemble_name: str,
    params: Optional[Dict[str, Any]] = None,
    prep_config: Optional[PreprocessingConfig] = None,
    random_state: int = RANDOM_STATE,
) -> EnsembleComparisonResult:
    """Train the selected ensemble AND its base estimators on identical train/test splits."""
    if task not in ("classification", "regression"):
        raise ValueError("Task must be 'classification' or 'regression'.")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")

    valid = [c for c in selected_features if c in df.columns and c != target_col]
    if not valid:
        raise ValueError("Select at least one non-target input feature.")

    warnings: List[str] = []
    base_cfg = prep_config or PreprocessingConfig(random_state=random_state)
    work = df.copy()
    if base_cfg.drop_duplicates:
        work = work.drop_duplicates(keep="first").reset_index(drop=True)

    if task == "regression":
        y_num = pd.to_numeric(work[target_col], errors="coerce")
        if y_num.notna().sum() == 0:
            raise ValueError(f"Target '{target_col}' is not numeric for regression.")
        work["_t_tmp"] = y_num
        work = work.dropna(subset=["_t_tmp"]).reset_index(drop=True)
        y = work["_t_tmp"].to_numpy(dtype=np.float64)
        stratify_arg = None
    else:
        work = work.dropna(subset=[target_col]).reset_index(drop=True)
        if infer_task_type(work[target_col]) == "regression":
            raise ValueError(f"Target '{target_col}' looks continuous/regression. Switch task to Regression.")
        le = LabelEncoder()
        y = le.fit_transform(work[target_col].astype(str))
        if len(le.classes_) < 2:
            raise ValueError("Classification requires at least 2 target classes.")
        vc = pd.Series(y).value_counts()
        n_test = int(np.ceil(len(work) * base_cfg.test_size))
        stratify_arg = y if (base_cfg.stratify and int(vc.min()) >= 2 and n_test >= len(le.classes_) and (len(work) - n_test) >= len(le.classes_)) else None

    if len(work) < 10:
        raise ValueError("At least 10 usable rows are required for ensemble comparison.")

    X_train, X_test, y_train, y_test = train_test_split(
        work[valid], y, test_size=base_cfg.test_size, random_state=random_state, stratify=stratify_arg
    )

    num_c, cat_c, bool_c, skipped_c = [], [], [], []
    for col in valid:
        ct = detect_column_type(X_train[col])
        if ct == "numerical":
            num_c.append(col)
        elif ct == "boolean":
            bool_c.append(col)
        elif ct == "categorical":
            cat_c.append(col)
        else:
            skipped_c.append(col)
            warnings.append(f"Skipped column '{col}' ({ct}).")

    active = num_c + bool_c + cat_c
    if not active:
        raise ValueError("No usable numerical, boolean, or categorical features remain.")

    eff_cfg = PreprocessingConfig(
        num_imputer=base_cfg.num_imputer,
        num_constant_value=base_cfg.num_constant_value,
        cat_imputer=base_cfg.cat_imputer,
        cat_constant_value=base_cfg.cat_constant_value,
        bool_imputer=base_cfg.bool_imputer,
        bool_constant_value=base_cfg.bool_constant_value,
        scaler="standard" if base_cfg.scaler == "none" else base_cfg.scaler,
        encoder=base_cfg.encoder,
    )

    min_cls = int(pd.Series(y_train).value_counts().min()) if task == "classification" else 5
    ensemble_est, base_pairs = _build_ensemble_and_bases(
        task, ensemble_name, dict(params or {}), random_state, min_class_count=min_cls
    )

    rows: List[Dict[str, Any]] = []
    primary_metric = "Accuracy" if task == "classification" else "R²"

    def _fit_eval(label: str, role: str, estimator: Any) -> float:
        prep = build_preprocessor(num_c, cat_c, bool_c, eff_cfg)
        pipe = Pipeline([("preprocess", prep), ("model", estimator)])
        t0 = time.perf_counter()
        pipe.fit(X_train[active], y_train)
        train_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        y_pred = pipe.predict(X_test[active])
        pred_ms = (time.perf_counter() - t1) * 1000.0

        if task == "classification":
            acc = float(accuracy_score(y_test, y_pred))
            f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
            rows.append(
                {
                    "Model": label,
                    "Role": role,
                    "Accuracy": round(acc, 4),
                    "F1 (weighted)": round(f1, 4),
                    "Train Time (ms)": round(train_ms, 2),
                    "Predict Time (ms)": round(pred_ms, 2),
                }
            )
            return acc
        r2 = float(r2_score(y_test, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae = float(mean_absolute_error(y_test, y_pred))
        rows.append(
            {
                "Model": label,
                "Role": role,
                "R²": round(r2, 4),
                "RMSE": round(rmse, 4),
                "MAE": round(mae, 4),
                "Train Time (ms)": round(train_ms, 2),
                "Predict Time (ms)": round(pred_ms, 2),
            }
        )
        return r2

    single_scores = [_fit_eval(b_name, "Base / Single", b_est) for b_name, b_est in base_pairs]
    ens_score = _fit_eval(ensemble_name, "Ensemble", ensemble_est)

    best_single = max(single_scores) if single_scores else None
    gain = round(ens_score - best_single, 4) if best_single is not None else None
    comp_df = pd.DataFrame(rows).sort_values(primary_metric, ascending=False).reset_index(drop=True)

    return EnsembleComparisonResult(
        task=task,
        ensemble_name=ensemble_name,
        primary_metric=primary_metric,
        ensemble_score=round(ens_score, 4),
        best_single_score=round(best_single, 4) if best_single is not None else None,
        gain_vs_best_single=gain,
        comparison_df=comp_df,
        n_train=len(X_train),
        n_test=len(X_test),
        active_features=active,
        skipped_cols=skipped_c,
        warnings=warnings,
    )
