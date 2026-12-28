"""Classification Training & Evaluation Engine (Phase 4).

Strictly wraps preprocessing and estimator inside a Scikit-learn ``Pipeline``
fitted ONLY on ``X_train`` to prevent data leakage. Supports binary and
multiclass targets with accurate ROC/AUC, PR/AP, confusion matrices,
classification reports, timing, and mapped feature importance.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, label_binarize

from core.feature_analyzer import detect_column_type
from core.feature_selector import map_transformed_to_original
from core.model_factory import CLASSIFICATION_REGISTRY, build_classifier
from core.preprocessing import PreprocessingConfig, build_preprocessor
from utils.constants import RANDOM_STATE
from utils.helpers import infer_task_type


@dataclass
class CurveEntry:
    label: str
    x: np.ndarray
    y: np.ndarray
    score: float


@dataclass
class ClassificationEvalResult:
    """Complete verified evaluation results for a trained classification pipeline."""

    algorithm: str
    params: Dict[str, Any]
    pipeline: Pipeline
    class_labels: List[str]
    is_binary: bool
    feature_columns_in: List[str]
    active_original_features: List[str]
    skipped_cols: List[str]
    n_train: int
    n_test: int
    accuracy: float
    precision_weighted: float
    recall_weighted: float
    f1_weighted: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    roc_auc: Optional[float]
    train_time_ms: float
    predict_time_ms: float
    cm: np.ndarray
    report_df: pd.DataFrame
    roc_curves: List[CurveEntry]
    pr_curves: List[CurveEntry]
    predictions_df: pd.DataFrame
    importance_method: str
    importance_df: pd.DataFrame
    importance_note: str
    stratified_applied: bool
    warnings: List[str] = field(default_factory=list)


def _prepare_effective_prep(algorithm: str, base_cfg: PreprocessingConfig) -> Tuple[PreprocessingConfig, List[str]]:
    meta = CLASSIFICATION_REGISTRY[algorithm]
    notes: List[str] = []
    scaler = base_cfg.scaler
    if meta.requires_non_negative and scaler != "minmax":
        scaler = "minmax"
        notes.append(f"Applied MinMaxScaler automatically so '{algorithm}' receives non-negative inputs.")
    elif meta.needs_scaling and scaler == "none":
        scaler = "standard"
        notes.append(f"Applied StandardScaler automatically because '{algorithm}' benefits from feature scaling.")

    eff = PreprocessingConfig(
        drop_duplicates=base_cfg.drop_duplicates,
        drop_missing_target=True,
        num_imputer=base_cfg.num_imputer,
        num_constant_value=max(0.0, base_cfg.num_constant_value) if meta.requires_non_negative else base_cfg.num_constant_value,
        cat_imputer=base_cfg.cat_imputer,
        cat_constant_value=base_cfg.cat_constant_value,
        bool_imputer=base_cfg.bool_imputer,
        bool_constant_value=max(0, base_cfg.bool_constant_value) if meta.requires_non_negative else base_cfg.bool_constant_value,
        scaler=scaler,
        encoder=base_cfg.encoder,
        onehot_drop_first=base_cfg.onehot_drop_first,
        onehot_max_categories=base_cfg.onehot_max_categories,
        test_size=base_cfg.test_size,
        random_state=base_cfg.random_state,
        stratify=base_cfg.stratify,
    )
    return eff, notes


def _compute_curves(
    y_test_enc: np.ndarray,
    y_proba: Optional[np.ndarray],
    class_labels: List[str],
    is_binary: bool,
) -> Tuple[List[CurveEntry], List[CurveEntry], Optional[float]]:
    if y_proba is None:
        return [], [], None

    roc_entries: List[CurveEntry] = []
    pr_entries: List[CurveEntry] = []
    overall_auc: Optional[float] = None
    n_classes = len(class_labels)

    try:
        if is_binary and y_proba.shape[1] == 2:
            pos_scores = y_proba[:, 1]
            if len(np.unique(y_test_enc)) == 2:
                fpr, tpr, _ = roc_curve(y_test_enc, pos_scores)
                auc_val = float(roc_auc_score(y_test_enc, pos_scores))
                overall_auc = auc_val
                roc_entries.append(CurveEntry(label=f"Positive class ({class_labels[1]})", x=fpr, y=tpr, score=auc_val))

                prec, rec, _ = precision_recall_curve(y_test_enc, pos_scores)
                ap_val = float(average_precision_score(y_test_enc, pos_scores))
                pr_entries.append(CurveEntry(label=f"Positive class ({class_labels[1]})", x=rec, y=prec, score=ap_val))
        else:
            y_bin = label_binarize(y_test_enc, classes=list(range(n_classes)))
            aucs = []
            for idx, cls_name in enumerate(class_labels):
                if idx >= y_proba.shape[1] or len(np.unique(y_bin[:, idx])) < 2:
                    continue
                fpr, tpr, _ = roc_curve(y_bin[:, idx], y_proba[:, idx])
                auc_i = float(roc_auc_score(y_bin[:, idx], y_proba[:, idx]))
                aucs.append(auc_i)
                roc_entries.append(CurveEntry(label=f"Class {cls_name} (OvR)", x=fpr, y=tpr, score=auc_i))

                prec, rec, _ = precision_recall_curve(y_bin[:, idx], y_proba[:, idx])
                ap_i = float(average_precision_score(y_bin[:, idx], y_proba[:, idx]))
                pr_entries.append(CurveEntry(label=f"Class {cls_name} (OvR)", x=rec, y=prec, score=ap_i))
            if aucs:
                overall_auc = float(np.mean(aucs))
    except Exception:
        return [], [], None

    return roc_entries, pr_entries, overall_auc


def _compute_importance(
    pipe: Pipeline,
    X_test: pd.DataFrame,
    y_test_enc: np.ndarray,
    active_orig: List[str],
    random_state: int,
) -> Tuple[str, pd.DataFrame, str]:
    fitted_prep = pipe.named_steps["preprocess"]
    fitted_model = pipe.named_steps["model"]
    raw_names = [str(n) for n in fitted_prep.get_feature_names_out()]
    orig_mapped = [map_transformed_to_original(n, active_orig) for n in raw_names]

    if hasattr(fitted_model, "coef_"):
        coef = np.asarray(fitted_model.coef_, dtype=float)
        mag = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
        df_tmp = pd.DataFrame({"Feature": orig_mapped, "Importance": mag})
        agg = (
            df_tmp.groupby("Feature", as_index=False)["Importance"]
            .sum()
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )
        agg["Importance"] = agg["Importance"].round(5)
        return (
            "Linear Coefficients (|coef_|)",
            agg,
            "Summed absolute linear coefficients mapped back to original dataset columns.",
        )

    if hasattr(fitted_model, "feature_importances_"):
        imps = np.asarray(fitted_model.feature_importances_, dtype=float)
        df_tmp = pd.DataFrame({"Feature": orig_mapped, "Importance": imps})
        agg = (
            df_tmp.groupby("Feature", as_index=False)["Importance"]
            .sum()
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )
        agg["Importance"] = agg["Importance"].round(5)
        return (
            "Impurity-Based Feature Importance",
            agg,
            "Native tree split-impurity reduction mapped back to original columns (note: can be biased toward high cardinality).",
        )

    perm = permutation_importance(
        pipe,
        X_test[active_orig],
        y_test_enc,
        scoring="accuracy",
        n_repeats=6,
        random_state=random_state,
        n_jobs=-1,
    )
    agg = (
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
    return (
        "Permutation Importance (Held-Out Test Set)",
        agg,
        "Mean drop in test Accuracy when each original column is shuffled (model has no native feature importance).",
    )


def evaluate_classification_model(
    df: pd.DataFrame,
    selected_features: List[str],
    target_col: str,
    algorithm: str,
    params: Optional[Dict[str, Any]] = None,
    prep_config: Optional[PreprocessingConfig] = None,
    random_state: int = RANDOM_STATE,
    compute_importance: bool = True,
) -> ClassificationEvalResult:
    """Train, predict, and thoroughly evaluate any supported classification algorithm."""
    if algorithm not in CLASSIFICATION_REGISTRY:
        raise ValueError(f"Unsupported classification algorithm: '{algorithm}'.")
    if df is None or df.empty:
        raise ValueError("Dataset is empty.")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' does not exist in dataset.")

    valid_features = [c for c in selected_features if c in df.columns and c != target_col]
    if not valid_features:
        raise ValueError("Select at least one non-target input feature.")

    base_cfg = prep_config or PreprocessingConfig(random_state=random_state)
    eff_cfg, warnings = _prepare_effective_prep(algorithm, base_cfg)

    work_df = df.copy()
    if eff_cfg.drop_duplicates:
        n_dup = int(work_df.duplicated().sum())
        if n_dup > 0:
            work_df = work_df.drop_duplicates(keep="first").reset_index(drop=True)

    n_miss_t = int(work_df[target_col].isna().sum())
    if n_miss_t > 0:
        work_df = work_df.dropna(subset=[target_col]).reset_index(drop=True)
        warnings.append(f"Dropped {n_miss_t} row(s) with missing target values.")

    if len(work_df) < 8:
        raise ValueError(f"Need at least 8 usable rows for classification evaluation (found {len(work_df)}).")

    inferred = infer_task_type(work_df[target_col])
    if inferred == "regression":
        raise ValueError(
            f"Target column '{target_col}' appears to be continuous/regression ({work_df[target_col].nunique()} unique values). "
            "Choose a discrete categorical target for classification."
        )

    le = LabelEncoder()
    y_str = work_df[target_col].astype(str)
    y_enc = le.fit_transform(y_str)
    class_labels = [str(c) for c in le.classes_]
    n_classes = len(class_labels)
    if n_classes < 2:
        raise ValueError(f"Target column '{target_col}' has only {n_classes} class; classification requires ≥ 2 classes.")
    is_binary = n_classes == 2

    X = work_df[valid_features].copy()

    vc = pd.Series(y_enc).value_counts()
    n_test_est = int(np.ceil(len(work_df) * eff_cfg.test_size))
    stratify_arg = None
    stratified_applied = False
    if eff_cfg.stratify and int(vc.min()) >= 2 and n_test_est >= n_classes and (len(work_df) - n_test_est) >= n_classes:
        stratify_arg = y_enc
        stratified_applied = True
    elif eff_cfg.stratify:
        warnings.append("Stratified split could not be applied due to small class/test counts; used random split.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=eff_cfg.test_size, random_state=random_state, stratify=stratify_arg
    )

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
            warnings.append(f"Skipped column '{col}' ({ct}) during training.")

    active_orig = num_cols + bool_cols + cat_cols
    if not active_orig:
        raise ValueError("No usable numerical, boolean, or categorical features remain in the training split.")

    # Guard KNN n_neighbors against small training sets
    effective_params = dict(params or {})
    if algorithm == "K-Nearest Neighbors":
        req_k = int(effective_params.get("n_neighbors", 5))
        if req_k > len(X_train):
            effective_params["n_neighbors"] = max(1, len(X_train))
            warnings.append(f"Reduced KNN n_neighbors from {req_k} to {len(X_train)} to fit training set size.")

    min_train_cls = int(pd.Series(y_train).value_counts().min())

    preprocessor = build_preprocessor(num_cols, cat_cols, bool_cols, eff_cfg)
    estimator = build_classifier(
        algorithm=algorithm,
        params=effective_params,
        random_state=random_state,
        min_class_count=min_train_cls,
    )
    pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])

    t0 = time.perf_counter()
    pipe.fit(X_train[active_orig], y_train)
    train_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    y_pred = pipe.predict(X_test[active_orig])
    pred_ms = (time.perf_counter() - t1) * 1000.0

    y_proba: Optional[np.ndarray] = None
    if algorithm == "Voting Classifier" and str(effective_params.get("voting", "soft")) == "hard":
        warnings.append(
            "Hard voting does not produce probability estimates; ROC and Precision-Recall curves are skipped."
        )
    elif hasattr(pipe, "predict_proba"):
        try:
            y_proba = pipe.predict_proba(X_test[active_orig])
        except Exception:
            y_proba = None
            warnings.append(f"Probability scores unavailable for '{algorithm}' with current settings; ROC/PR curves skipped.")

    acc = float(accuracy_score(y_test, y_pred))
    prec_w = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    rec_w = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_w = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    prec_m = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec_m = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1_m = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    label_indices = list(range(n_classes))
    cm = confusion_matrix(y_test, y_pred, labels=label_indices)

    rep_dict = classification_report(
        y_test,
        y_pred,
        labels=label_indices,
        target_names=class_labels,
        output_dict=True,
        zero_division=0,
    )
    rep_rows = []
    for k, v in rep_dict.items():
        if isinstance(v, dict):
            rep_rows.append(
                {
                    "Class / Avg": k,
                    "Precision": round(float(v["precision"]), 4),
                    "Recall": round(float(v["recall"]), 4),
                    "F1-Score": round(float(v["f1-score"]), 4),
                    "Support": int(v["support"]),
                }
            )
    report_df = pd.DataFrame(rep_rows)

    roc_entries, pr_entries, overall_auc = _compute_curves(y_test, y_proba, class_labels, is_binary)

    pred_df = pd.DataFrame(
        {
            "Actual": [class_labels[int(i)] for i in y_test],
            "Predicted": [class_labels[int(i)] for i in y_pred],
            "Correct": y_test == y_pred,
        },
        index=X_test.index,
    )
    if y_proba is not None:
        pred_df["Confidence"] = np.round(np.max(y_proba, axis=1), 4)

    if compute_importance:
        imp_method, imp_df, imp_note = _compute_importance(pipe, X_test, y_test, active_orig, random_state)
    else:
        imp_method, imp_df, imp_note = "Disabled", pd.DataFrame(), ""

    return ClassificationEvalResult(
        algorithm=algorithm,
        params=effective_params,
        pipeline=pipe,
        class_labels=class_labels,
        is_binary=is_binary,
        feature_columns_in=valid_features,
        active_original_features=active_orig,
        skipped_cols=skipped_cols,
        n_train=len(X_train),
        n_test=len(X_test),
        accuracy=round(acc, 4),
        precision_weighted=round(prec_w, 4),
        recall_weighted=round(rec_w, 4),
        f1_weighted=round(f1_w, 4),
        precision_macro=round(prec_m, 4),
        recall_macro=round(rec_m, 4),
        f1_macro=round(f1_m, 4),
        roc_auc=round(overall_auc, 4) if overall_auc is not None else None,
        train_time_ms=round(train_ms, 2),
        predict_time_ms=round(pred_ms, 2),
        cm=cm,
        report_df=report_df,
        roc_curves=roc_entries,
        pr_curves=pr_entries,
        predictions_df=pred_df,
        importance_method=imp_method,
        importance_df=imp_df,
        importance_note=imp_note,
        stratified_applied=stratified_applied,
        warnings=warnings,
    )
