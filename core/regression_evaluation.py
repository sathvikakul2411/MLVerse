"""Regression Training, Evaluation & Comparison Engine (Phase 5).

Wraps preprocessing and estimator inside a Scikit-learn ``Pipeline`` fitted
strictly on ``X_train`` to prevent data leakage. Computes MAE, MSE, RMSE, R²,
residuals, timing, mapped feature importance, and fair multi-model comparison.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from core.feature_analyzer import detect_column_type
from core.feature_selector import map_transformed_to_original
from core.preprocessing import PreprocessingConfig, build_preprocessor
from core.regression_factory import REGRESSION_REGISTRY, build_regressor
from utils.constants import RANDOM_STATE


@dataclass
class RegressionEvalResult:
    """Verified evaluation results for a trained regression pipeline."""

    algorithm: str
    params: Dict[str, Any]
    pipeline: Pipeline
    feature_columns_in: List[str]
    active_original_features: List[str]
    skipped_cols: List[str]
    n_train: int
    n_test: int
    mae: float
    mse: float
    rmse: float
    r2: float
    train_time_ms: float
    predict_time_ms: float
    y_test: np.ndarray
    y_pred: np.ndarray
    residuals: np.ndarray
    predictions_df: pd.DataFrame
    importance_method: str
    importance_df: pd.DataFrame
    importance_note: str
    warnings: List[str] = field(default_factory=list)


def _prepare_effective_prep(algorithm: str, base_cfg: PreprocessingConfig) -> Tuple[PreprocessingConfig, List[str]]:
    meta = REGRESSION_REGISTRY[algorithm]
    notes: List[str] = []
    scaler = base_cfg.scaler
    if meta.needs_scaling and scaler == "none":
        scaler = "standard"
        notes.append(f"Applied StandardScaler automatically because '{algorithm}' benefits from feature scaling.")
    eff = PreprocessingConfig(
        drop_duplicates=base_cfg.drop_duplicates,
        drop_missing_target=True,
        num_imputer=base_cfg.num_imputer,
        num_constant_value=base_cfg.num_constant_value,
        cat_imputer=base_cfg.cat_imputer,
        cat_constant_value=base_cfg.cat_constant_value,
        bool_imputer=base_cfg.bool_imputer,
        bool_constant_value=base_cfg.bool_constant_value,
        scaler=scaler,
        encoder=base_cfg.encoder,
        onehot_drop_first=base_cfg.onehot_drop_first,
        onehot_max_categories=base_cfg.onehot_max_categories,
        test_size=base_cfg.test_size,
        random_state=base_cfg.random_state,
        stratify=False,  # never stratify continuous regression targets
    )
    return eff, notes


def _validate_and_split_regression(
    df: pd.DataFrame,
    selected_features: List[str],
    target_col: str,
    base_cfg: PreprocessingConfig,
    random_state: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, List[str], List[str], List[str], List[str], List[str]]:
    if df is None or df.empty:
        raise ValueError("Dataset is empty.")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' does not exist in dataset.")

    valid_features = [c for c in selected_features if c in df.columns and c != target_col]
    if not valid_features:
        raise ValueError("Select at least one non-target input feature.")

    warnings: List[str] = []
    work_df = df.copy()
    if base_cfg.drop_duplicates:
        n_dup = int(work_df.duplicated().sum())
        if n_dup > 0:
            work_df = work_df.drop_duplicates(keep="first").reset_index(drop=True)

    # Validate numeric target
    y_num = pd.to_numeric(work_df[target_col], errors="coerce")
    if y_num.notna().sum() == 0:
        raise ValueError(
            f"Target column '{target_col}' is not numeric. Regression requires a continuous numeric target."
        )
    non_numeric_bad = int(work_df[target_col].notna().sum() - y_num.notna().sum())
    if non_numeric_bad > 0:
        warnings.append(f"Ignored {non_numeric_bad} non-numeric target row(s) in '{target_col}'.")

    work_df["_reg_target_tmp_"] = y_num
    n_miss_t = int(work_df["_reg_target_tmp_"].isna().sum())
    if n_miss_t > 0:
        work_df = work_df.dropna(subset=["_reg_target_tmp_"]).reset_index(drop=True)
        warnings.append(f"Dropped {n_miss_t} row(s) with missing target values.")

    if len(work_df) < 8:
        raise ValueError(f"Need at least 8 usable rows for regression evaluation (found {len(work_df)}).")

    if work_df["_reg_target_tmp_"].nunique() < 2:
        raise ValueError(f"Target column '{target_col}' is constant; regression requires varying numeric targets.")

    X = work_df[valid_features].copy()
    y = work_df["_reg_target_tmp_"].to_numpy(dtype=np.float64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=base_cfg.test_size, random_state=random_state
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

    if not (num_cols or cat_cols or bool_cols):
        raise ValueError("No usable numerical, boolean, or categorical features remain in the training split.")

    return X_train, X_test, y_train, y_test, num_cols, cat_cols, bool_cols, skipped_cols, warnings


def _compute_regression_importance(
    pipe: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    active_orig: List[str],
    random_state: int,
) -> Tuple[str, pd.DataFrame, str]:
    fitted_prep = pipe.named_steps["preprocess"]
    fitted_model = pipe.named_steps["model"]
    raw_names = [str(n) for n in fitted_prep.get_feature_names_out()]
    orig_mapped = [map_transformed_to_original(n, active_orig) for n in raw_names]

    if hasattr(fitted_model, "coef_"):
        coef = np.asarray(fitted_model.coef_, dtype=float).ravel()
        df_tmp = pd.DataFrame({"Feature": orig_mapped, "Importance": np.abs(coef)})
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
        imps = np.asarray(fitted_model.feature_importances_, dtype=float).ravel()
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
            "Native tree variance-reduction importance mapped back to original columns (can favor high cardinality).",
        )

    perm = permutation_importance(
        pipe,
        X_test[active_orig],
        y_test,
        scoring="r2",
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
        "Mean drop in test R² when each original column is shuffled (model has no native feature importance).",
    )


def evaluate_regression_model(
    df: pd.DataFrame,
    selected_features: List[str],
    target_col: str,
    algorithm: str,
    params: Optional[Dict[str, Any]] = None,
    prep_config: Optional[PreprocessingConfig] = None,
    random_state: int = RANDOM_STATE,
    compute_importance: bool = True,
) -> RegressionEvalResult:
    """Train, predict, and evaluate a regression algorithm inside a leakage-free Pipeline."""
    if algorithm not in REGRESSION_REGISTRY:
        raise ValueError(f"Unsupported regression algorithm: '{algorithm}'.")

    base_cfg = prep_config or PreprocessingConfig(random_state=random_state)
    eff_cfg, prep_notes = _prepare_effective_prep(algorithm, base_cfg)

    X_train, X_test, y_train, y_test, num_cols, cat_cols, bool_cols, skipped_cols, warnings = (
        _validate_and_split_regression(df, selected_features, target_col, eff_cfg, random_state)
    )
    warnings = prep_notes + warnings
    active_orig = num_cols + bool_cols + cat_cols

    effective_params = dict(params or {})
    if algorithm == "KNN Regressor":
        req_k = int(effective_params.get("n_neighbors", 5))
        if req_k > len(X_train):
            effective_params["n_neighbors"] = max(1, len(X_train))
            warnings.append(f"Reduced KNN n_neighbors from {req_k} to {len(X_train)} to fit training size.")

    if algorithm == "Polynomial Regression":
        deg = int(effective_params.get("degree", 2))
        n_est_in = len(num_cols) + len(bool_cols) + len(cat_cols)
        if n_est_in > 12 and deg >= 3:
            effective_params["degree"] = 2
            warnings.append(
                f"Capped Polynomial degree from {deg} to 2 because {n_est_in} input features would cause feature explosion."
            )

    preprocessor = build_preprocessor(num_cols, cat_cols, bool_cols, eff_cfg)
    estimator = build_regressor(algorithm=algorithm, params=effective_params, random_state=random_state)
    pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])

    t0 = time.perf_counter()
    pipe.fit(X_train[active_orig], y_train)
    train_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    y_pred = np.asarray(pipe.predict(X_test[active_orig]), dtype=np.float64)
    pred_ms = (time.perf_counter() - t1) * 1000.0

    residuals = y_test - y_pred
    mae = float(mean_absolute_error(y_test, y_pred))
    mse = float(mean_squared_error(y_test, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, y_pred))

    pred_df = pd.DataFrame(
        {
            "Actual": np.round(y_test, 4),
            "Predicted": np.round(y_pred, 4),
            "Residual (Actual - Pred)": np.round(residuals, 4),
            "Abs Error": np.round(np.abs(residuals), 4),
        },
        index=X_test.index,
    )

    if compute_importance:
        imp_method, imp_df, imp_note = _compute_regression_importance(pipe, X_test, y_test, active_orig, random_state)
    else:
        imp_method, imp_df, imp_note = "Disabled", pd.DataFrame(), ""

    return RegressionEvalResult(
        algorithm=algorithm,
        params=effective_params,
        pipeline=pipe,
        feature_columns_in=[c for c in selected_features if c in df.columns and c != target_col],
        active_original_features=active_orig,
        skipped_cols=skipped_cols,
        n_train=len(X_train),
        n_test=len(X_test),
        mae=round(mae, 4),
        mse=round(mse, 4),
        rmse=round(rmse, 4),
        r2=round(r2, 4),
        train_time_ms=round(train_ms, 2),
        predict_time_ms=round(pred_ms, 2),
        y_test=y_test,
        y_pred=y_pred,
        residuals=residuals,
        predictions_df=pred_df,
        importance_method=imp_method,
        importance_df=imp_df,
        importance_note=imp_note,
        warnings=warnings,
    )


def compare_regression_models(
    df: pd.DataFrame,
    selected_features: List[str],
    target_col: str,
    algorithms: List[str],
    prep_config: Optional[PreprocessingConfig] = None,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, List[str]]:
    """Compare multiple regression models on the exact same train/test split."""
    if not algorithms:
        raise ValueError("Select at least one regression algorithm to compare.")

    base_cfg = prep_config or PreprocessingConfig(random_state=random_state)
    warnings: List[str] = []
    rows: List[Dict[str, Any]] = []

    for algo in algorithms:
        try:
            res = evaluate_regression_model(
                df=df,
                selected_features=selected_features,
                target_col=target_col,
                algorithm=algo,
                prep_config=base_cfg,
                random_state=random_state,
                compute_importance=False,
            )
            rows.append(
                {
                    "Algorithm": algo,
                    "R²": res.r2,
                    "RMSE": res.rmse,
                    "MAE": res.mae,
                    "MSE": res.mse,
                    "Train Time (ms)": res.train_time_ms,
                    "Predict Time (ms)": res.predict_time_ms,
                }
            )
        except Exception as exc:
            warnings.append(f"Skipped '{algo}': {exc}")

    if not rows:
        raise ValueError("None of the selected regression models could be trained.")

    comp_df = pd.DataFrame(rows).sort_values("R²", ascending=False).reset_index(drop=True)
    return comp_df, warnings
