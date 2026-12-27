"""Reusable, leakage-free Data Preprocessing Engine using Scikit-learn.

Built on ``Pipeline`` and ``ColumnTransformer`` so every downstream modeling
phase (Classification, Regression, Ensemble, Comparison) can reuse the exact
same transformer strictly fitted on training data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

from core.feature_analyzer import detect_column_type
from utils.constants import RANDOM_STATE
from utils.helpers import infer_task_type


NumImputerStrategy = Literal["mean", "median", "most_frequent", "constant"]
CatImputerStrategy = Literal["most_frequent", "constant"]
BoolImputerStrategy = Literal["most_frequent", "constant"]
ScalerStrategy = Literal["none", "standard", "minmax", "robust"]
EncoderStrategy = Literal["onehot", "ordinal"]


def _coerce_numeric_array(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Safely convert numeric/nullable columns to float64 numpy array with np.nan."""
    df_tmp = pd.DataFrame(X)
    return df_tmp.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)


def _coerce_boolean_array(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Convert boolean, 0/1 numeric, or true/false string columns to float64 (0.0/1.0/NaN)."""
    df_tmp = pd.DataFrame(X)
    out = np.full(df_tmp.shape, np.nan, dtype=np.float64)
    true_tokens = {"true", "t", "1", "1.0", "yes", "y"}
    false_tokens = {"false", "f", "0", "0.0", "no", "n"}

    for j, col in enumerate(df_tmp.columns):
        series = df_tmp[col]
        for i, val in enumerate(series):
            if pd.isna(val):
                continue
            if isinstance(val, (bool, np.bool_)):
                out[i, j] = 1.0 if bool(val) else 0.0
            elif isinstance(val, (int, float, np.integer, np.floating)):
                if float(val) == 1.0:
                    out[i, j] = 1.0
                elif float(val) == 0.0:
                    out[i, j] = 0.0
            else:
                token = str(val).strip().lower()
                if token in true_tokens:
                    out[i, j] = 1.0
                elif token in false_tokens:
                    out[i, j] = 0.0
    return out


def _coerce_categorical_array(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Convert categorical/object columns to object array preserving missing as np.nan."""
    df_tmp = pd.DataFrame(X).copy()
    arr = np.empty(df_tmp.shape, dtype=object)
    for j, col in enumerate(df_tmp.columns):
        series = df_tmp[col]
        for i, val in enumerate(series):
            if pd.isna(val):
                arr[i, j] = np.nan
            else:
                arr[i, j] = str(val)
    return arr


@dataclass
class PreprocessingConfig:
    """User-configurable preprocessing and train/test split settings."""

    drop_duplicates: bool = False
    drop_missing_target: bool = True
    num_imputer: NumImputerStrategy = "median"
    num_constant_value: float = 0.0
    cat_imputer: CatImputerStrategy = "most_frequent"
    cat_constant_value: str = "Missing"
    bool_imputer: BoolImputerStrategy = "most_frequent"
    bool_constant_value: int = 0
    scaler: ScalerStrategy = "standard"
    encoder: EncoderStrategy = "onehot"
    onehot_drop_first: bool = False
    onehot_max_categories: Optional[int] = None
    test_size: float = 0.2
    random_state: int = RANDOM_STATE
    stratify: bool = True


@dataclass
class PreprocessingResult:
    """Complete output and diagnostics from a fitted preprocessing run."""

    preprocessor: ColumnTransformer
    config: PreprocessingConfig
    target_col: Optional[str]
    inferred_task: str
    feature_columns_in: List[str]
    numeric_cols: List[str]
    categorical_cols: List[str]
    boolean_cols: List[str]
    skipped_cols: List[Tuple[str, str]]
    feature_names_out: List[str]
    X_train_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    X_train_transformed: pd.DataFrame
    X_test_transformed: pd.DataFrame
    y_train: Optional[pd.Series]
    y_test: Optional[pd.Series]
    rows_before: int
    rows_after_cleaning: int
    duplicates_detected: int
    duplicates_removed: int
    missing_target_rows_removed: int
    missing_before_train: int
    missing_after_train: int
    missing_before_test: int
    missing_after_test: int
    stratified_applied: bool
    outlier_summary: pd.DataFrame
    class_balance_df: Optional[pd.DataFrame]
    warnings: List[str] = field(default_factory=list)


def _clean_feature_name(raw_name: str) -> str:
    """Strip ColumnTransformer prefixes like 'num__', 'cat__', 'bool__'."""
    for prefix in ("num__", "cat__", "bool__"):
        if raw_name.startswith(prefix):
            return raw_name[len(prefix):]
    return raw_name


def compute_outlier_summary(df: pd.DataFrame, numeric_cols: List[str]) -> pd.DataFrame:
    """Inspect IQR-based outliers on numeric columns (intended strictly for X_train)."""
    rows: List[Dict[str, object]] = []
    for col in numeric_cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) < 4:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_outliers = int(((series < lower) | (series > upper)).sum())
        rows.append(
            {
                "Feature": col,
                "Q1": round(q1, 3),
                "Median": round(float(series.median()), 3),
                "Q3": round(q3, 3),
                "IQR": round(iqr, 3),
                "Lower Fence": round(lower, 3),
                "Upper Fence": round(upper, 3),
                "Outlier Count": n_outliers,
                "Outlier %": round(n_outliers / len(series) * 100.0, 2),
            }
        )
    return pd.DataFrame(rows)


def _compute_class_balance(
    y_full: pd.Series,
    y_train: pd.Series,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Compare class proportions across Full, Train, and Test splits."""
    labels = sorted(y_full.dropna().astype(str).unique().tolist())
    full_vc = y_full.astype(str).value_counts()
    tr_vc = y_train.astype(str).value_counts()
    te_vc = y_test.astype(str).value_counts()

    rows = []
    for lbl in labels:
        fc = int(full_vc.get(lbl, 0))
        tc = int(tr_vc.get(lbl, 0))
        ec = int(te_vc.get(lbl, 0))
        rows.append(
            {
                "Class": lbl,
                "Full Count": fc,
                "Full %": round(fc / max(len(y_full), 1) * 100.0, 2),
                "Train Count": tc,
                "Train %": round(tc / max(len(y_train), 1) * 100.0, 2),
                "Test Count": ec,
                "Test %": round(ec / max(len(y_test), 1) * 100.0, 2),
            }
        )
    return pd.DataFrame(rows)


def build_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
    boolean_cols: List[str],
    config: PreprocessingConfig,
) -> ColumnTransformer:
    """Construct an unfitted Scikit-learn ColumnTransformer from configuration."""
    transformers: List[Tuple[str, Pipeline, List[str]]] = []

    if numeric_cols:
        num_steps: List[Tuple[str, object]] = [
            ("to_float", FunctionTransformer(_coerce_numeric_array, feature_names_out="one-to-one")),
            (
                "imputer",
                SimpleImputer(
                    strategy=config.num_imputer,
                    fill_value=config.num_constant_value if config.num_imputer == "constant" else None,
                ),
            ),
        ]
        if config.scaler == "standard":
            num_steps.append(("scaler", StandardScaler()))
        elif config.scaler == "minmax":
            num_steps.append(("scaler", MinMaxScaler()))
        elif config.scaler == "robust":
            num_steps.append(("scaler", RobustScaler()))
        transformers.append(("num", Pipeline(num_steps), list(numeric_cols)))

    if boolean_cols:
        bool_steps: List[Tuple[str, object]] = [
            ("to_bool_num", FunctionTransformer(_coerce_boolean_array, feature_names_out="one-to-one")),
            (
                "imputer",
                SimpleImputer(
                    strategy=config.bool_imputer,
                    fill_value=float(config.bool_constant_value) if config.bool_imputer == "constant" else None,
                ),
            ),
        ]
        transformers.append(("bool", Pipeline(bool_steps), list(boolean_cols)))

    if categorical_cols:
        cat_steps: List[Tuple[str, object]] = [
            ("to_obj", FunctionTransformer(_coerce_categorical_array, feature_names_out="one-to-one")),
            (
                "imputer",
                SimpleImputer(
                    strategy=config.cat_imputer,
                    fill_value=config.cat_constant_value if config.cat_imputer == "constant" else None,
                ),
            ),
        ]
        if config.encoder == "onehot":
            ohe_kwargs: Dict[str, object] = {
                "handle_unknown": "ignore",
                "sparse_output": False,
                "drop": "first" if config.onehot_drop_first else None,
            }
            if config.onehot_max_categories is not None and config.onehot_max_categories >= 2:
                ohe_kwargs["max_categories"] = int(config.onehot_max_categories)
                # drop='first' cannot be combined with max_categories when handle_unknown='ignore' in older/strict configs
                if ohe_kwargs["drop"] is not None:
                    ohe_kwargs["drop"] = None
            cat_steps.append(("encoder", OneHotEncoder(**ohe_kwargs)))
        else:
            cat_steps.append(
                (
                    "encoder",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                )
            )
        transformers.append(("cat", Pipeline(cat_steps), list(categorical_cols)))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def _get_output_feature_names(preprocessor: ColumnTransformer, fallback_cols: List[str]) -> List[str]:
    """Extract clean, readable transformed feature names from a fitted ColumnTransformer."""
    try:
        raw_names = preprocessor.get_feature_names_out()
        return [_clean_feature_name(str(name)) for name in raw_names]
    except Exception:
        return list(fallback_cols)


def run_preprocessing(
    df: pd.DataFrame,
    selected_features: List[str],
    target_col: Optional[str],
    config: PreprocessingConfig,
) -> PreprocessingResult:
    """Clean, split, and preprocess a dataset without data leakage.

    Guarantees:
    - Duplicate removal (optional) happens before splitting so identical rows do not
      leak across train and test.
    - All imputers, scalers, and encoders are fitted strictly on ``X_train``.
    - ``X_test`` is transformed strictly using parameters learned from ``X_train``.
    """
    if df is None or df.empty:
        raise ValueError("Cannot preprocess an empty dataset.")

    valid_features = [c for c in selected_features if c in df.columns]
    if target_col is not None and target_col in valid_features:
        raise ValueError(f"Target leakage detected: '{target_col}' cannot be in selected features.")
    if not valid_features:
        raise ValueError("Select at least one input feature before running preprocessing.")
    if target_col is not None and target_col not in df.columns:
        raise ValueError(f"Selected target column '{target_col}' does not exist in dataset.")

    warnings: List[str] = []
    rows_before = len(df)
    working_df = df.copy()

    # 1. Duplicate detection & optional removal (before split to prevent leakage)
    duplicates_detected = int(working_df.duplicated().sum())
    duplicates_removed = 0
    if config.drop_duplicates and duplicates_detected > 0:
        working_df = working_df.drop_duplicates(keep="first").reset_index(drop=True)
        duplicates_removed = duplicates_detected

    # 2. Handle missing target values if supervised
    missing_target_rows_removed = 0
    inferred_task = "unsupervised"
    if target_col is not None:
        inferred_task = infer_task_type(working_df[target_col])
        n_missing_target = int(working_df[target_col].isna().sum())
        if n_missing_target > 0:
            if config.drop_missing_target:
                working_df = working_df.dropna(subset=[target_col]).reset_index(drop=True)
                missing_target_rows_removed = n_missing_target
                warnings.append(
                    f"Removed {n_missing_target} row(s) with missing target values in '{target_col}'."
                )
            else:
                raise ValueError(
                    f"Target column '{target_col}' contains {n_missing_target} missing value(s). "
                    "Enable 'Drop rows with missing target' before splitting."
                )

    rows_after_cleaning = len(working_df)
    if rows_after_cleaning < 4:
        raise ValueError(
            f"Only {rows_after_cleaning} usable row(s) remain after cleaning. "
            "At least 4 rows are required for a train/test split."
        )

    X = working_df[valid_features].copy()
    y = working_df[target_col].copy() if target_col is not None else None

    # 3. Validate split parameters & stratification
    if not (0.05 <= config.test_size <= 0.5):
        raise ValueError(f"test_size must be between 0.05 and 0.50 (got {config.test_size}).")

    n_test_est = int(np.ceil(rows_after_cleaning * config.test_size))
    if n_test_est < 1 or rows_after_cleaning - n_test_est < 1:
        raise ValueError("Train/test split would produce an empty train or test set. Adjust test_size.")

    stratify_arg = None
    stratified_applied = False
    if config.stratify and y is not None:
        if inferred_task == "classification":
            vc = y.value_counts(dropna=True)
            n_classes = len(vc)
            if n_classes < 2:
                warnings.append("Stratification skipped: target has fewer than 2 unique classes.")
            elif int(vc.min()) < 2:
                warnings.append(
                    f"Stratification skipped: smallest class has only {int(vc.min())} sample (need ≥ 2)."
                )
            elif n_test_est < n_classes:
                warnings.append(
                    f"Stratification skipped: test set size ({n_test_est}) is smaller than class count ({n_classes})."
                )
            elif (rows_after_cleaning - n_test_est) < n_classes:
                warnings.append("Stratification skipped: training set smaller than class count.")
            else:
                stratify_arg = y
                stratified_applied = True
        else:
            warnings.append("Stratification applies only to classification targets; using random split for regression.")

    # 4. Train/test split
    if y is not None:
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X,
            y,
            test_size=config.test_size,
            random_state=config.random_state,
            stratify=stratify_arg,
        )
    else:
        X_train_raw, X_test_raw = train_test_split(
            X,
            test_size=config.test_size,
            random_state=config.random_state,
        )
        y_train, y_test = None, None

    # 5. Classify feature columns strictly using X_train (no test peeking!)
    numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    boolean_cols: List[str] = []
    skipped_cols: List[Tuple[str, str]] = []

    for col in valid_features:
        col_type = detect_column_type(X_train_raw[col])
        if col_type == "empty":
            skipped_cols.append((col, "All values are missing in training split"))
            warnings.append(f"Skipped column '{col}' during transformation: all values are missing in training data.")
        elif col_type == "datetime":
            skipped_cols.append((col, "Datetime column (raw timestamps cannot be scaled/one-hot encoded safely)"))
            warnings.append(f"Skipped datetime column '{col}' from numeric/categorical pipeline.")
        elif col_type == "numerical":
            numeric_cols.append(col)
        elif col_type == "boolean":
            boolean_cols.append(col)
        else:
            categorical_cols.append(col)

    if not (numeric_cols or categorical_cols or boolean_cols):
        raise ValueError(
            "No transformable numerical, categorical, or boolean features remain in the training split "
            "(all selected features were empty or datetime)."
        )

    if config.encoder == "onehot" and config.onehot_max_categories is not None and config.onehot_drop_first:
        warnings.append(
            "Disabled 'drop_first' for OneHotEncoder because 'max_categories' is active."
        )

    # 6. Warn if user chose constant/mode or high-cardinality one-hot encoding
    if config.encoder == "onehot" and categorical_cols:
        high_card = [c for c in categorical_cols if int(X_train_raw[c].nunique(dropna=True)) > 30]
        if high_card and config.onehot_max_categories is None:
            warnings.append(
                f"High-cardinality categorical column(s) with OneHotEncoder may create many features: "
                f"{', '.join(high_card)}."
            )

    # 7. Check for columns with missing values in test that were unseen in train
    missing_before_train = int(X_train_raw[numeric_cols + boolean_cols + categorical_cols].isna().sum().sum())
    missing_before_test = int(X_test_raw[numeric_cols + boolean_cols + categorical_cols].isna().sum().sum())

    # 8. Build and fit ColumnTransformer STRICTLY on X_train
    preprocessor = build_preprocessor(numeric_cols, categorical_cols, boolean_cols, config)
    X_train_arr = preprocessor.fit_transform(X_train_raw)
    X_test_arr = preprocessor.transform(X_test_raw)

    feature_names_out = _get_output_feature_names(
        preprocessor,
        numeric_cols + boolean_cols + categorical_cols,
    )

    X_train_transformed = pd.DataFrame(X_train_arr, columns=feature_names_out, index=X_train_raw.index)
    X_test_transformed = pd.DataFrame(X_test_arr, columns=feature_names_out, index=X_test_raw.index)

    missing_after_train = int(X_train_transformed.isna().sum().sum())
    missing_after_test = int(X_test_transformed.isna().sum().sum())

    # 9. Outlier inspection strictly on X_train
    outlier_summary = compute_outlier_summary(X_train_raw, numeric_cols)

    # 10. Class balance across splits (classification only)
    class_balance_df = None
    if y is not None and y_train is not None and y_test is not None and inferred_task == "classification":
        class_balance_df = _compute_class_balance(y, y_train, y_test)

    return PreprocessingResult(
        preprocessor=preprocessor,
        config=config,
        target_col=target_col,
        inferred_task=inferred_task,
        feature_columns_in=valid_features,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        boolean_cols=boolean_cols,
        skipped_cols=skipped_cols,
        feature_names_out=feature_names_out,
        X_train_raw=X_train_raw,
        X_test_raw=X_test_raw,
        X_train_transformed=X_train_transformed,
        X_test_transformed=X_test_transformed,
        y_train=y_train,
        y_test=y_test,
        rows_before=rows_before,
        rows_after_cleaning=rows_after_cleaning,
        duplicates_detected=duplicates_detected,
        duplicates_removed=duplicates_removed,
        missing_target_rows_removed=missing_target_rows_removed,
        missing_before_train=missing_before_train,
        missing_after_train=missing_after_train,
        missing_before_test=missing_before_test,
        missing_after_test=missing_after_test,
        stratified_applied=stratified_applied,
        outlier_summary=outlier_summary,
        class_balance_df=class_balance_df,
        warnings=warnings,
    )
