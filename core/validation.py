"""Validation utilities for uploaded CSV files, DataFrames, and user selections."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd

from utils.constants import MAX_CSV_SIZE_MB


@dataclass
class ValidationResult:
    """Structured validation outcome with errors and non-fatal warnings."""

    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def validate_uploaded_file_meta(filename: str, size_bytes: int, max_mb: int = MAX_CSV_SIZE_MB) -> ValidationResult:
    """Validate uploaded CSV file metadata before parsing."""
    errors: List[str] = []
    warnings: List[str] = []

    if not filename:
        errors.append("No filename detected for the uploaded file.")
    elif not filename.lower().endswith(".csv"):
        errors.append(f"Unsupported file format '{filename}'. Please upload a .csv file.")

    if size_bytes <= 0:
        errors.append("The uploaded CSV file is empty (0 bytes).")
    elif size_bytes > max_mb * 1024 * 1024:
        errors.append(f"File size exceeds the {max_mb} MB upload limit.")
    elif size_bytes > 15 * 1024 * 1024:
        warnings.append("Large CSV detected (>15 MB). Visual exploration may take slightly longer.")

    return ValidationResult(is_valid=len(errors) == 0, errors=errors, warnings=warnings)


def validate_dataframe(df: Optional[pd.DataFrame]) -> ValidationResult:
    """Validate that a loaded DataFrame is usable for exploration and modeling."""
    errors: List[str] = []
    warnings: List[str] = []

    if df is None:
        return ValidationResult(is_valid=False, errors=["Dataset is empty or could not be loaded."])

    if len(df.columns) == 0:
        errors.append("Dataset contains no columns.")
        return ValidationResult(is_valid=False, errors=errors)

    if len(df) == 0:
        errors.append("Dataset contains headers only (0 data rows).")
        return ValidationResult(is_valid=False, errors=errors)

    if len(df.columns) < 2:
        warnings.append("Dataset has only 1 column. Supervised modeling requires at least 1 feature and 1 target.")

    if len(df) < 10:
        warnings.append(f"Very small dataset ({len(df)} rows). Train/test splits and statistical summaries may be unreliable.")

    n_all_null = int(df.isna().all(axis=0).sum())
    if n_all_null > 0:
        warnings.append(f"{n_all_null} column(s) contain only missing values.")

    n_dupes = int(df.duplicated().sum())
    if n_dupes > 0:
        warnings.append(f"Dataset contains {n_dupes} exact duplicate row(s).")

    return ValidationResult(is_valid=len(errors) == 0, errors=errors, warnings=warnings)


def validate_target_and_features(
    df: pd.DataFrame,
    target_col: Optional[str],
    selected_features: List[str],
) -> ValidationResult:
    """Validate user-selected target column and feature list."""
    errors: List[str] = []
    warnings: List[str] = []

    if target_col is not None and target_col not in df.columns:
        errors.append(f"Selected target column '{target_col}' does not exist in the dataset.")

    missing_features = [col for col in selected_features if col not in df.columns]
    if missing_features:
        errors.append(f"Selected feature(s) missing from dataset: {', '.join(missing_features)}.")

    if target_col is not None and target_col in selected_features:
        errors.append(
            f"Target leakage detected: target column '{target_col}' cannot also be selected as an input feature."
        )

    if len(selected_features) == 0:
        warnings.append("No input features are currently selected.")

    if target_col is not None and target_col in df.columns:
        target_nulls = int(df[target_col].isna().sum())
        if target_nulls == len(df):
            errors.append(f"Target column '{target_col}' contains only missing values.")
        elif target_nulls > 0:
            warnings.append(f"Target column '{target_col}' has {target_nulls} missing value(s). These rows should be handled before training.")

        n_unique = int(df[target_col].dropna().nunique())
        if n_unique <= 1:
            warnings.append(f"Target column '{target_col}' has only {n_unique} unique value(s). Supervised models cannot learn from a constant target.")

    return ValidationResult(is_valid=len(errors) == 0, errors=errors, warnings=warnings)
