"""Automatic Feature Detection & Quality Analysis Engine.

Phase 1 implements comprehensive column-level inspection:
- Semantic type detection (numerical, categorical, boolean, datetime)
- Missing value statistics
- Constant columns
- Duplicate columns
- High-cardinality features
- Potential identifier columns
- Potential data leakage hints (when a target is explicitly chosen)
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.constants import (
    HIGH_CARDINALITY_MIN_UNIQUE,
    HIGH_CARDINALITY_RATIO,
    ID_UNIQUENESS_RATIO,
    LEAKAGE_CORR_THRESHOLD,
)
from utils.helpers import infer_task_type, safe_percent


_ID_NAME_PATTERN = re.compile(r"(^id$|_id$|^uuid$|^guid$|_key$|^index$|^serial$|^record_?no$|^row_?num)", re.IGNORECASE)
_LEAKAGE_NAME_PATTERN = re.compile(r"(target|label|outcome|churn|result|class|future|post_|after_)", re.IGNORECASE)


@dataclass
class ColumnProfile:
    """Detailed analysis profile for a single dataset column."""

    name: str
    raw_dtype: str
    detected_type: str  # "numerical" | "categorical" | "boolean" | "datetime" | "empty"
    missing_count: int
    missing_pct: float
    unique_count: int
    unique_ratio: float
    is_constant: bool = False
    is_duplicate_of: Optional[str] = None
    is_high_cardinality: bool = False
    is_potential_id: bool = False
    is_potential_leakage: bool = False
    target_relationship: str = "—"
    flags: List[str] = field(default_factory=list)
    recommendation_status: str = "Include"  # "Include" | "Review" | "Exclude" | "Target"
    explanation: str = ""


@dataclass
class DatasetProfile:
    """Aggregated automatic feature detection report for an entire DataFrame."""

    n_rows: int
    n_cols: int
    n_duplicates_rows: int
    total_missing_cells: int
    total_missing_pct: float
    column_profiles: List[ColumnProfile]
    numerical_cols: List[str]
    categorical_cols: List[str]
    boolean_cols: List[str]
    datetime_cols: List[str]
    empty_cols: List[str]
    constant_cols: List[str]
    duplicate_cols: List[Tuple[str, str]]  # (duplicate_col, original_col)
    high_cardinality_cols: List[str]
    potential_id_cols: List[str]
    potential_leakage_cols: List[str]
    target_col: Optional[str] = None
    inferred_task: str = "unknown"

    def to_dataframe(self) -> pd.DataFrame:
        """Convert column profiles into a clean display DataFrame."""
        rows = []
        for cp in self.column_profiles:
            rows.append(
                {
                    "Feature": cp.name,
                    "Detected Type": cp.detected_type.title(),
                    "Raw Dtype": cp.raw_dtype,
                    "Missing": f"{cp.missing_count} ({cp.missing_pct:.1f}%)",
                    "Missing %": cp.missing_pct,
                    "Unique": cp.unique_count,
                    "Target Relation": cp.target_relationship,
                    "Flags": ", ".join(cp.flags) if cp.flags else "Clean",
                    "Status": cp.recommendation_status,
                    "Explanation": cp.explanation,
                }
            )
        return pd.DataFrame(rows)


def _detect_datetime_strings(series: pd.Series) -> bool:
    """Check whether an object/string series predominantly parses as datetimes."""
    sample = series.dropna().astype(str).str.strip()
    if sample.empty:
        return False
    # Exclude strings that look purely numeric
    if sample.str.fullmatch(r"[-+]?\d*\.?\d+").all():
        return False
    # Only test strings containing common date separators or month names
    has_date_chars = sample.str.contains(r"[-/:T]|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec", case=False, regex=True).mean()
    if has_date_chars < 0.8:
        return False
    if len(sample) > 100:
        sample = sample.sample(100, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return float(parsed.notna().mean()) >= 0.85


def detect_column_type(series: pd.Series) -> str:
    """Classify a pandas Series into numerical, categorical, boolean, datetime, or empty."""
    non_null = series.dropna()
    if non_null.empty:
        return "empty"

    if pd.api.types.is_bool_dtype(series):
        return "boolean"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    if isinstance(series.dtype, pd.CategoricalDtype):
        return "categorical"

    if pd.api.types.is_numeric_dtype(series):
        unique_vals = set(non_null.unique().tolist())
        if len(unique_vals) == 2 and unique_vals.issubset({0, 1, 0.0, 1.0}):
            return "boolean"
        return "numerical"

    # Object / string column
    lowered = set(non_null.astype(str).str.strip().str.lower().unique().tolist())
    if len(lowered) <= 2 and lowered.issubset({"true", "false", "yes", "no", "y", "n", "t", "f"}):
        # Keep classic Yes/No string targets readable as categorical if they aren't True/False
        if lowered.issubset({"true", "false", "t", "f"}):
            return "boolean"
        return "categorical"

    if _detect_datetime_strings(non_null):
        return "datetime"

    return "categorical"


def _find_duplicate_columns(df: pd.DataFrame) -> Dict[str, str]:
    """Identify columns whose values are identical to an earlier column."""
    duplicates: Dict[str, str] = {}
    cols = list(df.columns)
    seen_hashes: Dict[str, List[str]] = {}

    for col in cols:
        col_hash = str(pd.util.hash_pandas_object(df[col], index=False).sum())
        if col_hash in seen_hashes:
            for prev_col in seen_hashes[col_hash]:
                if df[col].equals(df[prev_col]):
                    duplicates[col] = prev_col
                    break
            else:
                seen_hashes[col_hash].append(col)
        else:
            seen_hashes[col_hash] = [col]
    return duplicates


def _compute_target_relationship(
    df: pd.DataFrame,
    feature_col: str,
    target_col: str,
    feature_type: str,
    task_type: str,
) -> Tuple[str, Optional[float]]:
    """Compute a lightweight, interpretable summary of feature-target association."""
    if feature_col == target_col:
        return "Target column", None

    valid = df[[feature_col, target_col]].dropna()
    if len(valid) < 5:
        return "Insufficient data", None

    try:
        if feature_type in ("numerical", "boolean") and task_type == "regression":
            f_vals = valid[feature_col].astype(float)
            t_vals = valid[target_col].astype(float)
            if f_vals.std() == 0 or t_vals.std() == 0:
                return "Undefined (constant)", None
            corr = float(f_vals.corr(t_vals))
            if np.isnan(corr):
                return "Undefined", None
            return f"Pearson r = {corr:+.3f}", abs(corr)

        if feature_type in ("numerical", "boolean") and task_type == "classification":
            # Numeric vs categorical target: compute simple eta-squared (variance explained ratio)
            f_vals = valid[feature_col].astype(float)
            total_var = float(f_vals.var())
            if total_var == 0:
                return "Undefined (constant)", None
            overall_mean = float(f_vals.mean())
            groups = valid.groupby(target_col, observed=False)[feature_col]
            between_ss = sum(len(g) * (float(g.astype(float).mean()) - overall_mean) ** 2 for _, g in groups)
            total_ss = float(((f_vals - overall_mean) ** 2).sum())
            eta_sq = between_ss / total_ss if total_ss > 0 else 0.0
            eta_sq = max(0.0, min(1.0, eta_sq))
            return f"η² = {eta_sq:.3f}", eta_sq

        if feature_type == "categorical" and task_type == "classification":
            n_cats = int(valid[feature_col].nunique())
            if n_cats < 2:
                return "Undefined (constant)", None
            if n_cats / len(valid) >= 0.9:
                return "Not meaningful (high uniqueness)", None
            # Cramér's V
            ct = pd.crosstab(valid[feature_col].astype(str), valid[target_col].astype(str))
            if ct.shape[0] < 2 or ct.shape[1] < 2:
                return "Undefined", None
            obs = ct.values.astype(float)
            n = obs.sum()
            row_sums = obs.sum(axis=1, keepdims=True)
            col_sums = obs.sum(axis=0, keepdims=True)
            expected = row_sums @ col_sums / n
            with np.errstate(divide="ignore", invalid="ignore"):
                chi2 = np.nansum((obs - expected) ** 2 / expected)
            min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
            cramers_v = float(np.sqrt((chi2 / n) / min_dim)) if min_dim > 0 and n > 0 else 0.0
            cramers_v = max(0.0, min(1.0, cramers_v))
            return f"Cramér's V = {cramers_v:.3f}", cramers_v

        if feature_type == "categorical" and task_type == "regression":
            n_cats = int(valid[feature_col].nunique())
            if n_cats < 2:
                return "Undefined (constant)", None
            if n_cats / len(valid) >= 0.9:
                return "Not meaningful (high uniqueness)", None
            t_vals = valid[target_col].astype(float)
            total_ss = float(((t_vals - t_vals.mean()) ** 2).sum())
            if total_ss == 0:
                return "Undefined", None
            overall_mean = float(t_vals.mean())
            groups = valid.groupby(feature_col, observed=False)[target_col]
            between_ss = sum(len(g) * (float(g.astype(float).mean()) - overall_mean) ** 2 for _, g in groups)
            eta_sq = max(0.0, min(1.0, between_ss / total_ss))
            return f"η² = {eta_sq:.3f}", eta_sq

        return "—", None
    except Exception:
        return "—", None


def analyze_dataset(df: pd.DataFrame, target_col: Optional[str] = None) -> DatasetProfile:
    """Run automatic feature detection and quality profiling on a DataFrame."""
    n_rows, n_cols = df.shape
    n_duplicates_rows = int(df.duplicated().sum()) if n_rows > 0 else 0
    total_cells = n_rows * n_cols
    total_missing_cells = int(df.isna().sum().sum()) if total_cells > 0 else 0
    total_missing_pct = safe_percent(total_missing_cells, total_cells)

    task_type = infer_task_type(df[target_col]) if (target_col and target_col in df.columns) else "unknown"
    dup_map = _find_duplicate_columns(df) if n_rows > 0 and n_cols > 1 else {}

    column_profiles: List[ColumnProfile] = []
    numerical_cols: List[str] = []
    categorical_cols: List[str] = []
    boolean_cols: List[str] = []
    datetime_cols: List[str] = []
    empty_cols: List[str] = []
    constant_cols: List[str] = []
    high_cardinality_cols: List[str] = []
    potential_id_cols: List[str] = []
    potential_leakage_cols: List[str] = []

    for col in df.columns:
        series = df[col]
        detected_type = detect_column_type(series)
        missing_count = int(series.isna().sum())
        missing_pct = safe_percent(missing_count, n_rows)
        non_null_count = max(n_rows - missing_count, 0)
        unique_count = int(series.nunique(dropna=True))
        unique_ratio = round(unique_count / non_null_count, 4) if non_null_count > 0 else 0.0

        # Track semantic groups
        if detected_type == "numerical":
            numerical_cols.append(col)
        elif detected_type == "categorical":
            categorical_cols.append(col)
        elif detected_type == "boolean":
            boolean_cols.append(col)
        elif detected_type == "datetime":
            datetime_cols.append(col)
        else:
            empty_cols.append(col)

        flags: List[str] = []
        explanations: List[str] = []
        status = "Include"

        is_target = target_col is not None and col == target_col
        is_constant = non_null_count > 0 and unique_count <= 1
        is_dup_of = dup_map.get(col)
        is_high_card = False
        is_id = False
        is_leakage = False

        if is_target:
            status = "Target"
            flags.append("Target")
            explanations.append("User-selected prediction target.")
            target_rel = "Target column"
        else:
            # Constant check
            if detected_type == "empty":
                flags.append("All Missing")
                explanations.append("Contains only missing values and carries no signal.")
                status = "Exclude"
            elif is_constant:
                constant_cols.append(col)
                flags.append("Constant")
                explanations.append("Only 1 unique value — provides zero variance for modeling.")
                status = "Exclude"

            # Duplicate column check
            if is_dup_of is not None:
                flags.append(f"Duplicate of '{is_dup_of}'")
                explanations.append(f"Values are identical to '{is_dup_of}'; keeping both adds redundancy.")
                status = "Exclude"

            # Missing values check
            if 0 < missing_pct < 40:
                flags.append("Has Missing")
                explanations.append(f"{missing_pct:.1f}% missing values — requires imputation before most models.")
                if status == "Include":
                    status = "Review"
            elif missing_pct >= 40 and detected_type != "empty":
                flags.append("High Missing")
                explanations.append(f"{missing_pct:.1f}% missing values — consider dropping or verifying data collection.")
                if status == "Include":
                    status = "Review"

            # ID-like column check
            name_matches_id = bool(_ID_NAME_PATTERN.search(col))
            if detected_type != "empty" and unique_count >= max(5, int(n_rows * 0.5)):
                if unique_ratio >= ID_UNIQUENESS_RATIO and (name_matches_id or detected_type == "categorical"):
                    is_id = True
                elif name_matches_id and unique_ratio >= 0.85:
                    is_id = True
                elif detected_type == "numerical" and pd.api.types.is_integer_dtype(series) and unique_ratio == 1.0 and name_matches_id:
                    is_id = True

            if is_id:
                potential_id_cols.append(col)
                flags.append("Potential ID")
                explanations.append("High uniqueness and/or ID-like name; identifiers rarely generalize and can cause overfitting.")
                status = "Exclude"

            # High-cardinality categorical check
            if (
                detected_type == "categorical"
                and not is_id
                and unique_count >= HIGH_CARDINALITY_MIN_UNIQUE
                and unique_ratio >= HIGH_CARDINALITY_RATIO
            ):
                is_high_card = True
                high_cardinality_cols.append(col)
                flags.append("High Cardinality")
                explanations.append("Many unique categories; naive OneHotEncoding can explode feature dimensionality.")
                if status == "Include":
                    status = "Review"

            # Datetime note
            if detected_type == "datetime":
                flags.append("Datetime")
                explanations.append("Raw timestamps need feature engineering (year, month, day, elapsed time) before ML models.")
                if status == "Include":
                    status = "Review"

            # Target relationship & potential leakage check
            target_rel = "Select target"
            strength: Optional[float] = None
            if target_col and target_col in df.columns:
                target_rel, strength = _compute_target_relationship(df, col, target_col, detected_type, task_type)
                leak_name = bool(_LEAKAGE_NAME_PATTERN.search(col)) and col != target_col
                if strength is not None and strength >= LEAKAGE_CORR_THRESHOLD:
                    is_leakage = True
                    potential_leakage_cols.append(col)
                    flags.append("Potential Leakage")
                    explanations.append(
                        f"Extremely strong statistical relationship with '{target_col}' ({target_rel}). "
                        "Verify this feature is actually known at prediction time."
                    )
                    if status == "Include":
                        status = "Review"
                elif leak_name and (strength is None or strength >= 0.7):
                    is_leakage = True
                    potential_leakage_cols.append(col)
                    flags.append("Leakage Risk (Name)")
                    explanations.append(
                        "Column name suggests post-outcome or target-related info. Verify it causes no data leakage."
                    )
                    if status == "Include":
                        status = "Review"

            if not explanations:
                explanations.append(f"Clean {detected_type} feature with no detected quality issues.")

        column_profiles.append(
            ColumnProfile(
                name=col,
                raw_dtype=str(series.dtype),
                detected_type=detected_type,
                missing_count=missing_count,
                missing_pct=missing_pct,
                unique_count=unique_count,
                unique_ratio=unique_ratio,
                is_constant=is_constant,
                is_duplicate_of=is_dup_of,
                is_high_cardinality=is_high_card,
                is_potential_id=is_id,
                is_potential_leakage=is_leakage,
                target_relationship=target_rel,
                flags=flags,
                recommendation_status=status,
                explanation=" ".join(explanations),
            )
        )

    return DatasetProfile(
        n_rows=n_rows,
        n_cols=n_cols,
        n_duplicates_rows=n_duplicates_rows,
        total_missing_cells=total_missing_cells,
        total_missing_pct=total_missing_pct,
        column_profiles=column_profiles,
        numerical_cols=numerical_cols,
        categorical_cols=categorical_cols,
        boolean_cols=boolean_cols,
        datetime_cols=datetime_cols,
        empty_cols=empty_cols,
        constant_cols=constant_cols,
        duplicate_cols=[(dup, orig) for dup, orig in dup_map.items()],
        high_cardinality_cols=high_cardinality_cols,
        potential_id_cols=potential_id_cols,
        potential_leakage_cols=potential_leakage_cols,
        target_col=target_col,
        inferred_task=task_type,
    )
