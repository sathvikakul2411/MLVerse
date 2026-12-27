"""Shared helper utilities for formatting, inspection, and safe operations."""

from __future__ import annotations

from typing import Iterable, List

import pandas as pd


def format_bytes(num_bytes: int) -> str:
    """Format a byte count into a human-readable string."""
    size = float(max(num_bytes, 0))
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{size:.1f} GB"


def dataframe_memory_bytes(df: pd.DataFrame) -> int:
    """Return approximate in-memory footprint of a DataFrame in bytes."""
    if df.empty and len(df.columns) == 0:
        return 0
    return int(df.memory_usage(deep=True).sum())


def deduplicate_column_names(columns: Iterable[str]) -> List[str]:
    """Ensure column names are unique strings, preserving original order."""
    seen: dict[str, int] = {}
    result: List[str] = []
    for raw_col in columns:
        name = str(raw_col).strip() or "unnamed"
        if name not in seen:
            seen[name] = 0
            result.append(name)
        else:
            seen[name] += 1
            candidate = f"{name}_{seen[name]}"
            while candidate in seen:
                seen[name] += 1
                candidate = f"{name}_{seen[name]}"
            seen[candidate] = 0
            result.append(candidate)
    return result


def infer_task_type(series: pd.Series) -> str:
    """Infer whether a selected target column looks like classification or regression."""
    clean = series.dropna()
    if clean.empty:
        return "unknown"
    if pd.api.types.is_bool_dtype(clean) or pd.api.types.is_object_dtype(clean) or isinstance(clean.dtype, pd.CategoricalDtype):
        return "classification"
    if pd.api.types.is_numeric_dtype(clean):
        n_unique = int(clean.nunique())
        # Heuristic: small integer cardinality typically indicates classification
        is_integer_like = pd.api.types.is_integer_dtype(clean) or (
            clean.dropna().apply(lambda x: float(x).is_integer()).all() if n_unique <= 20 else False
        )
        if n_unique <= 20 and is_integer_like:
            return "classification"
        return "regression"
    return "unknown"


def safe_percent(part: float, total: float) -> float:
    """Return percentage safely without ZeroDivisionError."""
    if total == 0:
        return 0.0
    return round((part / total) * 100.0, 2)


def is_package_available(module_name: str) -> bool:
    """Check whether an optional Python package is importable."""
    import importlib.util

    return importlib.util.find_spec(module_name) is not None
