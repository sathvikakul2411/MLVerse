"""Unit tests for the automatic feature detection engine."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.feature_analyzer import analyze_dataset, detect_column_type


def test_detect_column_types_mixed() -> None:
    df = pd.DataFrame(
        {
            "num": [1.5, 2.3, 3.8, 4.1, 5.0],
            "cat": ["red", "blue", "green", "red", "blue"],
            "flag_bool": [True, False, True, False, True],
            "flag_bin": [0, 1, 0, 1, 1],
            "dt_str": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
            "all_null": [None, None, None, None, None],
        }
    )
    assert detect_column_type(df["num"]) == "numerical"
    assert detect_column_type(df["cat"]) == "categorical"
    assert detect_column_type(df["flag_bool"]) == "boolean"
    assert detect_column_type(df["flag_bin"]) == "boolean"
    assert detect_column_type(df["dt_str"]) == "datetime"
    assert detect_column_type(df["all_null"]) == "empty"


def test_analyze_dataset_flags_quality_issues() -> None:
    n = 30
    rng = np.random.default_rng(42)
    target = np.linspace(0, 100, n)
    df = pd.DataFrame(
        {
            "user_id": [f"USR-{i:03d}" for i in range(n)],
            "age": rng.integers(20, 60, size=n),
            "age_copy": None,
            "const_col": [1] * n,
            "high_card": [f"city_{i}" for i in range(n)],
            "signup_date": pd.date_range("2023-01-01", periods=n, freq="D").astype(str),
            "leaky_score": target * 2.0 + 1.0,
            "target_val": target,
        }
    )
    df.loc[0, "age"] = np.nan
    df["age_copy"] = df["age"].copy()

    profile = analyze_dataset(df, target_col="target_val")

    assert "const_col" in profile.constant_cols
    assert "const_col" in profile.numerical_cols
    assert "user_id" in profile.potential_id_cols
    assert "user_id" not in profile.potential_leakage_cols
    assert "signup_date" in profile.datetime_cols
    assert "signup_date" not in profile.potential_id_cols
    assert "leaky_score" in profile.potential_leakage_cols
    assert any(dup == "age_copy" and orig == "age" for dup, orig in profile.duplicate_cols)
    assert profile.inferred_task == "regression"
    assert profile.total_missing_cells == 2

    # Display dataframe converts cleanly
    table = profile.to_dataframe()
    assert len(table) == df.shape[1]
    assert "Status" in table.columns


def test_analyze_dataset_on_sample_customers_csv() -> None:
    from core.data_loader import load_builtin_dataset

    ds, errs = load_builtin_dataset("sample_customers")
    assert errs == []
    assert ds is not None

    profile = analyze_dataset(ds.df, target_col="churned")
    assert "customer_id" in profile.potential_id_cols
    assert "customer_id" not in profile.potential_leakage_cols
    assert "constant_flag" in profile.constant_cols
    assert "signup_date" in profile.datetime_cols
    assert "annual_income" in profile.numerical_cols
    assert "city" in profile.categorical_cols
    assert profile.n_duplicates_rows == 1
    assert profile.inferred_task == "classification"
