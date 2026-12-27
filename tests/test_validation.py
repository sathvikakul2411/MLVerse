"""Unit tests for CSV and DataFrame validation rules."""

from __future__ import annotations

import pandas as pd

from core.validation import (
    validate_dataframe,
    validate_target_and_features,
    validate_uploaded_file_meta,
)


def test_validate_uploaded_file_meta_accepts_valid_csv() -> None:
    res = validate_uploaded_file_meta("housing.csv", 1024)
    assert res.is_valid
    assert res.errors == []


def test_validate_uploaded_file_meta_rejects_non_csv_and_empty() -> None:
    res_ext = validate_uploaded_file_meta("data.xlsx", 1024)
    assert not res_ext.is_valid
    assert any("Unsupported file format" in e for e in res_ext.errors)

    res_empty = validate_uploaded_file_meta("data.csv", 0)
    assert not res_empty.is_valid
    assert any("empty" in e.lower() for e in res_empty.errors)


def test_validate_uploaded_file_meta_rejects_oversized() -> None:
    res = validate_uploaded_file_meta("huge.csv", 60 * 1024 * 1024, max_mb=50)
    assert not res.is_valid
    assert any("exceeds" in e.lower() for e in res.errors)


def test_validate_dataframe_handles_empty_and_warnings() -> None:
    assert not validate_dataframe(None).is_valid
    assert not validate_dataframe(pd.DataFrame()).is_valid
    assert not validate_dataframe(pd.DataFrame(columns=["a", "b"])).is_valid

    small_df = pd.DataFrame({"a": [1, 1, 2], "b": [None, None, None]})
    res = validate_dataframe(small_df)
    assert res.is_valid
    assert len(res.warnings) >= 2


def test_validate_target_and_features_detects_leakage() -> None:
    df = pd.DataFrame({"x1": [1, 2, 3], "y": [0, 1, 0]})
    res = validate_target_and_features(df, target_col="y", selected_features=["x1", "y"])
    assert not res.is_valid
    assert any("Target leakage" in e for e in res.errors)

    ok_res = validate_target_and_features(df, target_col="y", selected_features=["x1"])
    assert ok_res.is_valid
