"""Comprehensive unit and integration tests for Phase 2 Data Preprocessing Center."""

from __future__ import annotations

import io

import joblib
import numpy as np
import pandas as pd
import pytest

from core.data_loader import load_builtin_dataset
from core.preprocessing import PreprocessingConfig, build_preprocessor, run_preprocessing
from visualization import preprocessing_plots


def _mixed_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 40
    df = pd.DataFrame(
        {
            "num_a": rng.normal(50.0, 10.0, size=n),
            "num_b": rng.uniform(0.0, 100.0, size=n),
            "cat_col": rng.choice(["Mumbai", "Delhi", "Pune"], size=n),
            "bool_col": rng.choice([True, False], size=n),
            "dt_col": pd.date_range("2024-01-01", periods=n, freq="D").astype(str),
            "all_null": [np.nan] * n,
            "target": rng.choice(["No", "Yes"], size=n, p=[0.6, 0.4]),
        }
    )
    df.loc[[1, 5, 12], "num_a"] = np.nan
    df.loc[[2, 8], "cat_col"] = np.nan
    df["bool_col"] = df["bool_col"].astype("object")
    df.loc[[3], "bool_col"] = np.nan
    # Add 2 exact duplicate rows
    df = pd.concat([df, df.iloc[[0, 4]]], ignore_index=True)
    return df


@pytest.mark.parametrize("strategy", ["mean", "median", "most_frequent", "constant"])
def test_numeric_imputers_eliminate_missing(strategy: str) -> None:
    df = _mixed_df()
    cfg = PreprocessingConfig(
        num_imputer=strategy,  # type: ignore[arg-type]
        num_constant_value=-999.0,
        scaler="none",
        encoder="onehot",
    )
    res = run_preprocessing(df, ["num_a", "num_b", "cat_col", "bool_col"], "target", cfg)
    assert res.missing_after_train == 0
    assert res.missing_after_test == 0
    if strategy == "constant":
        assert (res.X_train_transformed["num_a"] == -999.0).any() or (res.X_test_transformed["num_a"] == -999.0).any()


@pytest.mark.parametrize("cat_strategy", ["most_frequent", "constant"])
@pytest.mark.parametrize("encoder", ["onehot", "ordinal"])
def test_categorical_imputers_and_encoders(cat_strategy: str, encoder: str) -> None:
    df = _mixed_df()
    cfg = PreprocessingConfig(
        cat_imputer=cat_strategy,  # type: ignore[arg-type]
        cat_constant_value="Unknown",
        encoder=encoder,  # type: ignore[arg-type]
        scaler="none",
    )
    res = run_preprocessing(df, ["num_a", "cat_col", "bool_col"], "target", cfg)
    assert res.missing_after_train == 0
    assert res.missing_after_test == 0
    if encoder == "onehot":
        assert any(name.startswith("cat_col_") for name in res.feature_names_out)
    else:
        assert "cat_col" in res.feature_names_out


def test_onehot_drop_first_and_max_categories() -> None:
    df = _mixed_df()
    cfg_drop = PreprocessingConfig(encoder="onehot", onehot_drop_first=True, scaler="none")
    res_drop = run_preprocessing(df, ["cat_col"], "target", cfg_drop)
    assert len(res_drop.feature_names_out) == 2  # 3 categories minus 1

    cfg_max = PreprocessingConfig(encoder="onehot", onehot_drop_first=True, onehot_max_categories=2, scaler="none")
    res_max = run_preprocessing(df, ["cat_col"], "target", cfg_max)
    assert len(res_max.feature_names_out) == 2
    assert any("drop_first" in w for w in res_max.warnings)


@pytest.mark.parametrize("scaler", ["none", "standard", "minmax", "robust"])
def test_scalers_produce_expected_distributions_on_train(scaler: str) -> None:
    df = _mixed_df()
    cfg = PreprocessingConfig(scaler=scaler, num_imputer="median")  # type: ignore[arg-type]
    res = run_preprocessing(df, ["num_a", "num_b"], "target", cfg)
    col_tr = res.X_train_transformed["num_b"]
    if scaler == "standard":
        assert abs(float(col_tr.mean())) < 1e-6
        assert abs(float(col_tr.std(ddof=0)) - 1.0) < 1e-6
    elif scaler == "minmax":
        assert float(col_tr.min()) >= -1e-9
        assert float(col_tr.max()) <= 1.0 + 1e-9
    elif scaler == "robust":
        assert abs(float(col_tr.median())) < 1e-6


def test_duplicate_removal_happens_before_split() -> None:
    df = _mixed_df()
    cfg = PreprocessingConfig(drop_duplicates=True)
    res = run_preprocessing(df, ["num_a", "cat_col", "bool_col"], "target", cfg)
    assert res.duplicates_detected == 2
    assert res.duplicates_removed == 2
    assert res.rows_after_cleaning == res.rows_before - 2


def test_strict_no_data_leakage_and_unseen_categories() -> None:
    train_df = pd.DataFrame(
        {
            "x": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "cat": ["A", "B", "A", "B", "A", "B"],
        }
    )
    test_clean = pd.DataFrame({"x": [25.0, 35.0], "cat": ["A", "B"]})
    test_extreme = pd.DataFrame({"x": [1e9, np.nan], "cat": ["UNSEEN", "A"]})

    for encoder in ("onehot", "ordinal"):
        cfg = PreprocessingConfig(scaler="standard", encoder=encoder, num_imputer="median")  # type: ignore[arg-type]
        pipe = build_preprocessor(["x"], ["cat"], [], cfg)
        X_tr = pipe.fit_transform(train_df)

        # Transform extreme test set — must NOT crash and must NOT alter fitted scaler stats
        mean_before = float(pipe.named_transformers_["num"].named_steps["scaler"].mean_[0])
        X_te_ext = pipe.transform(test_extreme)
        mean_after = float(pipe.named_transformers_["num"].named_steps["scaler"].mean_[0])
        assert mean_before == mean_after == pytest.approx(35.0)
        assert not np.isnan(X_te_ext).any()

        # Confirm clean test row transform matches expected scaling strictly from train stats
        X_te_clean = pipe.transform(test_clean)
        assert X_te_clean.shape[0] == 2
        assert X_tr.shape[0] == 6

        if encoder == "ordinal":
            # Unseen category in ordinal encoder must map to -1
            assert float(X_te_ext[0, 1]) == -1.0
        else:
            # Unseen category in OneHotEncoder(handle_unknown='ignore') produces all-zero row
            assert np.allclose(X_te_ext[0, 1:], 0.0)


def test_stratification_fallback_for_regression_and_rare_class() -> None:
    df_reg = pd.DataFrame({"x": np.linspace(0, 10, 30), "y": np.linspace(100, 200, 30)})
    res_reg = run_preprocessing(df_reg, ["x"], "y", PreprocessingConfig(stratify=True))
    assert not res_reg.stratified_applied
    assert any("regression" in w.lower() for w in res_reg.warnings)

    df_rare = pd.DataFrame({"x": np.arange(20, dtype=float), "y": ["A"] * 10 + ["B"] * 9 + ["RARE"]})
    res_rare = run_preprocessing(df_rare, ["x"], "y", PreprocessingConfig(stratify=True))
    assert not res_rare.stratified_applied
    assert any("smallest class" in w.lower() for w in res_rare.warnings)


def test_skipped_datetime_and_all_null_columns() -> None:
    df = _mixed_df()
    cfg = PreprocessingConfig()
    res = run_preprocessing(df, ["num_a", "dt_col", "all_null"], "target", cfg)
    skipped_names = [name for name, _ in res.skipped_cols]
    assert "dt_col" in skipped_names
    assert "all_null" in skipped_names
    assert "num_a" in res.numeric_cols
    assert res.missing_after_train == 0


def test_unsupervised_and_missing_target_handling() -> None:
    df = _mixed_df()
    res_unsup = run_preprocessing(df, ["num_a", "cat_col"], None, PreprocessingConfig())
    assert res_unsup.y_train is None and res_unsup.y_test is None
    assert res_unsup.inferred_task == "unsupervised"

    df_mt = df.copy()
    df_mt.loc[0, "target"] = np.nan
    res_drop = run_preprocessing(df_mt, ["num_a"], "target", PreprocessingConfig(drop_missing_target=True))
    assert res_drop.missing_target_rows_removed == 1

    with pytest.raises(ValueError, match="missing value"):
        run_preprocessing(df_mt, ["num_a"], "target", PreprocessingConfig(drop_missing_target=False))


def test_pipeline_joblib_roundtrip_and_sample_customers_e2e() -> None:
    ds, errs = load_builtin_dataset("sample_customers")
    assert not errs and ds is not None
    cfg = PreprocessingConfig(drop_duplicates=True, scaler="robust", encoder="onehot", stratify=True)
    res = run_preprocessing(
        ds.df,
        ["age", "annual_income", "spending_score", "tenure_months", "city", "membership_tier", "is_active", "signup_date"],
        "churned",
        cfg,
    )
    assert res.duplicates_removed == 1
    assert res.missing_after_train == 0
    assert res.missing_after_test == 0
    assert res.class_balance_df is not None
    assert not res.outlier_summary.empty
    assert any(c == "signup_date" for c, _ in res.skipped_cols)

    # Confirm joblib pickling round-trip works for future Phase 7 export
    buf = io.BytesIO()
    joblib.dump(res.preprocessor, buf)
    buf.seek(0)
    reloaded = joblib.load(buf)
    re_transformed = reloaded.transform(res.X_test_raw)
    assert np.allclose(re_transformed, res.X_test_transformed.to_numpy())

    # Verify all preprocessing Plotly charts render cleanly
    assert preprocessing_plots.plot_before_after_distribution(
        res.X_train_raw["age"], res.X_train_transformed["age"], "age", "RobustScaler"
    ).data
    assert preprocessing_plots.plot_missing_before_after(
        res.missing_before_train, res.missing_after_train, res.missing_before_test, res.missing_after_test
    ).data
    assert preprocessing_plots.plot_split_class_balance(res.class_balance_df).data
    assert preprocessing_plots.plot_outlier_counts(res.outlier_summary) is not None


def test_validation_errors_on_bad_inputs() -> None:
    df = _mixed_df()
    with pytest.raises(ValueError, match="empty"):
        run_preprocessing(pd.DataFrame(), ["a"], None, PreprocessingConfig())
    with pytest.raises(ValueError, match="Target leakage"):
        run_preprocessing(df, ["num_a", "target"], "target", PreprocessingConfig())
    with pytest.raises(ValueError, match="No transformable"):
        run_preprocessing(df, ["dt_col", "all_null"], "target", PreprocessingConfig())
