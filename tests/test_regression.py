"""Automated tests for Phase 5 Regression Playground & Regression Curve Explorer."""

from __future__ import annotations

import numpy as np
import pytest

from core.data_loader import load_builtin_dataset
from core.model_factory import is_xgboost_available
from core.preprocessing import PreprocessingConfig
from core.regression_evaluation import compare_regression_models, evaluate_regression_model
from core.regression_factory import ALL_REGRESSOR_NAMES, REGRESSION_REGISTRY, build_regressor
from visualization.regression_plots import (
    build_regression_curve_figure,
    plot_actual_vs_predicted,
    plot_regression_comparison,
    plot_residual_distribution,
    plot_residuals,
)


def test_registry_has_all_15_regressors() -> None:
    expected = {
        "Linear Regression",
        "Polynomial Regression",
        "Ridge Regression",
        "Lasso Regression",
        "ElasticNet",
        "KNN Regressor",
        "Decision Tree Regressor",
        "Random Forest Regressor",
        "SVR",
        "Gradient Boosting Regressor",
        "AdaBoost Regressor",
        "Extra Trees Regressor",
        "Bagging Regressor",
        "Voting Regressor",
        "XGBoost Regressor",
    }
    assert len(ALL_REGRESSOR_NAMES) == 15
    assert set(ALL_REGRESSOR_NAMES) == expected
    assert set(REGRESSION_REGISTRY.keys()) == expected


@pytest.mark.parametrize("algorithm", [a for a in ALL_REGRESSOR_NAMES if a != "XGBoost Regressor"])
def test_all_14_builtin_regressors_on_diabetes(algorithm: str) -> None:
    ds, errs = load_builtin_dataset("diabetes")
    assert not errs and ds is not None
    feats = [c for c in ds.df.columns if c != "disease_progression"]

    res = evaluate_regression_model(
        df=ds.df,
        selected_features=feats,
        target_col="disease_progression",
        algorithm=algorithm,
        prep_config=PreprocessingConfig(scaler="none", test_size=0.25, random_state=42),
        compute_importance=True,
    )

    assert np.isfinite(res.mae) and res.mae >= 0.0
    assert np.isfinite(res.mse) and res.mse >= 0.0
    assert np.isfinite(res.rmse) and res.rmse == pytest.approx(np.sqrt(res.mse), rel=1e-3, abs=1e-2)
    assert np.isfinite(res.r2)
    assert res.train_time_ms >= 0.0
    assert res.predict_time_ms >= 0.0
    assert len(res.y_test) == res.n_test
    assert len(res.y_pred) == res.n_test
    assert len(res.residuals) == res.n_test
    assert not res.importance_df.empty
    assert set(res.importance_df["Feature"]).issubset(set(feats))

    # Verify plots render with real outputs
    assert plot_actual_vs_predicted(res.y_test, res.y_pred, algorithm).data
    assert plot_residuals(res.y_pred, res.residuals, algorithm).data
    assert plot_residual_distribution(res.residuals, algorithm).data


@pytest.mark.parametrize(
    "algorithm",
    ["Linear Regression", "Ridge Regression", "Random Forest Regressor", "SVR", "Voting Regressor"],
)
def test_regression_mixed_type_with_missing_sample_customers(algorithm: str) -> None:
    ds, errs = load_builtin_dataset("sample_customers")
    assert not errs and ds is not None
    feats = ["age", "annual_income", "tenure_months", "city", "membership_tier", "is_active", "signup_date"]

    res = evaluate_regression_model(
        df=ds.df,
        selected_features=feats,
        target_col="spending_score",
        algorithm=algorithm,
        prep_config=PreprocessingConfig(drop_duplicates=True, test_size=0.25, random_state=42),
        compute_importance=True,
    )
    assert "signup_date" in res.skipped_cols
    assert "signup_date" not in res.active_original_features
    assert np.isfinite(res.rmse) and np.isfinite(res.r2)
    assert set(res.importance_df["Feature"]).issubset(set(res.active_original_features))


def test_xgboost_regressor_optional_dependency_behavior() -> None:
    if is_xgboost_available():
        ds, _ = load_builtin_dataset("diabetes")
        assert ds is not None
        res = evaluate_regression_model(
            ds.df,
            [c for c in ds.df.columns if c != "disease_progression"],
            "disease_progression",
            "XGBoost Regressor",
            params={"n_estimators": 20, "max_depth": 3},
        )
        assert np.isfinite(res.r2)
    else:
        with pytest.raises(ImportError, match="xgboost"):
            build_regressor("XGBoost Regressor")


def test_compare_regression_models_and_plot() -> None:
    ds, _ = load_builtin_dataset("diabetes")
    assert ds is not None
    feats = [c for c in ds.df.columns if c != "disease_progression"]
    comp_df, warns = compare_regression_models(
        ds.df,
        feats,
        "disease_progression",
        ["Linear Regression", "Ridge Regression", "Random Forest Regressor", "SVR"],
    )
    assert len(comp_df) == 4
    assert warns == []
    assert list(comp_df["R²"]) == sorted(list(comp_df["R²"]), reverse=True)
    assert plot_regression_comparison(comp_df, metric="R²").data
    assert plot_regression_comparison(comp_df, metric="RMSE").data


@pytest.mark.parametrize("algorithm", ["Linear Regression", "Polynomial Regression", "Random Forest Regressor", "SVR"])
def test_1d_regression_curve_builder(algorithm: str) -> None:
    ds, _ = load_builtin_dataset("diabetes")
    assert ds is not None
    fig, info = build_regression_curve_figure(
        ds.df,
        feature_col="bmi",
        target_col="disease_progression",
        algorithm=algorithm,
        params={"degree": 3} if algorithm == "Polynomial Regression" else None,
    )
    assert fig.data
    assert info["feature"] == "bmi"
    assert np.isfinite(info["r2_1d"]) and np.isfinite(info["rmse_1d"])


def test_regression_guards_and_no_leakage() -> None:
    ds_iris, _ = load_builtin_dataset("iris")
    assert ds_iris is not None
    with pytest.raises(ValueError, match="not numeric"):
        evaluate_regression_model(ds_iris.df, ["sepal length (cm)"], "species", "Linear Regression")

    ds_cust, _ = load_builtin_dataset("sample_customers")
    assert ds_cust is not None
    with pytest.raises(ValueError, match="not numerical"):
        build_regression_curve_figure(ds_cust.df, "city", "spending_score", "Linear Regression")

    with pytest.raises(ValueError, match="at least 2 base estimators"):
        build_regressor("Voting Regressor", params={"base_models": ["Ridge Regression"]})

    # Verify strict train-only fitting (n_samples_seen_ == n_train)
    ds_diab, _ = load_builtin_dataset("diabetes")
    assert ds_diab is not None
    res = evaluate_regression_model(
        ds_diab.df,
        [c for c in ds_diab.df.columns if c != "disease_progression"],
        "disease_progression",
        "Ridge Regression",
        prep_config=PreprocessingConfig(scaler="standard", test_size=0.2, random_state=42),
        compute_importance=False,
    )
    scaler = res.pipeline.named_steps["preprocess"].named_transformers_["num"].named_steps["scaler"]
    assert int(scaler.n_samples_seen_) == res.n_train
    assert res.n_train + res.n_test == len(ds_diab.df)
