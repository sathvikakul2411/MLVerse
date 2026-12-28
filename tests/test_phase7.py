"""Automated tests for Phase 7 – Model Intelligence & Comparison."""

from __future__ import annotations

import numpy as np
import pytest

from core.data_loader import load_builtin_dataset
from core.experiment_manager import (
    experiments_to_dataframe,
    export_experiments_csv_bytes,
    log_experiment,
)
from core.model_analysis import (
    compare_models_unified,
    run_hyperparameter_sweep,
    run_learning_curve_analysis,
)
from core.recommendation import recommend_algorithms
from visualization.hyperparameter_plots import plot_hyperparam_impact, plot_unified_comparison
from visualization.learning_curves import plot_complexity_curve, plot_learning_curve


def test_hyperparameter_sweep_classification_and_regression() -> None:
    ds_i, _ = load_builtin_dataset("iris")
    assert ds_i is not None
    r_c = run_hyperparameter_sweep(
        ds_i.df,
        [c for c in ds_i.df.columns if c != "species"],
        "species",
        task="classification",
        algorithm="Random Forest",
        param_name="n_estimators",
        param_values=[10, 25, 50],
    )
    assert len(r_c.results_df) == 3
    assert r_c.best_value in [10, 25, 50]
    assert 0.0 <= r_c.best_test_score <= 1.0
    assert plot_hyperparam_impact(r_c.results_df, "n_estimators", r_c.primary_metric, r_c.algorithm).data

    ds_d, _ = load_builtin_dataset("diabetes")
    assert ds_d is not None
    r_r = run_hyperparameter_sweep(
        ds_d.df,
        [c for c in ds_d.df.columns if c != "disease_progression"],
        "disease_progression",
        task="regression",
        algorithm="Ridge Regression",
        param_name="alpha",
        param_values=[0.1, 1.0, 10.0],
    )
    assert len(r_r.results_df) == 3
    assert np.isfinite(r_r.best_test_score)
    assert plot_complexity_curve(r_r.results_df, "alpha", r_r.primary_metric, r_r.algorithm).data


def test_unified_comparison_all_three_tasks() -> None:
    # Classification
    ds_i, _ = load_builtin_dataset("iris")
    assert ds_i is not None
    c_df, c_w = compare_models_unified(
        ds_i.df,
        [c for c in ds_i.df.columns if c != "species"],
        "species",
        task="classification",
        algorithms=["Logistic Regression", "Decision Tree", "Random Forest"],
        rank_metric="Accuracy",
    )
    assert len(c_df) == 3 and not c_w
    assert list(c_df["Rank"]) == [1, 2, 3]
    assert plot_unified_comparison(c_df, "Accuracy", "classification").data

    # Regression (lower-is-better RMSE ranking)
    ds_d, _ = load_builtin_dataset("diabetes")
    assert ds_d is not None
    r_df, r_w = compare_models_unified(
        ds_d.df,
        [c for c in ds_d.df.columns if c != "disease_progression"],
        "disease_progression",
        task="regression",
        algorithms=["Linear Regression", "Ridge Regression", "Decision Tree Regressor"],
        rank_metric="RMSE",
    )
    assert len(r_df) == 3 and not r_w
    assert list(r_df["RMSE"]) == sorted(list(r_df["RMSE"]))
    assert plot_unified_comparison(r_df, "RMSE", "regression").data

    # Clustering
    ds_b, _ = load_builtin_dataset("make_blobs", n_samples=120, n_classes=3)
    assert ds_b is not None
    u_df, _ = compare_models_unified(
        ds_b.df,
        ["x1", "x2"],
        "true_cluster_ref",
        task="clustering",
        algorithms=["K-Means", "DBSCAN", "Agglomerative Clustering"],
        rank_metric="Silhouette",
    )
    assert len(u_df) == 3
    assert plot_unified_comparison(u_df, "Silhouette", "clustering").data


def test_algorithm_recommendation_engine_all_tasks() -> None:
    ds_c, _ = load_builtin_dataset("sample_customers")
    assert ds_c is not None
    rep_clf = recommend_algorithms(ds_c.df, target_col="churned")
    assert rep_clf.task_type == "classification"
    assert len(rep_clf.suggestions) >= 3
    assert any("no algorithm is universally best" in n.lower() for n in rep_clf.general_notes)

    ds_d, _ = load_builtin_dataset("diabetes")
    assert ds_d is not None
    rep_reg = recommend_algorithms(ds_d.df, target_col="disease_progression")
    assert rep_reg.task_type == "regression"
    assert any("Random Forest Regressor" == s.algorithm for s in rep_reg.suggestions)

    ds_b, _ = load_builtin_dataset("make_blobs", n_samples=100)
    assert ds_b is not None
    rep_clu = recommend_algorithms(ds_b.df, target_col=None)
    assert rep_clu.task_type == "clustering"
    assert any("K-Means" == s.algorithm for s in rep_clu.suggestions)


def test_learning_curves_classification_and_regression() -> None:
    ds_i, _ = load_builtin_dataset("iris")
    assert ds_i is not None
    lc_c = run_learning_curve_analysis(
        ds_i.df,
        [c for c in ds_i.df.columns if c != "species"],
        "species",
        task="classification",
        algorithm="Decision Tree",
        params={"max_depth": 4},
        cv_folds=3,
    )
    assert len(lc_c.curve_df) == 6
    assert plot_learning_curve(lc_c.curve_df, lc_c.algorithm, lc_c.scoring_label).data

    ds_d, _ = load_builtin_dataset("diabetes")
    assert ds_d is not None
    lc_r = run_learning_curve_analysis(
        ds_d.df,
        [c for c in ds_d.df.columns if c != "disease_progression"],
        "disease_progression",
        task="regression",
        algorithm="Ridge Regression",
        cv_folds=3,
    )
    assert len(lc_r.curve_df) == 6
    assert plot_learning_curve(lc_r.curve_df, lc_r.algorithm, lc_r.scoring_label).data


def test_experiment_history_logging_and_csv_export() -> None:
    store: dict = {}
    r1 = log_experiment(
        store,
        task="classification",
        dataset_name="Iris",
        algorithm="Random Forest",
        features=["sepal length (cm)", "petal length (cm)"],
        hyperparameters={"n_estimators": 100},
        metrics={"Accuracy": 0.9667},
        primary_metric="Accuracy",
        primary_score=0.9667,
        train_time_ms=42.5,
    )
    r2 = log_experiment(
        store,
        task="regression",
        dataset_name="Diabetes",
        algorithm="Ridge Regression",
        features=["bmi", "bp"],
        hyperparameters={"alpha": 1.0},
        metrics={"R²": 0.4541},
        primary_metric="R²",
        primary_score=0.4541,
        train_time_ms=8.2,
    )
    assert r1.experiment_id == "EXP-001"
    assert r2.experiment_id == "EXP-002"
    df = experiments_to_dataframe(store["experiments"])
    assert len(df) == 2
    csv_bytes = export_experiments_csv_bytes(store["experiments"])
    assert b"EXP-001" in csv_bytes and b"EXP-002" in csv_bytes
