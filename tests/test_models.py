"""Automated tests for Phase 4 Classification Playground & Decision Boundary Explorer."""

from __future__ import annotations

import numpy as np
import pytest

from core.data_loader import load_builtin_dataset
from core.evaluation import evaluate_classification_model
from core.model_factory import (
    ALL_CLASSIFIER_NAMES,
    CLASSIFICATION_REGISTRY,
    build_classifier,
    is_xgboost_available,
)
from core.preprocessing import PreprocessingConfig
from visualization.classification_plots import (
    build_decision_boundary_figure,
    plot_confusion_matrix,
    plot_precision_recall_curves,
    plot_roc_curves,
)


def test_registry_has_all_15_classifiers() -> None:
    expected = {
        "Logistic Regression",
        "K-Nearest Neighbors",
        "Support Vector Machine",
        "Decision Tree",
        "Random Forest",
        "Gaussian Naive Bayes",
        "Multinomial Naive Bayes",
        "Bernoulli Naive Bayes",
        "Gradient Boosting",
        "AdaBoost",
        "Extra Trees",
        "Bagging Classifier",
        "Voting Classifier",
        "Stacking Classifier",
        "XGBoost",
    }
    assert len(ALL_CLASSIFIER_NAMES) == 15
    assert set(ALL_CLASSIFIER_NAMES) == expected
    assert set(CLASSIFICATION_REGISTRY.keys()) == expected


@pytest.mark.parametrize("algorithm", [a for a in ALL_CLASSIFIER_NAMES if a != "XGBoost"])
def test_all_14_builtin_classifiers_multiclass_iris(algorithm: str) -> None:
    ds, errs = load_builtin_dataset("iris")
    assert not errs and ds is not None
    feats = [c for c in ds.df.columns if c != "species"]

    res = evaluate_classification_model(
        df=ds.df,
        selected_features=feats,
        target_col="species",
        algorithm=algorithm,
        prep_config=PreprocessingConfig(scaler="none", test_size=0.25, random_state=42),
        compute_importance=True,
    )

    assert not res.is_binary
    assert res.class_labels == ["setosa", "versicolor", "virginica"]
    assert 0.0 <= res.accuracy <= 1.0
    assert 0.0 <= res.precision_weighted <= 1.0
    assert 0.0 <= res.recall_weighted <= 1.0
    assert 0.0 <= res.f1_weighted <= 1.0
    assert 0.0 <= res.f1_macro <= 1.0
    assert res.train_time_ms >= 0.0
    assert res.predict_time_ms >= 0.0
    assert res.cm.shape == (3, 3)
    assert int(res.cm.sum()) == res.n_test
    assert not res.report_df.empty
    assert len(res.predictions_df) == res.n_test
    assert not res.importance_df.empty
    assert set(res.importance_df["Feature"]).issubset(set(feats))
    assert res.roc_auc is not None and 0.0 <= res.roc_auc <= 1.0
    assert len(res.roc_curves) == 3
    assert len(res.pr_curves) == 3

    # Verify plots render with real data
    assert plot_confusion_matrix(res.cm, res.class_labels, normalize=False).data
    assert plot_confusion_matrix(res.cm, res.class_labels, normalize=True).data
    assert plot_roc_curves(res.roc_curves, res.roc_auc).data
    assert plot_precision_recall_curves(res.pr_curves).data


@pytest.mark.parametrize(
    "algorithm",
    [
        "Logistic Regression",
        "Random Forest",
        "K-Nearest Neighbors",
        "Multinomial Naive Bayes",
        "Voting Classifier",
        "Stacking Classifier",
    ],
)
def test_binary_mixed_type_with_missing_sample_customers(algorithm: str) -> None:
    ds, errs = load_builtin_dataset("sample_customers")
    assert not errs and ds is not None
    feats = ["age", "annual_income", "spending_score", "tenure_months", "city", "membership_tier", "is_active", "signup_date"]

    res = evaluate_classification_model(
        df=ds.df,
        selected_features=feats,
        target_col="churned",
        algorithm=algorithm,
        prep_config=PreprocessingConfig(drop_duplicates=True, test_size=0.25, random_state=42),
        compute_importance=True,
    )
    assert res.is_binary
    assert "signup_date" in res.skipped_cols
    assert "signup_date" not in res.active_original_features
    assert res.cm.shape == (2, 2)
    assert 0.0 <= res.accuracy <= 1.0
    assert res.roc_auc is not None and len(res.roc_curves) == 1 and len(res.pr_curves) == 1
    assert set(res.importance_df["Feature"]).issubset(set(res.active_original_features))


def test_voting_classifier_hard_voting_skips_curves_gracefully() -> None:
    ds, _ = load_builtin_dataset("iris")
    assert ds is not None
    feats = [c for c in ds.df.columns if c != "species"]
    res = evaluate_classification_model(
        df=ds.df,
        selected_features=feats,
        target_col="species",
        algorithm="Voting Classifier",
        params={"voting": "hard", "base_models": ["Logistic Regression", "Random Forest", "KNN"]},
        compute_importance=False,
    )
    assert res.roc_auc is None
    assert res.roc_curves == []
    assert res.pr_curves == []
    assert any("hard voting" in w.lower() for w in res.warnings)


def test_xgboost_optional_dependency_behavior() -> None:
    if is_xgboost_available():
        ds, _ = load_builtin_dataset("iris")
        assert ds is not None
        res = evaluate_classification_model(
            df=ds.df,
            selected_features=[c for c in ds.df.columns if c != "species"],
            target_col="species",
            algorithm="XGBoost",
            params={"n_estimators": 20, "max_depth": 3},
        )
        assert 0.0 <= res.accuracy <= 1.0
    else:
        with pytest.raises(ImportError, match="xgboost"):
            build_classifier("XGBoost")


@pytest.mark.parametrize("algorithm", ["Logistic Regression", "K-Nearest Neighbors", "Decision Tree", "Multinomial Naive Bayes"])
def test_decision_boundary_two_features_and_pca(algorithm: str) -> None:
    ds, _ = load_builtin_dataset("iris")
    assert ds is not None
    feats = [c for c in ds.df.columns if c != "species"]

    fig_2d, info_2d = build_decision_boundary_figure(
        df=ds.df,
        selected_features=feats,
        target_col="species",
        algorithm=algorithm,
        mode="two_features",
        x_feature=feats[0],
        y_feature=feats[1],
        grid_resolution=60,
    )
    assert fig_2d.data
    assert info_2d["mode"] == "two_features"
    assert 0.0 <= info_2d["accuracy_2d"] <= 1.0
    if algorithm == "Multinomial Naive Bayes":
        # Lower bound of contour grid must be non-negative
        assert float(fig_2d.data[0].x.min()) >= 0.0
        assert float(fig_2d.data[0].y.min()) >= 0.0

    fig_pca, info_pca = build_decision_boundary_figure(
        df=ds.df,
        selected_features=feats,
        target_col="species",
        algorithm=algorithm,
        mode="pca",
        grid_resolution=60,
    )
    assert fig_pca.data
    assert info_pca["mode"] == "pca"
    assert "does NOT represent the complete original feature space" in info_pca["note"]
    assert "NOT Full Feature Space" in fig_pca.layout.title.text


def test_continuous_target_rejected_for_classification_and_boundary() -> None:
    ds_diab, _ = load_builtin_dataset("diabetes")
    assert ds_diab is not None
    feats = [c for c in ds_diab.df.columns if c != "disease_progression"]

    with pytest.raises(ValueError, match="continuous/regression"):
        evaluate_classification_model(ds_diab.df, feats, "disease_progression", "Random Forest")

    with pytest.raises(ValueError, match="continuous/regression"):
        build_decision_boundary_figure(
            ds_diab.df,
            feats,
            "disease_progression",
            "Decision Tree",
            mode="two_features",
            x_feature=feats[0],
            y_feature=feats[1],
        )


def test_validation_guards_for_voting_and_stacking() -> None:
    with pytest.raises(ValueError, match="at least 2 base estimators"):
        build_classifier("Voting Classifier", params={"base_models": ["Logistic Regression"]})
    with pytest.raises(ValueError, match="at least 2 base estimators"):
        build_classifier("Stacking Classifier", params={"base_models": ["Random Forest"]})
    with pytest.raises(ValueError, match="at least 2 samples per class"):
        build_classifier("Stacking Classifier", min_class_count=1)


def test_pipeline_leakage_prevention_no_test_refit() -> None:
    ds, _ = load_builtin_dataset("breast_cancer")
    assert ds is not None
    feats = [c for c in ds.df.columns if c != "diagnosis"]
    res = evaluate_classification_model(
        ds.df,
        feats,
        "diagnosis",
        "Logistic Regression",
        prep_config=PreprocessingConfig(scaler="standard", test_size=0.2, random_state=42),
        compute_importance=False,
    )
    # Confirm fitted scaler statistics come strictly from n_train samples, not full dataset
    fitted_scaler = res.pipeline.named_steps["preprocess"].named_transformers_["num"].named_steps["scaler"]
    assert int(fitted_scaler.n_samples_seen_) == res.n_train
    assert res.n_train + res.n_test == len(ds.df)
