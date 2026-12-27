"""Comprehensive unit and integration tests for Phase 3 Feature Intelligence Center."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.data_loader import load_builtin_dataset
from core.feature_analyzer import analyze_dataset
from core.feature_importance import compare_feature_subsets, compute_feature_importance
from core.feature_selector import (
    map_transformed_to_original,
    recommend_features_for_algorithm,
    run_feature_selection,
)
from core.preprocessing import PreprocessingConfig
from visualization import feature_importance as fi_plots


def test_map_transformed_to_original_longest_prefix() -> None:
    orig = ["income", "income_band", "city", "is_active"]
    assert map_transformed_to_original("num__income", orig) == "income"
    assert map_transformed_to_original("cat__income_band_High", orig) == "income_band"
    assert map_transformed_to_original("cat__city_Mumbai", orig) == "city"
    assert map_transformed_to_original("bool__is_active", orig) == "is_active"


def test_algorithm_recommendations_differ_technically() -> None:
    rng = np.random.default_rng(42)
    n = 40
    x1 = rng.normal(0, 1, n)
    df = pd.DataFrame(
        {
            "user_id": [f"U{i:03d}" for i in range(n)],
            "const_col": [5] * n,
            "neg_feature": x1,  # contains negatives!
            "corr_twin": x1 * 2.0 + rng.normal(0, 0.01, n),  # |r| > 0.99
            "pos_feature": np.abs(x1) + 1.0,
            "city": rng.choice(["A", "B", "C"], size=n),
            "target": rng.choice(["No", "Yes"], size=n),
        }
    )
    prof = analyze_dataset(df, target_col="target")

    # MultinomialNB must exclude neg_feature!
    mnb_rep = recommend_features_for_algorithm(df, prof, "Multinomial Naive Bayes", "target")
    assert "user_id" in mnb_rep.excluded_features
    assert "const_col" in mnb_rep.excluded_features
    assert "neg_feature" in mnb_rep.excluded_features

    # Logistic Regression must flag collinearity as Neutral
    lr_rep = recommend_features_for_algorithm(df, prof, "Logistic Regression", "target")
    assert "user_id" in lr_rep.excluded_features
    assert "const_col" in lr_rep.excluded_features
    assert len(lr_rep.collinear_pairs) == 1
    assert any(r.status == "Neutral" and "correlated" in r.reason.lower() for r in lr_rep.recommendations)

    # Random Forest does not require scaling
    rf_rep = recommend_features_for_algorithm(df, prof, "Random Forest", "target")
    assert rf_rep.recommended_scaler == "none"
    assert "pos_feature" in rf_rep.recommended_features


@pytest.mark.parametrize(
    "method",
    [
        "variance_threshold",
        "correlation",
        "mutual_info",
        "anova_f",
        "chi2",
        "rfe",
        "rfecv",
        "l1_selection",
        "tree_selection",
    ],
)
def test_all_selection_methods_classification_non_negative(method: str) -> None:
    ds, errs = load_builtin_dataset("iris")
    assert not errs and ds is not None
    feats = [c for c in ds.df.columns if c != "species"]
    res = run_feature_selection(
        ds.df,
        feats,
        "species",
        method=method,  # type: ignore[arg-type]
        prep_config=PreprocessingConfig(scaler="none", test_size=0.25, random_state=42),
        top_k=2,
        corr_threshold=0.90,
    )
    assert len(res.selected_original_features) >= 1
    assert not res.transformed_scores_df.empty
    assert not res.original_summary_df.empty
    assert fi_plots.plot_selection_scores(
        res.transformed_scores_df, "Transformed Feature", "Score", res.method
    ).data
    if method == "rfecv":
        assert res.cv_scores is not None and len(res.cv_scores) >= 1
        assert fi_plots.plot_rfecv_curve(res.cv_scores).data


def test_chi2_rejects_negative_and_regression() -> None:
    ds_diab, _ = load_builtin_dataset("diabetes")
    assert ds_diab is not None
    with pytest.raises(ValueError, match="classification"):
        run_feature_selection(
            ds_diab.df,
            [c for c in ds_diab.df.columns if c != "disease_progression"],
            "disease_progression",
            method="chi2",
        )

    df_neg = pd.DataFrame(
        {
            "x_neg": [-5.0, -2.0, 0.0, 1.0, 3.0, 5.0, -1.0, 2.0, -3.0, 4.0],
            "y": ["A", "A", "A", "B", "B", "B", "A", "B", "A", "B"],
        }
    )
    with pytest.raises(ValueError, match="negative"):
        run_feature_selection(df_neg, ["x_neg"], "y", method="chi2")


def test_regression_selection_methods() -> None:
    ds, _ = load_builtin_dataset("diabetes")
    assert ds is not None
    feats = [c for c in ds.df.columns if c != "disease_progression"]
    for method in ("correlation", "mutual_info", "anova_f", "rfe", "l1_selection", "tree_selection"):
        res = run_feature_selection(
            ds.df,
            feats,
            "disease_progression",
            method=method,  # type: ignore[arg-type]
            top_k=4,
        )
        assert len(res.selected_original_features) >= 1


def test_model_dependent_feature_importance_all_types() -> None:
    ds_cust, _ = load_builtin_dataset("sample_customers")
    assert ds_cust is not None
    feats = ["age", "annual_income", "spending_score", "tenure_months", "city", "membership_tier", "is_active"]

    # Tree (impurity + permutation) mapped back to original cols
    imp_rf = compute_feature_importance(ds_cust.df, feats, "churned", "Random Forest", include_permutation=True)
    assert "Impurity" in imp_rf.method_used
    assert set(imp_rf.original_importance_df["Feature"]).issubset(set(feats))
    assert imp_rf.permutation_df is not None
    assert fi_plots.plot_feature_importance_bar(imp_rf.original_importance_df).data

    # Linear (coefficients) mapped back to original cols
    imp_lr = compute_feature_importance(ds_cust.df, feats, "churned", "Logistic Regression", include_permutation=False)
    assert "Coefficients" in imp_lr.method_used
    assert imp_lr.transformed_importance_df is not None
    assert "Signed Coef" in imp_lr.transformed_importance_df.columns
    assert set(imp_lr.original_importance_df["Feature"]).issubset(set(feats))

    # Distance-based (no native importance -> permutation importance)
    imp_knn = compute_feature_importance(ds_cust.df, feats, "churned", "KNN", include_permutation=True)
    assert "Permutation" in imp_knn.method_used
    assert set(imp_knn.original_importance_df["Feature"]) == set(feats)

    # Regression linear + tree
    ds_diab, _ = load_builtin_dataset("diabetes")
    assert ds_diab is not None
    d_feats = [c for c in ds_diab.df.columns if c != "disease_progression"]
    imp_ridge = compute_feature_importance(ds_diab.df, d_feats, "disease_progression", "Ridge Regression", include_permutation=False)
    assert "Coefficients" in imp_ridge.method_used
    assert imp_ridge.model_score_label == "Test R²"


def test_abc_subset_comparison_same_split() -> None:
    ds, _ = load_builtin_dataset("sample_customers")
    assert ds is not None
    all_feats = [c for c in ds.df.columns if c != "churned"]
    prof = analyze_dataset(ds.df, target_col="churned")
    rep = recommend_features_for_algorithm(ds.df, prof, "Random Forest", "churned")
    user_feats = ["age", "annual_income", "tenure_months"]

    comp = compare_feature_subsets(
        ds.df,
        "churned",
        all_features=all_feats,
        recommended_features=rep.recommended_features,
        user_selected_features=user_feats,
        algorithm="Random Forest",
    )
    assert len(comp.comparison_df) == 3
    assert comp.primary_metric == "Accuracy"
    assert float(comp.comparison_df.loc[0, "Delta vs A"]) == 0.0
    assert fi_plots.plot_subset_comparison(comp.comparison_df, comp.primary_metric).data
