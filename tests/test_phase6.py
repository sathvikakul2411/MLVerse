"""Comprehensive automated tests for Phase 6 (Clustering, DR, Ensemble)."""

from __future__ import annotations

import numpy as np
import pytest

from core.clustering import CLUSTERING_ALGORITHMS, run_clustering
from core.data_loader import load_builtin_dataset
from core.dimensionality_reduction import DR_ALGORITHMS, run_dimensionality_reduction
from core.ensemble import (
    ENSEMBLE_CLF_NAMES,
    ENSEMBLE_REG_NAMES,
    run_ensemble_experiment,
)
from core.model_factory import is_xgboost_available
from core.preprocessing import PreprocessingConfig
from visualization.clustering_plots import (
    plot_cluster_scatter,
    plot_cluster_sizes,
    plot_dendrogram,
    plot_elbow_and_silhouette,
)
from visualization.comparison_plots import (
    plot_dr_projection,
    plot_ensemble_comparison,
    plot_explained_variance,
)


# --- 1. Clustering Tests ---
@pytest.mark.parametrize("algorithm", CLUSTERING_ALGORITHMS)
def test_all_clustering_algorithms_on_blobs(algorithm: str) -> None:
    ds, errs = load_builtin_dataset("make_blobs", n_samples=120, n_classes=3)
    assert not errs and ds is not None
    res = run_clustering(
        ds.df,
        ["x1", "x2"],
        algorithm=algorithm,
        params={"n_clusters": 3, "eps": 0.5, "min_samples": 4},
        target_col="true_cluster_ref",
    )
    assert res.n_samples == 120
    assert len(res.labels) == 120
    assert res.n_clusters >= 1
    assert not res.used_pca_projection
    assert plot_cluster_scatter(res.plot_df, res.axis_labels, res.centroids_2d, algorithm).data
    assert plot_cluster_sizes(res.cluster_sizes_df).data
    if algorithm == "K-Means":
        assert res.centroids_2d is not None and res.inertia is not None
        assert res.elbow_df is not None and not res.elbow_df.empty
        assert plot_elbow_and_silhouette(res.elbow_df).data
    if algorithm == "Hierarchical Clustering":
        assert res.linkage_matrix is not None
        assert plot_dendrogram(res.linkage_matrix, res.dendrogram_labels).data


def test_dbscan_noise_and_mixed_csv_clustering() -> None:
    ds_m, _ = load_builtin_dataset("make_moons", n_samples=120, noise=0.05)
    assert ds_m is not None
    res_tiny_eps = run_clustering(ds_m.df, ["x1", "x2"], "DBSCAN", params={"eps": 0.05, "min_samples": 10})
    assert res_tiny_eps.n_noise > 0
    assert res_tiny_eps.silhouette is None  # gracefully omitted when < 2 clusters
    assert any("≥ 2 non-noise clusters" in w for w in res_tiny_eps.warnings)

    ds_c, _ = load_builtin_dataset("sample_customers")
    assert ds_c is not None
    res_mix = run_clustering(
        ds_c.df,
        ["age", "annual_income", "spending_score", "city", "is_active", "signup_date"],
        "K-Means",
        params={"n_clusters": 3},
        prep_config=PreprocessingConfig(drop_duplicates=True),
        target_col="churned",
    )
    assert "signup_date" in res_mix.skipped_cols
    assert res_mix.used_pca_projection is True
    assert res_mix.silhouette is not None


# --- 2. Dimensionality Reduction Tests ---
@pytest.mark.parametrize("algorithm", DR_ALGORITHMS)
@pytest.mark.parametrize("n_comp", [2, 3])
def test_all_dr_algorithms_2d_and_3d_on_wine(algorithm: str, n_comp: int) -> None:
    ds, errs = load_builtin_dataset("wine")
    assert not errs and ds is not None
    feats = [c for c in ds.df.columns if c != "wine_class"]
    res = run_dimensionality_reduction(
        ds.df,
        feats,
        algorithm=algorithm,
        n_components=n_comp,
        params={"perplexity": 20.0, "max_iter": 250} if algorithm == "t-SNE" else None,
        color_col="wine_class",
        target_col="wine_class",
    )
    assert res.n_components == n_comp
    assert res.projection_df.shape[0] == len(ds.df)
    assert "Color" in res.projection_df.columns
    assert plot_dr_projection(res.projection_df, algorithm).data
    if algorithm in ("PCA", "Truncated SVD"):
        assert res.variance_df is not None and not res.variance_df.empty
        assert res.total_explained_pct is not None and 0.0 <= res.total_explained_pct <= 100.0
        assert res.information_loss_pct == pytest.approx(100.0 - res.total_explained_pct, abs=0.05)
        assert res.loadings_df is not None
        assert plot_explained_variance(res.variance_df, algorithm).data
    else:
        assert res.kl_divergence is not None and 0.0 <= res.kl_divergence < 100.0


def test_dr_handles_missing_categorical_and_small_tsne() -> None:
    ds_c, _ = load_builtin_dataset("sample_customers")
    assert ds_c is not None
    feats = ["age", "annual_income", "spending_score", "city", "membership_tier", "signup_date"]
    res = run_dimensionality_reduction(
        ds_c.df,
        feats,
        algorithm="t-SNE",
        n_components=2,
        params={"perplexity": 100.0, "max_iter": 250},  # intentionally too large -> clamped
        target_col="churned",
    )
    assert "signup_date" in res.skipped_cols
    assert any("perplexity" in w.lower() for w in res.warnings)


# --- 3. Ensemble Learning Tests ---
@pytest.mark.parametrize("ens_name", [n for n in ENSEMBLE_CLF_NAMES if "XGBoost" not in n])
def test_all_classification_ensembles_vs_bases(ens_name: str) -> None:
    ds, errs = load_builtin_dataset("iris")
    assert not errs and ds is not None
    feats = [c for c in ds.df.columns if c != "species"]
    res = run_ensemble_experiment(
        ds.df,
        feats,
        "species",
        task="classification",
        ensemble_name=ens_name,
        params={"n_estimators": 25, "max_depth": 4, "cv": 3},
    )
    assert res.primary_metric == "Accuracy"
    assert (res.comparison_df["Role"] == "Ensemble").sum() == 1
    assert (res.comparison_df["Role"] == "Base / Single").sum() >= 1
    assert 0.0 <= res.ensemble_score <= 1.0
    assert plot_ensemble_comparison(res.comparison_df, res.primary_metric, ens_name).data


@pytest.mark.parametrize("ens_name", [n for n in ENSEMBLE_REG_NAMES if "XGBoost" not in n])
def test_all_regression_ensembles_vs_bases(ens_name: str) -> None:
    ds, errs = load_builtin_dataset("diabetes")
    assert not errs and ds is not None
    feats = [c for c in ds.df.columns if c != "disease_progression"]
    res = run_ensemble_experiment(
        ds.df,
        feats,
        "disease_progression",
        task="regression",
        ensemble_name=ens_name,
        params={"n_estimators": 25, "max_depth": 4, "cv": 3},
    )
    assert res.primary_metric == "R²"
    assert (res.comparison_df["Role"] == "Ensemble").sum() == 1
    assert (res.comparison_df["Role"] == "Base / Single").sum() >= 1
    assert np.isfinite(res.ensemble_score)
    assert plot_ensemble_comparison(res.comparison_df, res.primary_metric, ens_name).data


def test_ensemble_xgboost_optional_and_guards() -> None:
    ds_i, _ = load_builtin_dataset("iris")
    assert ds_i is not None
    feats = [c for c in ds_i.df.columns if c != "species"]
    if not is_xgboost_available():
        with pytest.raises(ImportError, match="xgboost"):
            run_ensemble_experiment(ds_i.df, feats, "species", "classification", "XGBoost Classifier")

    with pytest.raises(ValueError, match="at least 2 base estimators"):
        run_ensemble_experiment(
            ds_i.df,
            feats,
            "species",
            "classification",
            "Voting Classifier",
            params={"base_models": ["Logistic Regression"]},
        )
