"""Automated tests for Phase 8 – Learning Center, Model Export & Final Release."""

from __future__ import annotations

import io
import json

import joblib
import numpy as np
import pytest

from core.clustering import run_clustering
from core.data_loader import load_builtin_dataset
from core.evaluation import evaluate_classification_model
from core.learning_content import (
    SELECTION_GUIDE_ROWS,
    get_algorithm_guide,
    get_all_learning_categories,
)
from core.model_export import (
    SECURITY_WARNING,
    build_export_metadata,
    generate_reload_snippet,
    metadata_to_json_bytes,
    predictions_to_csv_bytes,
    serialize_pipeline_joblib,
)
from core.preprocessing import PreprocessingConfig
from core.regression_evaluation import evaluate_regression_model
from utils.constants import NAVIGATION_ITEMS


def test_all_19_navigation_items_are_active() -> None:
    assert len(NAVIGATION_ITEMS) == 19
    assert all(item["available"] for item in NAVIGATION_ITEMS)
    ids = [item["id"] for item in NAVIGATION_ITEMS]
    assert len(ids) == len(set(ids))
    assert "learning_center" in ids
    assert "model_export" in ids


def test_learning_center_covers_every_category_and_algorithm() -> None:
    cats = get_all_learning_categories()
    assert set(cats.keys()) == {
        "Classification",
        "Regression",
        "Clustering",
        "Dimensionality Reduction",
        "Ensemble Concepts",
    }
    assert len(cats["Classification"]) == 15
    assert len(cats["Regression"]) == 15
    assert len(cats["Clustering"]) == 4
    assert len(cats["Dimensionality Reduction"]) == 3
    assert len(SELECTION_GUIDE_ROWS) >= 10

    for cat, items in cats.items():
        for name in items:
            guide = get_algorithm_guide(cat, name)
            assert guide["name"] == name
            assert guide["summary"]
            assert guide["how_it_works"]
            assert guide["when_to_use"]
            assert guide["when_to_avoid"]
            assert guide["code"]


def test_model_export_classification_joblib_roundtrip() -> None:
    ds, _ = load_builtin_dataset("sample_customers")
    assert ds is not None
    feats = ["age", "annual_income", "spending_score", "tenure_months", "city", "membership_tier", "is_active"]
    res = evaluate_classification_model(
        ds.df,
        feats,
        "churned",
        "Random Forest",
        prep_config=PreprocessingConfig(drop_duplicates=True, random_state=42),
        compute_importance=False,
    )
    raw_bytes = serialize_pipeline_joblib(res.pipeline)
    assert len(raw_bytes) > 100

    reloaded = joblib.load(io.BytesIO(raw_bytes))
    sample = ds.df[feats].head(5)
    preds = reloaded.predict(sample)
    assert len(preds) == 5

    meta = build_export_metadata(
        task="classification",
        algorithm=res.algorithm,
        dataset_name="sample_customers.csv",
        target_col="churned",
        features=res.active_original_features,
        hyperparameters=res.params,
        metrics={"accuracy": res.accuracy, "roc_auc": res.roc_auc},
    )
    meta_json = json.loads(metadata_to_json_bytes(meta).decode("utf-8"))
    assert meta_json["algorithm"] == "Random Forest"
    assert "scikit_learn" in meta_json["environment"]

    csv_bytes = predictions_to_csv_bytes(res.predictions_df)
    assert b"Actual" in csv_bytes and b"Predicted" in csv_bytes

    snippet = generate_reload_snippet("model.joblib", res.active_original_features, "classification")
    assert "joblib.load" in snippet and "predict_proba" in snippet
    assert "untrusted" in SECURITY_WARNING.lower()


def test_model_export_regression_and_kmeans_joblib_roundtrip() -> None:
    ds_d, _ = load_builtin_dataset("diabetes")
    assert ds_d is not None
    feats = [c for c in ds_d.df.columns if c != "disease_progression"]
    reg_res = evaluate_regression_model(ds_d.df, feats, "disease_progression", "Ridge Regression", compute_importance=False)
    reg_reloaded = joblib.load(io.BytesIO(serialize_pipeline_joblib(reg_res.pipeline)))
    reg_preds = reg_reloaded.predict(ds_d.df[feats].head(5))
    assert reg_preds.shape == (5,)
    assert np.isfinite(reg_preds).all()

    ds_b, _ = load_builtin_dataset("make_blobs", n_samples=60, n_classes=3)
    assert ds_b is not None
    km_res = run_clustering(ds_b.df, ["x1", "x2"], "K-Means", params={"n_clusters": 3})
    assert km_res.fitted_pipeline is not None
    km_reloaded = joblib.load(io.BytesIO(serialize_pipeline_joblib(km_res.fitted_pipeline)))
    km_preds = km_reloaded.predict(ds_b.df[["x1", "x2"]].head(5))
    assert km_preds.shape == (5,)


def test_model_export_guards_empty_or_none() -> None:
    import pandas as pd

    with pytest.raises(ValueError, match="No trained model"):
        serialize_pipeline_joblib(None)
    with pytest.raises(ValueError, match="No predictions"):
        predictions_to_csv_bytes(pd.DataFrame())
