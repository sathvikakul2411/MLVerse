"""Clustering Engine (Phase 6) — Unsupervised Learning.

Implements K-Means, DBSCAN, Agglomerative Clustering, and Hierarchical
Clustering (SciPy linkage/dendrogram) reusing the shared preprocessing engine.
Never leaks target labels into clustering and never reports supervised metrics
without ground-truth labels.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from core.feature_analyzer import detect_column_type
from core.preprocessing import PreprocessingConfig, build_preprocessor
from utils.constants import RANDOM_STATE


CLUSTERING_ALGORITHMS: List[str] = [
    "K-Means",
    "DBSCAN",
    "Agglomerative Clustering",
    "Hierarchical Clustering",
]

CLUSTERING_INFO: Dict[str, Dict[str, str]] = {
    "K-Means": {
        "short": "Centroid-based partitioning minimizing within-cluster squared Euclidean distance (inertia).",
        "how": "Iteratively assigns each point to its nearest centroid, then updates each centroid to the mean of its assigned points until convergence.",
        "when": "Roughly spherical, similarly sized clusters on scaled numerical features.",
        "avoid": "Non-convex shapes (moons/circles), heavy outliers, or unknown varying-density clusters.",
        "code": "from sklearn.cluster import KMeans\nmodel = KMeans(n_clusters=3, n_init='auto', random_state=42)\nlabels = model.fit_predict(X_scaled)",
    },
    "DBSCAN": {
        "short": "Density-based clustering discovering arbitrary shapes and labeling sparse points as noise (-1).",
        "how": "Expands clusters from core points that have at least min_samples neighbors within radius eps; points unreachable from any core point become noise (-1).",
        "when": "Non-convex geometries (moons, circles), noisy real-world data, or unknown cluster count.",
        "avoid": "Clusters with widely varying densities where a single eps cannot fit all groups.",
        "code": "from sklearn.cluster import DBSCAN\nmodel = DBSCAN(eps=0.5, min_samples=5)\nlabels = model.fit_predict(X_scaled)",
    },
    "Agglomerative Clustering": {
        "short": "Bottom-up hierarchical clustering merging the closest cluster pairs iteratively.",
        "how": "Starts with every sample as its own cluster and repeatedly merges the pair minimizing the chosen linkage criterion (ward, complete, average, single).",
        "when": "Small-to-medium datasets needing flexible linkage geometry and nested cluster intuition.",
        "avoid": "Very large datasets due to O(n²–n³) memory/time cost.",
        "code": "from sklearn.cluster import AgglomerativeClustering\nmodel = AgglomerativeClustering(n_clusters=3, linkage='ward')\nlabels = model.fit_predict(X_scaled)",
    },
    "Hierarchical Clustering": {
        "short": "SciPy agglomerative linkage producing a full merge dendrogram for visual cluster-count selection.",
        "how": "Computes exact pairwise linkage merges bottom-up so you can inspect merge heights (distances) in a dendrogram and cut the tree at k clusters.",
        "when": "Exploring hierarchical relationships and choosing cluster counts visually via merge-height gaps.",
        "avoid": "Very large datasets without subsampling (dendrograms become unreadable above ~150 leaves).",
        "code": "from scipy.cluster.hierarchy import linkage, fcluster\nZ = linkage(X_scaled, method='ward')\nlabels = fcluster(Z, t=3, criterion='maxclust') - 1",
    },
}


@dataclass
class ClusteringResult:
    """Verified unsupervised clustering outputs."""

    algorithm: str
    params: Dict[str, Any]
    active_features: List[str]
    skipped_cols: List[str]
    n_samples: int
    n_features_transformed: int
    labels: np.ndarray
    n_clusters: int
    n_noise: int
    noise_pct: float
    inertia: Optional[float]
    silhouette: Optional[float]
    davies_bouldin: Optional[float]
    calinski_harabasz: Optional[float]
    train_time_ms: float
    plot_df: pd.DataFrame
    centroids_2d: Optional[np.ndarray]
    axis_labels: Tuple[str, str]
    used_pca_projection: bool
    cluster_sizes_df: pd.DataFrame
    linkage_matrix: Optional[np.ndarray] = None
    dendrogram_labels: Optional[List[str]] = None
    elbow_df: Optional[pd.DataFrame] = None
    fitted_pipeline: Optional[Any] = None
    warnings: List[str] = field(default_factory=list)


def _preprocess_unsupervised(
    df: pd.DataFrame,
    selected_features: List[str],
    target_col: Optional[str],
    prep_config: Optional[PreprocessingConfig],
    force_scaler: str = "standard",
) -> Tuple[np.ndarray, List[str], List[str], List[str], List[str], Any]:
    if df is None or df.empty:
        raise ValueError("Dataset is empty.")
    warnings: List[str] = []
    valid = [c for c in selected_features if c in df.columns and c != target_col]
    if target_col and target_col in selected_features:
        warnings.append(f"Excluded target column '{target_col}' to keep clustering strictly unsupervised.")
    if not valid:
        raise ValueError("Select at least one input feature (excluding any target column).")

    work = df[valid].copy()
    if prep_config and prep_config.drop_duplicates:
        work = work.drop_duplicates(keep="first").reset_index(drop=True)
    if len(work) < 4:
        raise ValueError("At least 4 rows are required for clustering.")

    num_c, cat_c, bool_c, skipped_c = [], [], [], []
    for col in valid:
        ct = detect_column_type(work[col])
        if ct == "numerical":
            num_c.append(col)
        elif ct == "boolean":
            bool_c.append(col)
        elif ct == "categorical":
            cat_c.append(col)
        else:
            skipped_c.append(col)
            warnings.append(f"Skipped column '{col}' ({ct}) during clustering.")

    active = num_c + bool_c + cat_c
    if not active:
        raise ValueError("No usable numerical, boolean, or categorical features remain.")

    base = prep_config or PreprocessingConfig()
    scaler = base.scaler if base.scaler != "none" else force_scaler
    if base.scaler == "none" and force_scaler != "none":
        warnings.append(f"Applied {force_scaler.title()}Scaler because distance-based clustering is scale-sensitive.")

    eff_cfg = PreprocessingConfig(
        drop_duplicates=False,
        num_imputer=base.num_imputer,
        num_constant_value=base.num_constant_value,
        cat_imputer=base.cat_imputer,
        cat_constant_value=base.cat_constant_value,
        bool_imputer=base.bool_imputer,
        bool_constant_value=base.bool_constant_value,
        scaler=scaler,
        encoder=base.encoder,
    )
    prep = build_preprocessor(num_c, cat_c, bool_c, eff_cfg)
    X_proc = np.asarray(prep.fit_transform(work[active]), dtype=np.float64)
    feat_names = [str(n).split("__", 1)[-1] for n in prep.get_feature_names_out()]
    return X_proc, active, skipped_c, feat_names, warnings, prep


def _compute_elbow(X: np.ndarray, k_max: int = 10, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    max_k = min(k_max, len(X) - 1)
    if max_k < 2:
        return pd.DataFrame()
    rows = []
    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, n_init="auto", random_state=random_state)
        lbls = km.fit_predict(X)
        sil = float(silhouette_score(X, lbls)) if len(np.unique(lbls)) >= 2 else np.nan
        rows.append(
            {
                "k": k,
                "Inertia": round(float(km.inertia_), 3),
                "Silhouette": round(sil, 4) if np.isfinite(sil) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def run_clustering(
    df: pd.DataFrame,
    selected_features: List[str],
    algorithm: str,
    params: Optional[Dict[str, Any]] = None,
    prep_config: Optional[PreprocessingConfig] = None,
    target_col: Optional[str] = None,
    compute_elbow: bool = True,
    random_state: int = RANDOM_STATE,
) -> ClusteringResult:
    """Execute an unsupervised clustering algorithm and compute internal metrics only."""
    if algorithm not in CLUSTERING_ALGORITHMS:
        raise ValueError(f"Unsupported clustering algorithm: '{algorithm}'.")

    cfg = dict(params or {})
    X_proc, active_orig, skipped_c, feat_names, warnings, fitted_prep = _preprocess_unsupervised(
        df, selected_features, target_col, prep_config, force_scaler="standard"
    )
    n_samples, n_trans = X_proc.shape

    inertia: Optional[float] = None
    centroids_raw: Optional[np.ndarray] = None
    Z_link: Optional[np.ndarray] = None
    dend_labels: Optional[List[str]] = None
    elbow_df: Optional[pd.DataFrame] = None
    fitted_pipeline: Optional[Any] = None

    t0 = time.perf_counter()
    if algorithm == "K-Means":
        k = max(2, min(int(cfg.get("n_clusters", 3)), n_samples - 1))
        if k != int(cfg.get("n_clusters", 3)):
            warnings.append(f"Adjusted n_clusters to {k} to fit sample count ({n_samples}).")
        max_iter = int(cfg.get("max_iter", 300))
        model = KMeans(n_clusters=k, max_iter=max_iter, n_init="auto", random_state=random_state)
        labels = model.fit_predict(X_proc)
        inertia = float(model.inertia_)
        centroids_raw = model.cluster_centers_
        from sklearn.pipeline import Pipeline

        fitted_pipeline = Pipeline([("preprocess", fitted_prep), ("model", model)])
        if compute_elbow:
            elbow_df = _compute_elbow(X_proc, k_max=min(10, n_samples - 1), random_state=random_state)

    elif algorithm == "DBSCAN":
        eps = max(0.05, float(cfg.get("eps", 0.5)))
        min_samples = max(2, min(int(cfg.get("min_samples", 5)), n_samples))
        model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = model.fit_predict(X_proc)

    elif algorithm == "Agglomerative Clustering":
        k = max(2, min(int(cfg.get("n_clusters", 3)), n_samples - 1))
        linkage_method = str(cfg.get("linkage", "ward"))
        model = AgglomerativeClustering(n_clusters=k, linkage=linkage_method)
        labels = model.fit_predict(X_proc)

    elif algorithm == "Hierarchical Clustering":
        k = max(2, min(int(cfg.get("n_clusters", 3)), n_samples - 1))
        linkage_method = str(cfg.get("method", "ward"))
        # Subsample only for SciPy dendrogram if dataset is large (> 150 rows)
        if n_samples > 150:
            rng = np.random.default_rng(random_state)
            sub_idx = np.sort(rng.choice(n_samples, size=150, replace=False))
            Z_link = linkage(X_proc[sub_idx], method=linkage_method)
            dend_labels = [str(i) for i in sub_idx]
            warnings.append("Dendrogram displays a deterministic 150-row sample for visual readability.")
        else:
            Z_link = linkage(X_proc, method=linkage_method)
            dend_labels = [str(i) for i in range(n_samples)]
        # Full-data cluster labels via AgglomerativeClustering matching SciPy method
        full_agg = AgglomerativeClustering(n_clusters=k, linkage=linkage_method)
        labels = full_agg.fit_predict(X_proc)

    else:
        raise ValueError(f"Unhandled clustering algorithm: '{algorithm}'.")

    train_ms = (time.perf_counter() - t0) * 1000.0

    unique_labels = sorted(set(int(v) for v in labels))
    n_noise = int((labels == -1).sum())
    noise_pct = round(n_noise / max(n_samples, 1) * 100.0, 2)
    cluster_ids = [u for u in unique_labels if u != -1]
    n_clusters = len(cluster_ids)

    # Internal unsupervised metrics ONLY (never computed on noise-only or single-cluster output)
    sil: Optional[float] = None
    dbi: Optional[float] = None
    chi: Optional[float] = None
    valid_mask = labels != -1
    if n_clusters >= 2 and int(valid_mask.sum()) > n_clusters:
        try:
            sil = round(float(silhouette_score(X_proc[valid_mask], labels[valid_mask])), 4)
            dbi = round(float(davies_bouldin_score(X_proc[valid_mask], labels[valid_mask])), 4)
            chi = round(float(calinski_harabasz_score(X_proc[valid_mask], labels[valid_mask])), 2)
        except Exception as exc:
            warnings.append(f"Internal cluster metrics could not be computed: {exc}")
    else:
        warnings.append(
            f"Silhouette, Davies-Bouldin, and Calinski-Harabasz require ≥ 2 non-noise clusters "
            f"(found {n_clusters}). Adjust parameters (e.g. eps/min_samples for DBSCAN)."
        )

    # Build honest 2D coordinates (direct if 2 transformed features, else clearly labeled PCA 2D projection)
    used_pca = False
    centroids_2d: Optional[np.ndarray] = None
    if n_trans == 2:
        coords_2d = X_proc
        axis_labels = (feat_names[0], feat_names[1])
        if centroids_raw is not None:
            centroids_2d = centroids_raw
    elif n_trans == 1:
        coords_2d = np.column_stack([X_proc[:, 0], np.zeros(n_samples)])
        axis_labels = (feat_names[0], "0 (1D dataset)")
        if centroids_raw is not None:
            centroids_2d = np.column_stack([centroids_raw[:, 0], np.zeros(len(centroids_raw))])
    else:
        used_pca = True
        pca = PCA(n_components=2, random_state=random_state)
        coords_2d = pca.fit_transform(X_proc)
        ev = pca.explained_variance_ratio_ * 100.0
        axis_labels = (f"PC1 ({ev[0]:.1f}% var)", f"PC2 ({ev[1]:.1f}% var)")
        if centroids_raw is not None:
            centroids_2d = pca.transform(centroids_raw)
        warnings.append(
            f"2D scatter uses PCA projection retaining {ev.sum():.1f}% of variance (clustering itself ran in full {n_trans}D space)."
        )

    label_names = ["Noise (-1)" if int(v) == -1 else f"Cluster {int(v)}" for v in labels]
    plot_df = pd.DataFrame(
        {
            "x": coords_2d[:, 0],
            "y": coords_2d[:, 1],
            "Cluster": label_names,
            "Sample Index": np.arange(n_samples),
        }
    )

    vc = pd.Series(label_names).value_counts().reset_index()
    vc.columns = ["Cluster", "Count"]
    vc["Percent"] = (vc["Count"] / max(n_samples, 1) * 100.0).round(2)

    return ClusteringResult(
        algorithm=algorithm,
        params=cfg,
        active_features=active_orig,
        skipped_cols=skipped_c,
        n_samples=n_samples,
        n_features_transformed=n_trans,
        labels=labels,
        n_clusters=n_clusters,
        n_noise=n_noise,
        noise_pct=noise_pct,
        inertia=round(inertia, 3) if inertia is not None else None,
        silhouette=sil,
        davies_bouldin=dbi,
        calinski_harabasz=chi,
        train_time_ms=round(train_ms, 2),
        plot_df=plot_df,
        centroids_2d=centroids_2d,
        axis_labels=axis_labels,
        used_pca_projection=used_pca,
        cluster_sizes_df=vc,
        linkage_matrix=Z_link,
        dendrogram_labels=dend_labels,
        elbow_df=elbow_df,
        fitted_pipeline=fitted_pipeline,
        warnings=warnings,
    )
