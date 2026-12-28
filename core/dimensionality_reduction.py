"""Dimensionality Reduction Engine (Phase 6): PCA, t-SNE, Truncated SVD."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import TSNE

from core.clustering import _preprocess_unsupervised
from core.preprocessing import PreprocessingConfig
from utils.constants import RANDOM_STATE


DR_ALGORITHMS: List[str] = ["PCA", "t-SNE", "Truncated SVD"]

DR_INFO: Dict[str, Dict[str, str]] = {
    "PCA": {
        "short": "Linear orthogonal projection maximizing retained variance along principal components.",
        "how": "Computes eigenvectors of the covariance matrix (via SVD) of centered/scaled features, ordering axes by explained variance.",
        "when": "Linear compression, removing multicollinearity, noise reduction, and fast 2D/3D visualization.",
        "avoid": "Strongly curved nonlinear manifolds where linear axes flatten overlapping structure.",
        "code": "from sklearn.decomposition import PCA\npca = PCA(n_components=2)\nX_2d = pca.fit_transform(X_scaled)",
    },
    "t-SNE": {
        "short": "Nonlinear manifold embedding preserving local neighborhood similarities in 2D or 3D.",
        "how": "Converts high-dimensional distances into Gaussian neighbor probabilities and minimizes KL divergence against low-dimensional Student-t similarities.",
        "when": "Visual exploration of local cluster structure in complex nonlinear data.",
        "avoid": "Global distance interpretation, downstream supervised pipelines (no .transform()), or very large datasets without subsampling.",
        "code": "from sklearn.manifold import TSNE\ntsne = TSNE(n_components=2, perplexity=30, random_state=42)\nX_2d = tsne.fit_transform(X_scaled)",
    },
    "Truncated SVD": {
        "short": "Linear matrix factorization working directly on uncentered or sparse feature matrices.",
        "how": "Factorizes X ≈ U Σ Vᵀ keeping the top k singular values without subtracting feature means.",
        "when": "Sparse count/TF-IDF matrices or high-dimensional OneHotEncoded tables where centering destroys sparsity.",
        "avoid": "Unscaled mixed-unit numerical data unless scaled first.",
        "code": "from sklearn.decomposition import TruncatedSVD\nsvd = TruncatedSVD(n_components=2, random_state=42)\nX_2d = svd.fit_transform(X)",
    },
}


@dataclass
class DRResult:
    """Verified dimensionality reduction outputs."""

    algorithm: str
    params: Dict[str, Any]
    active_features: List[str]
    skipped_cols: List[str]
    n_samples_used: int
    n_features_in: int
    n_components: int
    projection_df: pd.DataFrame
    variance_df: Optional[pd.DataFrame]
    total_explained_pct: Optional[float]
    information_loss_pct: Optional[float]
    loadings_df: Optional[pd.DataFrame]
    kl_divergence: Optional[float]
    train_time_ms: float
    warnings: List[str] = field(default_factory=list)


def run_dimensionality_reduction(
    df: pd.DataFrame,
    selected_features: List[str],
    algorithm: str,
    n_components: int = 2,
    params: Optional[Dict[str, Any]] = None,
    prep_config: Optional[PreprocessingConfig] = None,
    color_col: Optional[str] = None,
    target_col: Optional[str] = None,
    random_state: int = RANDOM_STATE,
) -> DRResult:
    """Run PCA, t-SNE, or Truncated SVD using real Scikit-learn implementations."""
    if algorithm not in DR_ALGORITHMS:
        raise ValueError(f"Unsupported dimensionality reduction algorithm: '{algorithm}'.")

    cfg = dict(params or {})
    force_scaler = "none" if algorithm == "Truncated SVD" else "standard"
    X_proc, active_orig, skipped_c, feat_names, warnings, _ = _preprocess_unsupervised(
        df, selected_features, target_col, prep_config, force_scaler=force_scaler
    )

    # Preserve aligned color labels if requested (strictly for visual coloring, NEVER fed into DR!)
    color_series: Optional[pd.Series] = None
    if color_col and color_col in df.columns:
        work_color = df[color_col]
        if prep_config and prep_config.drop_duplicates:
            valid_tmp = [c for c in selected_features if c in df.columns and c != target_col]
            keep_idx = df[valid_tmp].drop_duplicates(keep="first").index
            work_color = df.loc[keep_idx, color_col]
        color_series = work_color.reset_index(drop=True)

    # Optional deterministic subsample for t-SNE speed
    n_rows, n_feat = X_proc.shape
    max_tsne_rows = int(cfg.get("max_samples", 600))
    if algorithm == "t-SNE" and n_rows > max_tsne_rows:
        rng = np.random.default_rng(random_state)
        idx = np.sort(rng.choice(n_rows, size=max_tsne_rows, replace=False))
        X_proc = X_proc[idx]
        if color_series is not None:
            color_series = color_series.iloc[idx].reset_index(drop=True)
        warnings.append(f"Subsampled {max_tsne_rows} of {n_rows} rows deterministically for interactive t-SNE runtime.")
        n_rows = len(X_proc)

    req_k = max(2, min(3, int(n_components)))
    max_k = min(req_k, n_rows - 1, n_feat if algorithm != "Truncated SVD" else max(1, n_feat - 1))
    if algorithm == "Truncated SVD" and n_feat <= 1:
        raise ValueError("Truncated SVD requires at least 2 transformed features.")
    if max_k < 2:
        raise ValueError(f"Need at least 2 usable features and 3 samples for {algorithm} projection.")
    if max_k < req_k:
        warnings.append(f"Reduced n_components from {req_k} to {max_k} to match dataset dimensions.")

    t0 = time.perf_counter()
    variance_df: Optional[pd.DataFrame] = None
    total_var_pct: Optional[float] = None
    info_loss_pct: Optional[float] = None
    loadings_df: Optional[pd.DataFrame] = None
    kl_div: Optional[float] = None

    if algorithm == "PCA":
        model = PCA(n_components=max_k, random_state=random_state)
        proj = model.fit_transform(X_proc)
        col_prefix = "PC"
        # Full spectrum (up to min(15, n_rows-1, n_feat)) for explained variance curve
        full_k = min(15, n_rows - 1, n_feat)
        full_pca = PCA(n_components=full_k, random_state=random_state).fit(X_proc)
        ev = full_pca.explained_variance_
        evr = full_pca.explained_variance_ratio_ * 100.0
        cum = np.cumsum(evr)
        variance_df = pd.DataFrame(
            {
                "Component": [f"PC{i + 1}" for i in range(full_k)],
                "Index": list(range(1, full_k + 1)),
                "Explained Variance": np.round(ev, 4),
                "Variance Ratio (%)": np.round(evr, 2),
                "Cumulative (%)": np.round(cum, 2),
            }
        )
        total_var_pct = round(float(np.sum(model.explained_variance_ratio_) * 100.0), 2)
        info_loss_pct = round(max(0.0, 100.0 - total_var_pct), 2)
        loadings_df = pd.DataFrame(
            np.round(model.components_.T, 4),
            index=feat_names,
            columns=[f"PC{i + 1}" for i in range(max_k)],
        ).reset_index().rename(columns={"index": "Feature"})

    elif algorithm == "Truncated SVD":
        model = TruncatedSVD(n_components=max_k, random_state=random_state)
        proj = model.fit_transform(X_proc)
        col_prefix = "SVD"
        full_k = min(15, n_feat - 1, n_rows - 1)
        full_svd = TruncatedSVD(n_components=full_k, random_state=random_state).fit(X_proc)
        ev = full_svd.explained_variance_
        evr = full_svd.explained_variance_ratio_ * 100.0
        cum = np.cumsum(evr)
        variance_df = pd.DataFrame(
            {
                "Component": [f"SVD{i + 1}" for i in range(full_k)],
                "Index": list(range(1, full_k + 1)),
                "Explained Variance": np.round(ev, 4),
                "Variance Ratio (%)": np.round(evr, 2),
                "Cumulative (%)": np.round(cum, 2),
            }
        )
        total_var_pct = round(float(np.sum(model.explained_variance_ratio_) * 100.0), 2)
        info_loss_pct = round(max(0.0, 100.0 - total_var_pct), 2)
        loadings_df = pd.DataFrame(
            np.round(model.components_.T, 4),
            index=feat_names,
            columns=[f"SVD{i + 1}" for i in range(max_k)],
        ).reset_index().rename(columns={"index": "Feature"})

    else:  # t-SNE
        req_perp = float(cfg.get("perplexity", 30.0))
        safe_perp = max(2.0, min(req_perp, max(2.0, float(n_rows - 1) / 3.0)))
        if safe_perp != req_perp:
            warnings.append(f"Adjusted t-SNE perplexity from {req_perp:.1f} to {safe_perp:.1f} for {n_rows} samples.")
        lr = float(cfg.get("learning_rate", 200.0))
        req_iter = int(cfg.get("max_iter", 500))
        max_iter = max(300, req_iter)
        if req_iter < 300:
            warnings.append(
                f"Raised t-SNE max_iter from {req_iter} to 300 so early exaggeration completes and KL divergence is computed properly."
            )
        model = TSNE(
            n_components=max_k,
            perplexity=safe_perp,
            learning_rate=lr,
            max_iter=max_iter,
            init="pca",
            random_state=random_state,
        )
        proj = model.fit_transform(X_proc)
        raw_kl = float(model.kl_divergence_)
        kl_div = round(raw_kl, 4) if (np.isfinite(raw_kl) and abs(raw_kl) < 1e6) else None
        col_prefix = "tSNE"
        warnings.append("t-SNE does NOT preserve global distances or explained variance; interpret local clusters only.")

    train_ms = (time.perf_counter() - t0) * 1000.0

    proj_cols = [f"{col_prefix}{i + 1}" for i in range(max_k)]
    proj_df = pd.DataFrame(proj, columns=proj_cols)
    if color_series is not None and len(color_series) == len(proj_df):
        proj_df["Color"] = color_series.astype(str).values

    return DRResult(
        algorithm=algorithm,
        params=cfg,
        active_features=active_orig,
        skipped_cols=skipped_c,
        n_samples_used=n_rows,
        n_features_in=n_feat,
        n_components=max_k,
        projection_df=proj_df,
        variance_df=variance_df,
        total_explained_pct=total_var_pct,
        information_loss_pct=info_loss_pct,
        loadings_df=loadings_df,
        kl_divergence=kl_div,
        train_time_ms=round(train_ms, 2),
        warnings=warnings,
    )
