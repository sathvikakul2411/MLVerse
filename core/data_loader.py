"""Dataset loading module: CSV upload parser and built-in Scikit-learn datasets."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn import datasets

from core.validation import validate_dataframe, validate_uploaded_file_meta
from utils.constants import RANDOM_STATE
from utils.helpers import deduplicate_column_names


SAMPLE_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_datasets" / "sample_customers.csv"


@dataclass
class LoadedDataset:
    """Container for a loaded dataset and its descriptive metadata."""

    name: str
    category: str
    description: str
    df: pd.DataFrame
    source: str  # "upload" | "builtin" | "sample"
    warnings: List[str]
    suggested_target: Optional[str] = None
    has_ground_truth: bool = True


def _detect_csv_delimiter(sample_text: str) -> str:
    """Safely detect delimiter among common CSV separators (never letters like 'o')."""
    lines = [ln for ln in sample_text.splitlines() if ln.strip()][:10]
    if not lines:
        return ","
    candidates = [",", ";", "\t", "|"]
    best_delim = ","
    best_score = (0, 0.0)
    import csv as _csv

    for delim in candidates:
        counts = []
        for ln in lines:
            try:
                counts.append(len(next(_csv.reader([ln], delimiter=delim), [])))
            except Exception:
                counts.append(0)
        if not counts or max(counts) <= 1:
            continue
        # Prefer delimiters yielding consistent multi-column counts across sample lines
        consistency = sum(1 for c in counts if c == counts[0]) / len(counts)
        score = (counts[0] if consistency >= 0.8 else 0, consistency)
        if score > best_score:
            best_score = score
            best_delim = delim
    return best_delim


def parse_uploaded_csv(
    file_bytes: bytes,
    filename: str,
    delimiter: Optional[str] = None,
    encoding: Optional[str] = None,
) -> Tuple[Optional[LoadedDataset], List[str]]:
    """Parse and validate an uploaded CSV byte payload into a LoadedDataset.

    Never silently guesses a target column; leaves ``suggested_target=None`` so
    the user explicitly chooses the target column.
    """
    meta_check = validate_uploaded_file_meta(filename, len(file_bytes))
    if not meta_check.is_valid:
        return None, meta_check.errors

    warnings = list(meta_check.warnings)
    encodings_to_try = [encoding] if encoding else ["utf-8-sig", "utf-8", "latin-1", "cp1252"]

    df: Optional[pd.DataFrame] = None
    used_encoding: Optional[str] = None
    detected_delim: Optional[str] = delimiter
    last_error: Optional[Exception] = None

    for enc in encodings_to_try:
        try:
            decoded_sample = file_bytes[:8192].decode(enc)
            sep_to_use = delimiter if delimiter is not None else _detect_csv_delimiter(decoded_sample)
            buffer = io.BytesIO(file_bytes)
            df = pd.read_csv(buffer, encoding=enc, sep=sep_to_use)
            used_encoding = enc
            detected_delim = sep_to_use
            break
        except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
            last_error = exc
            if isinstance(exc, pd.errors.EmptyDataError):
                return None, ["The uploaded CSV file contains no data or column headers."]

    if df is None:
        # Retry with standard comma separator in case detection missed edge-case quoting
        for enc in encodings_to_try:
            try:
                buffer = io.BytesIO(file_bytes)
                df = pd.read_csv(buffer, encoding=enc, sep=",")
                used_encoding = enc
                detected_delim = ","
                break
            except Exception as exc:
                last_error = exc

    if df is None:
        return None, [f"Failed to parse CSV file '{filename}': {last_error}"]

    if used_encoding and used_encoding not in ("utf-8", "utf-8-sig"):
        warnings.append(f"File was decoded using fallback encoding '{used_encoding}'.")

    # Detect and cleanly rename trimmed/duplicate column headers (avoiding pandas ' .1' artifacts)
    try:
        import csv as _csv

        header_line = file_bytes.decode(used_encoding or "utf-8-sig", errors="replace").splitlines()[0]
        raw_headers = next(_csv.reader([header_line], delimiter=detected_delim or ","), [])
        if len(raw_headers) == len(df.columns):
            stripped_headers = [h.strip() for h in raw_headers]
            if len(stripped_headers) != len(set(stripped_headers)):
                warnings.append("Duplicate column headers were detected and automatically deduplicated.")
            clean_cols = deduplicate_column_names(stripped_headers)
            df.columns = clean_cols
        else:
            original_cols = [str(c) for c in df.columns]
            clean_cols = deduplicate_column_names(original_cols)
            if clean_cols != original_cols:
                warnings.append("Some column names were trimmed or deduplicated to ensure unique identifiers.")
                df.columns = clean_cols
    except Exception:
        original_cols = [str(c) for c in df.columns]
        clean_cols = deduplicate_column_names(original_cols)
        if clean_cols != original_cols:
            warnings.append("Some column names were trimmed or deduplicated to ensure unique identifiers.")
            df.columns = clean_cols

    df_check = validate_dataframe(df)
    if not df_check.is_valid:
        return None, df_check.errors
    warnings.extend(df_check.warnings)

    dataset = LoadedDataset(
        name=filename,
        category="Uploaded CSV",
        description=f"User-uploaded CSV file ({len(df):,} rows, {len(df.columns)} columns).",
        df=df,
        source="upload",
        warnings=warnings,
        suggested_target=None,
        has_ground_truth=True,
    )
    return dataset, []


def load_csv_stream(uploaded_file: BinaryIO, filename: str, delimiter: Optional[str] = None) -> Tuple[Optional[LoadedDataset], List[str]]:
    """Convenience wrapper for Streamlit UploadedFile objects."""
    try:
        uploaded_file.seek(0)
        raw = uploaded_file.read()
    except Exception as exc:
        return None, [f"Could not read uploaded file: {exc}"]
    return parse_uploaded_csv(raw, filename=filename, delimiter=delimiter)


def load_builtin_dataset(
    dataset_id: str,
    n_samples: int = 300,
    n_features: int = 6,
    n_classes: int = 3,
    noise: float = 0.15,
    random_state: int = RANDOM_STATE,
) -> Tuple[Optional[LoadedDataset], List[str]]:
    """Load one of the built-in classification, regression, clustering, or sample datasets."""
    warnings: List[str] = []

    try:
        if dataset_id == "iris":
            raw = datasets.load_iris(as_frame=True)
            df = raw.frame.copy()
            target_names = {i: name for i, name in enumerate(raw.target_names)}
            df["species"] = df["target"].map(target_names)
            df = df.drop(columns=["target"])
            return LoadedDataset(
                name="Iris",
                category="Classification",
                description="Classic Fisher Iris dataset with 4 sepal/petal measurements across 3 species.",
                df=df,
                source="builtin",
                warnings=warnings,
                suggested_target="species",
            ), []

        if dataset_id == "breast_cancer":
            raw = datasets.load_breast_cancer(as_frame=True)
            df = raw.frame.copy()
            target_names = {i: str(name) for i, name in enumerate(raw.target_names)}
            df["diagnosis"] = df["target"].map(target_names)
            df = df.drop(columns=["target"])
            return LoadedDataset(
                name="Breast Cancer Wisconsin",
                category="Classification",
                description="Binary medical classification dataset predicting malignant vs benign tumors.",
                df=df,
                source="builtin",
                warnings=warnings,
                suggested_target="diagnosis",
            ), []

        if dataset_id == "wine":
            raw = datasets.load_wine(as_frame=True)
            df = raw.frame.copy()
            target_names = {i: str(name) for i, name in enumerate(raw.target_names)}
            df["wine_class"] = df["target"].map(target_names)
            df = df.drop(columns=["target"])
            return LoadedDataset(
                name="Wine Recognition",
                category="Classification",
                description="Chemical analysis of wines grown in the same region of Italy across 3 cultivars.",
                df=df,
                source="builtin",
                warnings=warnings,
                suggested_target="wine_class",
            ), []

        if dataset_id == "digits":
            raw = datasets.load_digits(as_frame=True)
            df = raw.frame.copy()
            df = df.rename(columns={"target": "digit"})
            return LoadedDataset(
                name="Digits (8x8)",
                category="Classification",
                description="Handwritten digits (0-9) represented as 64 pixel intensity features.",
                df=df,
                source="builtin",
                warnings=warnings,
                suggested_target="digit",
            ), []

        if dataset_id == "synthetic_clf":
            n_informative = max(2, min(n_features, max(2, int(np.ceil(np.log2(max(n_classes, 2)))) + 1)))
            n_redundant = max(0, min(n_features - n_informative, 1))
            X, y = datasets.make_classification(
                n_samples=n_samples,
                n_features=n_features,
                n_informative=n_informative,
                n_redundant=n_redundant,
                n_classes=n_classes,
                n_clusters_per_class=1,
                class_sep=max(0.5, 2.0 - noise * 2.5),
                flip_y=min(0.4, max(0.0, noise * 0.25)),
                random_state=random_state,
            )
            cols = [f"feature_{i + 1}" for i in range(n_features)]
            df = pd.DataFrame(X, columns=cols)
            df["target_class"] = [f"Class_{int(c)}" for c in y]
            return LoadedDataset(
                name="Synthetic Classification",
                category="Classification",
                description=f"Generated classification dataset ({n_samples} rows, {n_features} features, {n_classes} classes).",
                df=df,
                source="builtin",
                warnings=warnings,
                suggested_target="target_class",
            ), []

        if dataset_id == "diabetes":
            raw = datasets.load_diabetes(as_frame=True)
            df = raw.frame.copy()
            df = df.rename(columns={"target": "disease_progression"})
            return LoadedDataset(
                name="Diabetes",
                category="Regression",
                description="Ten baseline clinical variables predicting quantitative diabetes progression one year later.",
                df=df,
                source="builtin",
                warnings=warnings,
                suggested_target="disease_progression",
            ), []

        if dataset_id == "california_housing":
            try:
                raw = datasets.fetch_california_housing(as_frame=True)
                df = raw.frame.copy()
                return LoadedDataset(
                    name="California Housing",
                    category="Regression",
                    description="1990 California census housing data predicting median house value ($100k units).",
                    df=df,
                    source="builtin",
                    warnings=warnings,
                    suggested_target="MedHouseVal",
                ), []
            except Exception as exc:
                warnings.append(
                    f"California Housing could not be fetched (offline or blocked download: {type(exc).__name__}). "
                    "Loaded a local synthetic housing-style regression dataset instead."
                )
                X, y = datasets.make_regression(
                    n_samples=600,
                    n_features=6,
                    n_informative=5,
                    noise=18.0,
                    random_state=random_state,
                )
                df = pd.DataFrame(
                    X,
                    columns=["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup"],
                )
                df["MedHouseVal"] = np.clip((y - y.min()) / (y.max() - y.min() + 1e-9) * 4.5 + 0.5, 0.2, 5.0).round(3)
                return LoadedDataset(
                    name="Synthetic Housing (California Fallback)",
                    category="Regression",
                    description="Local offline fallback regression dataset shaped like California Housing.",
                    df=df,
                    source="builtin",
                    warnings=warnings,
                    suggested_target="MedHouseVal",
                ), []

        if dataset_id == "synthetic_reg":
            X, y = datasets.make_regression(
                n_samples=n_samples,
                n_features=n_features,
                n_informative=max(1, n_features - 1),
                noise=noise * 50.0,
                random_state=random_state,
            )
            cols = [f"feature_{i + 1}" for i in range(n_features)]
            df = pd.DataFrame(X, columns=cols)
            df["target_value"] = y
            return LoadedDataset(
                name="Synthetic Regression",
                category="Regression",
                description=f"Generated regression dataset ({n_samples} rows, {n_features} features, noise={noise:.2f}).",
                df=df,
                source="builtin",
                warnings=warnings,
                suggested_target="target_value",
            ), []

        if dataset_id == "make_blobs":
            X, y = datasets.make_blobs(
                n_samples=n_samples,
                centers=max(2, n_classes),
                n_features=2,
                cluster_std=max(0.2, noise * 4.0 + 0.4),
                random_state=random_state,
            )
            df = pd.DataFrame(X, columns=["x1", "x2"])
            df["true_cluster_ref"] = y
            warnings.append("Note: 'true_cluster_ref' is provided only for visual reference, not for unsupervised training.")
            return LoadedDataset(
                name="Make Blobs",
                category="Clustering",
                description=f"Isotropic Gaussian blobs ({n_samples} points, {max(2, n_classes)} centers).",
                df=df,
                source="builtin",
                warnings=warnings,
                suggested_target=None,
                has_ground_truth=False,
            ), []

        if dataset_id == "make_moons":
            X, y = datasets.make_moons(
                n_samples=n_samples,
                noise=max(0.0, min(0.5, noise)),
                random_state=random_state,
            )
            df = pd.DataFrame(X, columns=["x1", "x2"])
            df["true_cluster_ref"] = y
            warnings.append("Note: 'true_cluster_ref' is provided only for visual reference, not for unsupervised training.")
            return LoadedDataset(
                name="Make Moons",
                category="Clustering",
                description="Two interleaving half-circle clusters.",
                df=df,
                source="builtin",
                warnings=warnings,
                suggested_target=None,
                has_ground_truth=False,
            ), []

        if dataset_id == "make_circles":
            X, y = datasets.make_circles(
                n_samples=n_samples,
                noise=max(0.0, min(0.4, noise * 0.6)),
                factor=0.5,
                random_state=random_state,
            )
            df = pd.DataFrame(X, columns=["x1", "x2"])
            df["true_cluster_ref"] = y
            warnings.append("Note: 'true_cluster_ref' is provided only for visual reference, not for unsupervised training.")
            return LoadedDataset(
                name="Make Circles",
                category="Clustering",
                description="Two concentric circles illustrating non-linear cluster geometry.",
                df=df,
                source="builtin",
                warnings=warnings,
                suggested_target=None,
                has_ground_truth=False,
            ), []

        if dataset_id == "sample_customers":
            if not SAMPLE_CSV_PATH.exists():
                return None, [f"Sample dataset file not found at '{SAMPLE_CSV_PATH}'."]
            raw_bytes = SAMPLE_CSV_PATH.read_bytes()
            ds, errs = parse_uploaded_csv(raw_bytes, filename="sample_customers.csv")
            if ds is not None:
                ds.source = "sample"
                ds.category = "Sample Real-World"
                ds.description = (
                    "Mixed-type customer dataset containing numerical, categorical, boolean, datetime, "
                    "missing values, a constant column, a duplicate row, and an identifier column."
                )
            return ds, errs

        return None, [f"Unknown dataset identifier: '{dataset_id}'."]
    except Exception as exc:
        return None, [f"Error loading dataset '{dataset_id}': {exc}"]
