"""Safe session-state Experiment History manager (Phase 7)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, MutableMapping, Optional

import pandas as pd


@dataclass
class ExperimentRecord:
    """Immutable record of one completed real ML experiment."""

    experiment_id: str
    timestamp: str
    task: str  # "classification" | "regression" | "clustering" | "ensemble"
    dataset_name: str
    algorithm: str
    n_features: int
    features: List[str]
    hyperparameters: Dict[str, Any]
    metrics: Dict[str, float]
    primary_metric: str
    primary_score: Optional[float]
    train_time_ms: float
    notes: str = ""

    def to_flat_dict(self) -> Dict[str, Any]:
        row: Dict[str, Any] = {
            "Experiment ID": self.experiment_id,
            "Timestamp": self.timestamp,
            "Task": self.task.title(),
            "Dataset": self.dataset_name,
            "Algorithm": self.algorithm,
            "Features": self.n_features,
            "Primary Metric": self.primary_metric,
            "Primary Score": round(self.primary_score, 4) if self.primary_score is not None else None,
            "Train Time (ms)": round(self.train_time_ms, 2),
        }
        for k, v in self.metrics.items():
            row[k] = round(float(v), 4) if v is not None else None
        row["Hyperparameters"] = str(self.hyperparameters)
        if self.notes:
            row["Notes"] = self.notes
        return row


def log_experiment(
    store: MutableMapping[str, Any],
    task: str,
    dataset_name: str,
    algorithm: str,
    features: List[str],
    hyperparameters: Dict[str, Any],
    metrics: Dict[str, float],
    primary_metric: str,
    primary_score: Optional[float],
    train_time_ms: float,
    notes: str = "",
) -> ExperimentRecord:
    """Append a real experiment record safely to session-state-like mapping."""
    existing: List[ExperimentRecord] = list(store.get("experiments", []))
    next_num = len(existing) + 1
    rec = ExperimentRecord(
        experiment_id=f"EXP-{next_num:03d}",
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        task=task,
        dataset_name=dataset_name,
        algorithm=algorithm,
        n_features=len(features),
        features=list(features),
        hyperparameters=dict(hyperparameters),
        metrics=dict(metrics),
        primary_metric=primary_metric,
        primary_score=float(primary_score) if primary_score is not None else None,
        train_time_ms=float(train_time_ms),
        notes=notes,
    )
    existing.append(rec)
    # Cap at 200 records in session memory
    store["experiments"] = existing[-200:]
    return rec


def experiments_to_dataframe(experiments: List[Any]) -> pd.DataFrame:
    """Convert stored ExperimentRecord items into a clean DataFrame for display/CSV export."""
    if not experiments:
        return pd.DataFrame()
    rows = []
    for item in experiments:
        if isinstance(item, ExperimentRecord):
            rows.append(item.to_flat_dict())
        elif isinstance(item, dict):
            rows.append(item)
    return pd.DataFrame(rows)


def export_experiments_csv_bytes(experiments: List[Any]) -> bytes:
    """Serialize experiment history table into UTF-8 CSV bytes."""
    df = experiments_to_dataframe(experiments)
    return df.to_csv(index=False).encode("utf-8")
