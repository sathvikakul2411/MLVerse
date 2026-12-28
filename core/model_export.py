"""Model Export utilities (Phase 8) using joblib for full Pipelines & metadata.

Guarantees:
- Exports real fitted Scikit-learn Pipeline objects (preprocessing + estimator).
- Never fabricates or exports untrained/unavailable models.
- Includes explicit metadata (library versions, features, metrics, timestamp).
"""

from __future__ import annotations

import io
import json
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd
import sklearn


SECURITY_WARNING = (
    "Security Warning: Pickle and Joblib files can execute arbitrary code when loaded. "
    "NEVER load a `.joblib` or `.pkl` file received from an untrusted or unverified source. "
    "Only deserialize models that you trained and saved yourself in a trusted environment."
)


def serialize_pipeline_joblib(pipeline: Any) -> bytes:
    """Serialize a fitted Scikit-learn Pipeline or estimator to joblib bytes."""
    if pipeline is None:
        raise ValueError("No trained model pipeline is available to export.")
    buf = io.BytesIO()
    joblib.dump(pipeline, buf)
    buf.seek(0)
    return buf.getvalue()


def build_export_metadata(
    task: str,
    algorithm: str,
    dataset_name: str,
    target_col: Optional[str],
    features: List[str],
    hyperparameters: Dict[str, Any],
    metrics: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Create a JSON-serializable metadata dictionary describing an exported model."""
    meta: Dict[str, Any] = {
        "platform": "MLVerse (ML Playground)",
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "task": task,
        "algorithm": algorithm,
        "dataset": dataset_name,
        "target_column": target_col,
        "input_features": list(features),
        "hyperparameters": _json_safe(hyperparameters),
        "metrics": _json_safe(metrics),
        "environment": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "security_note": "Only load joblib files from trusted sources.",
    }
    if extra:
        meta.update(_json_safe(extra))
    return meta


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


def metadata_to_json_bytes(metadata: Dict[str, Any]) -> bytes:
    """Serialize metadata dictionary to pretty-printed UTF-8 JSON bytes."""
    return json.dumps(metadata, indent=2).encode("utf-8")


def predictions_to_csv_bytes(pred_df: pd.DataFrame) -> bytes:
    """Serialize prediction or cluster-assignment DataFrame to CSV bytes."""
    if pred_df is None or pred_df.empty:
        raise ValueError("No predictions are available to export.")
    return pred_df.to_csv(index=True).encode("utf-8")


def generate_reload_snippet(filename: str, features: List[str], task: str) -> str:
    """Generate accurate Python snippet demonstrating safe reload and inference."""
    feat_preview = ", ".join(f'"{f}"' for f in features[:5])
    if len(features) > 5:
        feat_preview += ", ..."
    return (
        "import joblib\n"
        "import pandas as pd\n\n"
        "# SECURITY: Only load .joblib files from trusted sources!\n"
        f'pipeline = joblib.load("{filename}")\n\n'
        f"# Provide raw DataFrame with original input columns: [{feat_preview}]\n"
        "# Preprocessing (imputation, encoding, scaling) runs automatically inside the pipeline.\n"
        'new_data = pd.read_csv("new_samples.csv")\n'
        f"predictions = pipeline.predict(new_data[{features!r}])\n"
        'print("Predictions:", predictions[:5])\n'
        + (
            '\n# Optional class probabilities (if supported by estimator):\n'
            'if hasattr(pipeline, "predict_proba"):\n'
            f'    probs = pipeline.predict_proba(new_data[{features!r}])\n'
            '    print("Probabilities shape:", probs.shape)\n'
            if task == "classification"
            else ""
        )
    )
