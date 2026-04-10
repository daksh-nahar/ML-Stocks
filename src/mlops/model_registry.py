# src/mlops/model_registry.py
"""
Local model registry for ML Stocks.
Tracks model versions, metadata, and promotion status (staging → production).
"""
import json
import shutil
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, List

from src.utils.config import MODELS_DIR

logger = logging.getLogger(__name__)

REGISTRY_DIR = MODELS_DIR / "registry"
REGISTRY_INDEX = REGISTRY_DIR / "index.json"


def _load_index() -> List[Dict]:
    """Load or initialise the registry index."""
    if REGISTRY_INDEX.exists():
        with open(REGISTRY_INDEX) as f:
            return json.load(f)
    return []


def _save_index(entries: List[Dict]):
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    with open(REGISTRY_INDEX, "w") as f:
        json.dump(entries, f, indent=2, default=str)


def register_model(
    model_name: str,
    source_path: str,
    metrics: Dict[str, float],
    params: Optional[Dict] = None,
    tags: Optional[Dict[str, str]] = None,
    stage: str = "staging",
) -> Dict:
    """
    Register a trained model artifact.

    Args:
        model_name: Logical name (e.g. 'lgbm_GLOBAL').
        source_path: Absolute path to the .joblib artifact.
        metrics: Performance metrics dict (auc, f1, sharpe, etc.).
        params: Hyperparameters dict.
        tags: Free-form metadata tags.
        stage: One of 'staging', 'production', 'archived'.

    Returns:
        Registry entry dict.
    """
    entries = _load_index()
    version = sum(1 for e in entries if e["model_name"] == model_name) + 1

    # Copy artifact into registry directory
    dest_dir = REGISTRY_DIR / model_name / f"v{version}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / Path(source_path).name
    shutil.copy2(source_path, dest_path)

    entry = {
        "model_name": model_name,
        "version": version,
        "stage": stage,
        "artifact_path": str(dest_path),
        "metrics": metrics,
        "params": params or {},
        "tags": tags or {},
        "registered_at": datetime.now().isoformat(),
    }
    entries.append(entry)
    _save_index(entries)

    logger.info(f"Registered {model_name} v{version} ({stage}) → {dest_path}")
    return entry


def promote_model(model_name: str, version: int, target_stage: str = "production"):
    """
    Promote a specific version to 'production' (and archive the current prod).
    """
    entries = _load_index()
    for e in entries:
        if e["model_name"] == model_name and e["stage"] == "production":
            e["stage"] = "archived"
    for e in entries:
        if e["model_name"] == model_name and e["version"] == version:
            e["stage"] = target_stage
    _save_index(entries)
    logger.info(f"Promoted {model_name} v{version} → {target_stage}")


def get_production_model(model_name: str) -> Optional[Dict]:
    """Return the current production entry for a model, or None."""
    entries = _load_index()
    for e in reversed(entries):
        if e["model_name"] == model_name and e["stage"] == "production":
            return e
    return None


def list_models(model_name: Optional[str] = None) -> List[Dict]:
    """List all registry entries, optionally filtered by model_name."""
    entries = _load_index()
    if model_name:
        return [e for e in entries if e["model_name"] == model_name]
    return entries
