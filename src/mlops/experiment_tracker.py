# src/mlops/experiment_tracker.py
"""
MLflow-based experiment tracking for ML Stocks.
Logs hyperparameters, metrics, artifacts, and model metadata for every training run.
"""
import logging
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

# Whether MLflow is available
_MLFLOW_AVAILABLE = False
try:
    import mlflow
    from mlflow.tracking import MlflowClient
    _MLFLOW_AVAILABLE = True
except ImportError:
    pass


class ExperimentTracker:
    """
    Unified experiment tracking interface.
    Uses MLflow when available, falls back to local JSON logs.
    """

    FALLBACK_DIR = Path("data/mlops_logs")

    def __init__(self, experiment_name: str = "ml_stocks"):
        self.experiment_name = experiment_name
        self._active_run = None

        if _MLFLOW_AVAILABLE:
            mlflow.set_experiment(experiment_name)
            logger.info(f"MLflow experiment set to '{experiment_name}'")
        else:
            logger.warning("MLflow not installed - using local JSON fallback.")
            self.FALLBACK_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Context manager interface
    # ------------------------------------------------------------------ #
    def start_run(self, run_name: str = None) -> "ExperimentTracker":
        """Begin a tracked run."""
        if _MLFLOW_AVAILABLE:
            self._active_run = mlflow.start_run(run_name=run_name)
        else:
            self._run_data = {
                "run_name": run_name or f"run_{datetime.now():%Y%m%d_%H%M%S}",
                "start_time": datetime.now().isoformat(),
                "params": {},
                "metrics": {},
                "artifacts": [],
                "tags": {},
            }
        return self

    def end_run(self):
        """Finish the current run."""
        if _MLFLOW_AVAILABLE and self._active_run:
            mlflow.end_run()
            self._active_run = None
        elif hasattr(self, "_run_data"):
            self._run_data["end_time"] = datetime.now().isoformat()
            self._save_fallback()

    def __enter__(self):
        return self.start_run()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_run()

    # ------------------------------------------------------------------ #
    # Logging helpers
    # ------------------------------------------------------------------ #
    def log_params(self, params: Dict[str, Any]):
        if _MLFLOW_AVAILABLE:
            mlflow.log_params(params)
        elif hasattr(self, "_run_data"):
            self._run_data["params"].update(params)

    def log_param(self, key: str, value: Any):
        self.log_params({key: value})

    def log_metrics(self, metrics: Dict[str, float], step: int = None):
        if _MLFLOW_AVAILABLE:
            mlflow.log_metrics(metrics, step=step)
        elif hasattr(self, "_run_data"):
            self._run_data["metrics"].update(metrics)

    def log_metric(self, key: str, value: float, step: int = None):
        self.log_metrics({key: value}, step=step)

    def log_artifact(self, local_path: str):
        if _MLFLOW_AVAILABLE:
            mlflow.log_artifact(local_path)
        elif hasattr(self, "_run_data"):
            self._run_data["artifacts"].append(str(local_path))

    def set_tag(self, key: str, value: str):
        if _MLFLOW_AVAILABLE:
            mlflow.set_tag(key, value)
        elif hasattr(self, "_run_data"):
            self._run_data["tags"][key] = value

    # ------------------------------------------------------------------ #
    # Convenience: log a full training result dict
    # ------------------------------------------------------------------ #
    def log_training_result(
        self,
        run_name: str,
        params: Dict[str, Any],
        metrics: Dict[str, float],
        model_path: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
    ):
        """One-shot helper to log an entire training run."""
        self.start_run(run_name=run_name)
        self.log_params(params)
        self.log_metrics(metrics)
        if model_path:
            self.log_artifact(model_path)
        if tags:
            for k, v in tags.items():
                self.set_tag(k, v)
        self.end_run()

    # ------------------------------------------------------------------ #
    # Fallback persistence
    # ------------------------------------------------------------------ #
    def _save_fallback(self):
        fname = self.FALLBACK_DIR / f"{self._run_data['run_name']}.json"
        with open(fname, "w") as f:
            json.dump(self._run_data, f, indent=2, default=str)
        logger.info(f"Run logged to {fname}")
