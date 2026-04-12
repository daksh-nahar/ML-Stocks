import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import pickle
import json
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Union, Optional, Protocol
from datetime import datetime
from scipy import stats

from mapie.regression import MapieRegressor
from mapie.metrics import regression_coverage_score

logger = logging.getLogger(__name__)

# Confidence levels for prediction intervals
ALPHA_90 = 0.10   # 90% coverage interval
ALPHA_80 = 0.20   # 80% coverage interval
ALPHA_95 = 0.05   # 95% coverage interval

# Interval width thresholds for confidence classification
# Computed as multiples of median historical interval width
HIGH_CONFIDENCE_WIDTH_MULTIPLIER = 1.5
LOW_CONFIDENCE_WIDTH_MULTIPLIER  = 2.5

# Calibration set size
CALIBRATION_SET_DAYS = 252  # 1 year of trading days

# Model persistence paths
CONFORMAL_MODEL_DIR = Path("models/conformal/")
CALIBRATION_SCORES_PATH = CONFORMAL_MODEL_DIR / "calibration_scores.npy"
INTERVAL_HISTORY_PATH   = CONFORMAL_MODEL_DIR / "interval_history.json"


@dataclass
class ConformalPrediction:
    """
    Complete prediction output from conformal predictor.
    Contains point estimate plus statistically guaranteed
    prediction interval with full metadata.
    """
    ticker: str
    prediction_date: str

    # Point estimate from base model
    point_prediction: float

    # 90% Prediction interval (primary)
    lower_bound_90: float
    upper_bound_90: float
    interval_width_90: float

    # 80% Prediction interval (tighter, higher bar)
    lower_bound_80: float
    upper_bound_80: float
    interval_width_80: float

    # 95% Prediction interval (wider safety net)
    lower_bound_95: float
    upper_bound_95: float
    interval_width_95: float

    # Confidence classification
    is_high_confidence: bool
    is_low_confidence: bool
    confidence_tier: str        # 'high', 'medium', 'low', 'very_low'
    interval_width_percentile: float  # where this width ranks historically

    # Signal strength metrics
    signal_direction: str       # 'long', 'short', 'neutral'
    signal_strength: float      # [0, 1] normalized signal magnitude
    lower_bound_positive: bool  # True if even lower bound > 0

    # Calibration metadata
    calibration_sample_size: int
    coverage_achieved: float    # empirical coverage on calibration set
    model_version: str


@dataclass
class CalibrationResult:
    """
    Output from model calibration process.
    Validates that conformal intervals achieve stated coverage.
    """
    model_name: str
    calibration_date: str
    n_calibration_samples: int

    # Coverage validation per alpha level
    coverage_90: float    # should be >= 0.90
    coverage_80: float    # should be >= 0.80
    coverage_95: float    # should be >= 0.95

    # Interval efficiency metrics
    median_width_90: float
    std_width_90: float
    width_percentiles: dict   # {10, 25, 50, 75, 90, 95}

    # Nonconformity scores (stored for live inference)
    nonconformity_scores: np.ndarray

    # Validation flags
    calibration_valid: bool     # True if all coverages within 2% of target
    calibration_warning: str    # empty string if valid


class ConformalPredictor:
    """
    Split Conformal Predictor for regression.
    """

    def __init__(
        self,
        base_model: Union[lgb.Booster, xgb.Booster, 'sklearn.base.BaseEstimator'],
        model_name: str = "lgbm",
        model_version: str = "v001"
    ):
        """
        Initialize conformal predictor with trained base model.
        """
        self.base_model = base_model
        self.model_name = model_name
        self.model_version = model_version
        self.mapie_regressor: Optional[MapieRegressor] = None
        self.calibration_result: Optional[CalibrationResult] = None
        self.nonconformity_scores: Optional[np.ndarray] = None
        self.interval_history: list[float] = []
        self.median_interval_width_90: float = 0.02

        CONFORMAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    def _model_predict(self, X: np.ndarray) -> np.ndarray:
        """Unified prediction interface."""
        if isinstance(self.base_model, lgb.Booster):
            return self.base_model.predict(X)
        elif isinstance(self.base_model, xgb.Booster):
            dmatrix = xgb.DMatrix(X)
            return self.base_model.predict(dmatrix)
        else:
            return self.base_model.predict(X)

    def calibrate(
        self,
        X_calibration: np.ndarray,
        y_calibration: np.ndarray
    ) -> CalibrationResult:
        """Calibrate conformal predictor on held-out calibration set."""
        logger.info(
            f"Calibrating conformal predictor on "
            f"{len(y_calibration)} samples..."
        )
        
        # Initialize MapieRegressor
        class _Wrapper:
            def __init__(self, predictor):
                self.predictor = predictor
            def predict(self, X):
                return self.predictor(X)
            def fit(self, X, y):
                return self
                
        self.mapie_regressor = MapieRegressor(
            estimator=_Wrapper(self._model_predict),
            cv="prefit",
            method="plus"
        )
        self.mapie_regressor.fit(X_calibration, y_calibration)

        cal_predictions = self._model_predict(X_calibration)

        nonconformity_scores = np.abs(y_calibration - cal_predictions)
        self.nonconformity_scores = np.sort(nonconformity_scores)

        n_cal = len(nonconformity_scores)

        def get_quantile(scores: np.ndarray, alpha: float) -> float:
            n = len(scores)
            level = np.ceil((n + 1) * (1 - alpha)) / n
            level = min(level, 1.0)
            return float(np.quantile(scores, level))

        q_90 = get_quantile(self.nonconformity_scores, ALPHA_90)
        q_80 = get_quantile(self.nonconformity_scores, ALPHA_80)
        q_95 = get_quantile(self.nonconformity_scores, ALPHA_95)

        lower_90 = cal_predictions - q_90
        upper_90 = cal_predictions + q_90
        lower_80 = cal_predictions - q_80
        upper_80 = cal_predictions + q_80
        lower_95 = cal_predictions - q_95
        upper_95 = cal_predictions + q_95

        cov_90 = float(np.mean((y_calibration >= lower_90) & (y_calibration <= upper_90)))
        cov_80 = float(np.mean((y_calibration >= lower_80) & (y_calibration <= upper_80)))
        cov_95 = float(np.mean((y_calibration >= lower_95) & (y_calibration <= upper_95)))

        widths_90 = upper_90 - lower_90
        self.median_interval_width_90 = float(np.median(widths_90))
        self.interval_history = widths_90.tolist()

        width_percentiles = {
            str(p): float(np.percentile(widths_90, p))
            for p in [10, 25, 50, 75, 90, 95]
        }

        calibration_valid = all([
            cov_90 >= (1 - ALPHA_90) - 0.02,
            cov_80 >= (1 - ALPHA_80) - 0.02,
            cov_95 >= (1 - ALPHA_95) - 0.02,
        ])

        warning = ""
        if not calibration_valid:
            warning = (
                f"Coverage below target: "
                f"90%->{cov_90:.3f}, "
                f"80%->{cov_80:.3f}, "
                f"95%->{cov_95:.3f}."
            )
            logger.warning(warning)
        else:
            logger.info(
                f"Calibration valid. Coverage: "
                f"90%->{cov_90:.3f}, "
                f"80%->{cov_80:.3f}, "
                f"95%->{cov_95:.3f}"
            )

        result = CalibrationResult(
            model_name=self.model_name,
            calibration_date=datetime.now().isoformat(),
            n_calibration_samples=n_cal,
            coverage_90=cov_90,
            coverage_80=cov_80,
            coverage_95=cov_95,
            median_width_90=self.median_interval_width_90,
            std_width_90=float(np.std(widths_90)),
            width_percentiles=width_percentiles,
            nonconformity_scores=self.nonconformity_scores,
            calibration_valid=calibration_valid,
            calibration_warning=warning
        )

        self.calibration_result = result
        self._save_calibration(result)

        return result

    def predict(
        self,
        X: np.ndarray,
        ticker: str = "",
        prediction_date: str = ""
    ) -> ConformalPrediction:
        """Generate point prediction with conformal interval."""
        if self.nonconformity_scores is None:
            raise RuntimeError("Conformal predictor not calibrated. Call calibrate() before predict().")

        n_cal = len(self.nonconformity_scores)
        point_pred = float(self._model_predict(X.reshape(1, -1))[0])

        def get_q(alpha: float) -> float:
            level = min(np.ceil((n_cal + 1) * (1 - alpha)) / n_cal, 1.0)
            return float(np.quantile(self.nonconformity_scores, level))

        q_90 = get_q(ALPHA_90)
        q_80 = get_q(ALPHA_80)
        q_95 = get_q(ALPHA_95)

        lower_90 = point_pred - q_90
        upper_90 = point_pred + q_90
        width_90  = upper_90 - lower_90

        lower_80 = point_pred - q_80
        upper_80 = point_pred + q_80

        lower_95 = point_pred - q_95
        upper_95 = point_pred + q_95

        med = max(self.median_interval_width_90, 1e-6)
        ratio = width_90 / med

        if ratio < 0.8:
            confidence_tier = 'high'
            is_high_confidence = True
            is_low_confidence  = False
        elif ratio < HIGH_CONFIDENCE_WIDTH_MULTIPLIER:
            confidence_tier = 'medium'
            is_high_confidence = True
            is_low_confidence  = False
        elif ratio < LOW_CONFIDENCE_WIDTH_MULTIPLIER:
            confidence_tier = 'low'
            is_high_confidence = False
            is_low_confidence  = True
        else:
            confidence_tier = 'very_low'
            is_high_confidence = False
            is_low_confidence  = True

        if self.interval_history:
            width_pctile = float(np.mean(np.array(self.interval_history) <= width_90))
        else:
            width_pctile = 0.5

        if point_pred > 0.005:
            signal_direction = 'long'
        elif point_pred < -0.005:
            signal_direction = 'short'
        else:
            signal_direction = 'neutral'

        if self.calibration_result is not None:
            signal_strength = float(min(1.0, abs(point_pred) / max(med * 0.5, 1e-6)))
        else:
            signal_strength = 0.5

        lower_bound_positive = (lower_90 > 0.0)

        self.interval_history.append(width_90)
        if len(self.interval_history) > 1000:
            self.interval_history = self.interval_history[-1000:]

        return ConformalPrediction(
            ticker=ticker,
            prediction_date=prediction_date or datetime.now().strftime("%Y-%m-%d"),
            point_prediction=point_pred,
            lower_bound_90=lower_90,
            upper_bound_90=upper_90,
            interval_width_90=width_90,
            lower_bound_80=lower_80,
            upper_bound_80=upper_80,
            interval_width_80=upper_80 - lower_80,
            lower_bound_95=lower_95,
            upper_bound_95=upper_95,
            interval_width_95=upper_95 - lower_95,
            is_high_confidence=is_high_confidence,
            is_low_confidence=is_low_confidence,
            confidence_tier=confidence_tier,
            interval_width_percentile=width_pctile,
            signal_direction=signal_direction,
            signal_strength=signal_strength,
            lower_bound_positive=lower_bound_positive,
            calibration_sample_size=n_cal,
            coverage_achieved=getattr(self.calibration_result, 'coverage_90', 0.0),
            model_version=self.model_version
        )

    def predict_batch(
        self,
        X_batch: np.ndarray,
        tickers: list[str],
        prediction_date: str = ""
    ) -> list[ConformalPrediction]:
        """Batch prediction for multiple tickers."""
        if self.nonconformity_scores is None:
            raise RuntimeError("Must call calibrate() first.")

        n_cal = len(self.nonconformity_scores)
        point_preds = self._model_predict(X_batch)

        def get_q(alpha: float) -> float:
            level = min(np.ceil((n_cal + 1) * (1 - alpha)) / n_cal, 1.0)
            return float(np.quantile(self.nonconformity_scores, level))

        q_90 = get_q(ALPHA_90)
        q_80 = get_q(ALPHA_80)
        q_95 = get_q(ALPHA_95)

        med = max(self.median_interval_width_90, 1e-6)
        results = []

        for i, (ticker, pred) in enumerate(zip(tickers, point_preds)):
            pred = float(pred)
            width_90 = 2 * q_90
            ratio = width_90 / med

            if ratio < 0.8:
                tier = 'high'
                high_conf = True
                low_conf = False
            elif ratio < HIGH_CONFIDENCE_WIDTH_MULTIPLIER:
                tier = 'medium'
                high_conf = True
                low_conf = False
            elif ratio < LOW_CONFIDENCE_WIDTH_MULTIPLIER:
                tier = 'low'
                high_conf = False
                low_conf = True
            else:
                tier = 'very_low'
                high_conf = False
                low_conf = True

            direction = 'long' if pred > 0.005 else 'short' if pred < -0.005 else 'neutral'
            strength = float(min(1.0, abs(pred) / (med * 0.5 + 1e-6)))
            lower_90 = pred - q_90

            results.append(ConformalPrediction(
                ticker=ticker,
                prediction_date=prediction_date or datetime.now().strftime("%Y-%m-%d"),
                point_prediction=pred,
                lower_bound_90=lower_90,
                upper_bound_90=pred + q_90,
                interval_width_90=width_90,
                lower_bound_80=pred - q_80,
                upper_bound_80=pred + q_80,
                interval_width_80=2 * q_80,
                lower_bound_95=pred - q_95,
                upper_bound_95=pred + q_95,
                interval_width_95=2 * q_95,
                is_high_confidence=high_conf,
                is_low_confidence=low_conf,
                confidence_tier=tier,
                interval_width_percentile=0.5,
                signal_direction=direction,
                signal_strength=strength,
                lower_bound_positive=(lower_90 > 0.0),
                calibration_sample_size=n_cal,
                coverage_achieved=getattr(self.calibration_result, 'coverage_90', 0.0),
                model_version=self.model_version
            ))

        results.sort(key=lambda r: r.signal_strength, reverse=True)
        return results

    def _save_calibration(self, result: CalibrationResult) -> None:
        """Persist calibration scores and metadata to disk."""
        import os
        CONFORMAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

        scores_path = CONFORMAL_MODEL_DIR / f"calibration_scores_{self.model_name}.npy"
        tmp_scores = scores_path.with_suffix('.tmp')
        np.save(str(tmp_scores), result.nonconformity_scores)
        os.replace(tmp_scores, scores_path)

        meta = {
            "model_name": result.model_name,
            "calibration_date": result.calibration_date,
            "n_calibration_samples": result.n_calibration_samples,
            "coverage_90": result.coverage_90,
            "coverage_80": result.coverage_80,
            "coverage_95": result.coverage_95,
            "median_width_90": result.median_width_90,
            "std_width_90": result.std_width_90,
            "width_percentiles": result.width_percentiles,
            "calibration_valid": result.calibration_valid,
            "calibration_warning": result.calibration_warning,
        }
        meta_path = CONFORMAL_MODEL_DIR / f"calibration_metadata_{self.model_name}.json"
        tmp_meta = meta_path.with_suffix('.tmp')
        with open(tmp_meta, "w") as f:
            json.dump(meta, f, indent=2)
        os.replace(tmp_meta, meta_path)

        history_path = CONFORMAL_MODEL_DIR / f"interval_history_{self.model_name}.json"
        tmp_hist = history_path.with_suffix('.tmp')
        with open(tmp_hist, "w") as f:
            json.dump(self.interval_history, f)
        os.replace(tmp_hist, history_path)

    def load_calibration(self) -> bool:
        """Load persisted calibration from disk."""
        scores_path = CONFORMAL_MODEL_DIR / f"calibration_scores_{self.model_name}.npy"
        meta_path = CONFORMAL_MODEL_DIR / f"calibration_metadata_{self.model_name}.json"
        history_path = CONFORMAL_MODEL_DIR / f"interval_history_{self.model_name}.json"

        if not scores_path.exists() or not meta_path.exists():
            return False

        self.nonconformity_scores = np.load(str(scores_path))

        with open(meta_path) as f:
            meta = json.load(f)

        self.median_interval_width_90 = meta["median_width_90"]

        self.calibration_result = CalibrationResult(
            model_name=meta["model_name"],
            calibration_date=meta["calibration_date"],
            n_calibration_samples=meta["n_calibration_samples"],
            coverage_90=meta["coverage_90"],
            coverage_80=meta["coverage_80"],
            coverage_95=meta["coverage_95"],
            median_width_90=meta["median_width_90"],
            std_width_90=meta["std_width_90"],
            width_percentiles=meta["width_percentiles"],
            nonconformity_scores=self.nonconformity_scores,
            calibration_valid=meta["calibration_valid"],
            calibration_warning=meta["calibration_warning"]
        )

        if history_path.exists():
            with open(history_path) as f:
                self.interval_history = json.load(f)

        return True

    def save(self) -> None:
        """Save complete conformal predictor state to disk."""
        import os
        self._save_calibration(self.calibration_result)
        predictor_path = CONFORMAL_MODEL_DIR / f"conformal_{self.model_name}.pkl"
        tmp_path = predictor_path.with_suffix('.tmp')
        with open(tmp_path, "wb") as f:
            pickle.dump(self, f)
        os.replace(tmp_path, predictor_path)

    @classmethod
    def load(
        cls,
        model_name: str,
        base_model: Union[lgb.Booster, xgb.Booster]
    ) -> "ConformalPredictor":
        """Load persisted conformal predictor from disk."""
        predictor = cls(base_model=base_model, model_name=model_name)
        success = predictor.load_calibration()
        if not success:
            raise FileNotFoundError(f"No calibration found for {model_name}.")
        return predictor
