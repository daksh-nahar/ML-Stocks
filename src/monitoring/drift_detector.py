"""
Drift Detector - monitors for feature and prediction distribution shifts.

Compares a reference distribution (training data) against live (today's) data
and flags when any feature or the model's mean prediction probability has
drifted beyond acceptable thresholds.
"""
from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

# How many standard deviations of shift triggers a feature drift warning
FEATURE_DRIFT_SIGMA = 3.0

# If mean predicted probability shifts by more than this fraction, flag drift
PREDICTION_DRIFT_THRESHOLD = 0.15


def check_feature_drift(
    df_ref: pd.DataFrame,
    df_live: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[bool, Dict[str, float]]:
    """
    Compare feature distributions between reference and live slices.

    Args:
        df_ref: Historical (training-time) feature DataFrame
        df_live: Latest-date feature DataFrame
        feature_cols: Features to check

    Returns:
        (is_drifted, drift_report)
        drift_report maps feature_name → z-score of mean shift
    """
    drift_report: Dict[str, float] = {}
    any_drift = False

    for col in feature_cols:
        if col not in df_ref.columns or col not in df_live.columns:
            continue

        ref_vals = df_ref[col].dropna()
        live_vals = df_live[col].dropna()

        if ref_vals.empty or live_vals.empty:
            continue

        ref_mean = ref_vals.mean()
        ref_std = ref_vals.std()

        if ref_std == 0 or np.isnan(ref_std):
            continue

        live_mean = live_vals.mean()
        z_score = abs(live_mean - ref_mean) / ref_std

        drift_report[col] = round(z_score, 3)
        if z_score > FEATURE_DRIFT_SIGMA:
            any_drift = True
            logger.warning(
                f"DRIFT DETECTED - {col}: z-score={z_score:.2f} "
                f"(ref_mean={ref_mean:.4f}, live_mean={live_mean:.4f})"
            )

    return any_drift, drift_report


def check_prediction_drift(
    ref_probs: np.ndarray,
    live_probs: np.ndarray,
) -> Tuple[bool, float]:
    """
    Check if the model's mean predicted probability has shifted.

    Args:
        ref_probs: Array of probabilities from a reference (recent lookback) period
        live_probs: Array of today's predicted probabilities

    Returns:
        (is_drifted, shift_magnitude)
    """
    if len(ref_probs) == 0 or len(live_probs) == 0:
        return False, 0.0

    ref_mean = float(np.mean(ref_probs))
    live_mean = float(np.mean(live_probs))
    shift = abs(live_mean - ref_mean)

    if shift > PREDICTION_DRIFT_THRESHOLD:
        logger.warning(
            f"PREDICTION DRIFT DETECTED - shift={shift:.3f} "
            f"(ref_mean={ref_mean:.3f}, live_mean={live_mean:.3f})"
        )
        return True, shift

    return False, shift


def run_drift_check(
    df_ref: pd.DataFrame,
    df_live: pd.DataFrame,
    feature_cols: List[str],
    ref_probs: np.ndarray | None = None,
    live_probs: np.ndarray | None = None,
) -> Dict:
    """
    Convenience wrapper: runs both feature and prediction drift checks.

    Returns:
        drift_summary dict with keys:
            feature_drift (bool), feature_report (dict),
            prediction_drift (bool), prediction_shift (float)
    """
    feat_drift, feat_report = check_feature_drift(df_ref, df_live, feature_cols)

    pred_drift = False
    pred_shift = 0.0
    if ref_probs is not None and live_probs is not None:
        pred_drift, pred_shift = check_prediction_drift(ref_probs, live_probs)

    drifted_features = [f for f, z in feat_report.items() if z > FEATURE_DRIFT_SIGMA]
    if drifted_features:
        logger.warning(f"Drifted features: {drifted_features}")

    return {
        "feature_drift": feat_drift,
        "feature_report": feat_report,
        "drifted_features": drifted_features,
        "prediction_drift": pred_drift,
        "prediction_shift": pred_shift,
        "any_drift": feat_drift or pred_drift,
    }
