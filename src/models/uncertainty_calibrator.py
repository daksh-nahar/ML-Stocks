import numpy as np
import pandas as pd
import logging
from dataclasses import dataclass
from typing import Optional
from scipy.special import expit  # sigmoid function

logger = logging.getLogger(__name__)

@dataclass
class UnifiedUncertaintySignal:
    """
    Merged uncertainty signal from all uncertainty sources.
    This is the single object passed to kelly_sizer.py.
    """
    ticker: str

    # From conformal predictor
    point_prediction: float
    conformal_lower_90: float
    conformal_upper_90: float
    is_high_confidence: bool
    confidence_tier: str
    lower_bound_positive: bool

    # From quantile regressor
    q10: float
    q25: float
    q50: float
    q75: float
    q90: float
    upside_potential: float
    downside_risk: float
    quantile_risk_reward: float
    return_skewness: float

    # Calibrated win probability (from Platt scaling)
    win_probability_calibrated: float

    # Combined uncertainty score [0, 1]
    # 0 = maximum uncertainty, 1 = maximum confidence
    uncertainty_score: float

    # Final trading signals
    signal_direction: str          # 'long', 'short', 'neutral'
    trade_approved_by_uncertainty: bool
    position_size_multiplier: float  # [0.0, 1.25] multiplier for Kelly


class UncertaintyCalibrator:
    """
    Synthesize all uncertainty signals into actionable
    position-sizing guidance.
    """

    def __init__(self):
        self.platt_A: float = -1.0
        self.platt_B: float = 0.0
        self.is_calibrated: bool = False

    def fit_platt_scaling(
        self,
        raw_scores: np.ndarray,
        true_labels: np.ndarray
    ) -> dict:
        """Fit Platt scaling parameters on calibration data."""
        from scipy.optimize import minimize
        from sklearn.metrics import log_loss

        n_pos = np.sum(true_labels == 1)
        n_neg = np.sum(true_labels == 0)

        t_pos = (n_pos + 1) / (n_pos + 2)
        t_neg = 1.0 / (n_neg + 2)
        soft_labels = np.where(true_labels == 1, t_pos, t_neg)

        def neg_log_likelihood(params):
            A, B = params
            probs = expit(A * raw_scores + B)
            probs = np.clip(probs, 1e-7, 1 - 1e-7)
            return -np.mean(
                soft_labels * np.log(probs) +
                (1 - soft_labels) * np.log(1 - probs)
            )

        result = minimize(
            neg_log_likelihood,
            x0=[-1.0, 0.0],
            method='Nelder-Mead'
        )

        self.platt_A = float(result.x[0])
        self.platt_B = float(result.x[1])
        self.is_calibrated = True

        calibrated_probs = expit(
            self.platt_A * raw_scores + self.platt_B
        )
        achieved_logloss = log_loss(true_labels, calibrated_probs)

        logger.info(
            f"Platt scaling fitted: A={self.platt_A:.4f}, "
            f"B={self.platt_B:.4f}, "
            f"log_loss={achieved_logloss:.4f}"
        )

        return {
            "platt_A": self.platt_A,
            "platt_B": self.platt_B,
            "log_loss": achieved_logloss
        }

    def calibrate_win_probability(
        self,
        raw_score: float
    ) -> float:
        """Convert raw model score to calibrated win probability."""
        if not self.is_calibrated:
            logger.warning(
                "Platt scaling not fitted. "
                "Using default 50% win probability."
            )
            return 0.50

        prob = float(expit(self.platt_A * raw_score + self.platt_B))
        return max(0.30, min(0.75, prob))

    def compute_uncertainty_score(
        self,
        conformal_pred: "ConformalPrediction",
        quantile_pred: "QuantilePrediction"
    ) -> float:
        """Compute unified uncertainty score [0, 1]."""
        # Component 1: conformal width
        med = max(conformal_pred.interval_width_90 /
                  max(conformal_pred.interval_width_percentile, 0.01), 0.01)
        ratio = conformal_pred.interval_width_90 / max(med, 1e-6)
        width_score = max(0.0, 1.0 - min(1.0, ratio / 3.0))

        # Component 2: quantile risk reward
        rr_score = min(1.0, quantile_pred.risk_reward_quantile / 3.0)

        # Component 3: direction consistency
        conf_dir = np.sign(conformal_pred.point_prediction)
        q_dir    = np.sign(quantile_pred.q50)
        if conf_dir == 0 or q_dir == 0:
            consistency = 0.5
        elif conf_dir == q_dir:
            consistency = 1.0
        else:
            consistency = 0.0

        uncertainty_score = (
            0.40 * width_score +
            0.30 * rr_score +
            0.30 * consistency
        )

        return float(np.clip(uncertainty_score, 0.0, 1.0))

    def compute_position_size_multiplier(
        self,
        uncertainty_score: float,
        conformal_pred: "ConformalPrediction",
        quantile_pred: "QuantilePrediction"
    ) -> float:
        """Translate uncertainty score into Kelly size multiplier."""
        if uncertainty_score >= 0.80 and conformal_pred.lower_bound_positive:
            base = 1.25
        elif uncertainty_score >= 0.70:
            base = 1.00
        elif uncertainty_score >= 0.50:
            base = 0.75
        elif uncertainty_score >= 0.30:
            base = 0.50
        elif uncertainty_score >= 0.10:
            base = 0.25
        else:
            return 0.0

        tail_adj = 0.80 if quantile_pred.q10 < -0.05 else 1.00

        if quantile_pred.skewness_estimate > 0.01:
            skew_adj = 1.10
        elif quantile_pred.skewness_estimate < -0.01:
            skew_adj = 0.90
        else:
            skew_adj = 1.00

        multiplier = base * tail_adj * skew_adj
        return float(np.clip(multiplier, 0.0, 1.25))

    def synthesize(
        self,
        conformal_pred: "ConformalPrediction",
        quantile_pred: "QuantilePrediction",
        raw_model_score: float
    ) -> UnifiedUncertaintySignal:
        """MASTER SYNTHESIS FUNCTION."""
        win_prob = self.calibrate_win_probability(raw_model_score)
        uncertainty_score = self.compute_uncertainty_score(
            conformal_pred, quantile_pred
        )
        size_multiplier = self.compute_position_size_multiplier(
            uncertainty_score, conformal_pred, quantile_pred
        )

        conf_dir = conformal_pred.signal_direction
        q_dir = (
            'long'  if quantile_pred.q50 > 0.005 else
            'short' if quantile_pred.q50 < -0.005 else
            'neutral'
        )

        if conf_dir == q_dir:
            final_direction = conf_dir
        elif uncertainty_score >= 0.85:
            final_direction = conf_dir
        else:
            final_direction = 'neutral'

        trade_approved = (
            size_multiplier > 0.0 and
            final_direction != 'neutral'
        )

        return UnifiedUncertaintySignal(
            ticker=conformal_pred.ticker,
            point_prediction=conformal_pred.point_prediction,
            conformal_lower_90=conformal_pred.lower_bound_90,
            conformal_upper_90=conformal_pred.upper_bound_90,
            is_high_confidence=conformal_pred.is_high_confidence,
            confidence_tier=conformal_pred.confidence_tier,
            lower_bound_positive=conformal_pred.lower_bound_positive,
            q10=quantile_pred.q10,
            q25=quantile_pred.q25,
            q50=quantile_pred.q50,
            q75=quantile_pred.q75,
            q90=quantile_pred.q90,
            upside_potential=quantile_pred.upside_potential,
            downside_risk=quantile_pred.downside_risk,
            quantile_risk_reward=quantile_pred.risk_reward_quantile,
            return_skewness=quantile_pred.skewness_estimate,
            win_probability_calibrated=win_prob,
            uncertainty_score=uncertainty_score,
            signal_direction=final_direction,
            trade_approved_by_uncertainty=trade_approved,
            position_size_multiplier=size_multiplier
        )
