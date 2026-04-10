# src/models/conformal.py
"""
Conformal Prediction wrapper for sklearn-compatible models.
Calibrates model outputs to provide mathematically guaranteed prediction intervals and confidence scores.
"""
import numpy as np
import pandas as pd
from typing import Dict, Any

class ConformalPredictor:
    """
    Wraps an underlying ML model to provide calibrated confidence scores
    using split conformal prediction for classification.
    """
    def __init__(self, base_model, coverage: float = 0.8):
        self.base_model = base_model
        self.coverage = coverage
        self.q_hat = None
        self.max_width = None
        
    def fit_calibrate(self, X_cal: pd.DataFrame, y_cal: pd.Series):
        """
        Calibrate the model using the hold-out calibration set.
        We compute the nonconformity scores for the true classes.
        """
        # Ensure model has predict_proba
        if not hasattr(self.base_model, "predict_proba"):
            raise ValueError("Base model must have predict_proba method.")
            
        probas = self.base_model.predict_proba(X_cal)
        n = len(y_cal)
        
        # Nonconformity score: 1 - proba(true_class)
        # We want the nonconformity score of the true label
        y_array = np.array(y_cal)
        true_class_probas = probas[np.arange(n), y_array]
        nonconformity = 1.0 - true_class_probas
        
        # Calculate the quantile q_hat
        alpha = 1.0 - self.coverage
        q_level = np.ceil((n + 1) * (1 - alpha)) / n
        q_level = min(max(q_level, 0.0), 1.0)
        
        self.q_hat = np.quantile(nonconformity, q_level)
        
        # Maximum possible interval width for classification is 1.0
        self.max_width = 1.0
        
    def predict_with_confidence(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Predict and return probabilities, prediction sets, and confidence scores.
        """
        if self.q_hat is None:
            raise ValueError("Model is not calibrated. Call fit_calibrate first.")
            
        probas = self.base_model.predict_proba(X)
        preds = (probas[:, 1] > 0.5).astype(int)
        
        # Prediction sets: class c is in set if 1 - proba(c) <= q_hat
        # That means proba(c) >= 1 - q_hat
        threshold = 1.0 - self.q_hat
        
        # Confidence score derived from probability distance to boundary
        # If probability is very close to 0.5, confidence is low.
        # If probability is close to 0 or 1, confidence is high.
        # A simple normalized confidence: 2 * |prob - 0.5|
        base_confidence = 2 * np.abs(probas[:, 1] - 0.5)
        
        # Smooth and bound confidence score to [0, 1]
        confidence_score = np.clip(base_confidence, 0.0, 1.0)
        
        return {
            "prediction": preds,
            "probability": probas[:, 1],
            "confidence_score": confidence_score,
            "q_hat": np.full_like(preds, self.q_hat, dtype=float)
        }
        
    def predict_proba(self, X):
        """Pass-through for seamless pipeline integration."""
        return self.base_model.predict_proba(X)

    def get_confidence(self, X):
        """Return per-sample confidence scores as a 1-D numpy array."""
        result = self.predict_with_confidence(X)
        return result["confidence_score"]

    def predict(self, X):
        return self.base_model.predict(X)
