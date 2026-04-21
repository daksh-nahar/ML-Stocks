# tests/test_conformal.py
"""Tests for ConformalPredictor wrapper."""
import pytest
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from src.models.conformal import ConformalPredictor


@pytest.fixture
def trained_conformal():
    """Create a fitted ConformalPredictor on synthetic data."""
    rng = np.random.default_rng(42)
    n = 500
    X = pd.DataFrame(rng.standard_normal((n, 5)), columns=[f"f{i}" for i in range(5)])
    y = pd.Series((X["f0"] + X["f1"] > 0).astype(int))

    # Split: train / calibration / test
    X_train, y_train = X.iloc[:300], y.iloc[:300]
    X_cal, y_cal = X.iloc[300:400], y.iloc[300:400]
    X_test = X.iloc[400:]

    base = GradientBoostingClassifier(n_estimators=50, random_state=42)
    base.fit(X_train, y_train)

    cp = ConformalPredictor(base, coverage=0.8)
    cp.fit_calibrate(X_cal, y_cal)

    return cp, X_test, y.iloc[400:]


class TestConformalPredictor:
    def test_calibration_sets_q_hat(self, trained_conformal):
        cp, _, _ = trained_conformal
        assert cp.q_hat is not None, "q_hat must be set after calibration"
        assert 0.0 <= cp.q_hat <= 1.0, "q_hat must be in [0, 1]"

    def test_predict_proba_passthrough(self, trained_conformal):
        cp, X_test, _ = trained_conformal
        probs = cp.predict_proba(X_test)
        assert probs.shape == (len(X_test), 2), "predict_proba must return (n, 2)"
        assert np.allclose(probs.sum(axis=1), 1.0), "Probabilities must sum to 1"

    def test_predict_passthrough(self, trained_conformal):
        cp, X_test, _ = trained_conformal
        preds = cp.predict(X_test)
        assert len(preds) == len(X_test)
        assert set(np.unique(preds)).issubset({0, 1})

    def test_predict_with_confidence_keys(self, trained_conformal):
        cp, X_test, _ = trained_conformal
        result = cp.predict_with_confidence(X_test)
        required_keys = {"prediction", "probability", "confidence_score", "q_hat"}
        assert required_keys.issubset(result.keys())

    def test_confidence_score_range(self, trained_conformal):
        cp, X_test, _ = trained_conformal
        result = cp.predict_with_confidence(X_test)
        cs = result["confidence_score"]
        assert np.all(cs >= 0.0) and np.all(cs <= 1.0), "Confidence must be in [0,1]"

    def test_uncalibrated_raises(self):
        base = GradientBoostingClassifier(n_estimators=10, random_state=0)
        X = pd.DataFrame(np.random.randn(50, 3), columns=["a", "b", "c"])
        y = pd.Series(np.random.randint(0, 2, 50))
        base.fit(X, y)

        cp = ConformalPredictor(base)
        with pytest.raises(ValueError, match="not calibrated"):
            cp.predict_with_confidence(X)
