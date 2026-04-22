import pytest
import numpy as np
import lightgbm as lgb
from src.models.conformal_predictor import ConformalPredictor, ALPHA_90, ALPHA_80, ALPHA_95
from src.models.quantile_regressor import QuantileRegressorSuite
from src.models.uncertainty_calibrator import UncertaintyCalibrator
import os

@pytest.fixture
def synthetic_data():
    np.random.seed(42)
    n_samples = 1000
    n_features = 10
    X = np.random.randn(n_samples, n_features)
    w = np.random.randn(n_features)
    y = X @ w + np.random.randn(n_samples) * 0.5
    
    train_size = int(n_samples * 0.8)
    X_train, y_train = X[:train_size], y[:train_size]
    X_cal, y_cal = X[train_size:], y[train_size:]
    
    model = lgb.LGBMRegressor(n_estimators=50, max_depth=3, random_state=42)
    model.fit(X_train, y_train)
    
    return model, X_cal, y_cal, X_train, y_train

def test_calibration_coverage(synthetic_data):
    model, X_cal, y_cal, _, _ = synthetic_data
    predictor = ConformalPredictor(model, model_name="test_model")
    res = predictor.calibrate(X_cal, y_cal)
    
    assert res.coverage_90 >= 0.88
    assert res.coverage_95 >= 0.93
    assert res.coverage_80 >= 0.78
    assert res.calibration_valid

def test_prediction_interval_structure(synthetic_data):
    model, X_cal, y_cal, _, _ = synthetic_data
    predictor = ConformalPredictor(model, model_name="test_model")
    predictor.calibrate(X_cal, y_cal)
    
    res = predictor.predict(X_cal[0])
    
    assert res.lower_bound_90 < res.point_prediction
    assert res.upper_bound_90 > res.point_prediction
    assert res.lower_bound_80 > res.lower_bound_90
    assert res.upper_bound_80 < res.upper_bound_90
    assert res.interval_width_90 > 0

def test_high_confidence_classification(synthetic_data):
    model, X_cal, y_cal, _, _ = synthetic_data
    predictor = ConformalPredictor(model, model_name="test_model")
    predictor.calibrate(X_cal, y_cal)
    
    # Mock a very narrow interval by setting med to a large value
    predictor.median_interval_width_90 = 100.0
    res = predictor.predict(X_cal[0])
    
    assert res.confidence_tier in ['high', 'medium']
    assert res.is_high_confidence

def test_low_confidence_classification(synthetic_data):
    model, X_cal, y_cal, _, _ = synthetic_data
    predictor = ConformalPredictor(model, model_name="test_model")
    predictor.calibrate(X_cal, y_cal)
    
    # Mock a very wide interval by setting med to a tiny value
    predictor.median_interval_width_90 = 0.001
    res = predictor.predict(X_cal[0])
    
    assert res.confidence_tier in ['low', 'very_low']
    assert not res.is_high_confidence

def test_lower_bound_positive_signal(synthetic_data):
    model, X_cal, y_cal, _, _ = synthetic_data
    predictor = ConformalPredictor(model, model_name="test_model")
    predictor.calibrate(X_cal, y_cal)
    
    # We mock model predict to return a huge value
    original_predict = predictor._model_predict
    predictor._model_predict = lambda x: np.array([1000.0])
    
    res = predictor.predict(X_cal[0])
    assert res.lower_bound_positive
    assert res.signal_direction == 'long'
    
    predictor._model_predict = lambda x: np.array([0.001])
    res = predictor.predict(X_cal[0])
    assert not res.lower_bound_positive
    
    predictor._model_predict = original_predict

def test_batch_prediction_sorting(synthetic_data):
    model, X_cal, y_cal, _, _ = synthetic_data
    predictor = ConformalPredictor(model, model_name="test_model")
    predictor.calibrate(X_cal, y_cal)
    
    tickers = [f"T{i}" for i in range(10)]
    X_10 = X_cal[:10]
    
    results = predictor.predict_batch(X_10, tickers)
    
    strengths = [r.signal_strength for r in results]
    assert all(strengths[i] >= strengths[i+1] for i in range(len(strengths)-1))

def test_platt_scaling_output_range():
    calibrator = UncertaintyCalibrator()
    raw_scores = np.random.randn(100) * 2
    true_labels = (raw_scores + np.random.randn(100) > 0).astype(int)
    
    calibrator.fit_platt_scaling(raw_scores, true_labels)
    
    test_scores = np.random.randn(100) * 2
    for score in test_scores:
        prob = calibrator.calibrate_win_probability(score)
        assert 0.30 <= prob <= 0.75
        
    # Monotonicity check
    assert calibrator.calibrate_win_probability(10.0) >= calibrator.calibrate_win_probability(-10.0)

def test_quantile_monotonicity(synthetic_data):
    _, _, _, X_train, y_train = synthetic_data
    X_val, y_val = X_train[:50], y_train[:50]
    
    suite = QuantileRegressorSuite()
    # Mocking QUANTILE_LEVELS locally or passing it to fit.
    # Training takes a bit, so just train on a tiny subset
    suite.train(X_train[:100], y_train[:100], X_val, y_val)
    
    for i in range(20):
        pred = suite.predict(X_val[i])
        assert pred.q05 <= pred.q10 <= pred.q25 <= pred.q50 <= pred.q75 <= pred.q90 <= pred.q95

def test_uncertainty_score_range(synthetic_data):
    model, X_cal, y_cal, X_train, y_train = synthetic_data
    predictor = ConformalPredictor(model, model_name="test_model")
    predictor.calibrate(X_cal, y_cal)
    
    suite = QuantileRegressorSuite()
    suite.train(X_train[:100], y_train[:100], X_cal[:50], y_cal[:50])
    
    calibrator = UncertaintyCalibrator()
    
    for i in range(50):
        c_pred = predictor.predict(X_cal[i])
        q_pred = suite.predict(X_cal[i])
        score = calibrator.compute_uncertainty_score(c_pred, q_pred)
        assert 0.0 <= score <= 1.0

def test_save_load_calibration(synthetic_data):
    model, X_cal, y_cal, _, _ = synthetic_data
    model_name = "test_save_load"
    
    predictor = ConformalPredictor(model, model_name=model_name)
    predictor.calibrate(X_cal, y_cal)
    predictor.save()
    
    res1 = predictor.predict(X_cal[0])
    
    predictor2 = ConformalPredictor.load(model_name, model)
    res2 = predictor2.predict(X_cal[0])
    
    assert res1.point_prediction == res2.point_prediction
    assert res1.lower_bound_90 == res2.lower_bound_90
    assert predictor.median_interval_width_90 == predictor2.median_interval_width_90
    
    # Cleanup
    base = "models/conformal"
    files_to_remove = [
        f"{base}/conformal_{model_name}.pkl",
        f"{base}/calibration_scores_{model_name}.npy",
        f"{base}/calibration_metadata_{model_name}.json",
        f"{base}/interval_history_{model_name}.json"
    ]
    for f in files_to_remove:
        if os.path.exists(f):
            os.remove(f)
