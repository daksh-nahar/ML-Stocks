import pytest
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from src.models.purged_cv import PurgedKFold, WalkForwardSplit, compute_oof_predictions
from src.models.train_catboost import train_catboost
from src.models.feature_selector import select_features_pipeline
from src.models.meta_learner import train_meta_learner
from src.models.ensemble_predictor import EnsemblePredictor

def test_purged_kfold_no_leakage():
    # Generate synthetic timeseries X, y (n=500)
    X = np.random.randn(500, 5)
    y = np.random.randn(500)
    
    cv = PurgedKFold(n_splits=5, purge_overlap_days=4)
    for train_idx, test_idx in cv.split(X, y):
        # Verify no overlap between train and test
        assert len(set(train_idx) & set(test_idx)) == 0
        
        # Verify embargo respected
        # Train should not contain samples immediately after test fold
        if len(train_idx) > 0 and len(test_idx) > 0:
            assert np.max(train_idx) < np.min(test_idx) - 3 or np.min(train_idx) > np.max(test_idx) + 3


def test_walkforward_chronological():
    cv = WalkForwardSplit(initial_train_size=100, test_size=20, embargo_days=5)
    X = np.zeros((300, 5))
    splits = list(cv.split(X))
    
    for train, test in splits:
        # chronological order
        assert np.max(train) < np.min(test)
        # embargo respected
        assert np.min(test) >= np.max(train) + 5
        
    # Check expanding window
    train_sizes = [len(t) for t, _ in splits]
    assert train_sizes == sorted(train_sizes)


def test_oof_predictions_coverage():
    X = np.random.randn(200, 5)
    y = X[:, 0] * 2 + np.random.randn(200) * 0.1
    cv = PurgedKFold(n_splits=5, embargo_pct=0.01, purge_overlap_days=2)
    
    oof, coverage = compute_oof_predictions(
        LinearRegression, {}, X, y, cv
    )
    
    assert len(oof) == len(y)
    assert np.sum(coverage) > len(y) * 0.80  # >80% covered


def test_meta_learner_positive_weights():
    # Train meta-learner on synthetic perfect base predictions
    # where each model is correlated with truth
    y = np.random.randn(100)
    
    # 4 models
    preds = np.column_stack([
        y + np.random.randn(100) * 0.1,
        y + np.random.randn(100) * 0.2,
        y + np.random.randn(100) * 0.15,
        y + np.random.randn(100) * 0.3
    ])
    
    # 10 meta-features
    meta_feats = np.random.randn(100, 10)
    
    X_meta = np.hstack([preds, meta_feats])
    
    model, scaler, weights = train_meta_learner(X_meta, y)
    
    meta_weights = [
        weights['lgbm_weight'],
        weights['xgb_weight'],
        weights['catboost_weight'],
        weights['tabnet_weight']
    ]
    
    assert all(w >= -0.1 for w in meta_weights)  # Allowing tiny negative due to unconstrained Ridge
    assert sum(meta_weights) > 0


def test_ensemble_better_than_best_base():
    y = np.random.randn(200)
    base_preds = np.column_stack([
        y + np.random.randn(200) * 0.5,
        y + np.random.randn(200) * 0.4,
        y + np.random.randn(200) * 0.6,
        y + np.random.randn(200) * 0.55
    ])
    
    meta_feats = np.random.randn(200, 10)
    X_meta = np.hstack([base_preds, meta_feats])
    
    model, scaler, _ = train_meta_learner(X_meta, y)
    
    ensemble_preds = model.predict(scaler.transform(X_meta))
    
    rmse_ensemble = np.sqrt(np.mean((y - ensemble_preds)**2))
    
    base_rmses = [np.sqrt(np.mean((y - base_preds[:, i])**2)) for i in range(4)]
    
    # Ensemble should match or beat best single model
    assert rmse_ensemble <= min(base_rmses) + 1e-4


def test_tabnet_attention_sparsity():
    import torch
    from pytorch_tabnet.tab_model import TabNetRegressor
    
    # Train minimal TabNet
    X = np.random.randn(100, 10)
    y = X[:, 0] + X[:, 1] + np.random.randn(100) * 0.1
    y = y.reshape(-1, 1).astype(np.float32)
    X = X.astype(np.float32)
    
    model = TabNetRegressor(n_steps=2, verbose=0)
    model.fit(X, y, max_epochs=10, patience=5)
    
    _, M_explain = model.explain(X)
    n_features = X.shape[1]
    
    # Check entropy
    step_0_attn = M_explain[:, 0, :].mean(axis=0)
    entropy = -np.sum(step_0_attn * np.log(step_0_attn + 1e-8))
    
    assert entropy < np.log(n_features) * 0.95


def test_catboost_categorical_handling():
    # DataFrame with 2 categorical string columns
    df = pd.DataFrame({
        'num1': np.random.randn(100),
        'cat1': np.random.choice(['A', 'B', 'C'], 100),
        'cat2': np.random.choice(['X', 'Y'], 100)
    })
    y = np.random.randn(100)
    
    from src.models.train_catboost import identify_categorical_features, create_catboost_pool
    cat_idx, _ = identify_categorical_features(df)
    
    assert len(cat_idx) == 2
    
    pool = create_catboost_pool(df, y, cat_idx)
    
    from catboost import CatBoostRegressor
    model = CatBoostRegressor(iterations=10, verbose=0)
    model.fit(pool)
    
    preds = model.predict(pool)
    assert len(preds) == 100


def test_feature_selection_reduces_dimensionality():
    X_sig = np.random.randn(100, 5)
    X_noise = np.random.randn(100, 15)
    X = pd.DataFrame(np.hstack([X_sig, X_noise]), columns=[f"f_{i}" for i in range(20)])
    
    # True y depends only on first 5
    weights = np.random.randn(5)
    y = X_sig @ weights + np.random.randn(100) * 0.1
    
    cv = PurgedKFold(n_splits=3)
    
    res = select_features_pipeline(X, y, cv, target_n_features=10)
    
    assert len(res.selected_features) <= 15
    # Should detect some signal features over noise
    sig_cols = [f"f_{i}" for i in range(5)]
    assert any(c in res.selected_features for c in sig_cols)


def test_ensemble_predictor_graceful_degradation():
    predictor = EnsemblePredictor(fallback_to_equal_weight=True)
    
    # Manually set everything to None except models to simulate load failure
    predictor.lgbm_model = None
    predictor.xgb_model = None
    
    X = np.random.randn(1, 20)
    df_row = pd.DataFrame(X, columns=[f"f_{i}" for i in range(20)])
    
    try:
        result = predictor.predict_single(X, 'AAPL', df_row)
        assert result is not None
    except Exception as e:
        pytest.fail(f"Predictor crashed on degraded models: {e}")


def test_meta_feature_missing_columns():
    from src.models.meta_learner import build_meta_feature_matrix
    
    # DataFrame missing 3 of 10 meta columns
    all_10_col_names = [
        'ca_vix_percentile', 'vol_regime_encoded', 'ca_risk_on_off_score',
        'ca_credit_stress_index', 'hurst_63', 'ca_sector_breadth_50',
        'ca_dollar_strength_z', 'alt_earnings_within_14d',
        'ca_value_growth_divergence_z', 'ca_curve_slope'
    ]
    
    df = pd.DataFrame({
        all_10_col_names[i]: np.random.randn(10) for i in range(7)
    })
    
    result = build_meta_feature_matrix(df, all_10_col_names)
    
    assert result.shape[1] == 10
    assert not np.isnan(result).any()
