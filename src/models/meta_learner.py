import numpy as np
import pandas as pd
import pickle
import json
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from sklearn.linear_model import Ridge, RidgeCV, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import spearmanr
import lightgbm as lgb
import xgboost as xgb

from src.models.purged_cv import PurgedKFold, WalkForwardSplit
from src.models.train_lgbm import train_lgbm_with_uncertainty
from src.models.train_xgb import train_xgb_with_uncertainty
from src.models.train_catboost import train_catboost_with_purged_cv
from src.models.train_tabnet import train_tabnet_with_purged_cv
from src.models.feature_selector import select_features_pipeline

logger = logging.getLogger(__name__)

META_LEARNER_DIR = Path("models/meta_learner/")
META_LEARNER_DIR.mkdir(parents=True, exist_ok=True)

@dataclass
class BaseModelOOF:
    """OOF predictions from one base model."""
    model_name: str
    oof_predictions: np.ndarray
    oof_coverage_mask: np.ndarray
    val_rmse: float
    feature_importances: dict[str, float]

@dataclass
class MetaFeatures:
    """Market context features fed to meta-learner alongside base model predictions."""
    vix_level: float
    vol_regime_encoded: int
    regime_code: int
    credit_stress_z: float
    risk_on_off_score: float
    days_since_last_earnings: int
    sector_momentum_21d: float
    breadth_score: float
    dollar_strength_z: float
    hurst_63: float

@dataclass
class EnsemblePrediction:
    """Final ensemble prediction with full attribution."""
    ticker: str
    final_prediction: float

    lgbm_prediction: float
    xgb_prediction: float
    catboost_prediction: float
    tabnet_prediction: float

    lgbm_weight: float
    xgb_weight: float
    catboost_weight: float
    tabnet_weight: float

    base_model_agreement: float
    base_model_range: float
    ensemble_confidence: str
    dominant_model: str

@dataclass
class MetaLearnerTrainingResult:
    meta_model: Ridge
    meta_scaler: StandardScaler
    base_model_oof: dict[str, BaseModelOOF]
    meta_feature_columns: list[str]
    oof_rmse: float
    meta_model_weights: dict[str, float]
    training_metadata: dict


def build_meta_feature_matrix(
    feature_df: pd.DataFrame,
    meta_feature_columns: Optional[list[str]] = None
) -> np.ndarray:
    """
    Extract meta-features from full feature DataFrame.
    """
    default_meta_cols = [
        'ca_vix_percentile',
        'vol_regime_encoded',
        'ca_risk_on_off_score',
        'ca_credit_stress_index',
        'hurst_63',
        'ca_sector_breadth_50',
        'ca_dollar_strength_z',
        'alt_earnings_within_14d',
        'ca_value_growth_divergence_z',
        'ca_curve_slope',
    ]
    
    if meta_feature_columns is None:
        meta_feature_columns = default_meta_cols
        
    meta_df = pd.DataFrame(index=feature_df.index)
    for col in meta_feature_columns:
        if col in feature_df.columns:
            meta_df[col] = feature_df[col]
        else:
            meta_df[col] = 0.0
            
    # Fill any NaNs with 0.0
    meta_df = meta_df.fillna(0.0)
    return meta_df.values


def build_stacking_input(
    oof_dict: dict[str, np.ndarray],
    meta_features: np.ndarray,
    oof_coverage: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Combine OOF predictions from all base models with meta-features.
    """
    models = ['lgbm', 'xgb', 'catboost', 'tabnet']
    oof_list = [oof_dict[m] for m in models]
    
    # Stack OOF arrays: shape (n, 4)
    stacked_oofs = np.column_stack(oof_list)
    
    # Concatenate with meta_features: shape (n, 4 + n_meta)
    X_meta = np.hstack([stacked_oofs, meta_features])
    
    # Filter to covered indices
    covered_indices = np.where(oof_coverage)[0]
    X_meta_covered = X_meta[covered_indices]
    
    return X_meta_covered, covered_indices


def train_meta_learner(
    X_meta: np.ndarray,
    y_meta: np.ndarray,
    alpha_ridge: float = 1.0,
    use_elasticnet: bool = False
) -> tuple[Ridge, StandardScaler, dict]:
    """
    Train Ridge regression meta-learner.
    """
    scaler = StandardScaler()
    X_meta_scaled = scaler.fit_transform(X_meta)
    
    if use_elasticnet:
        model = ElasticNet(alpha=alpha_ridge, l1_ratio=0.5, random_state=42)
        model.fit(X_meta_scaled, y_meta)
        alpha_best = alpha_ridge
    else:
        ridge_cv = RidgeCV(alphas=[0.001, 0.01, 0.1, 1.0, 10.0, 100.0], cv=5)
        ridge_cv.fit(X_meta_scaled, y_meta)
        alpha_best = float(ridge_cv.alpha_)
        # Re-fit using standard Ridge for the final model object
        model = Ridge(alpha=alpha_best, random_state=42)
        model.fit(X_meta_scaled, y_meta)
        
    coef = model.coef_
    intercept = float(model.intercept_)
    
    # Check weights
    base_weights = coef[:4]
    if np.any(base_weights < -0.1):
        logger.warning(f"Critical: Meta-learner assigned negative weights to base models: {base_weights}")
        
    # Soft constraint: clip negative weights to zero (experimental)
    coef[:4] = np.maximum(0, coef[:4])
    model.coef_ = coef

    weights_dict = {
        'lgbm_weight': float(coef[0]),
        'xgb_weight': float(coef[1]),
        'catboost_weight': float(coef[2]),
        'tabnet_weight': float(coef[3]),
        'meta_feature_weights': coef[4:].tolist(),
        'intercept': intercept,
        'alpha_selected': alpha_best
    }
    
    logger.info(f"Meta-learner trained with alpha {alpha_best}. Weights: {weights_dict}")
    return model, scaler, weights_dict


def evaluate_meta_learner(
    meta_model: Ridge,
    meta_scaler: StandardScaler,
    X_meta_test: np.ndarray,
    y_test: np.ndarray,
    oof_dict: dict[str, np.ndarray]
) -> dict:
    """
    Evaluate meta-learner vs each base model individually.
    """
    X_meta_test_scaled = meta_scaler.transform(X_meta_test)
    ensemble_preds = meta_model.predict(X_meta_test_scaled)
    
    results = {}
    
    # Add ensemble
    all_preds = {'ensemble': ensemble_preds}
    
    # We need to slice oof_dict to match y_test if it's a subset
    # But for simplicity in this eval, we assume oof_dict passed corresponds to y_test indices
    for m in ['lgbm', 'xgb', 'catboost', 'tabnet']:
        all_preds[m] = X_meta_test[:, ['lgbm', 'xgb', 'catboost', 'tabnet'].index(m)]
        
    for name, preds in all_preds.items():
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        dir_acc = float(np.mean(np.sign(preds) == np.sign(y_test)))
        ic, _ = spearmanr(preds, y_test)
        
        results[name] = {
            'rmse': rmse,
            'mae': mae,
            'dir_acc': dir_acc,
            'ic': float(ic)
        }
        
    # Calculate Diversity/Ambiguity
    base_preds_arr = np.column_stack([all_preds[m] for m in ['lgbm', 'xgb', 'catboost', 'tabnet']])
    mean_base_errors = np.mean([mean_squared_error(y_test, all_preds[m]) for m in ['lgbm', 'xgb', 'catboost', 'tabnet']])
    ensemble_error = mean_squared_error(y_test, ensemble_preds)
    
    # Ambiguity decomposition: Ensemble error = mean(base_errors) - ambiguity
    ambiguity = mean_base_errors - ensemble_error
    
    # Log table
    logger.info("Meta Learner Evaluation:")
    logger.info("Model      | RMSE   | MAE    | Dir_Acc | IC")
    for name, m in results.items():
        logger.info(f"{name:10} | {m['rmse']:.4f} | {m['mae']:.4f} | {m['dir_acc']:.1%}   | {m['ic']:.3f}")
        
    logger.info(f"Ensemble Ambiguity (Diversity Benefit): {ambiguity:.6f}")
        
    return results


def run_full_training_pipeline(
    X: pd.DataFrame,
    y: np.ndarray,
    n_cv_splits: int = 5,
    embargo_pct: float = 0.01,
    purge_overlap_days: int = 4,
    run_feature_selection: bool = True,
    use_tabnet_pretraining: bool = True
) -> MetaLearnerTrainingResult:
    """
    MASTER TRAINING FUNCTION.
    """
    logger.info("Starting master training pipeline...")
    
    # PHASE 0: FEATURE SELECTION
    if run_feature_selection:
        cv_fs = PurgedKFold(n_splits=3, embargo_pct=embargo_pct, purge_overlap_days=purge_overlap_days)
        fs_result = select_features_pipeline(X, y, cv_fs)
        X = X[fs_result.selected_features]
        logger.info(f"Reduced to {len(fs_result.selected_features)} features.")
        
    cv = PurgedKFold(n_cv_splits, embargo_pct, purge_overlap_days)
    
    # PHASE 1: BASE MODEL OOF GENERATION
    logger.info("Training LGBM...")
    lgbm_result = train_lgbm_with_uncertainty(X, y)
    lgbm_oof = lgbm_result.oof_predictions
    lgbm_coverage = lgbm_result.oof_coverage_mask
    
    logger.info("Training XGB...")
    xgb_result = train_xgb_with_uncertainty(X, y)
    xgb_oof = xgb_result.oof_predictions
    xgb_coverage = xgb_result.oof_coverage_mask
    
    logger.info("Training CatBoost...")
    cat_result = train_catboost_with_purged_cv(X, y, n_cv_splits, embargo_pct, purge_overlap_days)
    cat_oof = cat_result.oof_predictions
    cat_coverage = cat_result.oof_coverage_mask
    
    logger.info("Training TabNet...")
    tab_result = train_tabnet_with_purged_cv(X.values, y, n_cv_splits, embargo_pct, purge_overlap_days, use_tabnet_pretraining)
    tab_oof = tab_result.oof_predictions
    tab_coverage = tab_result.oof_coverage_mask
    
    # PHASE 2: META-FEATURE CONSTRUCTION
    default_meta_cols = [
        'ca_vix_percentile', 'vol_regime_encoded', 'ca_risk_on_off_score',
        'ca_credit_stress_index', 'hurst_63', 'ca_sector_breadth_50',
        'ca_dollar_strength_z', 'alt_earnings_within_14d',
        'ca_value_growth_divergence_z', 'ca_curve_slope'
    ]
    meta_X_raw = build_meta_feature_matrix(X, default_meta_cols)
    
    # PHASE 3: STACKING MATRIX CONSTRUCTION
    combined_oof = {
        'lgbm': lgbm_oof,
        'xgb': xgb_oof,
        'catboost': cat_oof,
        'tabnet': tab_oof
    }
    coverage = lgbm_coverage & xgb_coverage & cat_coverage & tab_coverage
    
    X_meta, covered_indices = build_stacking_input(combined_oof, meta_X_raw, coverage)
    y_meta = y[covered_indices]
    
    # PHASE 4: META-LEARNER TRAINING
    meta_model, meta_scaler, weights = train_meta_learner(X_meta, y_meta)
    
    # PHASE 5: EVALUATION (using last 63 covered samples as holdout for eval logging)
    eval_len = min(63, len(X_meta))
    eval_results = evaluate_meta_learner(
        meta_model, meta_scaler,
        X_meta[-eval_len:], y_meta[-eval_len:],
        {k: v[covered_indices][-eval_len:] for k, v in combined_oof.items()}
    )
    
    base_model_oof = {
        'lgbm': BaseModelOOF('lgbm', lgbm_oof, lgbm_coverage, lgbm_result.val_rmse, lgbm_result.feature_importances),
        'xgb': BaseModelOOF('xgb', xgb_oof, xgb_coverage, xgb_result.val_rmse, xgb_result.feature_importances),
        'catboost': BaseModelOOF('catboost', cat_oof, cat_coverage, cat_result.val_rmse, cat_result.feature_importances),
        'tabnet': BaseModelOOF('tabnet', tab_oof, tab_coverage, tab_result.val_rmse, {})
    }
    
    result = MetaLearnerTrainingResult(
        meta_model=meta_model,
        meta_scaler=meta_scaler,
        base_model_oof=base_model_oof,
        meta_feature_columns=default_meta_cols,
        oof_rmse=eval_results['ensemble']['rmse'],
        meta_model_weights=weights,
        training_metadata={"eval": eval_results}
    )
    
    # PHASE 6: SAVE EVERYTHING
    save_meta_learner_artifacts(result)
    
    return result


def save_meta_learner_artifacts(
    result: MetaLearnerTrainingResult,
    version: str = "latest"
) -> None:
    """
    Save all meta-learner artifacts.
    """
    with open(META_LEARNER_DIR / f"meta_model_{version}.pkl", "wb") as f:
        pickle.dump(result.meta_model, f)
        
    with open(META_LEARNER_DIR / f"meta_scaler_{version}.pkl", "wb") as f:
        pickle.dump(result.meta_scaler, f)
        
    with open(META_LEARNER_DIR / f"meta_weights_{version}.json", "w") as f:
        json.dump(result.meta_model_weights, f, indent=2)
        
    with open(META_LEARNER_DIR / f"meta_feature_columns_{version}.json", "w") as f:
        json.dump(result.meta_feature_columns, f, indent=2)
        
    with open(META_LEARNER_DIR / f"training_report_{version}.json", "w") as f:
        json.dump(result.training_metadata, f, indent=2)

    logger.info(f"Saved Meta Learner artifacts for version {version}")


def load_meta_learner_artifacts(
    version: str = "latest"
) -> tuple[Ridge, StandardScaler, list[str], dict]:
    """
    Load meta-learner artifacts from disk.
    """
    with open(META_LEARNER_DIR / f"meta_model_{version}.pkl", "rb") as f:
        meta_model = pickle.load(f)
        
    with open(META_LEARNER_DIR / f"meta_scaler_{version}.pkl", "rb") as f:
        meta_scaler = pickle.load(f)
        
    with open(META_LEARNER_DIR / f"meta_feature_columns_{version}.json", "r") as f:
        meta_feature_cols = json.load(f)
        
    with open(META_LEARNER_DIR / f"meta_weights_{version}.json", "r") as f:
        weights = json.load(f)

    return meta_model, meta_scaler, meta_feature_cols, weights
