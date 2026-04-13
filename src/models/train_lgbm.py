import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, f1_score
import joblib
from pathlib import Path
import logging

from src.features.feature_registry import FEATURE_COLS
from src.utils.config import MODELS_DIR
from src.models.conformal import ConformalPredictor

logger = logging.getLogger(__name__)

REGIMES = ['BULL', 'BEAR', 'HIGH_VOL', 'SIDEWAYS']

def train_single_model(X_train, y_train, X_test, y_test, scale_pos_weight, best_params):
    """Trains a single model and evaluates it, returning the best model wrapped in conformal predictor."""
    # Split train down to 80/20 for conformal calibration
    calib_idx = int(len(X_train) * 0.8)
    X_tr, y_tr = X_train.iloc[:calib_idx], y_train.iloc[:calib_idx]
    X_cal, y_cal = X_train.iloc[calib_idx:], y_train.iloc[calib_idx:]
    
    model = lgb.LGBMClassifier(
        **best_params,
        n_estimators=300,
        objective='binary',
        metric='auc',
        boosting_type='gbdt',
        random_state=42,
        verbosity=-1,
        importance_type='gain',
        scale_pos_weight=scale_pos_weight,
    )
    
    model.fit(X_tr, y_tr)
    
    # Wrap in conformal predictor
    conformal = ConformalPredictor(model, coverage=0.8)
    conformal.fit_calibrate(X_cal, y_cal)
    
    if len(X_test) > 0:
        p = conformal.predict_proba(X_test)[:, 1]
        p_bin = (p > 0.5).astype(int)
        
        # Check if true samples exist for both classes in test set to avoid auc error
        if len(np.unique(y_test)) > 1:
            auc = roc_auc_score(y_test, p)
            f1 = f1_score(y_test, p_bin, zero_division=0)
        else:
            auc, f1 = 0.0, 0.0
    else:
        auc, f1 = 0.0, 0.0
        
    return conformal, auc, f1


def train_regime_model(df, regime_name, best_params):
    """Filter DataFrame by regime and train/evaluate via TimeSeriesSplit."""
    if regime_name == "GLOBAL":
        rdf = df.copy()
    else:
        rdf = df[df[f'regime_{regime_name}'] == 1].copy()
        
    if len(rdf) < 200:
        print(f"Regime {regime_name} has < 200 samples ({len(rdf)}). Skipping.")
        return None, 0.0, 0.0
        
    rdf = rdf.sort_values("date")
    X = rdf[FEATURE_COLS]
    y = rdf["y"].astype(int)
    
    neg_count = (y == 0).sum()
    pos_count = (y == 1).sum()
    scale_pos_weight = float(neg_count / pos_count) if pos_count > 0 else 1.0
    
    print(f"\n--- Training {regime_name} Model ---")
    print(f"Samples: {len(X)} | Pos: {pos_count} | Neg: {neg_count} | Weight: {scale_pos_weight:.2f}")

    dates = rdf['date'].unique()
    # At least 5 splits, unless not enough dates
    try:
        tss = TimeSeriesSplit(n_splits=min(5, max(2, len(dates)//10)))
    except ValueError:
        return None, 0.0, 0.0

    aucs, f1s = [], []
    best_auc = -1.0
    best_model = None

    for fold, (train_date_idx, test_date_idx) in enumerate(tss.split(dates), start=1):
        train_dates = dates[train_date_idx]
        test_dates = dates[test_date_idx]
        
        train_mask = rdf['date'].isin(train_dates)
        test_mask = rdf['date'].isin(test_dates)
        
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        
        if len(X_train) < 50: # Skip micro-folds
            continue
            
        conformal_model, auc, f1 = train_single_model(X_train, y_train, X_test, y_test, scale_pos_weight, best_params)
        
        aucs.append(auc)
        f1s.append(f1)
        
        if auc > best_auc:
            best_auc = auc
            best_model = conformal_model

    mean_auc = sum(aucs) / len(aucs) if aucs else 0.0
    mean_f1 = sum(f1s) / len(f1s) if f1s else 0.0
    
    print(f"{regime_name} Mean AUC: {mean_auc:.4f} | Mean F1: {mean_f1:.4f} | Best AUC: {best_auc:.4f}")
    
    # Save the model
    if best_model is not None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODELS_DIR / f"lgbm_model_{regime_name}.joblib"
        joblib.dump(best_model, model_path)
        print(f"[SUCCESS] Saved to {model_path}")

    return best_model, mean_auc, mean_f1


def train_eval(df: pd.DataFrame, tune_hyperparams=False):
    # Basic cleanup
    df = df.dropna(subset=FEATURE_COLS + ["y"]).copy()

    # Sort by date
    df = df.sort_values("date")
    
    best_params = {
        'num_leaves': 50,
        'learning_rate': 0.05,
        'max_depth': 6,
        'min_child_samples': 20,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 0.1
    }

    # 1. Train GLOBAL Master Model First
    global_model, g_auc, g_f1 = train_regime_model(df, "GLOBAL", best_params)
    
    # 2. Train Specific Regime Models
    models = {"GLOBAL": global_model}
    for regime in REGIMES:
        rmodel, auc, f1 = train_regime_model(df, regime, best_params)
        if rmodel is not None:
            models[regime] = rmodel

    # --- MLflow Experiment Tracking ---
    try:
        import mlflow
        with mlflow.start_run(run_name="lgbm_regimes_training"):
            mlflow.log_params(best_params)
            mlflow.log_metric("global_mean_auc", g_auc)
            mlflow.log_metric("global_mean_f1", g_f1)
            # Log artifacts
            for k in models.keys():
                model_path = MODELS_DIR / f"lgbm_model_{k}.joblib"
                if model_path.exists():
                    mlflow.log_artifact(str(model_path))
        print("\n[SUCCESS] MLflow run recorded")
    except ImportError:
        logger.warning("mlflow not installed - skipping experiment tracking.")
    except Exception as e:
        logger.warning(f"MLflow logging failed: {e}")

    return models

def validate_calibration(
    conformal_predictor,
    threshold: float = 0.88
) -> bool:
    """
    Validate that conformal predictor achieves minimum coverage.
    """
    if conformal_predictor.calibration_result is None:
        return False
        
    cov_90 = conformal_predictor.calibration_result.coverage_90
    if cov_90 < threshold:
        logger.critical(
            f"CRITICAL: Conformal coverage below threshold "
            f"({cov_90:.3f} < {threshold}). Intervals untrustworthy."
        )
        conformal_predictor.calibration_result.calibration_valid = False
        return False
    return True

def train_lgbm_with_uncertainty(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    calibration_size: int = 252
):
    """
    Full training pipeline including uncertainty quantification.
    """
    from src.models.prepare_dataset import create_train_val_cal_split
    from src.models.conformal_predictor import ConformalPredictor
    from src.models.quantile_regressor import QuantileRegressorSuite
    import lightgbm as lgb
    
    splits = create_train_val_cal_split(
        X, y, val_size=63, cal_size=calibration_size, gap_size=5
    )
    
    X_train, y_train = splits['X_train'], splits['y_train']
    X_val, y_val = splits['X_val'], splits['y_val']
    X_cal, y_cal = splits['X_cal'], splits['y_cal']
    
    logger.info("Training point model (LGBMRegressor)...")
    base_model = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=50,
        random_state=42,
        n_jobs=-1
    )
    
    base_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=False),
            lgb.log_evaluation(period=-1)
        ]
    )
    
    logger.info("Training QuantileRegressorSuite...")
    quantile_suite = QuantileRegressorSuite()
    quantile_suite.train(X_train, y_train, X_val, y_val, feature_names)
    
    logger.info("Calibrating ConformalPredictor...")
    conformal_predictor = ConformalPredictor(base_model, model_name="lgbm_reg")
    conformal_predictor.calibrate(X_cal, y_cal)
    
    validate_calibration(conformal_predictor)
    
    conformal_predictor.save()
    quantile_suite.save()
    
    return base_model, conformal_predictor, quantile_suite

if __name__ == "__main__":
    processed_path = Path("data/processed/features.parquet")
    if processed_path.exists():
        df = pd.read_parquet(processed_path)
        train_eval(df)
    else:
        print(f"Processed file {processed_path} not found. Run pipeline or prepare_dataset first.")
