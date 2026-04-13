import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, f1_score
import joblib
from pathlib import Path
import logging

from src.features.feature_registry import FEATURE_COLS
from src.utils.config import MODELS_DIR
from src.models.conformal import ConformalPredictor

logger = logging.getLogger(__name__)

def train_eval(df: pd.DataFrame):
    df = df.dropna(subset=FEATURE_COLS + ["y"]).copy()
    df = df.sort_values("date")

    X = df[FEATURE_COLS]
    y = df["y"].astype(int)

    neg_count = (y == 0).sum()
    pos_count = (y == 1).sum()
    scale_pos_weight = float(neg_count / pos_count) if pos_count > 0 else 1.0

    dates = df['date'].unique()
    try:
        tss = TimeSeriesSplit(n_splits=5)
    except ValueError:
        return None

    aucs = []
    f1s = []

    best_auc = -1.0
    best_model = None

    print(f"Training XGBoost on {len(X)} samples...")

    for fold, (train_date_idx, test_date_idx) in enumerate(tss.split(dates), start=1):
        train_dates = dates[train_date_idx]
        test_dates = dates[test_date_idx]
        
        train_mask = df['date'].isin(train_dates)
        test_mask = df['date'].isin(test_dates)
        
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        
        if len(X_train) < 50:
            continue

        calib_idx = int(len(X_train) * 0.8)
        X_tr, y_tr = X_train.iloc[:calib_idx], y_train.iloc[:calib_idx]
        X_cal, y_cal = X_train.iloc[calib_idx:], y_train.iloc[calib_idx:]

        model = xgb.XGBClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='logloss',
            scale_pos_weight=scale_pos_weight,
            verbosity=0,
        )
        model.fit(X_tr, y_tr)

        conformal_model = ConformalPredictor(model, coverage=0.8)
        conformal_model.fit_calibrate(X_cal, y_cal)

        if len(X_test) > 0 and len(np.unique(y_test)) > 1:
            p = conformal_model.predict_proba(X_test)[:, 1]
            p_bin = (p > 0.5).astype(int)

            auc = roc_auc_score(y_test, p)
            f1 = f1_score(y_test, p_bin, zero_division=0)
        else:
            auc, f1 = 0.0, 0.0

        aucs.append(auc)
        f1s.append(f1)

        print(f"Fold {fold} | AUC: {auc:.4f} | F1: {f1:.4f}")

        if auc > best_auc:
            best_auc = auc
            best_model = conformal_model

    mean_auc = sum(aucs) / len(aucs) if aucs else 0.0
    mean_f1 = sum(f1s) / len(f1s) if f1s else 0.0

    print(f"\nMean XGBoost AUC: {mean_auc:.4f}")
    
    if best_model is not None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODELS_DIR / "xgb_model.joblib"
        joblib.dump(best_model, model_path)
        print(f"[SUCCESS] Best model saved to {model_path}")

        try:
            import mlflow
            params = {
                "n_estimators": 500,
                "learning_rate": 0.05,
                "max_depth": 6,
                "scale_pos_weight": round(scale_pos_weight, 4),
            }
            with mlflow.start_run(run_name="xgb_training"):
                mlflow.log_params(params)
                mlflow.log_metric("mean_auc", mean_auc)
                mlflow.log_metric("mean_f1", mean_f1)
                mlflow.log_artifact(str(model_path))
        except Exception as e:
            pass

    return best_model

def train_xgb_with_uncertainty(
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
    import xgboost as xgb
    from src.models.train_lgbm import validate_calibration
    
    splits = create_train_val_cal_split(
        X, y, val_size=63, cal_size=calibration_size, gap_size=5
    )
    
    X_train, y_train = splits['X_train'], splits['y_train']
    X_val, y_val = splits['X_val'], splits['y_val']
    X_cal, y_cal = splits['X_cal'], splits['y_cal']
    
    logger.info("Training point model (XGBRegressor)...")
    base_model = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        early_stopping_rounds=50
    )
    
    base_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    
    logger.info("Training QuantileRegressorSuite...")
    quantile_suite = QuantileRegressorSuite(model_type='xgb')
    quantile_suite.train(X_train, y_train, X_val, y_val, feature_names)
    
    logger.info("Calibrating ConformalPredictor...")
    conformal_predictor = ConformalPredictor(base_model, model_name="xgb_reg")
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
