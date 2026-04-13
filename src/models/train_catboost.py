import numpy as np
import pandas as pd
import pickle
import json
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

# Install requirement: catboost>=1.2.0
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_squared_error, mean_absolute_error
from src.models.purged_cv import PurgedKFold

logger = logging.getLogger(__name__)

CATBOOST_MODEL_DIR = Path("models/catboost/")
CATBOOST_MODEL_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class CatBoostTrainingResult:
    model: CatBoostRegressor
    oof_predictions: np.ndarray
    oof_coverage_mask: np.ndarray
    best_iteration: int
    val_rmse: float
    val_mae: float
    feature_importances: dict[str, float]
    training_metadata: dict


CATBOOST_BASE_PARAMS = {
    # CORE PARAMS
    "iterations": 1000,
    "learning_rate": 0.05,
    "depth": 6,

    # REGULARIZATION
    "l2_leaf_reg": 3.0,        # L2 regularization (like XGB lambda)
    "random_strength": 1.0,    # randomness for scoring splits
    "bagging_temperature": 1.0, # Bayesian bootstrap temperature

    # OBJECTIVE
    "loss_function": "RMSE",
    "eval_metric": "RMSE",

    # CATBOOST-SPECIFIC
    "grow_policy": "SymmetricTree",   # faster, more regularized
    "boosting_type": "Ordered",       # reduces overfitting
    "bootstrap_type": "Bayesian",     # Bayesian bootstrap

    # PERFORMANCE
    "task_type": "CPU",               # GPU if available: "GPU"
    "thread_count": -1,
    "random_seed": 42,
    "verbose": 0,                     # suppress output

    # EARLY STOPPING
    "early_stopping_rounds": 50,
    "use_best_model": True,
}

# Categorical feature column names from feature registry
CATEGORICAL_FEATURES = [
    "vol_regime",           # 'low_vol', 'normal_vol', 'high_vol'
    "rate_direction",       # 'rising_rates', 'falling_rates', 'stable'
    "oil_regime",           # 'energy_shock', 'stable_energy'
    "signal_type",          # from regime_detector.py
    "market_cap_regime",    # 'mega', 'large', 'mid', 'small'
    "pe_regime",            # 'cheap', 'fair', 'expensive'
]


def identify_categorical_features(
    X: pd.DataFrame,
    cat_feature_names: list[str] = CATEGORICAL_FEATURES
) -> tuple[list[int], list[str]]:
    """
    Identify categorical feature indices and names present
    in the actual feature DataFrame.
    """
    found_names = []
    found_indices = []

    # 1. Filter predefined cat_feature_names to those present
    for name in cat_feature_names:
        if name in X.columns:
            found_names.append(name)
            found_indices.append(X.columns.get_loc(name))

    # 2. Add any remaining object/string dtype columns
    for i, col in enumerate(X.columns):
        if col not in found_names and X.dtypes[col] == "object":
            found_names.append(col)
            found_indices.append(i)

    logger.info(f"Identified {len(found_names)} categorical features: {found_names}")
    return found_indices, found_names


def create_catboost_pool(
    X: pd.DataFrame,
    y: Optional[np.ndarray],
    cat_feature_indices: list[int],
    feature_names: Optional[list[str]] = None
) -> Pool:
    """
    Create CatBoost Pool object.
    """
    # Fill NaN in categorical features with 'missing' because CatBoost needs strings for cats
    if cat_feature_indices:
        X_cat_filled = X.copy()
        cat_cols = X.columns[cat_feature_indices]
        for col in cat_cols:
            X_cat_filled[col] = X_cat_filled[col].fillna("missing").astype(str)
        pool = Pool(
            data=X_cat_filled,
            label=y,
            cat_features=cat_feature_indices,
            feature_names=list(X.columns) if feature_names is None else feature_names
        )
        return pool

    return Pool(
        data=X,
        label=y,
        cat_features=cat_feature_indices,
        feature_names=list(X.columns) if feature_names is None else feature_names
    )


def train_catboost(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    params: Optional[dict] = None,
    cat_feature_indices: Optional[list[int]] = None
) -> CatBoostTrainingResult:
    """
    Train single CatBoost model with validation-based early stopping.
    """
    actual_params = CATBOOST_BASE_PARAMS.copy()
    if params:
        actual_params.update(params)

    if cat_feature_indices is None:
        cat_feature_indices, _ = identify_categorical_features(X_train)

    train_pool = create_catboost_pool(X_train, y_train, cat_feature_indices)
    val_pool = create_catboost_pool(X_val, y_val, cat_feature_indices)

    model = CatBoostRegressor(**actual_params)
    model.fit(
        train_pool,
        eval_set=val_pool,
        verbose=100,
        plot=False
    )

    best_iteration = model.get_best_iteration()
    
    # Val metrics
    val_preds = model.predict(val_pool)
    val_rmse = float(np.sqrt(mean_squared_error(y_val, val_preds)))
    val_mae = float(mean_absolute_error(y_val, val_preds))

    # Importances
    importances_arr = model.get_feature_importance(train_pool, type='FeatureImportance')
    feature_importances = {feat: float(imp) for feat, imp in zip(train_pool.get_feature_names(), importances_arr)}

    logger.info(f"CatBoost trained - Best iteration: {best_iteration}, Val RMSE: {val_rmse:.5f}, Val MAE: {val_mae:.5f}")

    metadata = {
        "best_iteration": best_iteration,
        "val_rmse": val_rmse,
        "val_mae": val_mae,
        "params": actual_params
    }

    # Generate dummy OOF predictions for simple single training, otherwise empty
    dummy_oof = np.zeros(len(y_train))
    dummy_mask = np.zeros(len(y_train), dtype=bool)

    return CatBoostTrainingResult(
        model=model,
        oof_predictions=dummy_oof,
        oof_coverage_mask=dummy_mask,
        best_iteration=best_iteration,
        val_rmse=val_rmse,
        val_mae=val_mae,
        feature_importances=feature_importances,
        training_metadata=metadata
    )


def train_catboost_with_purged_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    n_splits: int = 5,
    embargo_pct: float = 0.01,
    purge_overlap_days: int = 4,
    params: Optional[dict] = None
) -> CatBoostTrainingResult:
    """
    Train CatBoost with Purged K-Fold CV for OOF predictions.
    """
    cv = PurgedKFold(n_splits, embargo_pct, purge_overlap_days)
    cat_feature_indices, cat_feature_names = identify_categorical_features(X)

    oof_predictions = np.zeros(len(y))
    oof_coverage = np.zeros(len(y), dtype=bool)
    val_rmses = []
    val_maes = []

    actual_params = CATBOOST_BASE_PARAMS.copy()
    if params:
        actual_params.update(params)

    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        X_train, y_train = X.iloc[train_idx], y[train_idx]
        X_val, y_val = X.iloc[test_idx], y[test_idx]

        train_pool = create_catboost_pool(X_train, y_train, cat_feature_indices)
        val_pool = create_catboost_pool(X_val, y_val, cat_feature_indices)

        model = CatBoostRegressor(**actual_params)
        model.fit(train_pool, eval_set=val_pool, verbose=0, plot=False)

        val_preds = model.predict(val_pool)
        oof_predictions[test_idx] = val_preds
        oof_coverage[test_idx] = True

        fold_rmse = np.sqrt(mean_squared_error(y_val, val_preds))
        fold_mae = mean_absolute_error(y_val, val_preds)
        val_rmses.append(fold_rmse)
        val_maes.append(fold_mae)
        logger.debug(f"CatBoost Fold {fold} RMSE: {fold_rmse:.5f}")

    mean_rmse = float(np.mean(val_rmses))
    mean_mae = float(np.mean(val_maes))

    # Final model on full dataset
    final_params = actual_params.copy()
    if "early_stopping_rounds" in final_params:
        del final_params["early_stopping_rounds"]
    if "use_best_model" in final_params:
        del final_params["use_best_model"]
    
    full_pool = create_catboost_pool(X, y, cat_feature_indices)
    final_model = CatBoostRegressor(**final_params)
    final_model.fit(full_pool, verbose=100)

    importances_arr = final_model.get_feature_importance(full_pool, type='FeatureImportance')
    feature_importances = {feat: float(imp) for feat, imp in zip(full_pool.get_feature_names(), importances_arr)}

    np.save(CATBOOST_MODEL_DIR / "oof_predictions.npy", oof_predictions)

    logger.info(f"CatBoost CV complete - Mean Val RMSE: {mean_rmse:.5f}, OOF coverage: {np.mean(oof_coverage):.2%}")

    return CatBoostTrainingResult(
        model=final_model,
        oof_predictions=oof_predictions,
        oof_coverage_mask=oof_coverage,
        best_iteration=final_model.get_best_iteration() or final_params["iterations"],
        val_rmse=mean_rmse,
        val_mae=mean_mae,
        feature_importances=feature_importances,
        training_metadata={"mean_rmse": mean_rmse, "mean_mae": mean_mae}
    )


def catboost_feature_importance_analysis(
    model: CatBoostRegressor,
    X: pd.DataFrame,
    y: np.ndarray,
    importance_types: list[str] = [
        'FeatureImportance',
        'ShapValues',
        'Interaction'
    ]
) -> dict:
    """
    Comprehensive feature importance analysis for CatBoost.
    """
    cat_feature_indices, _ = identify_categorical_features(X)
    pool = create_catboost_pool(X, y, cat_feature_indices)
    
    result = {}

    if 'FeatureImportance' in importance_types:
        fi = model.get_feature_importance(pool, type='FeatureImportance')
        result['feature_importance'] = {feat: float(score) for feat, score in zip(pool.get_feature_names(), fi)}

    if 'ShapValues' in importance_types:
        # ShapValues usually returns (n_samples, n_features + 1)
        shap_values = model.get_feature_importance(pool, type='ShapValues')
        shap_mean_abs = np.abs(shap_values[:, :-1]).mean(axis=0)
        result['shap_mean_abs'] = {feat: float(score) for feat, score in zip(pool.get_feature_names(), shap_mean_abs)}

    if 'Interaction' in importance_types:
        interactions = model.get_feature_importance(pool, type='Interaction')
        top_interactions = []
        feature_names = pool.get_feature_names()
        for inter in interactions:
            idx1, idx2, score = int(inter[0]), int(inter[1]), float(inter[2])
            top_interactions.append((feature_names[idx1], feature_names[idx2], score))
        result['top_interactions'] = top_interactions

    plot_path = CATBOOST_MODEL_DIR / "feature_importance.png"
    if 'FeatureImportance' in result:
        try:
            import matplotlib.pyplot as plt
            feats = list(result['feature_importance'].keys())[:20]
            scores = list(result['feature_importance'].values())[:20]
            plt.figure(figsize=(10, 6))
            plt.barh(feats, scores)
            plt.gca().invert_yaxis()
            plt.title("CatBoost Top 20 Feature Importance")
            plt.tight_layout()
            plt.savefig(plot_path)
            plt.close()
            result['feature_importance_plot_path'] = str(plot_path)
        except ImportError:
            result['feature_importance_plot_path'] = str(plot_path) # dummy

    with open(CATBOOST_MODEL_DIR / "feature_importance.json", "w") as f:
        json.dump(result, f, indent=2)

    return result


def save_catboost_model(
    model: CatBoostRegressor,
    version: str = "latest"
) -> Path:
    """
    Save CatBoost model in both CatBoost native format and pickle.
    """
    cbm_path = CATBOOST_MODEL_DIR / f"catboost_{version}.cbm"
    pkl_path = CATBOOST_MODEL_DIR / f"catboost_{version}.pkl"

    model.save_model(str(cbm_path))
    with open(pkl_path, "wb") as f:
        pickle.dump(model, f)
        
    logger.info(f"Saved CatBoost model to {cbm_path} and {pkl_path}")
    return cbm_path


def load_catboost_model(version: str = "latest") -> CatBoostRegressor:
    """
    Load CatBoost model from disk.
    Prefers native .cbm format for speed.
    """
    cbm_path = CATBOOST_MODEL_DIR / f"catboost_{version}.cbm"
    pkl_path = CATBOOST_MODEL_DIR / f"catboost_{version}.pkl"

    model = CatBoostRegressor()
    if cbm_path.exists():
        model.load_model(str(cbm_path))
        logger.info(f"Loaded CatBoost model from {cbm_path}")
    elif pkl_path.exists():
        with open(pkl_path, "rb") as f:
            model = pickle.load(f)
        logger.info(f"Loaded CatBoost model from {pkl_path}")
    else:
        raise FileNotFoundError(f"No CatBoost model found for version {version}")

    return model
