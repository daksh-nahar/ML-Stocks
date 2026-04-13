import numpy as np
import pandas as pd
import torch
import pickle
import json
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from src.models.purged_cv import PurgedKFold

# Install requirement: pytorch-tabnet>=4.1.0
from pytorch_tabnet.tab_model import TabNetRegressor
from pytorch_tabnet.pretraining import TabNetPretrainer

logger = logging.getLogger(__name__)

TABNET_MODEL_DIR = Path("models/tabnet/")
TABNET_MODEL_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

@dataclass
class TabNetTrainingResult:
    model: TabNetRegressor
    scaler: StandardScaler
    oof_predictions: np.ndarray
    oof_coverage_mask: np.ndarray
    val_rmse: float
    best_epoch: int
    feature_importances: np.ndarray
    attention_weights: Optional[np.ndarray]
    training_metadata: dict


TABNET_PARAMS = {
    # ARCHITECTURE
    "n_d": 64,          # width of prediction layer
    "n_a": 64,          # width of attention embedding (= n_d)
    "n_steps": 5,       # number of sequential attention steps
    "gamma": 1.5,       # coefficient for feature reuse penalty
                        # higher = more diverse feature selection
    "n_independent": 2, # independent GLU layers per step
    "n_shared": 2,      # shared GLU layers across steps

    # REGULARIZATION
    "lambda_sparse": 1e-3,  # sparsity regularization
                             # encourages fewer features per step
    "momentum": 0.02,        # batch normalization momentum
    "epsilon": 1e-15,        # numerical stability

    # TRAINING
    "optimizer_fn": torch.optim.Adam,
    "optimizer_params": {"lr": 2e-3, "weight_decay": 1e-5},
    "scheduler_fn": torch.optim.lr_scheduler.ReduceLROnPlateau,
    "scheduler_params": {
        "mode": "min",
        "factor": 0.5,
        "patience": 10,
        "verbose": False
    },
    "mask_type": "sparsemax",  # 'sparsemax' or 'entmax'
    "device_name": DEVICE,
    "verbose": 0,
    "seed": 42,
}

TABNET_FIT_PARAMS = {
    "max_epochs": 200,
    "patience": 20,          # early stopping patience
    "batch_size": 1024,
    "virtual_batch_size": 128,  # ghost batch normalization size
    "num_workers": 0,
    "drop_last": False,
    "loss_fn": torch.nn.HuberLoss(delta=0.01),
}


def preprocess_for_tabnet(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: Optional[np.ndarray] = None,
    scaler: Optional[StandardScaler] = None
) -> tuple:
    """
    TabNet preprocessing pipeline.
    """
    # Create and fit scaler on X_train ONLY
    if scaler is None:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
    else:
        X_train_scaled = scaler.transform(X_train)
        
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test) if X_test is not None else None

    # Replace NaNs with 0.0
    X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0)
    X_val_scaled = np.nan_to_num(X_val_scaled, nan=0.0)
    if X_test_scaled is not None:
        X_test_scaled = np.nan_to_num(X_test_scaled, nan=0.0)

    # Cast to float32
    X_train_scaled = X_train_scaled.astype(np.float32)
    X_val_scaled = X_val_scaled.astype(np.float32)
    if X_test_scaled is not None:
        X_test_scaled = X_test_scaled.astype(np.float32)

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def pretrain_tabnet_autoencoder(
    X_train: np.ndarray,
    pretraining_ratio: float = 0.8
) -> TabNetPretrainer:
    """
    Self-supervised pre-training of TabNet as autoencoder.
    """
    logger.info("Starting TabNet pretraining...")
    pretrainer = TabNetPretrainer(**TABNET_PARAMS)
    
    # Scale and process X_train
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0).astype(np.float32)
    
    # Validation set for early stopping during pretraining (use 10% of train)
    val_idx = int(len(X_train_scaled) * 0.9)
    X_t = X_train_scaled[:val_idx]
    X_v = X_train_scaled[val_idx:]
    
    pretrainer.fit(
        X_train=X_t,
        eval_set=[X_v],
        max_epochs=100,
        patience=10,
        batch_size=1024,
        virtual_batch_size=128,
        num_workers=0,
        drop_last=False,
        pretraining_ratio=pretraining_ratio
    )
    
    pretrainer_path = str(TABNET_MODEL_DIR / "pretrained_weights")
    pretrainer.save_model(pretrainer_path)
    logger.info(f"Pretraining finished, weights saved to {pretrainer_path}.zip")
    
    return pretrainer


def train_tabnet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    use_pretraining: bool = True,
    pretrained_weights_path: Optional[str] = None,
    params: Optional[dict] = None,
    fit_params: Optional[dict] = None
) -> TabNetTrainingResult:
    """
    Train TabNet regressor with optional pre-trained weights.
    """
    X_train_scaled, X_val_scaled, _, scaler = preprocess_for_tabnet(X_train, X_val)
    
    y_train_res = y_train.reshape(-1, 1).astype(np.float32)
    y_val_res = y_val.reshape(-1, 1).astype(np.float32)

    actual_params = TABNET_PARAMS.copy()
    if params:
        actual_params.update(params)
        
    actual_fit_params = TABNET_FIT_PARAMS.copy()
    if fit_params:
        actual_fit_params.update(fit_params)

    model = TabNetRegressor(**actual_params)

    if use_pretraining:
        if pretrained_weights_path is None:
            pretrainer = pretrain_tabnet_autoencoder(X_train)
            model.load_weights_from_unsupervised(pretrainer)
        else:
            # We would load pretrainer and then load weights
            pretrainer = TabNetPretrainer()
            pretrainer.load_model(pretrained_weights_path)
            model.load_weights_from_unsupervised(pretrainer)

    model.fit(
        X_train=X_train_scaled,
        y_train=y_train_res,
        eval_set=[(X_val_scaled, y_val_res)],
        eval_name=['val'],
        eval_metric=['rmse'],
        **actual_fit_params
    )

    best_epoch = model.best_epoch
    val_preds = model.predict(X_val_scaled)
    val_rmse = float(np.sqrt(mean_squared_error(y_val, val_preds)))
    
    importances = model.feature_importances_
    
    _, attention = model.explain(X_val_scaled)
    mean_attention = attention.mean(axis=0)

    metadata = {
        "best_epoch": best_epoch,
        "val_rmse": val_rmse,
        "params": actual_params
    }

    dummy_oof = np.zeros(len(y_train))
    dummy_mask = np.zeros(len(y_train), dtype=bool)

    logger.info(f"TabNet trained - Best epoch: {best_epoch}, Val RMSE: {val_rmse:.5f}")

    return TabNetTrainingResult(
        model=model,
        scaler=scaler,
        oof_predictions=dummy_oof,
        oof_coverage_mask=dummy_mask,
        val_rmse=val_rmse,
        best_epoch=best_epoch,
        feature_importances=importances,
        attention_weights=mean_attention,
        training_metadata=metadata
    )


def train_tabnet_with_purged_cv(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    embargo_pct: float = 0.01,
    purge_overlap_days: int = 4,
    use_pretraining: bool = True,
    params: Optional[dict] = None
) -> TabNetTrainingResult:
    """
    Train TabNet with Purged K-Fold CV for OOF predictions.
    """
    cv = PurgedKFold(n_splits, embargo_pct, purge_overlap_days)

    oof_predictions = np.zeros(len(y))
    oof_coverage = np.zeros(len(y), dtype=bool)
    val_rmses = []

    actual_params = TABNET_PARAMS.copy()
    if params:
        actual_params.update(params)
        
    actual_fit_params = TABNET_FIT_PARAMS.copy()

    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[test_idx], y[test_idx]

        X_train_scaled, X_val_scaled, _, _ = preprocess_for_tabnet(X_train, X_val)
        y_train_res = y_train.reshape(-1, 1).astype(np.float32)
        y_val_res = y_val.reshape(-1, 1).astype(np.float32)

        model = TabNetRegressor(**actual_params)
        model.fit(
            X_train=X_train_scaled,
            y_train=y_train_res,
            eval_set=[(X_val_scaled, y_val_res)],
            eval_name=['val'],
            eval_metric=['rmse'],
            **actual_fit_params
        )

        val_preds = model.predict(X_val_scaled).flatten()
        oof_predictions[test_idx] = val_preds
        oof_coverage[test_idx] = True

        fold_rmse = np.sqrt(mean_squared_error(y_val, val_preds))
        val_rmses.append(fold_rmse)
        logger.debug(f"TabNet Fold {fold} RMSE: {fold_rmse:.5f}")

    mean_rmse = float(np.mean(val_rmses))

    # Final model on full dataset
    final_scaler = StandardScaler()
    X_full_scaled = final_scaler.fit_transform(X)
    X_full_scaled = np.nan_to_num(X_full_scaled, nan=0.0).astype(np.float32)
    y_full_res = y.reshape(-1, 1).astype(np.float32)

    final_model = TabNetRegressor(**actual_params)
    
    if use_pretraining:
        pretrainer = pretrain_tabnet_autoencoder(X)
        final_model.load_weights_from_unsupervised(pretrainer)

    # Train final model without early stopping (or use dummy val set)
    # Using small dummy val set from the end just to satisfy API
    val_idx = int(len(X_full_scaled) * 0.95)
    X_t = X_full_scaled[:val_idx]
    y_t = y_full_res[:val_idx]
    X_v = X_full_scaled[val_idx:]
    y_v = y_full_res[val_idx:]

    final_model.fit(
        X_train=X_t,
        y_train=y_t,
        eval_set=[(X_v, y_v)],
        eval_name=['val'],
        eval_metric=['rmse'],
        **actual_fit_params
    )

    importances = final_model.feature_importances_
    np.save(TABNET_MODEL_DIR / "oof_predictions.npy", oof_predictions)
    
    logger.info(f"TabNet CV complete - Mean Val RMSE: {mean_rmse:.5f}, OOF coverage: {np.mean(oof_coverage):.2%}")

    return TabNetTrainingResult(
        model=final_model,
        scaler=final_scaler,
        oof_predictions=oof_predictions,
        oof_coverage_mask=oof_coverage,
        val_rmse=mean_rmse,
        best_epoch=final_model.best_epoch,
        feature_importances=importances,
        attention_weights=None,
        training_metadata={"mean_rmse": mean_rmse}
    )


def extract_tabnet_attention_analysis(
    model: TabNetRegressor,
    X: np.ndarray,
    feature_names: list[str],
    n_samples: int = 500
) -> dict:
    """
    Extract and analyze TabNet attention weights.
    """
    n = len(X)
    idx = np.random.choice(n, min(n, n_samples), replace=False)
    X_sample = X[idx]
    
    # Make sure X_sample is scaled properly (assuming it was already or scale it here)
    # usually this is passed the scaled X. If not, it needs to be scaled.
    # Assuming X is ALREADY scaled
    explain_res, M_explain = model.explain(X_sample)
    
    n_steps = M_explain.shape[1]
    
    global_feat_imp = M_explain.mean(axis=(0,1))
    global_importance = {feat: float(score) for feat, score in zip(feature_names, global_feat_imp)}
    
    per_step_importance = {}
    attention_entropy = []
    top_features_per_step = {}
    
    for step in range(n_steps):
        step_attention = M_explain[:, step, :].mean(axis=0)
        per_step_importance[f"step_{step}"] = {feat: float(score) for feat, score in zip(feature_names, step_attention)}
        
        entropy = -np.sum(step_attention * np.log(step_attention + 1e-8))
        attention_entropy.append(float(entropy))
        
        top_idx = np.argsort(step_attention)[::-1][:5]
        top_features_per_step[f"step_{step}"] = [feature_names[i] for i in top_idx]

    result = {
        'global_importance': global_importance,
        'per_step_importance': per_step_importance,
        'step_weights': explain_res.mean(axis=0).tolist(),
        'attention_entropy': attention_entropy,
        'top_features_per_step': top_features_per_step,
    }

    with open(TABNET_MODEL_DIR / "attention_analysis.json", "w") as f:
        json.dump(result, f, indent=2)

    return result


def save_tabnet_model(
    result: TabNetTrainingResult,
    version: str = "latest"
) -> Path:
    """
    Save TabNet model and scaler to disk.
    """
    model_path = str(TABNET_MODEL_DIR / f"tabnet_{version}")
    scaler_path = TABNET_MODEL_DIR / f"tabnet_scaler_{version}.pkl"
    meta_path = TABNET_MODEL_DIR / f"tabnet_metadata_{version}.json"

    result.model.save_model(model_path)
    with open(scaler_path, "wb") as f:
        pickle.dump(result.scaler, f)
        
    with open(meta_path, "w") as f:
        json.dump({
            "val_rmse": result.val_rmse,
            "best_epoch": result.best_epoch,
            "feature_importances": result.feature_importances.tolist()
        }, f, indent=2)

    logger.info(f"Saved TabNet to {model_path}.zip")
    return Path(f"{model_path}.zip")


def load_tabnet_model(
    version: str = "latest"
) -> tuple[TabNetRegressor, StandardScaler]:
    """
    Load TabNet model and scaler from disk.
    """
    model_path = str(TABNET_MODEL_DIR / f"tabnet_{version}.zip")
    scaler_path = TABNET_MODEL_DIR / f"tabnet_scaler_{version}.pkl"

    model = TabNetRegressor()
    model.load_model(model_path)
    
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    logger.info(f"Loaded TabNet from {model_path}")
    return model, scaler
