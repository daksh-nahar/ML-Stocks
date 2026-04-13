import numpy as np
import pandas as pd
import lightgbm as lgb
import pickle
import logging
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

QUANTILE_MODEL_DIR = Path("models/quantile/")
QUANTILE_LEVELS = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]

@dataclass
class QuantilePrediction:
    """
    Output from quantile regression model.
    Provides full return distribution estimate.
    """
    ticker: str
    q05: float    # 5th percentile  (extreme downside)
    q10: float    # 10th percentile (pessimistic)
    q25: float    # 25th percentile (bearish)
    q50: float    # median prediction
    q75: float    # 75th percentile (bullish)
    q90: float    # 90th percentile (optimistic)
    q95: float    # 95th percentile (extreme upside)

    # Derived asymmetry metrics
    upside_potential: float    # q75 - q50
    downside_risk: float       # q50 - q25
    risk_reward_quantile: float # upside_potential / downside_risk
    skewness_estimate: float   # (q90-q50) - (q50-q10) (positive=right skew)
    interquartile_range: float # q75 - q25 (spread measure)
    tail_ratio: float          # q95 / abs(q05) if q05 < 0


class QuantileRegressorSuite:
    """
    Train and serve a suite of LightGBM or XGBoost quantile regressors.
    """

    def __init__(self, model_type: str = 'lgbm'):
        self.model_type = model_type
        self.models = {}
        self.is_fitted: bool = False
        QUANTILE_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        feature_names: Optional[list[str]] = None
    ) -> dict[float, float]:
        """Train one LightGBM quantile regressor per quantile level."""
        from sklearn.metrics import mean_pinball_loss

        val_losses = {}

        for q in QUANTILE_LEVELS:
            logger.info(f"Training quantile model: q={q:.2f} ({self.model_type})")

            if self.model_type == 'lgbm':
                model = lgb.LGBMRegressor(
                    objective='quantile',
                    alpha=q,
                    n_estimators=500,
                    learning_rate=0.05,
                    num_leaves=63,
                    min_child_samples=20,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=0.1,
                    random_state=42,
                    n_jobs=-1,
                    verbose=-1
                )
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    callbacks=[
                        lgb.early_stopping(stopping_rounds=50, verbose=False),
                        lgb.log_evaluation(period=-1)
                    ]
                )
            else:
                import xgboost as xgb
                model = xgb.XGBRegressor(
                    objective='reg:quantileerror',
                    quantile_alpha=q,
                    n_estimators=500,
                    learning_rate=0.05,
                    max_depth=6,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    n_jobs=-1,
                    early_stopping_rounds=50
                )
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    verbose=False
                )

            val_pred = model.predict(X_val)
            loss = mean_pinball_loss(y_val, val_pred, alpha=q)
            val_losses[q] = float(loss)

            self.models[q] = model
            logger.info(f"  q={q:.2f} | pinball_loss={loss:.6f}")

        self.is_fitted = True
        logger.info(
            f"Quantile suite trained. "
            f"Median pinball loss: "
            f"{np.mean(list(val_losses.values())):.6f}"
        )
        return val_losses

    def predict(
        self,
        X: np.ndarray,
        ticker: str = ""
    ) -> QuantilePrediction:
        """Generate full quantile distribution for one observation."""
        if not self.is_fitted:
            raise RuntimeError("Must call train() first.")

        from sklearn.isotonic import IsotonicRegression

        raw_preds = []
        for q in QUANTILE_LEVELS:
            pred = float(self.models[q].predict(X.reshape(1, -1))[0])
            raw_preds.append(pred)

        ir = IsotonicRegression(increasing=True)
        preds = ir.fit_transform(QUANTILE_LEVELS, raw_preds)

        q05, q10, q25, q50, q75, q90, q95 = preds

        upside   = q75 - q50
        downside = q50 - q25
        rr_q     = upside / max(downside, 1e-8)
        skew_est = (q90 - q50) - (q50 - q10)
        iqr      = q75 - q25
        tail_r   = q95 / max(abs(q05), 1e-8) if q05 < 0 else q95 / 0.01

        return QuantilePrediction(
            ticker=ticker,
            q05=float(q05), q10=float(q10),
            q25=float(q25), q50=float(q50),
            q75=float(q75), q90=float(q90),
            q95=float(q95),
            upside_potential=float(upside),
            downside_risk=float(downside),
            risk_reward_quantile=float(rr_q),
            skewness_estimate=float(skew_est),
            interquartile_range=float(iqr),
            tail_ratio=float(tail_r)
        )

    def save(self) -> None:
        """Persist all quantile models to disk."""
        for q, model in self.models.items():
            path = QUANTILE_MODEL_DIR / f"{self.model_type}_quantile_model_q{int(q*100):02d}.pkl"
            tmp_path = path.with_suffix('.tmp')
            with open(tmp_path, "wb") as f:
                pickle.dump(model, f)
            os.replace(tmp_path, path)
        logger.info(f"Quantile suite saved: {len(self.models)} models")

    def load(self) -> bool:
        """Load all quantile models from disk."""
        for q in QUANTILE_LEVELS:
            path = QUANTILE_MODEL_DIR / f"{self.model_type}_quantile_model_q{int(q*100):02d}.pkl"
            if not path.exists():
                logger.warning(f"Missing quantile model: {path}")
                return False
            with open(path, "rb") as f:
                self.models[q] = pickle.load(f)

        self.is_fitted = True
        logger.info(f"Quantile suite loaded: {len(self.models)} models")
        return True
