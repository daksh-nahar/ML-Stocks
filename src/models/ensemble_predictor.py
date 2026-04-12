import numpy as np
import pandas as pd
import logging
import xgboost as xgb
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

from src.models.meta_learner import (
    load_meta_learner_artifacts,
    build_meta_feature_matrix,
    EnsemblePrediction
)
from src.models.conformal_predictor import ConformalPredictor
from src.models.quantile_regressor import QuantileRegressorSuite
from src.models.uncertainty_calibrator import UncertaintyCalibrator
from src.models.train_catboost import load_catboost_model
from src.models.train_tabnet import load_tabnet_model

logger = logging.getLogger(__name__)


class EnsemblePredictor:
    """
    Production ensemble inference engine.
    """

    def __init__(
        self,
        model_version: str = "latest",
        fallback_to_equal_weight: bool = True
    ):
        self.model_version = model_version
        self.fallback_to_equal_weight = fallback_to_equal_weight

        # Model holders
        self.lgbm_model = None
        self.xgb_model = None
        self.catboost_model = None
        self.tabnet_model = None
        self.tabnet_scaler = None
        self.meta_model = None
        self.meta_scaler = None
        self.meta_feature_cols = None
        self.meta_weights = None
        self.conformal_lgbm = None
        self.conformal_xgb = None
        self.quantile_suite = None
        self.uncertainty_calibrator = None

        self.loaded_models: list[str] = []
        self.failed_models: list[str] = []
        self.is_ready: bool = False

    def load_all_models(self) -> bool:
        """
        Load all models from disk with graceful degradation.
        """
        import pickle
        import lightgbm as lgb
        
        # 1. LGBM
        try:
            with open(f"models/lgbm/lgbm_{self.model_version}.pkl", "rb") as f:
                self.lgbm_model = pickle.load(f)
            self.loaded_models.append('lgbm')
            
            try:
                self.conformal_lgbm = ConformalPredictor()
                self.conformal_lgbm.load(f"models/conformal/conformal_lgbm_{self.model_version}.pkl")
            except Exception as ce:
                logger.warning(f"Failed to load Conformal LGBM: {ce}")
        except Exception as e:
            logger.warning(f"Failed to load LGBM: {e}")
            self.failed_models.append('lgbm')

        # 2. Meta Learner
        try:
            self.meta_model, self.meta_scaler, self.meta_feature_cols, self.meta_weights = load_meta_learner_artifacts(self.model_version)
            self.loaded_models.append('meta')
        except Exception as e:
            logger.warning(f"Failed to load Meta Learner: {e}")
            self.failed_models.append('meta')

        # 3. XGBoost
        try:
            self.xgb_model = xgb.Booster()
            self.xgb_model.load_model(f"models/xgb/xgb_{self.model_version}.json")
            self.loaded_models.append('xgb')
            
            try:
                self.conformal_xgb = ConformalPredictor()
                self.conformal_xgb.load(f"models/conformal/conformal_xgb_{self.model_version}.pkl")
            except Exception as ce:
                logger.warning(f"Failed to load Conformal XGB: {ce}")
        except Exception as e:
            logger.warning(f"Failed to load XGBoost: {e}")
            self.failed_models.append('xgb')

        # 4. CatBoost
        try:
            self.catboost_model = load_catboost_model(self.model_version)
            self.loaded_models.append('catboost')
        except Exception as e:
            logger.warning(f"Failed to load CatBoost: {e}")
            self.failed_models.append('catboost')

        # 5. TabNet
        try:
            self.tabnet_model, self.tabnet_scaler = load_tabnet_model(self.model_version)
            self.loaded_models.append('tabnet')
        except Exception as e:
            logger.warning(f"Failed to load TabNet: {e}")
            self.failed_models.append('tabnet')
            
        # 6. Quantile suite
        try:
            self.quantile_suite = QuantileRegressorSuite()
            self.quantile_suite.load(f"models/quantile/quantile_{self.model_version}.pkl")
            self.loaded_models.append('quantile')
        except Exception as e:
            logger.warning(f"Failed to load Quantile Suite: {e}")
            self.failed_models.append('quantile')
            
        # 7. Uncertainty Calibrator
        try:
            self.uncertainty_calibrator = UncertaintyCalibrator()
            self.uncertainty_calibrator.load(f"models/calibrator/calibrator_{self.model_version}.json")
            self.loaded_models.append('calibrator')
        except Exception as e:
            logger.warning(f"Failed to load Uncertainty Calibrator: {e}")
            self.failed_models.append('calibrator')

        if 'lgbm' in self.loaded_models and 'meta' in self.loaded_models:
            self.is_ready = True
        else:
            self.is_ready = False
            logger.critical("Critical failure: LGBM or Meta Learner failed to load.")
            
        logger.info(f"Loaded: {', '.join(self.loaded_models)}. Failed: {', '.join(self.failed_models)}")
        
        return self.is_ready

    def predict_single(
        self,
        X: np.ndarray,
        ticker: str,
        feature_df_row: pd.DataFrame,
        prediction_date: str = ""
    ) -> EnsemblePrediction:
        """
        Generate ensemble prediction for single ticker.
        """
        X_df = pd.DataFrame(X, columns=feature_df_row.columns) if len(X.shape) == 2 else pd.DataFrame([X], columns=feature_df_row.columns)
        X_2d = X.reshape(1, -1) if len(X.shape) == 1 else X
        
        preds = []
        lgbm_pred, xgb_pred, cat_pred, tab_pred = np.nan, np.nan, np.nan, np.nan
        
        if self.lgbm_model:
            lgbm_pred = self.lgbm_model.predict(X_df)[0]
            preds.append(lgbm_pred)
            
        if self.xgb_model:
            dmatrix = xgb.DMatrix(X_df)
            xgb_pred = self.xgb_model.predict(dmatrix)[0]
            preds.append(xgb_pred)
            
        if self.catboost_model:
            cat_pred = self.catboost_model.predict(X_df)[0]
            preds.append(cat_pred)
            
        if self.tabnet_model and self.tabnet_scaler:
            X_scaled = self.tabnet_scaler.transform(X_2d)
            X_scaled = np.nan_to_num(X_scaled, nan=0.0).astype(np.float32)
            tab_pred = self.tabnet_model.predict(X_scaled)[0][0]
            preds.append(tab_pred)
            
        mean_pred = float(np.mean(preds)) if preds else 0.0
        
        # Fill missing with mean
        l_p = float(lgbm_pred if not np.isnan(lgbm_pred) else mean_pred)
        x_p = float(xgb_pred if not np.isnan(xgb_pred) else mean_pred)
        c_p = float(cat_pred if not np.isnan(cat_pred) else mean_pred)
        t_p = float(tab_pred if not np.isnan(tab_pred) else mean_pred)

        if self.meta_model and self.meta_scaler:
            meta_feats = build_meta_feature_matrix(feature_df_row, self.meta_feature_cols)
            X_meta = np.array([[l_p, x_p, c_p, t_p] + meta_feats[0].tolist()])
            X_meta_scaled = self.meta_scaler.transform(X_meta)
            final_pred = float(self.meta_model.predict(X_meta_scaled)[0])
            
            weights = self.meta_weights
            lw = weights.get('lgbm_weight', 0.25)
            xw = weights.get('xgb_weight', 0.25)
            cw = weights.get('catboost_weight', 0.25)
            tw = weights.get('tabnet_weight', 0.25)
        else:
            final_pred = mean_pred
            lw, xw, cw, tw = 0.25, 0.25, 0.25, 0.25
            
        base_preds = [l_p, x_p, c_p, t_p]
        agreement = float(np.std(base_preds))
        pred_range = float(np.max(base_preds) - np.min(base_preds))
        
        if agreement < 0.002:
            conf = 'high'
        elif agreement < 0.005:
            conf = 'medium'
        else:
            conf = 'low'
            
        ws = [lw, xw, cw, tw]
        m_names = ['lgbm', 'xgb', 'catboost', 'tabnet']
        dom = m_names[np.argmax(ws)]

        return EnsemblePrediction(
            ticker=ticker,
            final_prediction=final_pred,
            lgbm_prediction=l_p,
            xgb_prediction=x_p,
            catboost_prediction=c_p,
            tabnet_prediction=t_p,
            lgbm_weight=lw,
            xgb_weight=xw,
            catboost_weight=cw,
            tabnet_weight=tw,
            base_model_agreement=agreement,
            base_model_range=pred_range,
            ensemble_confidence=conf,
            dominant_model=dom
        )

    def predict_batch(
        self,
        X_batch: np.ndarray,
        tickers: list[str],
        feature_df: pd.DataFrame,
        prediction_date: str = ""
    ) -> list[EnsemblePrediction]:
        """
        Batch prediction for full universe.
        """
        n = len(X_batch)
        lgbm_preds = np.full(n, np.nan)
        xgb_preds = np.full(n, np.nan)
        cat_preds = np.full(n, np.nan)
        tab_preds = np.full(n, np.nan)
        
        X_df = pd.DataFrame(X_batch, columns=feature_df.columns)
        
        if self.lgbm_model:
            lgbm_preds = self.lgbm_model.predict(X_df)
            
        if self.xgb_model:
            dmatrix = xgb.DMatrix(X_df)
            xgb_preds = self.xgb_model.predict(dmatrix)
            
        if self.catboost_model:
            cat_preds = self.catboost_model.predict(X_df)
            
        if self.tabnet_model and self.tabnet_scaler:
            X_scaled = self.tabnet_scaler.transform(X_batch)
            X_scaled = np.nan_to_num(X_scaled, nan=0.0).astype(np.float32)
            tab_preds = self.tabnet_model.predict(X_scaled).flatten()
            
        base_preds_matrix = np.column_stack([lgbm_preds, xgb_preds, cat_preds, tab_preds])
        mean_preds = np.nanmean(base_preds_matrix, axis=1)
        
        # fill missing
        for i in range(4):
            mask = np.isnan(base_preds_matrix[:, i])
            base_preds_matrix[mask, i] = mean_preds[mask]
            
        if self.meta_model and self.meta_scaler:
            meta_feats = build_meta_feature_matrix(feature_df, self.meta_feature_cols)
            X_meta = np.hstack([base_preds_matrix, meta_feats])
            X_meta_scaled = self.meta_scaler.transform(X_meta)
            final_preds = self.meta_model.predict(X_meta_scaled)
            weights = self.meta_weights
            lw = weights.get('lgbm_weight', 0.25)
            xw = weights.get('xgb_weight', 0.25)
            cw = weights.get('catboost_weight', 0.25)
            tw = weights.get('tabnet_weight', 0.25)
        else:
            final_preds = mean_preds
            lw, xw, cw, tw = 0.25, 0.25, 0.25, 0.25

        results = []
        for i in range(n):
            l_p, x_p, c_p, t_p = base_preds_matrix[i]
            agreement = float(np.std([l_p, x_p, c_p, t_p]))
            pred_range = float(np.max([l_p, x_p, c_p, t_p]) - np.min([l_p, x_p, c_p, t_p]))
            
            if agreement < 0.002:
                conf = 'high'
            elif agreement < 0.005:
                conf = 'medium'
            else:
                conf = 'low'
                
            ws = [lw, xw, cw, tw]
            m_names = ['lgbm', 'xgb', 'catboost', 'tabnet']
            dom = m_names[np.argmax(ws)]
            
            results.append(
                EnsemblePrediction(
                    ticker=tickers[i],
                    final_prediction=float(final_preds[i]),
                    lgbm_prediction=float(l_p),
                    xgb_prediction=float(x_p),
                    catboost_prediction=float(c_p),
                    tabnet_prediction=float(t_p),
                    lgbm_weight=lw,
                    xgb_weight=xw,
                    catboost_weight=cw,
                    tabnet_weight=tw,
                    base_model_agreement=agreement,
                    base_model_range=pred_range,
                    ensemble_confidence=conf,
                    dominant_model=dom
                )
            )
            
        results.sort(key=lambda x: abs(x.final_prediction), reverse=True)
        return results

    def predict_with_uncertainty(
        self,
        X: np.ndarray,
        ticker: str,
        feature_df_row: pd.DataFrame,
        prediction_date: str = ""
    ):
        """
        Full prediction pipeline: ensemble + uncertainty.
        """
        ensemble_pred = self.predict_single(X, ticker, feature_df_row, prediction_date)
        
        unified_signal = None
        if self.uncertainty_calibrator and self.conformal_lgbm and self.quantile_suite:
            try:
                # 2. Conformal bound around ensemble prediction
                conf_pred = self.conformal_lgbm.predict(X, ensemble_pred.final_prediction)
                
                # 3. Quantile suite estimation
                X_df = pd.DataFrame(X, columns=feature_df_row.columns) if len(X.shape) == 2 else pd.DataFrame([X], columns=feature_df_row.columns)
                quant_pred = self.quantile_suite.predict(X_df)
                
                # 4. Synthesize unified signal
                unified_signal = self.uncertainty_calibrator.synthesize(
                    ensemble_pred,
                    conf_pred,
                    quant_pred
                )
            except Exception as e:
                logger.error(f"Error computing uncertainty for {ticker}: {e}")
            
        return ensemble_pred, unified_signal

    def get_model_health_report(self) -> dict:
        """
        Report on which models are loaded and operational.
        """
        rec = "full_trading"
        if not self.is_ready:
            rec = "halt"
        elif len(self.failed_models) > 0:
            rec = "reduced_confidence"
            
        return {
            'is_ready': self.is_ready,
            'loaded_models': self.loaded_models,
            'failed_models': self.failed_models,
            'fallback_active': not ('meta' in self.loaded_models),
            'meta_weights': self.meta_weights if self.meta_weights else {},
            'n_base_models': len([m for m in ['lgbm', 'xgb', 'catboost', 'tabnet'] if m in self.loaded_models]),
            'recommendation': rec
        }
