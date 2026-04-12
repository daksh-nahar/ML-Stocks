import numpy as np
import pandas as pd
import lightgbm as lgb
import logging
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance
from scipy import stats

from src.models.purged_cv import PurgedKFold

logger = logging.getLogger(__name__)

FEATURE_SELECTION_DIR = Path("models/feature_selection/")
FEATURE_SELECTION_DIR.mkdir(parents=True, exist_ok=True)

@dataclass
class FeatureSelectionResult:
    selected_features: list[str]
    eliminated_features: list[str]
    feature_scores: dict[str, float]
    selection_method: str
    n_original: int
    n_selected: int
    selection_metadata: dict


def compute_feature_importance_lgbm(
    X: pd.DataFrame,
    y: np.ndarray,
    n_estimators: int = 200
) -> dict[str, float]:
    """
    Fast LightGBM-based feature importance for initial screening.
    """
    cat_features = [c for c in X.columns if X.dtypes[c] == "object"]
    for c in cat_features:
        X[c] = X[c].astype('category')
        
    model = lgb.LGBMRegressor(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    model.fit(X, y)
    
    # Gain-based importance is more reliable than split count
    importances = model.booster_.feature_importance(importance_type='gain')
    importance_dict = {feat: float(imp) for feat, imp in zip(X.columns, importances)}
    
    return importance_dict


def compute_mutual_information(
    X: pd.DataFrame,
    y: np.ndarray,
    n_neighbors: int = 5
) -> dict[str, float]:
    """
    Compute mutual information between each feature and target.
    """
    # mutual_info_regression doesn't handle NaNs well, fill with 0 temporarily
    X_num = X.select_dtypes(include=[np.number]).fillna(0.0)
    
    # Limit samples for speed if very large
    if len(X_num) > 50000:
        idx = np.random.choice(len(X_num), 50000, replace=False)
        X_num = X_num.iloc[idx]
        y_samp = y[idx]
    else:
        y_samp = y
        
    mi_scores = mutual_info_regression(X_num, y_samp, n_neighbors=n_neighbors, random_state=42)
    return {feat: float(score) for feat, score in zip(X_num.columns, mi_scores)}


def detect_redundant_features(
    X: pd.DataFrame,
    correlation_threshold: float = 0.95,
    importance_dict: Optional[dict[str, float]] = None
) -> list[tuple[str, str, float]]:
    """
    Detect pairs of features with correlation > threshold.
    """
    X_num = X.select_dtypes(include=[np.number])
    corr_matrix = X_num.corr().abs()
    
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    
    redundant_pairs = []
    
    # Use importance dict to decide which to keep if provided, else arbitrary
    for col in upper_tri.columns:
        highly_correlated = upper_tri[col][upper_tri[col] > correlation_threshold]
        for row, corr_val in highly_correlated.items():
            feat_a, feat_b = row, col
            
            if importance_dict:
                imp_a = importance_dict.get(feat_a, 0.0)
                imp_b = importance_dict.get(feat_b, 0.0)
                if imp_a >= imp_b:
                    redundant_pairs.append((feat_a, feat_b, float(corr_val)))
                else:
                    redundant_pairs.append((feat_b, feat_a, float(corr_val)))
            else:
                redundant_pairs.append((feat_a, feat_b, float(corr_val)))
                
    return redundant_pairs


def boruta_feature_selection(
    X: pd.DataFrame,
    y: np.ndarray,
    n_iterations: int = 50,
    alpha: float = 0.05
) -> FeatureSelectionResult:
    """
    Boruta algorithm for feature selection implemented from scratch using LightGBM.
    """
    n_features = X.shape[1]
    features = list(X.columns)
    hits = np.zeros(n_features)
    
    for i in range(n_iterations):
        # Create shadow features
        X_shadow = X.copy()
        for col in X_shadow.columns:
            np.random.shuffle(X_shadow[col].values)
        X_shadow.columns = [f"shadow_{c}" for c in features]
        
        # Combine real and shadow
        X_combined = pd.concat([X, X_shadow], axis=1)
        
        # Train
        cat_features = [c for c in X_combined.columns if X_combined.dtypes[c] == "object" or X_combined.dtypes[c].name == 'category']
        for c in cat_features:
            X_combined[c] = X_combined[c].astype('category')
            
        model = lgb.LGBMRegressor(n_estimators=100, random_state=i, n_jobs=-1, max_depth=5)
        model.fit(X_combined, y)
        
        importances = model.booster_.feature_importance(importance_type='gain')
        real_imp = importances[:n_features]
        shadow_imp = importances[n_features:]
        
        max_shadow_imp = np.max(shadow_imp)
        
        hits += (real_imp > max_shadow_imp)
        
    # Binomial test
    # Null hypothesis: feature is as good as random (p=0.5 of beating max shadow)
    # We want features that beat max shadow significantly more than 50% of the time
    selected_features = []
    eliminated_features = []
    
    for i, f in enumerate(features):
        # probability of getting 'hits[i]' successes out of 'n_iterations' with p=0.5
        p_val_accept = stats.binom.sf(hits[i] - 1, n_iterations, 0.5)
        p_val_reject = stats.binom.cdf(hits[i], n_iterations, 0.5)
        
        # Bonferroni correction
        corrected_alpha = alpha / n_features
        
        if p_val_accept <= corrected_alpha:
            selected_features.append(f)
        elif p_val_reject <= corrected_alpha:
            eliminated_features.append(f)
        else:
            # Tentative, let's keep them conservatively
            selected_features.append(f)
            
    return FeatureSelectionResult(
        selected_features=selected_features,
        eliminated_features=eliminated_features,
        feature_scores={f: float(h) for f, h in zip(features, hits)},
        selection_method="boruta",
        n_original=n_features,
        n_selected=len(selected_features),
        selection_metadata={"n_iterations": n_iterations, "alpha": alpha}
    )


def recursive_feature_elimination_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    cv: "PurgedKFold",
    min_features: int = 20,
    step_pct: float = 0.10
) -> FeatureSelectionResult:
    """
    Recursive Feature Elimination with Cross-Validation.
    """
    current_features = list(X.columns)
    best_features = list(current_features)
    best_score = float('inf')
    
    def score_features(feats):
        X_sub = X[feats]
        # minimal cv loop
        rmses = []
        for train_idx, test_idx in cv.split(X_sub, y):
            X_tr, y_tr = X_sub.iloc[train_idx], y[train_idx]
            X_te, y_te = X_sub.iloc[test_idx], y[test_idx]
            
            cat_features = [c for c in X_tr.columns if X_tr.dtypes[c] == "object" or X_tr.dtypes[c].name == 'category']
            for c in cat_features:
                X_tr[c] = X_tr[c].astype('category')
                X_te[c] = X_te[c].astype('category')
                
            model = lgb.LGBMRegressor(n_estimators=100, random_state=42, n_jobs=-1, max_depth=5)
            model.fit(X_tr, y_tr)
            preds = model.predict(X_te)
            rmses.append(np.sqrt(mean_squared_error(y_te, preds)))
        return np.mean(rmses)
        
    score_0 = score_features(current_features)
    best_score = score_0
    logger.info(f"RFE CV Initial Score: {score_0:.5f} with {len(current_features)} features")
    
    while len(current_features) > min_features:
        # Get importances
        imp_dict = compute_feature_importance_lgbm(X[current_features], y, n_estimators=100)
        
        # Sort and remove bottom step_pct
        sorted_feats = sorted(imp_dict.keys(), key=lambda k: imp_dict[k])
        n_remove = max(1, int(len(current_features) * step_pct))
        
        if len(current_features) - n_remove < min_features:
            n_remove = len(current_features) - min_features
            
        next_features = sorted_feats[n_remove:]
        
        new_score = score_features(next_features)
        
        # If new score is not significantly worse (within 2% degradation)
        if new_score <= best_score * 1.02:
            current_features = next_features
            if new_score < best_score:
                best_score = new_score
                best_features = list(current_features)
            logger.info(f"RFE accepted removal. New size: {len(current_features)}, score: {new_score:.5f}")
        else:
            logger.info(f"RFE stopped. Score degraded to {new_score:.5f}. Restoring best features.")
            break
            
    eliminated = [f for f in X.columns if f not in best_features]
            
    return FeatureSelectionResult(
        selected_features=best_features,
        eliminated_features=eliminated,
        feature_scores={},
        selection_method="rfe_cv",
        n_original=X.shape[1],
        n_selected=len(best_features),
        selection_metadata={"best_score": float(best_score), "initial_score": float(score_0)}
    )


def select_features_pipeline(
    X: pd.DataFrame,
    y: np.ndarray,
    cv: "PurgedKFold",
    methods: list[str] = [
        'lgbm_importance',
        'mutual_information',
        'redundancy_removal',
        'rfe_cv'
    ],
    target_n_features: int = 80
) -> FeatureSelectionResult:
    """
    MASTER FEATURE SELECTION PIPELINE.
    """
    logger.info(f"Starting feature selection pipeline with {X.shape[1]} original features.")
    
    MANDATORY_FEATURES = [
        'close', 'volume', 'ca_risk_on_off_score',
        'ca_credit_stress_index', 'vol_regime_encoded',
        'realized_vol_21d', 'rsi_14', 'zscore_21'
    ]
    
    current_features = list(X.columns)
    
    # STAGE 1: lgbm_importance
    if 'lgbm_importance' in methods:
        imp_dict = compute_feature_importance_lgbm(X[current_features], y)
        sorted_feats = sorted(imp_dict.keys(), key=lambda k: imp_dict[k], reverse=True)
        # Top 120 or all if less
        keep_n = min(120, len(sorted_feats))
        current_features = sorted_feats[:keep_n]
        logger.info(f"After LGBM importance screening: {len(current_features)} features.")
        
    # STAGE 2: mutual_information
    if 'mutual_information' in methods:
        mi_dict = compute_mutual_information(X[current_features], y)
        sorted_feats = sorted(mi_dict.keys(), key=lambda k: mi_dict[k], reverse=True)
        keep_n = min(100, len(sorted_feats))
        current_features = sorted_feats[:keep_n]
        logger.info(f"After Mutual Information screening: {len(current_features)} features.")
        
    # STAGE 3: redundancy_removal
    if 'redundancy_removal' in methods:
        # Recompute MI for deciding which to keep
        mi_dict = compute_mutual_information(X[current_features], y)
        redundant_pairs = detect_redundant_features(X[current_features], 0.95, mi_dict)
        to_drop = set(pair[1] for pair in redundant_pairs)
        current_features = [f for f in current_features if f not in to_drop]
        logger.info(f"After redundancy removal: {len(current_features)} features.")
        
    # STAGE 4: rfe_cv
    if 'rfe_cv' in methods and len(current_features) > target_n_features:
        # Ensure mandatory features are in the mix if they exist in X
        run_features = list(set(current_features + [f for f in MANDATORY_FEATURES if f in X.columns]))
        rfe_result = recursive_feature_elimination_cv(X[run_features], y, cv, min_features=target_n_features)
        current_features = rfe_result.selected_features
        logger.info(f"After RFE CV: {len(current_features)} features.")
        
    # STAGE 5: MANDATORY FEATURES
    final_features = list(set(current_features + [f for f in MANDATORY_FEATURES if f in X.columns]))
    
    logger.info(f"Final selected features count: {len(final_features)}")
    
    with open(FEATURE_SELECTION_DIR / "selected_features.json", "w") as f:
        json.dump(final_features, f, indent=2)
        
    feature_scores_out = {}
    if 'lgbm_importance' in methods and 'imp_dict' in locals():
        feature_scores_out = imp_dict
        
    with open(FEATURE_SELECTION_DIR / "feature_scores.json", "w") as f:
        json.dump(feature_scores_out, f, indent=2)
        
    eliminated = [f for f in X.columns if f not in final_features]
        
    return FeatureSelectionResult(
        selected_features=final_features,
        eliminated_features=eliminated,
        feature_scores={},
        selection_method="pipeline",
        n_original=X.shape[1],
        n_selected=len(final_features),
        selection_metadata={"stages": methods}
    )
