import pandas as pd
import numpy as np

def prepare_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes 5 simultaneous targets for Phase 3 models and assigns 
    label quality weighting.
    """
    df = df.sort_values(["ticker", "date"]).copy()
    g = df.groupby("ticker", group_keys=False)

    # Base volatility for risk-adjusted calculations
    vol_21d = g["close"].apply(lambda x: x.pct_change().rolling(21).std()).reset_index(level=0, drop=True)
    
    # 1. RAW RETURN (5d forward projection)
    df["target_5d_return"] = g["close"].shift(-5) / df["close"] - 1.0
    
    # 2. RISK-ADJUSTED RETURN
    # Project 5d forward return normalized by current prevailing volatility regime
    # * sqrt(5) to annualize appropriately vs daily vol if needed, but simple division is ok.
    df["target_5d_sharpe"] = df["target_5d_return"] / (vol_21d * np.sqrt(5) + 1e-9)

    # 3. DIRECTION
    df["target_direction"] = (df["target_5d_return"] > 0.0).astype(int)
    
    # To calculate Alpha, we need the SPY baseline benchmark.
    spy_df = df[df["ticker"] == "SPY"][["date", "target_5d_return"]].rename(columns={"target_5d_return": "spy_5d_return"})
    if spy_df.empty:
        df["spy_5d_return"] = 0.0
    else:
        df = df.merge(spy_df, on="date", how="left")
        df["spy_5d_return"] = df["spy_5d_return"].ffill().fillna(0.0)
        
    # 5. EXCESS RETURN OVER SPY (Primary Target)
    df["target_alpha_5d"] = df["target_5d_return"] - df["spy_5d_return"]
    
    # 4. QUINTILE RANK
    # Applied globally cross-sectionally per date
    def qcut_safe(x):
        if len(x.dropna()) < 5:
            return pd.Series(2, index=x.index) # Default to middle quintile if lacking data
        # pd.qcut can fail if too many identical values (e.g. 0.0), use rank
        return pd.qcut(x.rank(method='first'), 5, labels=[0, 1, 2, 3, 4])
        
    df["target_quintile"] = df.groupby("date")["target_5d_return"].transform(qcut_safe).astype(float)
    
    # LABEL QUALITY WEIGHTING
    # Samples near the center of return distribution are noise.
    # We assign higher weights to extreme 75th percentile outcomes.
    def weight_fn(x):
        pct_75 = x.abs().quantile(0.75)
        is_extreme = (x.abs() > pct_75).astype(float)
        return is_extreme * 0.5 + 0.5
        
    df["label_weight"] = df.groupby("ticker")["target_5d_return"].transform(weight_fn)
    
    # Ensure no NaN drops in labels (unrealized future data becomes NaN)
    # The training scripts must drop these NaNs manually via `.dropna(subset=['target_alpha_5d'])` 
    # instead of filling with 0, which would distort supervised training.
    
    df.drop(columns=["spy_5d_return"], inplace=True)
    return df

def create_train_val_cal_split(
    X: np.ndarray,
    y: np.ndarray,
    val_size: int = 63,
    cal_size: int = 252,
    gap_size: int = 5
) -> dict:
    """
    Create chronological train/validation/calibration split.
    """
    n_samples = len(X)
    
    # Needs enough samples for val, cal, and 2 gaps
    min_required = val_size + cal_size + (2 * gap_size) + 100
    if n_samples < min_required:
        raise ValueError(f"Not enough samples ({n_samples}) for split. Need >= {min_required}")
        
    cal_start = n_samples - cal_size
    val_start = cal_start - gap_size - val_size
    train_end = val_start - gap_size
    
    X_train = X[:train_end]
    y_train = y[:train_end]
    
    X_val = X[val_start:val_start + val_size]
    y_val = y[val_start:val_start + val_size]
    
    X_cal = X[cal_start:]
    y_cal = y[cal_start:]
    
    return {
        'X_train': X_train, 'y_train': y_train,
        'X_val': X_val,     'y_val': y_val,
        'X_cal': X_cal,     'y_cal': y_cal,
        'train_size': len(X_train),
        'val_size': len(X_val),
        'cal_size': len(X_cal),
        'split_metadata': {
            'train_end_idx': train_end,
            'val_start_idx': val_start,
            'cal_start_idx': cal_start
        }
    }

def create_binary_labels(
    y_continuous: np.ndarray,
    threshold: float = 0.0
) -> np.ndarray:
    """
    Convert continuous return targets to binary win/loss labels.
    """
    return (y_continuous > threshold).astype(int)
