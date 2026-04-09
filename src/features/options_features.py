import numpy as np
import pandas as pd

def make_options_features(df: pd.DataFrame, options_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Computes options-derived sentiment and volatility features.
    
    If `options_df` is not provided (or columns missing), features will 
    be initialized to 0.0 to prevent pipeline breakage, as non-US or 
    illiquid stocks often lack robust options data.
    """
    df = df.copy()
    
    # Defaults in case options data is sparse
    cols = ['iv_atm_30d', 'total_put_volume', 'total_call_volume', 'total_put_OI', 
            'total_call_OI', 'iv_25delta_put', 'iv_25delta_call', 'max_pain_price',
            'days_to_expiry']
            
    if options_df is not None:
        # Assuming options_df is indexed by date (or merged onto df before this is called)
        # For safety, if they were already merged, we just use the existing columns.
        for c in cols:
            if c not in df.columns:
                if c in options_df.columns:
                    df[c] = options_df[c]
                else:
                    df[c] = np.nan
    else:
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan

    # Forward fill options data (as it might not update daily identically)
    for c in cols:
        df[c] = df[c].ffill().fillna(0.0)

    # 1. IMPLIED VOLATILITY FEATURES
    iv = df['iv_atm_30d']
    df['iv_rank_252d'] = iv.rolling(252).rank(pct=True)
    
    cond_iv = [
        df['iv_rank_252d'] < 0.25,
        df['iv_rank_252d'] < 0.50,
        df['iv_rank_252d'] < 0.75,
        df['iv_rank_252d'] >= 0.75
    ]
    # encoded as 1 (low iv) to 4 (high iv)
    df['iv_regime'] = np.select(cond_iv, [1, 2, 3, 4], default=2)

    # 2. PUT/CALL RATIO SIGNALS
    df['pc_ratio_volume'] = df['total_put_volume'] / (df['total_call_volume'] + 1e-9)
    df['pc_ratio_oi'] = df['total_put_OI'] / (df['total_call_OI'] + 1e-9)
    
    df['pc_ratio_extreme_fear'] = (df['pc_ratio_volume'] > 1.5).astype(int)
    df['pc_ratio_extreme_greed'] = (df['pc_ratio_volume'] < 0.5).astype(int)
    
    pc_roll_mean = df['pc_ratio_volume'].rolling(63).mean()
    pc_roll_std = df['pc_ratio_volume'].rolling(63).std()
    df['pc_ratio_zscore_21d'] = (df['pc_ratio_volume'] - pc_roll_mean) / (pc_roll_std + 1e-9)

    # 3. OPTIONS-IMPLIED MOVE
    df['implied_move_pct'] = df['iv_atm_30d'] * np.sqrt(np.maximum(df['days_to_expiry'], 1) / 252)
    
    daily_returns = df['close'].pct_change()
    realized_vol_21d = daily_returns.rolling(21).std() * np.sqrt(252)
    df['realized_vs_implied'] = realized_vol_21d / (df['iv_atm_30d'] + 1e-9)

    # 4. MAX PAIN LEVEL
    df['max_pain_distance'] = (df['close'] - df['max_pain_price']) / (df['close'] + 1e-9)
    df['above_max_pain'] = (df['close'] > df['max_pain_price']).astype(int)
    
    max_pain_grav = (df['days_to_expiry'] < 5) & (df['max_pain_distance'].abs() > 0.02)
    df['max_pain_gravity_signal'] = max_pain_grav.astype(int)

    # 5. SKEW SIGNALS
    df['iv_skew_25d'] = df['iv_25delta_put'] - df['iv_25delta_call']
    
    skew_mean = df['iv_skew_25d'].rolling(63).mean()
    skew_std = df['iv_skew_25d'].rolling(63).std()
    skew_z = (df['iv_skew_25d'] - skew_mean) / (skew_std + 1e-9)
    # Fill NaN before cutting to ensure valid category
    skew_z = skew_z.fillna(0)
    
    # skew_regime encoded as [-2, 2] integer
    bins = [-np.inf, -1.0, -0.5, 0.5, 1.0, np.inf]
    df['skew_regime'] = pd.cut(skew_z, bins=bins, labels=[-2, -1, 0, 1, 2]).fillna(0).astype(int)

    # Clean up any potential infs from division by zero
    cols_to_clean = ['pc_ratio_volume', 'pc_ratio_oi', 'pc_ratio_zscore_21d', 
                     'realized_vs_implied', 'max_pain_distance', 'skew_regime']
    for c in cols_to_clean:
        df[c] = df[c].replace([np.inf, -np.inf], 0.0).fillna(0.0)

    return df
