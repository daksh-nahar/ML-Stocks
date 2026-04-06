import numpy as np
import pandas as pd

def add_liquidity_features(df: pd.DataFrame) -> pd.DataFrame:
    """Group 1: Add vectorized liquidity microstructure features."""
    df = df.copy()
    
    # Pre-computations
    ret = df['close'].pct_change()
    ret_diff = df['close'].diff()
    dvol = df['close'] * df['volume']
    
    # 1. Amihud Illiquidity Ratio
    amihud = np.abs(ret) / (dvol + 1e-9)
    amihud_5d = amihud.rolling(5).mean()
    amihud_63d = amihud.rolling(63).mean()
    df['amihud_5d'] = amihud_5d
    df['amihud_21d'] = amihud.rolling(21).mean()
    df['amihud_63d'] = amihud_63d
    df['amihud_change'] = (amihud_5d / (amihud_63d + 1e-15)) - 1.0

    # 2. Kyle's Lambda Approximation (rolling OLS)
    # price_change ~ signed_volume + const. Slope = Cov(X,Y)/Var(X)
    signed_vol = np.sign(ret_diff) * df['volume']
    cov_xy = ret_diff.rolling(21).cov(signed_vol)
    var_x = signed_vol.rolling(21).var()
    kyle_lambda_21d = np.abs(cov_xy / (var_x + 1e-9))
    kyle_lambda_63d = np.abs(ret_diff.rolling(63).cov(signed_vol) / (signed_vol.rolling(63).var() + 1e-9))
    
    df['kyle_lambda_21d'] = kyle_lambda_21d
    df['kyle_lambda_change_63d'] = (kyle_lambda_21d / (kyle_lambda_63d + 1e-15)) - 1.0

    # 3. Roll's Effective Spread
    dp = df['close'].diff()
    dp_cov = dp.rolling(21).cov(dp.shift(1))
    roll_spread = 2 * np.sqrt(np.maximum(0, -dp_cov))
    df['roll_spread'] = roll_spread
    df['roll_spread_pct'] = roll_spread / df['close']

    # 4. Corwin-Schultz High-Low Spread Estimator
    hl_log = np.log(df['high'] / df['low']) ** 2
    beta = hl_log + hl_log.shift(1)
    
    h2 = df['high'].rolling(2).max()
    l2 = df['low'].rolling(2).min()
    gamma = np.log(h2 / l2) ** 2
    
    k = 3 - 2 * np.sqrt(2)
    alpha_term1 = (np.sqrt(2 * np.maximum(beta, 0)) - np.sqrt(np.maximum(beta, 0))) / k
    alpha_term2 = np.sqrt(np.maximum(gamma / k, 0))
    alpha = alpha_term1 - alpha_term2
    alpha = np.maximum(alpha, 0)
    
    cs_spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    df['corwin_schultz_spread_21d'] = cs_spread.rolling(21).mean()

    # 5. Dollar Volume Percentile Rank
    df['dvol_rank_63d'] = dvol.rolling(63).rank(pct=True)
    df['dvol_rank_252d'] = dvol.rolling(252).rank(pct=True)
    df['dvol_rank_jump'] = df['dvol_rank_63d'] - df['dvol_rank_252d']

    return df

def add_order_flow_features(df: pd.DataFrame) -> pd.DataFrame:
    """Group 2: Add vectorized order flow and position features."""
    df = df.copy()
    
    # 6. Tick Rule Signed Volume (OFI)
    sign_t = np.sign(df['close'].diff())
    signed_volume = sign_t * df['volume']
    
    df['ofi_1d'] = signed_volume
    df['ofi_5d'] = signed_volume.rolling(5).sum()
    ofi_21d = signed_volume.rolling(21).sum()
    df['ofi_21d'] = ofi_21d
    
    vol_mean_63d = np.abs(signed_volume).rolling(63).mean()
    df['ofi_ratio'] = df['ofi_5d'] / (vol_mean_63d + 1e-9)
    df['ofi_zscore_21d'] = (ofi_21d - ofi_21d.rolling(63).mean()) / (ofi_21d.rolling(63).std() + 1e-9)

    # 7. Volume Weighted Price Pressure
    buyer_volume = np.where(df['close'] > df['open'], df['volume'], 0)
    seller_volume = np.where(df['close'] < df['open'], df['volume'], 0)
    
    vol_sum_5d = df['volume'].rolling(5).sum() + 1e-9
    df['buy_pressure_5d'] = pd.Series(buyer_volume).rolling(5).sum() / vol_sum_5d
    df['sell_pressure_5d'] = pd.Series(seller_volume).rolling(5).sum() / vol_sum_5d
    df['net_pressure_5d'] = df['buy_pressure_5d'] - df['sell_pressure_5d']

    # 8. Intraday Price Position
    position = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-9)
    df['intraday_position_5d'] = position.rolling(5).mean()

    # 9. Gap and Trap Signals
    prev_close = df['close'].shift(1)
    gap_up = (df['open'] - prev_close) / prev_close
    is_gap_up = gap_up > 0.005
    gap_filled = is_gap_up & (df['low'] <= prev_close)
    gap_continuation = is_gap_up & (df['close'] > df['open'])

    df['gap_up_5d_count'] = is_gap_up.astype(float).rolling(5).sum()
    df['gap_fill_rate_21d'] = gap_filled.astype(float).rolling(21).mean()
    df['gap_continuation_rate_21d'] = gap_continuation.astype(float).rolling(21).mean()

    # 10. Overnight vs Intraday Return
    overnight_return = (df['open'] - prev_close) / prev_close
    intraday_return = (df['close'] - df['open']) / (df['open'] + 1e-9)
    
    overnight_mom_5d = overnight_return.rolling(5).sum()
    intraday_mom_5d = intraday_return.rolling(5).sum()
    
    df['overnight_momentum_5d'] = overnight_mom_5d
    df['intraday_momentum_5d'] = intraday_mom_5d
    df['overnight_vs_intraday'] = overnight_mom_5d - intraday_mom_5d

    return df

def add_volatility_microstructure(df: pd.DataFrame) -> pd.DataFrame:
    """Group 3: Add advanced volatility estimators and higher moments."""
    df = df.copy()
    
    # 11. Garman-Klass Volatility
    log_hl = np.log(df['high'] / df['low']) ** 2
    log_co = np.log(df['close'] / df['open']) ** 2
    
    gk_daily = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    
    gk_5d = np.sqrt(252 * np.maximum(gk_daily.rolling(5).mean(), 0))
    gk_21d = np.sqrt(252 * np.maximum(gk_daily.rolling(21).mean(), 0))
    gk_63d = np.sqrt(252 * np.maximum(gk_daily.rolling(63).mean(), 0))
    
    df['gk_5d'] = gk_5d
    df['gk_21d'] = gk_21d
    df['gk_63d'] = gk_63d
    df['gk_ratio'] = gk_5d / (gk_63d + 1e-9)

    # 12. Yang-Zhang Volatility
    prev_close = df['close'].shift(1)
    ho = np.log(df['high'] / df['open'])
    lo = np.log(df['low'] / df['open'])
    co = np.log(df['close'] / df['open'])
    oc_prev = np.log(df['open'] / prev_close)
    cc_prev = np.log(df['close'] / prev_close)
    
    rs_var = ho * (ho - co) + lo * (lo - co)
    
    def compute_yz_window(window: int) -> pd.Series:
        var_o = oc_prev.rolling(window).var(ddof=1)
        var_c = co.rolling(window).var(ddof=1)
        var_rs_curr = rs_var.rolling(window).mean()
        
        k = 0.34 / (1.34 + (window + 1) / (window - 1))
        # Handle var < 0 due to float imprecision
        yz_sq = var_o + k * var_c + (1 - k) * var_rs_curr
        return np.sqrt(252 * np.maximum(yz_sq, 0))

    df['yz_5d'] = compute_yz_window(5)
    df['yz_21d'] = compute_yz_window(21)

    # 13. Volatility of Volatility (VoV)
    daily_returns = df['close'].pct_change()
    vol_21d = daily_returns.rolling(21).std() * np.sqrt(252)
    vov_21d = vol_21d.rolling(21).std()
    
    df['vov_21d'] = vov_21d
    df['vov_zscore'] = (vov_21d - vov_21d.rolling(252).mean()) / (vov_21d.rolling(252).std() + 1e-9)

    # 14. Realized Skewness & Kurtosis
    df['skew_21d'] = daily_returns.rolling(21).skew()
    df['kurt_21d'] = daily_returns.rolling(21).kurt()
    df['skew_zscore_63d'] = (df['skew_21d'] - df['skew_21d'].rolling(63).mean()) / (df['skew_21d'].rolling(63).std() + 1e-9)

    return df

def make_microstructure_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run all microstructure feature pipelines cleanly."""
    if len(df) < 252:
        # We need at least one year of data
        return df
        
    df = add_liquidity_features(df)
    df = add_order_flow_features(df)
    df = add_volatility_microstructure(df)
    return df
