import pandas as pd
import numpy as np
import yfinance as yf
import logging
import json
import os
import time
from pathlib import Path
from datetime import datetime, timedelta
from scipy import stats
from typing import Optional

logger = logging.getLogger(__name__)

CROSS_ASSET_UNIVERSE = {
    # Equity Indices
    "SPY":  "sp500_etf",
    "QQQ":  "nasdaq_etf", 
    "IWM":  "russell2000_etf",
    "DIA":  "dow_etf",
    "VTV":  "value_etf",
    "VUG":  "growth_etf",
    
    # Fixed Income
    "TLT":  "longbond_etf",
    "IEF":  "midbond_etf",
    "SHY":  "shortbond_etf",
    "HYG":  "highyield_etf",
    "LQD":  "investgrade_etf",
    "TIP":  "tips_etf",
    
    # Commodities
    "GLD":  "gold_etf",
    "SLV":  "silver_etf",
    "USO":  "oil_etf",
    "DBA":  "agriculture_etf",
    
    # Volatility
    "VIXY": "vix_etf",
    "UVXY": "vix_2x_etf",
    
    # Dollar & International
    "UUP":  "dollar_etf",
    "EEM":  "emerging_etf",
    "EFA":  "developed_etf",
    
    # Sectors (GICS)
    "XLF":  "sector_financials",
    "XLK":  "sector_tech",
    "XLE":  "sector_energy",
    "XLV":  "sector_health",
    "XLI":  "sector_industrial",
    "XLY":  "sector_consumer_disc",
    "XLP":  "sector_consumer_staples",
    "XLU":  "sector_utilities",
    "XLRE": "sector_realestate",
    "XLB":  "sector_materials",
    "XLC":  "sector_communication",
}

def fetch_cross_asset_data(
    lookback_days: int = 504,
    cache_dir: str = "data/cross_asset/",
    force_refresh: bool = False
) -> dict[str, pd.DataFrame]:
    """
    Fetch OHLCV data for all cross-asset instruments.
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    result = {}
    
    tickers = list(CROSS_ASSET_UNIVERSE.keys())
    
    for ticker in tickers:
        cache_file = os.path.join(cache_dir, f"{ticker}_{today}.parquet")
        if not force_refresh and os.path.exists(cache_file):
            try:
                df = pd.read_parquet(cache_file)
                result[ticker] = df
                continue
            except Exception as e:
                logger.warning(f"Failed to read cache for {ticker}: {e}")
                
        # Fetch missing tickers from yfinance using batch
        missing_tickers = [t for t in tickers if t not in result]
        if missing_tickers:
            try:
                from src.data.fetch_yf import fetch_cross_asset_yf
                start_date = (datetime.now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
                
                # Using 10y period to cover the 504 days safely
                yf_data = fetch_cross_asset_yf(missing_tickers, period="10y", interval="1d")
                
                for t, df in yf_data.items():
                    # Filter by start_date
                    if not df.empty:
                        df = df[df.index >= pd.Timestamp(start_date)]
                    result[t] = df
                    cache_file = os.path.join(cache_dir, f"{t}_{today}.parquet")
                    df.to_parquet(cache_file)
            except Exception as e:
                logger.warning(f"Error in batch fetch from yfinance: {e}")
                for t in missing_tickers:
                    result[t] = pd.DataFrame(columns=['open', 'high', 'low', 'close', 'volume'])
                    
    return result

def align_cross_asset_dates(
    cross_asset_dict: dict[str, pd.DataFrame],
    reference_index: pd.DatetimeIndex
) -> dict[str, pd.DataFrame]:
    """
    Align all cross-asset DataFrames to the same date index.
    """
    aligned = {}
    for ticker, df in cross_asset_dict.items():
        if df.empty:
            df2 = pd.DataFrame(0.0, index=reference_index, columns=['open', 'high', 'low', 'close', 'volume'])
        else:
            df2 = df.reindex(reference_index)
            df2 = df2.ffill().bfill().fillna(0.0)
        assert df2.isna().sum().sum() == 0, f"NaNs remain in {ticker} after alignment"
        aligned[ticker] = df2
    return aligned

def _get_close(ca: dict[str, pd.DataFrame], tk: str) -> pd.Series:
    if tk in ca and 'close' in ca[tk].columns and not ca[tk].empty:
        return ca[tk]['close']
    idx = next(iter(ca.values())).index if ca else pd.DatetimeIndex([])
    return pd.Series(0.0, index=idx)

def compute_risk_on_off_score(
    cross_asset: dict[str, pd.DataFrame]
) -> pd.Series:
    ro = pd.DataFrame({tk: _get_close(cross_asset, tk).pct_change(21) for tk in ["IWM", "HYG", "EEM"]})
    ro_z = (ro - ro.rolling(252, min_periods=1).mean()) / (ro.rolling(252, min_periods=1).std() + 1e-9)
    risk_on_momentum = ro_z.mean(axis=1)
    
    rf = pd.DataFrame({tk: _get_close(cross_asset, tk).pct_change(21) for tk in ["TLT", "GLD", "UUP", "VIXY"]})
    rf_z = (rf - rf.rolling(252, min_periods=1).mean()) / (rf.rolling(252, min_periods=1).std() + 1e-9)
    risk_off_momentum = rf_z.mean(axis=1)
    
    score = risk_on_momentum - risk_off_momentum
    normalized_score = np.tanh(score)
    normalized_score.name = 'ca_risk_on_off_score'
    
    result = normalized_score.to_frame()
    result = result.ffill().fillna(0)
    return result['ca_risk_on_off_score']

def compute_credit_stress_index(
    cross_asset: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    hyg_return_21 = _get_close(cross_asset, "HYG").pct_change(21)
    spy_return_21 = _get_close(cross_asset, "SPY").pct_change(21)
    lqd_return_21 = _get_close(cross_asset, "LQD").pct_change(21)
    
    credit_lead = hyg_return_21 - spy_return_21
    quality_spread = lqd_return_21 - hyg_return_21
    
    stress_index = (quality_spread - quality_spread.rolling(252, min_periods=1).mean()) / (quality_spread.rolling(252, min_periods=1).std() + 1e-9)
    
    credit_stress_signal = pd.Series(0, index=stress_index.index)
    credit_stress_signal[stress_index > 2.0] = -1
    credit_stress_signal[stress_index < -1.0] = 1
    
    result = pd.DataFrame({
        'ca_credit_stress_index': stress_index,
        'ca_credit_stress_signal': credit_stress_signal
    })
    result = result.ffill().fillna(0)
    return result

def compute_rate_regime(
    cross_asset: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    ief_return_21 = _get_close(cross_asset, "IEF").pct_change(21)
    tlt_return_21 = _get_close(cross_asset, "TLT").pct_change(21)
    curve_slope = ief_return_21 - tlt_return_21
    
    tlt_momentum_63 = _get_close(cross_asset, "TLT").pct_change(63)
    rate_direction = pd.Series(0, index=tlt_momentum_63.index)
    rate_direction[tlt_momentum_63 > 0.02] = 1
    rate_direction[tlt_momentum_63 < -0.02] = -1
    
    tip_return_21 = _get_close(cross_asset, "TIP").pct_change(21)
    real_rate_proxy = ief_return_21 - tip_return_21
    
    tip_return_63 = _get_close(cross_asset, "TIP").pct_change(63)
    ief_return_63 = _get_close(cross_asset, "IEF").pct_change(63)
    breakeven_proxy = tip_return_63 - ief_return_63
    
    result = pd.DataFrame({
        'ca_curve_slope': curve_slope,
        'ca_rate_direction_encoded': rate_direction,
        'ca_real_rate_proxy': real_rate_proxy,
        'ca_breakeven_proxy': breakeven_proxy
    })
    result = result.ffill().fillna(0)
    return result

def compute_volatility_regime(
    cross_asset: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    vixy_close = _get_close(cross_asset, "VIXY")
    vix_percentile = vixy_close.rolling(252, min_periods=1).rank(pct=True)
    
    vol_regime = pd.Series(1, index=vixy_close.index)
    vol_regime[vix_percentile < 0.25] = 0
    vol_regime[vix_percentile >= 0.75] = 2
    
    uvxy_return_5d = _get_close(cross_asset, "UVXY").pct_change(5)
    vixy_return_5d = vixy_close.pct_change(5)
    vix_term_structure = uvxy_return_5d - vixy_return_5d
    
    vvix_proxy = vixy_close.pct_change().rolling(21, min_periods=1).std()
    
    vol_spike_signal = (vix_percentile > 0.90).astype(int)
    vol_crush_signal = (vix_percentile < 0.10).astype(int)
    
    result = pd.DataFrame({
        'ca_vix_percentile': vix_percentile,
        'ca_vol_regime_encoded': vol_regime,
        'ca_vix_term_structure': vix_term_structure,
        'ca_vvix_proxy': vvix_proxy,
        'ca_vol_spike_signal': vol_spike_signal,
        'ca_vol_crush_signal': vol_crush_signal
    })
    result = result.ffill().fillna(0)
    return result

def compute_equity_breadth(
    cross_asset: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    sectors = ["XLF", "XLK", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLRE", "XLB", "XLC"]
    sector_closes = pd.DataFrame({s: _get_close(cross_asset, s) for s in sectors})
    
    sma_50 = sector_closes.rolling(50, min_periods=1).mean()
    sma_200 = sector_closes.rolling(200, min_periods=1).mean()
    
    above_sma50 = (sector_closes > sma_50).sum(axis=1)
    above_sma200 = (sector_closes > sma_200).sum(axis=1)
    
    sector_breadth_50 = above_sma50 / 11.0
    sector_breadth_200 = above_sma200 / 11.0
    
    breadth_thrust = pd.Series(0, index=sector_breadth_50.index)
    lows = sector_breadth_50.rolling(10, min_periods=1).min()
    highs = sector_breadth_50.rolling(10, min_periods=1).max()
    thrust_condition = (lows < 0.40) & (highs > 0.70)
    breadth_thrust[thrust_condition] = 1
    
    sector_returns_21 = sector_closes.pct_change(21)
    sector_dispersion = sector_returns_21.std(axis=1)
    
    sector_returns_63 = sector_closes.pct_change(63)
    ranks = sector_returns_63.rank(axis=1, ascending=False)
    rotation_signals = pd.DataFrame(0, index=ranks.index, columns=ranks.columns)
    rotation_signals[ranks <= 3] = 1
    rotation_signals[ranks >= 9] = -1
    
    cyclical_mom = sector_returns_21[["XLF", "XLI", "XLY", "XLE"]].mean(axis=1)
    defensive_mom = sector_returns_21[["XLP", "XLU", "XLV"]].mean(axis=1)
    risk_appetite_raw = cyclical_mom - defensive_mom
    risk_appetite = (risk_appetite_raw - risk_appetite_raw.rolling(252, min_periods=1).mean()) / (risk_appetite_raw.rolling(252, min_periods=1).std() + 1e-9)
    
    result = pd.DataFrame({
        'ca_sector_breadth_50': sector_breadth_50,
        'ca_sector_breadth_200': sector_breadth_200,
        'ca_breadth_thrust': breadth_thrust,
        'ca_sector_dispersion': sector_dispersion,
        'ca_risk_appetite': risk_appetite
    })
    
    for sec in sectors:
        result[f'ca_sector_rotation_{sec}'] = rotation_signals[sec]
        
    result = result.ffill().fillna(0)
    return result

def compute_dollar_commodity_signals(
    cross_asset: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    uup_ret_21 = _get_close(cross_asset, "UUP").pct_change(21)
    dollar_strength_z = (uup_ret_21 - uup_ret_21.rolling(252, min_periods=1).mean()) / (uup_ret_21.rolling(252, min_periods=1).std() + 1e-9)
    
    gld_close = _get_close(cross_asset, "GLD")
    spy_close = _get_close(cross_asset, "SPY")
    gold_spy_ratio = gld_close / (spy_close + 1e-9)
    gold_spy_ratio_momentum = gold_spy_ratio.pct_change(63)
    
    uso_momentum_21 = _get_close(cross_asset, "USO").pct_change(21)
    oil_regime_encoded = pd.Series(0, index=uso_momentum_21.index)
    oil_regime_encoded[uso_momentum_21 > 0.10] = -1
    oil_regime_encoded[uso_momentum_21 < -0.10] = -1
    
    infl_basket = pd.DataFrame({tk: _get_close(cross_asset, tk).pct_change(21) for tk in ["GLD", "SLV", "USO", "DBA"]}).mean(axis=1)
    commodity_inflation_z = (infl_basket - infl_basket.rolling(252, min_periods=1).mean()) / (infl_basket.rolling(252, min_periods=1).std() + 1e-9)
    
    result = pd.DataFrame({
        'ca_dollar_strength_z': dollar_strength_z,
        'ca_gold_spy_ratio_momentum': gold_spy_ratio_momentum,
        'ca_oil_regime_encoded': oil_regime_encoded,
        'ca_commodity_inflation_z': commodity_inflation_z
    })
    result = result.ffill().fillna(0)
    return result

def compute_intermarket_divergences(
    cross_asset: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    spy_return_21 = _get_close(cross_asset, "SPY").pct_change(21)
    tlt_return_21 = _get_close(cross_asset, "TLT").pct_change(21)
    
    stock_bond_divergence = pd.Series(0, index=spy_return_21.index)
    stock_bond_divergence[(spy_return_21 > 0) & (tlt_return_21 > 0)] = 1
    stock_bond_divergence[(spy_return_21 < 0) & (tlt_return_21 < 0)] = -1
    
    iwm_spy_ratio_momentum = (_get_close(cross_asset, "IWM") / (_get_close(cross_asset, "SPY") + 1e-9)).pct_change(21)
    small_large_divergence_z = (iwm_spy_ratio_momentum - iwm_spy_ratio_momentum.rolling(252, min_periods=1).mean()) / (iwm_spy_ratio_momentum.rolling(252, min_periods=1).std() + 1e-9)
    
    vtv_vug_ratio_momentum = (_get_close(cross_asset, "VTV") / (_get_close(cross_asset, "VUG") + 1e-9)).pct_change(21)
    value_growth_divergence_z = (vtv_vug_ratio_momentum - vtv_vug_ratio_momentum.rolling(252, min_periods=1).mean()) / (vtv_vug_ratio_momentum.rolling(252, min_periods=1).std() + 1e-9)
    
    efa_spy_relative = _get_close(cross_asset, "EFA").pct_change(21) - spy_return_21
    us_intl_divergence_z = (efa_spy_relative - efa_spy_relative.rolling(252, min_periods=1).mean()) / (efa_spy_relative.rolling(252, min_periods=1).std() + 1e-9)
    
    result = pd.DataFrame({
        'ca_stock_bond_divergence': stock_bond_divergence,
        'ca_small_large_divergence_z': small_large_divergence_z,
        'ca_value_growth_divergence_z': value_growth_divergence_z,
        'ca_us_intl_divergence_z': us_intl_divergence_z
    })
    result = result.ffill().fillna(0)
    return result

def build_cross_asset_features(
    reference_index: pd.DatetimeIndex,
    lookback_days: int = 504,
    cache_dir: str = "data/cross_asset/",
    sector: str = ""
) -> pd.DataFrame:
    """
    MASTER FUNCTION - Call this from make_features.py
    """
    start_time = time.time()
    
    raw_data = fetch_cross_asset_data(lookback_days, cache_dir)
    data = align_cross_asset_dates(raw_data, reference_index)
    
    risk_on_off = compute_risk_on_off_score(data)
    credit = compute_credit_stress_index(data)
    rates = compute_rate_regime(data)
    vol = compute_volatility_regime(data)
    breadth = compute_equity_breadth(data)
    dollar = compute_dollar_commodity_signals(data)
    diverg = compute_intermarket_divergences(data)
    
    result = pd.concat([
        risk_on_off, credit, rates, vol, breadth, dollar, diverg
    ], axis=1)
    
    if sector and f'ca_sector_rotation_{sector}' in result.columns:
        result['ca_sector_rotation_signal'] = result[f'ca_sector_rotation_{sector}']
    else:
        result['ca_sector_rotation_signal'] = 0
        
    cols_to_drop = [c for c in result.columns if c.startswith('ca_sector_rotation_') and c != 'ca_sector_rotation_signal']
    result = result.drop(columns=cols_to_drop)
    
    result = result.ffill().fillna(0)
    assert result.index.equals(reference_index)
    assert result.isna().sum().sum() == 0
    
    logger.info(f"Cross-asset features: {len(result.columns)} columns")
    logger.info(f"Successfully fetched {len(raw_data)} cross-asset tickers")
    logger.info(f"Cross-asset computation time: {time.time() - start_time:.2f}s")
    
    return result
