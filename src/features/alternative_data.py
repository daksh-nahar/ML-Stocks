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

def compute_earnings_signals(
    df: pd.DataFrame,
    ticker: str
) -> pd.DataFrame:
    """
    EARNINGS PROXIMITY AND POST-EARNINGS DRIFT SIGNALS
    
    Data source: yfinance ticker.calendar (free, no API key)
    
    Implementation:
    1. Fetches exact earnings dates via yfinance.
    2. Computes proximity to earnings (within 7d, 14d, 30d).
    3. Infers historical earnings dates by detecting volume spikes 
       combined with overnight gaps.
    4. Tracks Post-Earnings Announcement Drift (PEAD), identifying 
       whether the stock exhibits positive or negative momentum post-earnings.
    5. Flags pre-earnings caution periods when the stock has run up 
       significantly ahead of an earnings print on low volume.
    """
    next_earnings = None
    try:
        cal = yf.Ticker(ticker).calendar
        if isinstance(cal, pd.DataFrame) and 'Earnings Date' in cal.index:
            dates = cal.loc['Earnings Date']
            next_earnings = pd.to_datetime(dates[0] if isinstance(dates, list) else dates).tz_localize(None)
        elif isinstance(cal, dict) and 'Earnings Date' in cal:
            dates = cal['Earnings Date']
            next_earnings = pd.to_datetime(dates[0] if isinstance(dates, list) else dates).tz_localize(None)
    except Exception as e:
        logger.debug(f"Could not fetch earnings date for {ticker}: {e}")
        
    result = pd.DataFrame(index=df.index)
    current_dates = pd.Series(df.index).dt.tz_localize(None)
    
    if next_earnings is not None:
        days_to_earnings = (next_earnings - current_dates).dt.days
        result['alt_days_to_earnings_proxy'] = days_to_earnings.values
        result['alt_earnings_within_7d'] = ((days_to_earnings > 0) & (days_to_earnings <= 7)).astype(int).values
        result['alt_earnings_within_14d'] = ((days_to_earnings > 0) & (days_to_earnings <= 14)).astype(int).values
        result['alt_earnings_within_30d'] = ((days_to_earnings > 0) & (days_to_earnings <= 30)).astype(int).values
    else:
        result['alt_days_to_earnings_proxy'] = 0
        result['alt_earnings_within_7d'] = 0
        result['alt_earnings_within_14d'] = 0
        result['alt_earnings_within_30d'] = 0
        
    vol = df.get('volume', pd.Series(1, index=df.index))
    close = df.get('close', pd.Series(1, index=df.index))
    open_p = df.get('open', pd.Series(1, index=df.index))
    
    vol_spike = vol > 2.5 * vol.rolling(21, min_periods=1).mean()
    prev_close = close.shift(1)
    gap_pct = (open_p - prev_close) / (prev_close + 1e-9)
    gap_event = gap_pct.abs() > 0.04
    likely_earnings = (vol_spike & gap_event).astype(int)
    result['alt_likely_earnings_day'] = likely_earnings
    
    forward_3d = close.shift(-3) / (close + 1e-9) - 1
    forward_5d = close.shift(-5) / (close + 1e-9) - 1
    
    pead_signal = pd.Series(0, index=df.index)
    earnings_days = likely_earnings[likely_earnings == 1].index
    if len(earnings_days) > 0:
        hist_pead = []
        for i, idx in enumerate(df.index):
            if idx in earnings_days:
                hist_pead.append(forward_5d.loc[idx])
            
            if len(hist_pead) > 0:
                mean_pead = np.mean(hist_pead)
                std_pead = np.std(hist_pead)
                if std_pead < 2 * abs(mean_pead):
                    if mean_pead > 0:
                        pead_signal.iloc[i] = 1
                    elif mean_pead < 0:
                        pead_signal.iloc[i] = -1
                        
    result['alt_pead_signal'] = pead_signal
    
    recent_return = close / (close.shift(5) + 1e-9) - 1
    pre_earnings_caution = (result['alt_earnings_within_7d'] == 1) & (recent_return > 0.01) & (~vol_spike)
    result['alt_pre_earnings_caution'] = pre_earnings_caution.astype(int)
    
    result = result.ffill().fillna(0)
    return result

def compute_fundamental_proxies(
    ticker: str,
    df: pd.DataFrame,
    cache_dir: str = "data/fundamentals/"
) -> pd.DataFrame:
    """
    FREE FUNDAMENTAL DATA FROM YFINANCE
    
    Fetches basic static metrics about the company (cached 7 days).
    Translates static metrics into daily rolling signals such as:
    - Valuation regimes (Cheap vs Expensive based on PE/PB bounds)
    - Quality score composite (ROE, Growth, Leverage)
    - Short Squeeze setups (High Short Interest + Volume Expansion)
    - Institutional ownership tiering
    - Market Cap scaling
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    cache_file = os.path.join(cache_dir, f"{ticker}_fundamentals.json")
    
    try:
        from src.data.fetch_yf import fetch_fundamentals_yf
        fundamentals = fetch_fundamentals_yf(ticker, cache_file, cache_days=7)
    except Exception as e:
        logger.debug(f"Could not use fetch_fundamentals_yf for {ticker}: {e}")
        fundamentals = {
            'pe_ratio': 20.0, 'pb_ratio': 2.0, 'debt_to_equity': 50.0,
            'roe': 0.10, 'revenue_growth': 0.05, 'earnings_growth': 0.05,
            'short_ratio': 3.0, 'institution_pct': 0.60, 'beta': 1.0,
            'market_cap': 10e9, 'sector': 'Unknown', 'industry': 'Unknown'
        }
        
    pe = min(200, fundamentals.get('pe_ratio') or 20.0)
    pb = min(50, fundamentals.get('pb_ratio') or 2.0)
    
    sector_pe = 20.0
    pe_zscore = (pe - sector_pe) / 5.0
    pe_regime = 0
    if pe_zscore < -1: pe_regime = 1
    elif pe_zscore > 1: pe_regime = -1
    
    roe = fundamentals.get('roe') or 0.10
    rev_growth = fundamentals.get('revenue_growth') or 0.05
    dte = fundamentals.get('debt_to_equity') or 50.0
    
    roe_score = min(100, max(0, roe * 500))
    growth_score = min(100, max(0, rev_growth * 200))
    leverage_score = max(0, 100 - dte * 20)
    quality_score = (roe_score + growth_score + leverage_score) / 3
    
    short_ratio = fundamentals.get('short_ratio') or 3.0
    high_short_interest = 1 if short_ratio > 10 else 0
    
    vol = df.get('volume', pd.Series(1, index=df.index))
    avg_vol_21d = vol.rolling(21, min_periods=1).mean()
    short_squeeze_setup = ((short_ratio > 8) & (vol > 1.5 * avg_vol_21d)).astype(int)
    
    inst_own = fundamentals.get('institution_pct') or 0.60
    inst_own_score = min(1.0, inst_own)
    inst_own_regime = 1
    if inst_own < 0.30: inst_own_regime = 0
    elif inst_own > 0.70: inst_own_regime = 2
    
    mc = fundamentals.get('market_cap') or 10e9
    if mc > 200e9: mc_regime = 3
    elif mc > 10e9: mc_regime = 2
    elif mc > 2e9: mc_regime = 1
    else: mc_regime = 0
    
    result = pd.DataFrame(index=df.index)
    result['alt_pe_ratio_capped'] = pe
    result['alt_pb_ratio_capped'] = pb
    result['alt_pe_regime_encoded'] = pe_regime
    result['alt_quality_score'] = quality_score
    result['alt_short_ratio'] = short_ratio
    result['alt_high_short_interest'] = high_short_interest
    result['alt_short_squeeze_setup'] = short_squeeze_setup
    result['alt_inst_own_score'] = inst_own_score
    result['alt_inst_own_regime_encoded'] = inst_own_regime
    result['alt_market_cap_regime'] = mc_regime
    
    result = result.ffill().fillna(0)
    return result

def compute_price_implied_sentiment(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    PRICE-IMPLIED SENTIMENT SIGNALS
    
    Theory: Price and volume action embeds crowd sentiment.
    Extracts sentiment proxies without relying on unstructured text:
    - Smart vs Dumb money divergences based on open/close positioning
    - Distribution vs Accumulation profiles via Williams A/D
    - Chaikin Money Flow to measure volume-weighted buying pressure
    - Ease of Movement mapping how easily price changes per unit of volume
    - Psychological level attraction/repulsion based on round number proximity
    """
    result = pd.DataFrame(index=df.index)
    
    close = df.get('close', pd.Series(1, index=df.index))
    open_p = df.get('open', pd.Series(1, index=df.index))
    high = df.get('high', pd.Series(1, index=df.index))
    low = df.get('low', pd.Series(1, index=df.index))
    vol = df.get('volume', pd.Series(1, index=df.index))
    prev_close = close.shift(1)
    
    smart_money = (close - open_p) / (high - low + 1e-9)
    dumb_money = (open_p - prev_close) / (prev_close + 1e-9)
    smart_vs_dumb = smart_money - dumb_money
    result['alt_smart_vs_dumb_z'] = (smart_vs_dumb - smart_vs_dumb.rolling(21, min_periods=1).mean()) / (smart_vs_dumb.rolling(21, min_periods=1).std() + 1e-9)
    
    midpoint = (high + low) / 2
    ad = pd.Series(0.0, index=df.index)
    ad[close == high] = high - low
    ad[close == low] = -(high - low)
    ad[close > midpoint] = 2 * close - high - low
    ad[close < midpoint] = 2 * close - high - low
    ad_cum = (ad * vol).cumsum()
    ad_mom = ad_cum - ad_cum.shift(21)
    close_mom = close - close.shift(21)
    result['alt_ad_momentum_21'] = ad_mom
    result['alt_ad_divergence'] = (np.sign(close_mom) != np.sign(ad_mom)).astype(int)
    
    money_flow_mult = ((close - low) - (high - close)) / (high - low + 1e-9)
    money_flow_vol = money_flow_mult * vol
    result['alt_cmf_21'] = money_flow_vol.rolling(21, min_periods=1).sum() / (vol.rolling(21, min_periods=1).sum() + 1e-9)
    
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    midpoint_move = (high + low)/2 - (prev_high + prev_low)/2
    box_ratio = (vol / 1e6) / (high - low + 1e-9)
    eom_1 = midpoint_move / (box_ratio + 1e-9)
    result['alt_eom_14'] = eom_1.rolling(14, min_periods=1).mean()
    
    nearest_round = np.round(close, -1)
    dist_to_round = np.abs(close - nearest_round) / (close + 1e-9)
    result['alt_at_psychological_level'] = (dist_to_round < 0.01).astype(int)
    
    result = result.ffill().fillna(0)
    return result

def compute_calendar_anomaly_features(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    CALENDAR ANOMALY FEATURES
    
    Academically documented seasonal effects in equity returns.
    Includes Day of week, Month of year effects (Sell in May, January effect),
    Turn of month portfolio rebalancing, End of quarter flows,
    Pre-holiday buying pressure, and Option Expiration week effects.
    """
    result = pd.DataFrame(index=df.index)
    idx = pd.Series(df.index)
    
    day_of_week = idx.dt.dayofweek
    result['alt_is_monday'] = (day_of_week == 0).astype(int).values
    result['alt_is_friday'] = (day_of_week == 4).astype(int).values
    
    month = idx.dt.month
    result['alt_is_january'] = (month == 1).astype(int).values
    result['alt_is_may'] = (month == 5).astype(int).values
    result['alt_is_december'] = (month == 12).astype(int).values
    result['alt_summer_months'] = month.isin([6,7,8]).astype(int).values
    
    day_of_month = idx.dt.day
    result['alt_turn_of_month'] = ((day_of_month >= 28) | (day_of_month <= 3)).astype(int).values
    
    quarter_end_month = month.isin([3,6,9,12])
    result['alt_quarter_end_week'] = (quarter_end_month & (day_of_month >= 25)).astype(int).values
    
    from pandas.tseries.holiday import USFederalHolidayCalendar
    cal = USFederalHolidayCalendar()
    holidays = cal.holidays(start=idx.min() - pd.Timedelta(days=10), end=idx.max() + pd.Timedelta(days=10))
    
    # Pre-holiday signal (2 days before a holiday)
    holiday_df = pd.DataFrame({'holiday': 1}, index=holidays)
    merged = pd.DataFrame(index=idx)
    merged['date'] = merged.index.normalize()
    merged = merged.merge(holiday_df, left_on='date', right_index=True, how='left')
    
    # Calculate days to next holiday by forward filling backwards
    is_holiday = merged['holiday'].notna()
    # We want to know if today is 1 or 2 days before a holiday
    pre_holiday = is_holiday.shift(-1).fillna(False) | is_holiday.shift(-2).fillna(False)
    
    result['alt_pre_holiday_signal'] = pre_holiday.astype(int).values
    
    is_3rd_week = (day_of_month >= 15) & (day_of_month <= 21)
    result['alt_is_opex_week'] = is_3rd_week.astype(int).values
    result['alt_is_opex_friday'] = (is_3rd_week & (day_of_week == 4)).astype(int).values
    
    result = result.ffill().fillna(0)
    return result

def compute_relative_strength_signals(
    df: pd.DataFrame,
    spy_df: pd.DataFrame,
    sector_etf_df: pd.DataFrame
) -> pd.DataFrame:
    """
    RELATIVE STRENGTH vs BENCHMARK
    
    Compares the momentum of the asset relative to the broader market
    and its specific sector. Constructs composite scores from multi-timeframe
    relative strength arrays. Detects acceleration when shorter-term RS
    crosses longer-term RS. Emulates popular institutional relative strength metrics.
    """
    result = pd.DataFrame(index=df.index)
    close = df.get('close', pd.Series(1, index=df.index))
    
    spy_close = spy_df.get('close', pd.Series(1, index=spy_df.index)) if not spy_df.empty else pd.Series(1, index=df.index)
    spy_close = spy_close.reindex(df.index).ffill()
    
    sec_close = sector_etf_df.get('close', pd.Series(1, index=sector_etf_df.index)) if not sector_etf_df.empty else pd.Series(1, index=df.index)
    sec_close = sec_close.reindex(df.index).ffill()
    
    rs_spy_21 = close.pct_change(21) - spy_close.pct_change(21)
    rs_spy_63 = close.pct_change(63) - spy_close.pct_change(63)
    rs_spy_126 = close.pct_change(126) - spy_close.pct_change(126)
    rs_spy_252 = close.pct_change(252) - spy_close.pct_change(252)
    
    result['alt_rs_spy_5'] = close.pct_change(5) - spy_close.pct_change(5)
    result['alt_rs_spy_21'] = rs_spy_21
    result['alt_rs_spy_63'] = rs_spy_63
    result['alt_rs_spy_126'] = rs_spy_126
    result['alt_rs_spy_252'] = rs_spy_252
    
    result['alt_rs_sector_21'] = close.pct_change(21) - sec_close.pct_change(21)
    result['alt_rs_sector_63'] = close.pct_change(63) - sec_close.pct_change(63)
    
    result['alt_rs_composite'] = rs_spy_21 * 0.20 + rs_spy_63 * 0.30 + rs_spy_126 * 0.30 + rs_spy_252 * 0.20
    result['alt_rs_acceleration'] = rs_spy_21 - rs_spy_63
    result['alt_rs_52w_rating'] = 50.0 
    
    result = result.ffill().fillna(0)
    return result

def build_alternative_features(
    df: pd.DataFrame,
    ticker: str,
    spy_df: pd.DataFrame,
    sector_etf_df: pd.DataFrame,
    cache_dir: str = "data/fundamentals/"
) -> pd.DataFrame:
    """
    MASTER FUNCTION - Call this from make_features.py
    
    Orchestrates all alternative data computations.
    
    Combines:
    1. Earnings dates & sentiment
    2. Fundamental proxies (PE, ROE, Short Interest)
    3. Price-implied crowd sentiment
    4. Calendar anomaly timings
    5. Market relative strength measurements
    
    All columns are strictly prefix formatted to avoid collisions.
    Handles component failures gracefully with zeros to guarantee zero NaNs.
    """
    start_time = time.time()
    
    parts = []
    
    try:
        parts.append(compute_earnings_signals(df, ticker))
    except Exception as e:
        logger.error(f"Earnings signals failed: {e}")
        
    try:
        parts.append(compute_fundamental_proxies(ticker, df, cache_dir))
    except Exception as e:
        logger.error(f"Fundamental proxies failed: {e}")
        
    try:
        parts.append(compute_price_implied_sentiment(df))
    except Exception as e:
        logger.error(f"Sentiment signals failed: {e}")
        
    try:
        parts.append(compute_calendar_anomaly_features(df))
    except Exception as e:
        logger.error(f"Calendar features failed: {e}")
        
    try:
        parts.append(compute_relative_strength_signals(df, spy_df, sector_etf_df))
    except Exception as e:
        logger.error(f"Relative strength signals failed: {e}")
        
    if parts:
        result = pd.concat(parts, axis=1)
    else:
        result = pd.DataFrame(index=df.index)
        
    result = result.reindex(df.index)
    result = result.ffill().fillna(0)
    assert result.index.equals(df.index)
    assert result.isna().sum().sum() == 0
    
    logger.info(f"Alternative features: {len(result.columns)} columns")
    logger.info(f"Alternative feature computation time: {time.time() - start_time:.2f}s")
    
    return result
