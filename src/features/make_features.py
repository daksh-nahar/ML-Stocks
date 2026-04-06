"""
make_features.py — Production Feature Engineering Layer
========================================================

Generates 71 predictive alpha signals from raw OHLCV bars across six
orthogonal research categories:

  A. Market Microstructure
  B. Advanced Momentum
  C. Mean Reversion
  D. Volume & Breadth
  E. Candlestick Patterns
  F. Regime & Structure

Guarantees
----------
- Zero NaN in output (forward-fill → zero-fill)
- Zero data leakage (all features use past data only)
- Fully vectorized (no Python-level loops)
- Output shape rows == input shape rows
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

logger = logging.getLogger(__name__)


# ╔══════════════════════════════════════════════════════════════════╗
# ║  HELPER UTILITIES                                              ║
# ╚══════════════════════════════════════════════════════════════════╝

def _rsi(close: pd.Series, window: int) -> pd.Series:
    """Wilder-smoothed RSI for a given look-back window."""
    delta = close.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    ema_up = up.ewm(com=window - 1, adjust=False).mean()
    ema_down = down.ewm(com=window - 1, adjust=False).mean()
    rs = ema_up / (ema_down + 1e-10)
    return 100.0 - (100.0 / (1.0 + rs))


# ╔══════════════════════════════════════════════════════════════════╗
# ║  SECTION A — MARKET MICROSTRUCTURE FEATURES                    ║
# ╚══════════════════════════════════════════════════════════════════╝

def compute_amihud_illiquidity(df: pd.DataFrame) -> pd.DataFrame:
    """Amihud (2002) illiquidity ratio: |return| / dollar_volume.

    Higher values → less liquid, wider effective spread.
    Rolling averages at 5/21/63 days capture short/medium/long-term
    liquidity regimes.
    """
    ret = df["close"].pct_change().abs()
    dollar_vol = df["close"] * df["volume"] + 1e-10
    amihud = ret / dollar_vol
    df["amihud_5"] = amihud.rolling(5, min_periods=1).mean()
    df["amihud_21"] = amihud.rolling(21, min_periods=1).mean()
    df["amihud_63"] = amihud.rolling(63, min_periods=1).mean()
    return df


def compute_garman_klass_volatility(df: pd.DataFrame) -> pd.DataFrame:
    """Garman-Klass (1980) range-based volatility estimator.

    Uses full OHLC information, ~5× more efficient than close-to-close
    volatility.  Annualised via sqrt(252 × rolling_mean(daily_gk)).
    """
    log_hl = np.log(df["high"] / df["low"]) ** 2
    log_co = np.log(df["close"] / df["open"]) ** 2
    gk_daily = 0.5 * log_hl - (2.0 * np.log(2.0) - 1.0) * log_co
    for win, col in [(5, "gk_vol_5"), (10, "gk_vol_10"), (21, "gk_vol_21")]:
        df[col] = np.sqrt(252.0 * gk_daily.rolling(win, min_periods=1).mean().clip(lower=0))
    return df


def compute_roll_spread(df: pd.DataFrame) -> pd.DataFrame:
    """Roll (1984) effective spread estimator.

    Infers the bid-ask spread from the first-order autocovariance
    of daily price changes.  2 × sqrt(|autocovariance|).
    """
    dp = df["close"].diff()
    dp_cov = dp.rolling(21, min_periods=2).cov(dp.shift(1))
    df["roll_spread_21"] = 2.0 * np.sqrt(dp_cov.abs())
    return df


def compute_order_flow_imbalance(df: pd.DataFrame) -> pd.DataFrame:
    """Tick-rule order flow imbalance (OFI).

    Classifies each day's volume as buying or selling pressure based on
    close-to-close price changes, then normalises by trailing mean volume.
    """
    sign_t = np.sign(df["close"].diff())
    # Fill 0 signs with 1 to avoid zeros, typical in tick rules
    sign_t = sign_t.replace(0, 1).fillna(1)
    signed_vol = sign_t * df["volume"]
    vol_mean_21 = df["volume"].rolling(21, min_periods=1).mean() + 1e-10
    df["ofi_1"] = signed_vol / vol_mean_21
    df["ofi_5"] = signed_vol.rolling(5, min_periods=1).sum() / vol_mean_21
    df["ofi_21"] = signed_vol.rolling(21, min_periods=1).sum() / vol_mean_21
    return df


def compute_kyle_lambda(df: pd.DataFrame) -> pd.DataFrame:
    """Kyle's (1985) lambda — price impact per unit of signed order flow.

    Estimated as β from rolling OLS: Δprice ~ signed_volume.
    β = Cov(ΔP, SV) / Var(SV).  Higher λ → more informed trading.
    """
    price_change = df["close"].diff()
    signed_vol = np.sign(price_change).replace(0, 1).fillna(1) * df["volume"]
    cov_xy = price_change.rolling(21, min_periods=2).cov(signed_vol)
    var_x = signed_vol.rolling(21, min_periods=2).var() + 1e-10
    df["kyle_lambda_21"] = (cov_xy / var_x).abs()
    return df


def compute_overnight_gap(df: pd.DataFrame) -> pd.DataFrame:
    """Overnight gap and intraday return decomposition.

    gap_fade (gap_pct × intraday_pct) < 0 indicates the market faded
    the overnight gap — a well-documented mean reversion pattern.
    """
    prev_close = df["close"].shift(1)
    df["gap_pct"] = (df["open"] - prev_close) / (prev_close + 1e-10)
    df["intraday_pct"] = (df["close"] - df["open"]) / (df["open"] + 1e-10)
    df["gap_fade"] = df["gap_pct"] * df["intraday_pct"]
    df["gap_momentum_5"] = df["gap_pct"].rolling(5, min_periods=1).mean()
    return df


# ╔══════════════════════════════════════════════════════════════════╗
# ║  SECTION B — ADVANCED MOMENTUM FEATURES                       ║
# ╚══════════════════════════════════════════════════════════════════╝

def compute_multi_timeframe_rsi(df: pd.DataFrame) -> pd.DataFrame:
    """Multi-timeframe RSI alignment.

    When all timeframes agree (all > 50 or all < 50) directional
    conviction is highest.  alignment_score counts bullish timeframes.
    momentum_strength = mean(RSIs) / 100 → bounded [0, 1].
    """
    windows = [3, 7, 14, 28, 56]
    rsi_cols = []
    for w in windows:
        col = f"rsi_{w}"
        df[col] = _rsi(df["close"], w)
        rsi_cols.append(col)
    rsi_matrix = df[rsi_cols]
    df["rsi_alignment"] = (rsi_matrix > 50).sum(axis=1).astype(int)
    df["momentum_strength"] = rsi_matrix.mean(axis=1) / 100.0
    return df


def compute_hurst_exponent(df: pd.DataFrame) -> pd.DataFrame:
    """Hurst exponent via Rescaled Range (R/S) analysis.

    H > 0.5 → trending regime (momentum alpha).
    H < 0.5 → mean-reverting regime (reversion alpha).
    H ≈ 0.5 → random walk (no edge).
    
    Computed using 100% vectorized numpy via sliding_window_view.
    """
    window = 63
    arr = df['close'].pct_change().fillna(0).values
    n_len = len(arr)
    
    res = np.full(n_len, 0.5)
    
    if n_len >= window:
        windows = sliding_window_view(arr, window_shape=window)
        mean_adj = windows - windows.mean(axis=1, keepdims=True)
        cum_sum = mean_adj.cumsum(axis=1)
        R = cum_sum.max(axis=1) - cum_sum.min(axis=1)
        S = windows.std(axis=1, ddof=1)
        
        # Protect against div by zero
        S = np.where(S == 0, 1e-10, S)
        RS = R / S
        RS = np.where(RS <= 0, 1e-10, RS)
        H = np.log(RS) / np.log(window)
        
        res[window-1:] = H
        
    df["hurst_63"] = res
    return df


def compute_anchored_vwap(df: pd.DataFrame) -> pd.DataFrame:
    """Volume-Weighted Average Price deviations.

    63-day rolling VWAP plus deviations anchored to 52-week high/low
    price levels. Computed fully vectorized using numpy stride tricks.
    Positive vwap_dev_63 → trading above fair value.
    """
    cv = df['volume'].cumsum().values
    cpv = (df['close'] * df['volume']).cumsum().values
    
    cum_v_63 = df['volume'].rolling(63, min_periods=1).sum()
    cum_pv_63 = (df['close'] * df['volume']).rolling(63, min_periods=1).sum()
    vwap_63 = cum_pv_63 / (cum_v_63 + 1e-10)
    df['vwap_63'] = vwap_63
    df['vwap_dev_63'] = (df['close'] - vwap_63) / (vwap_63 + 1e-10)
    
    n = 252
    arr_len = len(df)
    
    df['vwap_dev_hi52'] = np.nan
    df['vwap_dev_lo52'] = np.nan
    
    if arr_len >= n:
        idx_end = np.arange(n-1, arr_len)
        
        # High 52 Anchor
        windows_high = sliding_window_view(df['high'].values, window_shape=n)
        argmax_rel = np.argmax(windows_high, axis=1)
        anchor_idx = idx_end - (n - 1) + argmax_rel
        cpv_prev = np.where(anchor_idx > 0, cpv[anchor_idx - 1], 0)
        cv_prev = np.where(anchor_idx > 0, cv[anchor_idx - 1], 0)
        vwap_hi = (cpv[idx_end] - cpv_prev) / (cv[idx_end] - cv_prev + 1e-10)
        df.loc[df.index[n-1:], 'vwap_dev_hi52'] = (df['close'].values[n-1:] - vwap_hi) / (vwap_hi + 1e-10)
        
        # Low 52 Anchor
        windows_low = sliding_window_view(df['low'].values, window_shape=n)
        argmin_rel = np.argmin(windows_low, axis=1)
        anchor_idx_lo = idx_end - (n - 1) + argmin_rel
        cpv_prev_lo = np.where(anchor_idx_lo > 0, cpv[anchor_idx_lo - 1], 0)
        cv_prev_lo = np.where(anchor_idx_lo > 0, cv[anchor_idx_lo - 1], 0)
        vwap_lo = (cpv[idx_end] - cpv_prev_lo) / (cv[idx_end] - cv_prev_lo + 1e-10)
        df.loc[df.index[n-1:], 'vwap_dev_lo52'] = (df['close'].values[n-1:] - vwap_lo) / (vwap_lo + 1e-10)
        
    return df


def compute_time_series_momentum(df: pd.DataFrame) -> pd.DataFrame:
    """Time-series momentum (Moskowitz, Ooi & Pedersen 2012).

    Skip-month construction: compute return over look-back, excluding
    the most recent 21 days, to avoid short-term reversal contamination.
    """
    close = df["close"]
    # Return from T-252 to T-21 (skip most recent month)
    df["tsm_12_1"] = close.shift(21) / (close.shift(252) + 1e-10) - 1.0
    df["tsm_6_1"] = close.shift(21) / (close.shift(126) + 1e-10) - 1.0
    df["tsm_3_1"] = close.shift(21) / (close.shift(63) + 1e-10) - 1.0
    return df


def compute_momentum_crash_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Momentum crash protection flag.

    Flags days where the trailing 5-day return exceeds 3× the 63-day
    realised volatility.  Extreme short-term moves historically precede
    momentum factor crashes (Daniel & Moskowitz 2016).
    """
    ret_5d = df["close"].pct_change(5)
    vol_63d = df["close"].pct_change().rolling(63, min_periods=1).std() * np.sqrt(5)
    df["momentum_crash_flag"] = (ret_5d.abs() > 3.0 * vol_63d).astype(int)
    return df


# ╔══════════════════════════════════════════════════════════════════╗
# ║  SECTION C — MEAN REVERSION FEATURES                          ║
# ╚══════════════════════════════════════════════════════════════════╝

def compute_zscore_mean_reversion(df: pd.DataFrame) -> pd.DataFrame:
    """Z-score of close price vs rolling mean.

    |z| > 2.0 marks the classic ±2σ statistical reversion zone where
    contrarian strategies historically generate positive alpha.
    """
    close = df["close"]
    for win in [10, 21, 63]:
        mu = close.rolling(win, min_periods=1).mean()
        sigma = close.rolling(win, min_periods=1).std() + 1e-10
        df[f"zscore_{win}"] = (close - mu) / sigma
    return df


def compute_distance_from_mas(df: pd.DataFrame) -> pd.DataFrame:
    """Distance from key Simple Moving Averages.

    Institutional traders monitor the 10/20/50/100/200 SMA constellation.
    ma_alignment (0–5) counts how many SMAs price trades above — a
    simple but powerful trend/regime filter.
    """
    close = df["close"]
    sma_cols = []
    for win in [10, 20, 50, 100, 200]:
        sma = close.rolling(win, min_periods=1).mean()
        col = f"dist_sma{win}"
        df[col] = (close - sma) / (sma + 1e-10)
        sma_cols.append((col, sma))
        
    above = pd.concat(
        [(close > sma).astype(int) for _, sma in sma_cols], axis=1
    )
    df["ma_alignment"] = above.sum(axis=1).astype(int)
    return df


def compute_bollinger_advanced(df: pd.DataFrame) -> pd.DataFrame:
    """Advanced Bollinger Band features.

    bb_position ∈ [0, 1] shows where price sits within the bands.
    bb_squeeze flags low-volatility compression (< 20th percentile
    over trailing 126 days) — precursors to directional breakouts.
    """
    close = df["close"]
    sma_20 = close.rolling(20, min_periods=1).mean()
    std_20 = close.rolling(20, min_periods=1).std() + 1e-10
    upper = sma_20 + 2.0 * std_20
    lower = sma_20 - 2.0 * std_20
    band_range = upper - lower + 1e-10
    df["bb_position"] = (close - lower) / band_range
    df["bb_width"] = (upper - lower) / (sma_20 + 1e-10)
    bb_width_q20 = df["bb_width"].rolling(126, min_periods=1).quantile(0.20)
    df["bb_squeeze"] = (df["bb_width"] < bb_width_q20).astype(int)
    return df


def compute_mean_reversion_composite(df: pd.DataFrame) -> pd.DataFrame:
    """Composite mean reversion score combining z-score, Bollinger
    position, and SMA distance into a single [-1, +1] signal.

    -1 = extreme oversold → buy candidate.
    +1 = extreme overbought → sell candidate.
    """
    z_rank = df["zscore_21"].rolling(252, min_periods=1).rank(pct=True)
    bb_rank = df["bb_position"].rolling(252, min_periods=1).rank(pct=True)
    sma_rank = df["dist_sma50"].rolling(252, min_periods=1).rank(pct=True)
    avg_rank = (z_rank + bb_rank + sma_rank) / 3.0
    df["mr_composite"] = avg_rank * 2.0 - 1.0  # scale [0,1] → [-1,+1]
    return df


# ╔══════════════════════════════════════════════════════════════════╗
# ║  SECTION D — VOLUME & BREADTH FEATURES                        ║
# ╚══════════════════════════════════════════════════════════════════╝

def compute_obv(df: pd.DataFrame) -> pd.DataFrame:
    """On-Balance Volume (Granville 1963) and derivatives.

    OBV divergence from price is one of the most reliable technical
    warnings of trend exhaustion.
    """
    ret = df["close"].diff()
    obv_step = np.where(ret > 0, df["volume"], np.where(ret < 0, -df["volume"], 0))
    obv = pd.Series(obv_step, index=df.index, dtype=float).cumsum()
    df["obv"] = obv
    obv_21_ago = obv.shift(21)
    df["obv_momentum_21"] = obv - obv_21_ago
    close_chg_21 = df["close"].pct_change(21)
    obv_chg_21 = obv - obv_21_ago
    df["obv_divergence"] = (np.sign(close_chg_21) != np.sign(obv_chg_21)).astype(int)
    return df


def compute_vpt(df: pd.DataFrame) -> pd.DataFrame:
    """Volume Price Trend — cumulative volume weighted by return.

    The EMA(21) signal line crossover highlights shifts in institutional
    accumulation vs distribution.
    """
    ret = df["close"].pct_change()
    vpt = (ret * df["volume"]).cumsum()
    df["vpt"] = vpt
    df["vpt_signal"] = vpt.ewm(span=21, min_periods=1).mean()
    return df


def compute_force_index(df: pd.DataFrame) -> pd.DataFrame:
    """Elder's Force Index — price change × volume.

    EMA smoothing at 13d (swing) and 52d (trend) captures institutional
    conviction behind price moves.
    """
    force_1 = df["close"].diff() * df["volume"]
    df["force_13"] = force_1.ewm(span=13, min_periods=1).mean()
    df["force_52"] = force_1.ewm(span=52, min_periods=1).mean()
    return df


def compute_volume_regime(df: pd.DataFrame) -> pd.DataFrame:
    """Volume regime classification via volume ratio.

    Flags high-volume days (>2×), climax volume (>3×), and dry-up
    days (<0.3×) relative to the 21-day moving average.
    """
    vol_ma_21 = df["volume"].rolling(21, min_periods=1).mean() + 1e-10
    df["vol_ratio"] = df["volume"] / vol_ma_21
    df["high_vol_day"] = (df["vol_ratio"] > 2.0).astype(int)
    df["climax_vol"] = (df["vol_ratio"] > 3.0).astype(int)
    df["dry_up_vol"] = (df["vol_ratio"] < 0.3).astype(int)
    return df


# ╔══════════════════════════════════════════════════════════════════╗
# ║  SECTION E — CANDLESTICK PATTERN ENCODING                     ║
# ╚══════════════════════════════════════════════════════════════════╝

def compute_candlestick_anatomy(df: pd.DataFrame) -> pd.DataFrame:
    """Normalised candlestick anatomy (body, wicks) for tree models.

    All values bounded [0, 1] by dividing by total range.
    """
    rng = df["high"] - df["low"] + 1e-10
    df["body_size"] = (df["close"] - df["open"]).abs() / rng
    df["upper_wick"] = (df["high"] - np.maximum(df["open"], df["close"])) / rng
    df["lower_wick"] = (np.minimum(df["open"], df["close"]) - df["low"]) / rng
    df["is_bullish_candle"] = (df["close"] > df["open"]).astype(int)
    return df


def compute_candlestick_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """Single-candle pattern recognition — binary encoded.

    Doji (indecision), Hammer (reversal), Shooting Star (distribution),
    Marubozu (conviction).  All encoded 0/1 for tree consumption.
    """
    df["doji"] = (df["body_size"] < 0.1).astype(int)
    df["hammer"] = (
        (df["lower_wick"] > 0.6)
        & (df["upper_wick"] < 0.1)
        & (df["is_bullish_candle"] == 1)
    ).astype(int)
    df["shooting_star"] = (
        (df["upper_wick"] > 0.6)
        & (df["lower_wick"] < 0.1)
        & (df["is_bullish_candle"] == 0)
    ).astype(int)
    df["marubozu"] = (df["body_size"] > 0.9).astype(int)
    return df


def compute_engulfing_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """Two-candle engulfing patterns — strong reversal signals.

    Bull engulf: bearish candle followed by larger bullish candle.
    Bear engulf: bullish candle followed by larger bearish candle.
    """
    prev_body = (df["close"].shift(1) - df["open"].shift(1)).abs()
    curr_body = (df["close"] - df["open"]).abs()
    bull = df["is_bullish_candle"]
    df["bull_engulf"] = (
        (bull == 1) & (bull.shift(1) == 0) & (curr_body > prev_body)
    ).astype(int)
    df["bear_engulf"] = (
        (bull == 0) & (bull.shift(1) == 1) & (curr_body > prev_body)
    ).astype(int)
    return df


# ╔══════════════════════════════════════════════════════════════════╗
# ║  SECTION F — REGIME & STRUCTURAL FEATURES                     ║
# ╚══════════════════════════════════════════════════════════════════╝

def compute_trend_strength(df: pd.DataFrame) -> pd.DataFrame:
    """ADX-proxy trend strength index.

    Ratio of directional movement to average true range over 14 days.
    Higher values → stronger trend irrespective of direction.
    """
    plus_dm = (df["high"] - df["high"].shift(1)).clip(lower=0)
    minus_dm = (df["low"].shift(1) - df["low"]).clip(lower=0)
    adx_proxy = plus_dm - minus_dm
    atr_proxy = (df["high"] - df["low"]).rolling(14, min_periods=1).mean() + 1e-10
    df["trend_strength_14"] = adx_proxy.abs().rolling(14, min_periods=1).mean() / atr_proxy
    return df


def compute_volatility_regime(df: pd.DataFrame) -> pd.DataFrame:
    """Realised volatility regime classification.

    Annualised 21-day vol is ranked over 252 days.  Three regimes:
    0 = low (<25th pctile), 1 = normal, 2 = high (>75th pctile).
    """
    ret = df["close"].pct_change()
    df["realized_vol_21"] = ret.rolling(21, min_periods=1).std() * np.sqrt(252)
    df["vol_percentile"] = df["realized_vol_21"].rolling(252, min_periods=1).rank(pct=True)
    df["vol_regime"] = np.select(
        [df["vol_percentile"] < 0.25, df["vol_percentile"] > 0.75],
        [0, 2],
        default=1,
    )
    return df


def compute_earnings_proxy(df: pd.DataFrame) -> pd.DataFrame:
    """Earnings day proxy using volume/body heuristics.

    Flags days with >2.5× average volume AND >70% body-to-range ratio
    as likely earnings reactions.  rolling_earnings_freq_63 counts such
    events over the past quarter — useful for earnings-cycle seasonality.
    """
    df["likely_earnings_day"] = (
        (df["vol_ratio"] > 2.5) & (df["body_size"] > 0.7)
    ).astype(int)
    df["rolling_earnings_freq_63"] = (
        df["likely_earnings_day"].rolling(63, min_periods=1).sum()
    )
    return df


# ╔══════════════════════════════════════════════════════════════════╗
# ║  MAIN ENTRY POINT                                             ║
# ╚══════════════════════════════════════════════════════════════════╝

def make_features(df: pd.DataFrame, ticker: str = "") -> pd.DataFrame:
    """Generate predictive alpha features from a single-ticker OHLCV DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns [open, high, low, close, volume].
        Should have a DatetimeIndex (or at minimum be date-sorted).
    ticker : str, optional
        Ticker symbol for logging context.

    Returns
    -------
    pd.DataFrame
        Original columns + feature columns.
        Guarantee: zero NaN values in the output.
    """
    t_total = time.perf_counter()
    n_rows = len(df)
    log_prefix = f"[{ticker}] " if ticker else ""
    df_out = df.copy()

    # Validate input
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df_out.columns)
    assert not missing, f"Missing required columns: {missing}"

    # ── Section A: Market Microstructure ──────────────────────────
    t0 = time.perf_counter()
    df_out = compute_amihud_illiquidity(df_out)
    df_out = compute_garman_klass_volatility(df_out)
    df_out = compute_roll_spread(df_out)
    df_out = compute_order_flow_imbalance(df_out)
    df_out = compute_kyle_lambda(df_out)
    df_out = compute_overnight_gap(df_out)
    logger.debug(f"{log_prefix}Section A (Microstructure): {time.perf_counter() - t0:.3f}s")

    # ── Section B: Advanced Momentum ─────────────────────────────
    t0 = time.perf_counter()
    df_out = compute_multi_timeframe_rsi(df_out)
    df_out = compute_hurst_exponent(df_out)
    df_out = compute_anchored_vwap(df_out)
    df_out = compute_time_series_momentum(df_out)
    df_out = compute_momentum_crash_flag(df_out)
    logger.debug(f"{log_prefix}Section B (Momentum): {time.perf_counter() - t0:.3f}s")

    # ── Section C: Mean Reversion ────────────────────────────────
    t0 = time.perf_counter()
    df_out = compute_zscore_mean_reversion(df_out)
    df_out = compute_distance_from_mas(df_out)
    df_out = compute_bollinger_advanced(df_out)
    df_out = compute_mean_reversion_composite(df_out)
    logger.debug(f"{log_prefix}Section C (Mean Reversion): {time.perf_counter() - t0:.3f}s")

    # ── Section D: Volume & Breadth ──────────────────────────────
    t0 = time.perf_counter()
    df_out = compute_obv(df_out)
    df_out = compute_vpt(df_out)
    df_out = compute_force_index(df_out)
    df_out = compute_volume_regime(df_out)
    logger.debug(f"{log_prefix}Section D (Volume): {time.perf_counter() - t0:.3f}s")

    # ── Section E: Candlestick Patterns ──────────────────────────
    t0 = time.perf_counter()
    df_out = compute_candlestick_anatomy(df_out)
    df_out = compute_candlestick_patterns(df_out)
    df_out = compute_engulfing_patterns(df_out)
    logger.debug(f"{log_prefix}Section E (Candlestick): {time.perf_counter() - t0:.3f}s")

    # ── Section F: Regime & Structure ────────────────────────────
    t0 = time.perf_counter()
    df_out = compute_trend_strength(df_out)
    df_out = compute_volatility_regime(df_out)
    df_out = compute_earnings_proxy(df_out)
    logger.debug(f"{log_prefix}Section F (Regime): {time.perf_counter() - t0:.3f}s")

    # ── Final NaN scrubbing ──────────────────────────────────────
    df_out.ffill(inplace=True)
    df_out.fillna(0.0, inplace=True)

    # ── Integrity assertions ─────────────────────────────────────
    assert len(df_out) == n_rows, (
        f"Row count mismatch: input={n_rows}, output={len(df_out)}"
    )
    assert df_out.isna().sum().sum() == 0, "NaN detected!"

    elapsed = time.perf_counter() - t_total
    logger.info(
        f"{log_prefix}Feature engineering complete: "
        f"{n_rows} rows × {len(df_out.columns)} cols in {elapsed:.3f}s"
    )
    return df_out
