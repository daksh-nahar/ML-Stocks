"""
Feature Registry — Single source of truth for all feature column names.

Every feature produced by make_features.py is catalogued here with
grouped lists for selective model consumption and analysis.
"""

from __future__ import annotations

# ════════════════════════════════════════════════
# Raw input columns required by the feature layer
# ════════════════════════════════════════════════

REQUIRED_RAW_COLUMNS: list[str] = ["open", "high", "low", "close", "volume"]

# ════════════════════════════════════════════════
# Section A — Market Microstructure Features
# ════════════════════════════════════════════════

MICROSTRUCTURE_FEATURES: list[str] = [
    # 1. Amihud Illiquidity Ratio
    "amihud_5",
    "amihud_21",
    "amihud_63",
    # 2. Garman-Klass Volatility Estimator
    "gk_vol_5",
    "gk_vol_10",
    "gk_vol_21",
    # 3. Roll Spread Estimator
    "roll_spread_21",
    # 4. Order Flow Imbalance (tick-rule signed volume)
    "ofi_1",
    "ofi_5",
    "ofi_21",
    # 5. Kyle's Lambda
    "kyle_lambda_21",
    # 6. Overnight Gap Features
    "gap_pct",
    "intraday_pct",
    "gap_fade",
    "gap_momentum_5",
]

# ════════════════════════════════════════════════
# Section B — Advanced Momentum Features
# ════════════════════════════════════════════════

MOMENTUM_FEATURES: list[str] = [
    # 7. Multi-Timeframe RSI Alignment
    "rsi_3",
    "rsi_7",
    "rsi_14",
    "rsi_28",
    "rsi_56",
    "rsi_alignment",
    "momentum_strength",
    # 8. Hurst Exponent
    "hurst_63",
    # 9. Anchored VWAP Deviations
    "vwap_63",
    "vwap_dev_63",
    "vwap_dev_hi52",
    "vwap_dev_lo52",
    # 10. Time-Series Momentum (skip-month)
    "tsm_12_1",
    "tsm_6_1",
    "tsm_3_1",
    # 11. Momentum Crash Protection
    "momentum_crash_flag",
]

# ════════════════════════════════════════════════
# Section C — Mean Reversion Features
# ════════════════════════════════════════════════

MEAN_REVERSION_FEATURES: list[str] = [
    # 12. Z-Score Mean Reversion
    "zscore_10",
    "zscore_21",
    "zscore_63",
    # 13. Distance from Moving Averages
    "dist_sma10",
    "dist_sma20",
    "dist_sma50",
    "dist_sma100",
    "dist_sma200",
    "ma_alignment",
    # 14. Bollinger Band Advanced
    "bb_position",
    "bb_width",
    "bb_squeeze",
    # 15. Mean Reversion Composite
    "mr_composite",
]

# ════════════════════════════════════════════════
# Section D — Volume & Breadth Features
# ════════════════════════════════════════════════

VOLUME_FEATURES: list[str] = [
    # 16. OBV and Derivatives
    "obv",
    "obv_momentum_21",
    "obv_divergence",
    # 17. Volume Price Trend
    "vpt",
    "vpt_signal",
    # 18. Force Index
    "force_13",
    "force_52",
    # 19. Volume Regime Detection
    "vol_ratio",
    "high_vol_day",
    "climax_vol",
    "dry_up_vol",
]

# ════════════════════════════════════════════════
# Section E — Candlestick Pattern Encoding
# ════════════════════════════════════════════════

PATTERN_FEATURES: list[str] = [
    # 20. Candlestick Anatomy
    "body_size",
    "upper_wick",
    "lower_wick",
    "is_bullish_candle",
    # 21. Single-Candle Patterns
    "doji",
    "hammer",
    "shooting_star",
    "marubozu",
    # 22. Engulfing Patterns
    "bull_engulf",
    "bear_engulf",
]

# ════════════════════════════════════════════════
# Section F — Regime & Structural Features
# ════════════════════════════════════════════════

REGIME_FEATURES: list[str] = [
    # 23. Trend Strength
    "trend_strength_14",
    # 24. Volatility Regime
    "realized_vol_21",
    "vol_percentile",
    "vol_regime",
    # 25. Earnings Proximity Proxy
    "likely_earnings_day",
    "rolling_earnings_freq_63",
]

# ════════════════════════════════════════════════
# Composite list of ALL feature columns
# ════════════════════════════════════════════════

FEATURE_COLUMNS: list[str] = (
    MICROSTRUCTURE_FEATURES
    + MOMENTUM_FEATURES
    + MEAN_REVERSION_FEATURES
    + VOLUME_FEATURES
    + PATTERN_FEATURES
    + REGIME_FEATURES
)

# Backward-compatible alias used throughout the codebase
FEATURE_COLS = FEATURE_COLUMNS
