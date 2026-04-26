import pytest
import pandas as pd
import numpy as np
import time
from src.features.make_features import make_features
from src.features.feature_registry import FEATURE_COLUMNS


def generate_single_ticker_data(num_days: int, seed: int = 0) -> pd.DataFrame:
    """Generate deterministic synthetic OHLCV data for a single ticker."""
    np.random.seed(seed)
    dates = pd.bdate_range("2018-01-01", periods=num_days)
    rets = np.random.normal(0.0005, 0.02, num_days)
    close = 100 * np.cumprod(1 + rets)
    high = close * (1 + np.random.uniform(0, 0.02, num_days))
    low = close * (1 - np.random.uniform(0, 0.02, num_days))
    op = low + (high - low) * np.random.uniform(0, 1, num_days)
    vol = np.random.randint(500_000, 5_000_000, num_days).astype(float)

    df = pd.DataFrame(
        {"open": op, "high": high, "low": low, "close": close, "volume": vol},
        index=dates,
    )
    return df


def generate_synthetic_data(num_tickers: int, num_days: int) -> pd.DataFrame:
    """Generate multi-ticker synthetic data (legacy helper for other tests)."""
    dfs = []
    for i in range(num_tickers):
        df = generate_single_ticker_data(num_days, seed=i)
        df["ticker"] = f"TICK{i}"
        df["date"] = df.index
        df = df.reset_index(drop=True)
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def test_feature_nan_free():
    """Verify that feature generation yields strictly 0 NaNs."""
    df = generate_single_ticker_data(num_days=300)

    out_df = make_features(df, ticker="TEST")

    assert len(out_df) > 0, "Output dataframe should not be empty."
    assert len(out_df) == len(df), "Row count must be preserved."

    nan_counts = out_df.isna().sum()
    total_nans = nan_counts.sum()

    if total_nans > 0:
        bad_cols = nan_counts[nan_counts > 0]
        print("Columns with NaNs:")
        print(bad_cols)

    assert total_nans == 0, f"Expected 0 NaNs, found {total_nans}."


def test_all_registry_features_present():
    """Every column in FEATURE_COLUMNS must appear in the output."""
    df = generate_single_ticker_data(num_days=300)
    out_df = make_features(df, ticker="TEST")
    missing = [c for c in FEATURE_COLUMNS if c not in out_df.columns]
    assert missing == [], f"Missing features: {missing}"
