# tests/test_target_variable.py
"""Tests for multi-horizon target variable computation."""
import pytest
import pandas as pd
import numpy as np
from src.models.prepare_dataset import add_target_nextday


@pytest.fixture
def sample_features_df():
    """Create a minimal DataFrame that mimics make_features output."""
    dates = pd.bdate_range("2023-01-02", periods=30, freq="B")
    tickers = ["AAPL", "MSFT"]
    rows = []
    rng = np.random.default_rng(42)
    for t in tickers:
        base_price = 150.0 if t == "AAPL" else 300.0
        prices = base_price * np.cumprod(1 + rng.normal(0.0005, 0.015, len(dates)))
        for i, d in enumerate(dates):
            rows.append({
                "date": d,
                "ticker": t,
                "open": prices[i] * 0.999,
                "high": prices[i] * 1.01,
                "low": prices[i] * 0.99,
                "close": prices[i],
                "volume": int(rng.integers(1_000_000, 10_000_000)),
            })

    # Add SPY as benchmark
    spy_prices = 450.0 * np.cumprod(1 + rng.normal(0.0003, 0.012, len(dates)))
    for i, d in enumerate(dates):
        rows.append({
            "date": d,
            "ticker": "SPY",
            "open": spy_prices[i] * 0.999,
            "high": spy_prices[i] * 1.01,
            "low": spy_prices[i] * 0.99,
            "close": spy_prices[i],
            "volume": int(rng.integers(50_000_000, 100_000_000)),
        })

    return pd.DataFrame(rows)


class TestTargetVariableDesign:
    def test_adds_target_column(self, sample_features_df):
        result = add_target_nextday(sample_features_df)
        assert "y" in result.columns, "Target column 'y' must be present"

    def test_multi_horizon_returns(self, sample_features_df):
        result = add_target_nextday(sample_features_df)
        for col in ["horizon_1d", "horizon_5d", "horizon_10d"]:
            assert col in result.columns, f"Missing multi-horizon column: {col}"

    def test_forward_sharpe(self, sample_features_df):
        result = add_target_nextday(sample_features_df)
        assert "forward_sharpe_5d" in result.columns

    def test_target_is_binary(self, sample_features_df):
        result = add_target_nextday(sample_features_df)
        valid_y = result["y"].dropna()
        assert set(valid_y.unique()).issubset({0, 1}), "Target must be binary 0/1"

    def test_no_lookahead_in_target(self, sample_features_df):
        """Target must be NaN for the last rows where forward returns can't be computed."""
        result = add_target_nextday(sample_features_df)
        # For each ticker, the last N rows should have NaN target
        for ticker in ["AAPL", "MSFT"]:
            ticker_df = result[result["ticker"] == ticker].sort_values("date")
            # Last row's forward return should be NaN
            assert pd.isna(ticker_df["horizon_1d"].iloc[-1]), \
                f"Last row for {ticker} should have NaN horizon_1d (no lookahead)"

    def test_output_shape_preserved(self, sample_features_df):
        result = add_target_nextday(sample_features_df)
        assert len(result) == len(sample_features_df), "Row count should not change"
