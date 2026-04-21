# tests/test_backtest_costs.py
"""Tests for realistic backtest friction modeling."""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock
from src.backtest.walkforward import simulate_backtest, compute_max_drawdown


@pytest.fixture
def mock_model():
    """Model that always predicts 'buy' (prob=0.9)."""
    model = MagicMock()
    model.predict_proba = MagicMock(
        side_effect=lambda X: np.column_stack([np.full(len(X), 0.1), np.full(len(X), 0.9)])
    )
    return model


@pytest.fixture
def backtest_df():
    """Minimal OHLCV DataFrame with 2 tickers over 30 days."""
    dates = pd.bdate_range("2023-01-02", periods=30, freq="B")
    feature_cols = ["ret_1d", "vol_20d"]
    rows = []
    rng = np.random.default_rng(123)
    for t in ["AAPL", "MSFT"]:
        base = 150.0 if t == "AAPL" else 300.0
        prices = base * np.cumprod(1 + rng.normal(0.001, 0.02, len(dates)))
        for i, d in enumerate(dates):
            rows.append({
                "date": d, "ticker": t,
                "open": prices[i] * 0.999,
                "high": prices[i] * 1.01,
                "low": prices[i] * 0.99,
                "close": prices[i],
                "volume": 5_000_000,
                "avg_dollar_vol_20d": prices[i] * 5_000_000,
                "ret_1d": rng.normal(0.001, 0.02),
                "vol_20d": 0.02,
                "y": int(rng.random() > 0.5),
            })
    return pd.DataFrame(rows), feature_cols


class TestBacktestCosts:
    def test_returns_stats_dataframe(self, backtest_df, mock_model):
        df, fcols = backtest_df
        stats, signals = simulate_backtest(df, mock_model, fcols)
        assert isinstance(stats, pd.DataFrame)
        assert "strat_ret" in stats.columns
        assert "cum_strat" in stats.columns

    def test_execution_at_next_open(self, backtest_df, mock_model):
        df, fcols = backtest_df
        stats, signals = simulate_backtest(df, mock_model, fcols)
        # Signal df should have next_open and next_close columns
        assert "next_open" in signals.columns
        assert "next_close" in signals.columns

    def test_spread_and_slippage_reduce_returns(self, backtest_df, mock_model):
        df, fcols = backtest_df
        stats, _ = simulate_backtest(df, mock_model, fcols)
        # Total spread and slippage should be > 0 (since we trade every day)
        assert stats["total_spread_cost"].sum() > 0, "Spread costs must be positive"
        assert stats["total_slippage_cost"].sum() > 0, "Slippage costs must be positive"

    def test_net_less_than_gross(self, backtest_df, mock_model):
        df, fcols = backtest_df
        stats, _ = simulate_backtest(df, mock_model, fcols)
        trading_days = stats[stats["trades"] > 0]
        if len(trading_days) > 0:
            # Net return should be less than gross on average (friction eats returns)
            gross_total = trading_days["gross_return"].sum()
            net_total = trading_days["strat_ret"].sum()
            assert net_total <= gross_total, "Net should be ≤ gross after costs"

    def test_cash_interest_on_idle_days(self, backtest_df):
        """When model predicts no buys, idle cash should earn interest."""
        model = MagicMock()
        model.predict_proba = MagicMock(
            side_effect=lambda X: np.column_stack([np.full(len(X), 0.9), np.full(len(X), 0.1)])
        )
        df, fcols = backtest_df
        stats, _ = simulate_backtest(df, model, fcols)
        idle_days = stats[stats["trades"] == 0]
        if len(idle_days) > 0:
            assert idle_days["cash_interest_earned"].sum() > 0

    def test_max_drawdown_computation(self):
        cum = pd.Series([1.0, 1.1, 1.05, 0.9, 0.95, 1.0])
        dd = compute_max_drawdown(cum)
        # Max drawdown from 1.1 to 0.9 = (0.9 - 1.1) / 1.1 ≈ -0.1818
        assert dd < 0
        assert abs(dd - (-0.1818)) < 0.01
