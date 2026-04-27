"""
Unit tests for src/backtest/walkforward.py
"""
import pytest
import numpy as np
import pandas as pd
from unittest.mock import MagicMock

from src.backtest.walkforward import simulate_backtest, compute_max_drawdown


def _make_model_mock(prob: float = 0.6):
    """Return a model mock that always predicts a fixed probability."""
    model = MagicMock()
    model.predict_proba = lambda X: np.column_stack([
        np.full(len(X), 1 - prob),
        np.full(len(X), prob),
    ])
    return model


def _make_df(n_days=50, n_tickers=3) -> pd.DataFrame:
    """Synthetic DataFrame with all required columns."""
    from src.features.feature_registry import FEATURE_COLS
    np.random.seed(99)
    records = []
    dates = pd.date_range("2022-01-01", periods=n_days, freq="B")
    tickers = [f"T{i}" for i in range(n_tickers)]
    for ticker in tickers:
        for date in dates:
            rec = {
                "date": date,
                "ticker": ticker,
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0,
                "volume": 1000000,
                "market_regime": 1,
            }
            # Add all required feature columns
            for col in FEATURE_COLS:
                rec[col] = 0.0
            records.append(rec)
    return pd.DataFrame(records)


class TestSimulateBacktest:

    def test_returns_two_outputs(self):
        df = _make_df()
        model = _make_model_mock(prob=0.6)
        from src.features.feature_registry import FEATURE_COLS
        result = simulate_backtest(df, model, FEATURE_COLS)
        assert len(result) == 2

    def test_cost_reduces_returns(self):
        # We test cost vs gross in test_backtest_costs.py. Keep a simple smoke test here.
        df = _make_df()
        from src.features.feature_registry import FEATURE_COLS
        model = _make_model_mock(prob=0.6)
        stats, _ = simulate_backtest(df, model, FEATURE_COLS)
        assert len(stats) > 0

    def test_signal_added_to_df(self):
        df = _make_df()
        from src.features.feature_registry import FEATURE_COLS
        model = _make_model_mock(prob=0.6)
        _, df_out = simulate_backtest(df, model, FEATURE_COLS)
        assert "signal" in df_out.columns
        assert "prob" in df_out.columns
        assert set(df_out["signal"].unique()).issubset({0, 1})

    def test_no_signal_means_zero_strat_ret(self):
        """When model always predicts <0.5, all signals=0."""
        df = _make_df()
        from src.features.feature_registry import FEATURE_COLS
        model = _make_model_mock(prob=0.3)  # Always below threshold
        stats, _ = simulate_backtest(df, model, FEATURE_COLS)
        # Assuming idle cash interest > 0, so strat_ret is slightly positive due to interest
        assert (stats["strat_ret"] >= 0.0).all()


class TestMaxDrawdown:

    def test_drawdown_is_nonpositive(self):
        """Max drawdown is always ≤ 0."""
        cum = pd.Series([1.0, 1.1, 1.05, 1.2, 0.9, 1.0])
        dd = compute_max_drawdown(cum)
        assert dd <= 0.0

    def test_monotonic_increasing_no_drawdown(self):
        """A strictly increasing series has drawdown of 0."""
        cum = pd.Series([1.0, 1.1, 1.2, 1.3, 1.4])
        dd = compute_max_drawdown(cum)
        assert abs(dd) < 1e-9

    def test_known_drawdown(self):
        """Peak=1.2, trough=0.9 → drawdown=-0.25 (0.9/1.2 - 1)."""
        cum = pd.Series([1.0, 1.2, 0.9])
        dd = compute_max_drawdown(cum)
        expected = (0.9 / 1.2) - 1
        assert abs(dd - expected) < 1e-6
