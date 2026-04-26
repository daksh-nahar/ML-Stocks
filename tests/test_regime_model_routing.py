# tests/test_regime_model_routing.py
"""Tests for regime detection and model routing logic."""
import pytest
import pandas as pd
import numpy as np
from src.models.regime_detector import detect_regime, REGIME_MAP


@pytest.fixture
def regime_df():
    """DataFrame with spy_50d_above_200d and vix_level columns."""
    dates = pd.bdate_range("2023-01-02", periods=20, freq="B")
    rows = []
    for d in dates:
        rows.append({"date": d, "ticker": "AAPL", "close": 150.0,
                      "spy_50d_above_200d": 1, "vix_level": 15.0})
    return pd.DataFrame(rows)


class TestRegimeDetector:
    def test_bull_regime(self, regime_df):
        """SPY trending up + low VIX = BULL."""
        result = detect_regime(regime_df)
        assert (result["market_regime"] == 0).all()
        assert (result["market_regime_label"] == "BULL").all()

    def test_bear_regime(self):
        df = pd.DataFrame([{
            "date": pd.Timestamp("2023-06-01"), "ticker": "AAPL", "close": 100.0,
            "spy_50d_above_200d": 0, "vix_level": 28.0,
        }])
        result = detect_regime(df)
        assert result["market_regime"].iloc[0] == 1
        assert result["market_regime_label"].iloc[0] == "BEAR"

    def test_high_vol_overrides(self):
        """VIX > 30 should override even bull conditions."""
        df = pd.DataFrame([{
            "date": pd.Timestamp("2023-06-01"), "ticker": "AAPL", "close": 100.0,
            "spy_50d_above_200d": 1, "vix_level": 35.0,
        }])
        result = detect_regime(df)
        assert result["market_regime"].iloc[0] == 2
        assert result["market_regime_label"].iloc[0] == "HIGH_VOL"

    def test_sideways_default(self):
        """Conditions that don't match bull/bear/high_vol = SIDEWAYS."""
        df = pd.DataFrame([{
            "date": pd.Timestamp("2023-06-01"), "ticker": "AAPL", "close": 100.0,
            "spy_50d_above_200d": 1, "vix_level": 22.0,
        }])
        result = detect_regime(df)
        assert result["market_regime"].iloc[0] == 3
        assert result["market_regime_label"].iloc[0] == "SIDEWAYS"

    def test_one_hot_encoding(self, regime_df):
        result = detect_regime(regime_df)
        for col in ["regime_BULL", "regime_BEAR", "regime_HIGH_VOL", "regime_SIDEWAYS"]:
            assert col in result.columns, f"Missing one-hot column: {col}"
        # For bull regime, only regime_BULL should be 1
        assert (result["regime_BULL"] == 1).all()
        assert (result["regime_BEAR"] == 0).all()

    def test_missing_macro_fallback(self):
        """Without macro columns, should fallback to SIDEWAYS."""
        df = pd.DataFrame([{
            "date": pd.Timestamp("2023-06-01"), "ticker": "AAPL", "close": 100.0,
        }])
        result = detect_regime(df)
        assert result["market_regime"].iloc[0] == 3

    def test_regime_map_completeness(self):
        assert set(REGIME_MAP.values()) == {"BULL", "BEAR", "HIGH_VOL", "SIDEWAYS"}
