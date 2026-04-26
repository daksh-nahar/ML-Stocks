# tests/test_kelly.py
"""Tests for Kelly Criterion and confidence-scaled position sizing."""
import pytest
from unittest.mock import MagicMock, PropertyMock
from src.trading.risk_manager import RiskManager


@pytest.fixture
def risk_manager():
    """Create a RiskManager with a mocked portfolio."""
    portfolio = MagicMock()
    portfolio.get_portfolio_value.return_value = 100_000.0
    portfolio.get_num_positions.return_value = 3
    portfolio.positions = MagicMock()
    portfolio.positions.empty = True

    # Mock get_latest_quotes to return a price
    portfolio.client = MagicMock()
    portfolio.client.get_latest_quotes.return_value = {"AAPL": 150.0}

    rm = RiskManager.__new__(RiskManager)
    rm.portfolio = portfolio
    rm.daily_start_equity = 100_000.0
    return rm


class TestKellyCriterion:
    def test_kelly_positive_edge(self, risk_manager):
        """55% win rate with 1.5:1 payoff should yield a positive fraction."""
        frac = risk_manager.compute_kelly_fraction(win_rate=0.55, payoff_ratio=1.5)
        assert frac > 0, "Positive edge must produce positive Kelly fraction"

    def test_kelly_no_edge(self, risk_manager):
        """50% win rate with 1:1 payoff → zero or negative edge → 0."""
        frac = risk_manager.compute_kelly_fraction(win_rate=0.50, payoff_ratio=1.0)
        assert frac == 0.0, "No edge should produce zero Kelly"

    def test_kelly_negative_edge(self, risk_manager):
        """40% win rate with 1:1 payoff → negative edge → clamped to 0."""
        frac = risk_manager.compute_kelly_fraction(win_rate=0.40, payoff_ratio=1.0)
        assert frac == 0.0

    def test_kelly_is_half(self, risk_manager):
        """Should return half-Kelly for conservatism."""
        full_kelly = 0.55 - (0.45 / 1.5)  # 0.55 - 0.30 = 0.25
        half = full_kelly / 2.0
        result = risk_manager.compute_kelly_fraction(win_rate=0.55, payoff_ratio=1.5)
        assert abs(result - half) < 1e-6

    def test_kelly_cap_at_40pct(self, risk_manager):
        """Even extreme edge should be capped at 40% full (20% half)."""
        frac = risk_manager.compute_kelly_fraction(win_rate=0.95, payoff_ratio=5.0)
        assert frac <= 0.20, "Half-Kelly must cap at 20%"

    def test_zero_payoff_ratio(self, risk_manager):
        frac = risk_manager.compute_kelly_fraction(win_rate=0.60, payoff_ratio=0.0)
        assert frac == 0.0


class TestConfidenceScaling:
    def test_full_confidence(self, risk_manager):
        scaled = risk_manager.get_confidence_scaled_size(0.10, confidence_score=1.0)
        assert scaled == 0.10

    def test_half_confidence(self, risk_manager):
        scaled = risk_manager.get_confidence_scaled_size(0.10, confidence_score=0.5)
        assert abs(scaled - 0.05) < 1e-6

    def test_zero_confidence(self, risk_manager):
        scaled = risk_manager.get_confidence_scaled_size(0.10, confidence_score=0.0)
        assert scaled == 0.0


class TestOptimalPositionSize:
    def test_returns_integer_shares(self, risk_manager):
        shares = risk_manager.get_optimal_position_size("AAPL", confidence=0.8)
        assert isinstance(shares, int)
        assert shares >= 0

    def test_higher_confidence_more_shares(self, risk_manager):
        low = risk_manager.get_optimal_position_size("AAPL", confidence=0.3)
        high = risk_manager.get_optimal_position_size("AAPL", confidence=1.0)
        assert high >= low, "Higher confidence should yield ≥ shares"

    def test_unknown_ticker_zero(self, risk_manager):
        risk_manager.portfolio.client.get_latest_quotes.return_value = {}
        shares = risk_manager.get_optimal_position_size("UNKNOWN", confidence=1.0)
        assert shares == 0
