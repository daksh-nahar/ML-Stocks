import pytest
import pandas as pd
from src.trading.kelly_sizer import (
    compute_full_kelly, apply_fractional_kelly, VolRegime,
    apply_portfolio_heat_check, apply_correlation_penalty
)
from src.trading.risk_manager import (
    compute_current_drawdown, DrawdownLevel, get_drawdown_size_multiplier,
    check_liquidity, check_sector_concentration, compute_mae_stop
)

def test_kelly_zero_edge():
    """Input: win_prob=0.40, win_return=0.01, loss_return=0.02. Expected: full_kelly < 0 -> clamped to 0.0"""
    result = compute_full_kelly(win_probability=0.40, expected_win_return=0.01, expected_loss_return=0.02)
    assert result == 0.0

def test_kelly_positive_edge():
    """Input: win_prob=0.60, win_return=0.02, loss_return=0.01. Expected: kelly approx 0.40"""
    result = compute_full_kelly(win_probability=0.60, expected_win_return=0.02, expected_loss_return=0.01)
    assert abs(result - 0.40) < 0.01

def test_fractional_kelly_crisis():
    """Input: full_kelly=0.30, regime=CRISIS, confidence=True. Expected: fractional = 0.30 * 0.05 = 0.015"""
    result, _ = apply_fractional_kelly(full_kelly=0.30, vol_regime=VolRegime.CRISIS, is_high_confidence=True)
    assert abs(result - 0.015) < 0.0001

def test_drawdown_waterfall_level3():
    """Input: current=85000, peak=100000 -> DD=15%. Expected: DrawdownLevel.LEVEL_3"""
    dd_pct, level = compute_current_drawdown(current_equity=85000, peak_equity=100000)
    assert level == DrawdownLevel.LEVEL_3
    size_multiplier = get_drawdown_size_multiplier(level)
    assert size_multiplier == 0.0

def test_drawdown_waterfall_level1():
    """Input: current=93000, peak=100000 -> DD=7%. Expected: DrawdownLevel.LEVEL_1"""
    dd_pct, level = compute_current_drawdown(current_equity=93000, peak_equity=100000)
    assert level == DrawdownLevel.LEVEL_1
    size_multiplier = get_drawdown_size_multiplier(level)
    assert size_multiplier == 0.75

def test_heat_check_at_capacity():
    """Input: position_fraction=0.15, deployed=0.75. Expected: trimmed to 0.05 (only 5% room left)"""
    result, passed = apply_portfolio_heat_check(position_fraction=0.15, current_deployed_pct=0.75, portfolio_value=100000)
    assert abs(result - 0.05) < 0.001
    assert passed == True

def test_correlation_rejection():
    """Input: avg_corr=0.90. Expected: position rejected"""
    result, penalty, reason = apply_correlation_penalty(position_fraction=0.10, avg_corr_to_portfolio=0.90)
    assert result == 0.0
    assert penalty == True
    assert "corr" in reason

def test_liquidity_filter_price():
    """Input: current_price=3.50. Expected: fails liquidity check"""
    passed, reason = check_liquidity("XYZ", current_price=3.50, avg_dollar_volume_21d=10_000_000, roll_spread_pct=0.001)
    assert passed == False
    assert "low_price" in reason

def test_sector_concentration():
    """Input: sector='Technology', current_tech_pct=0.28, new_position=0.05. Expected: fail limit"""
    passed, reason = check_sector_concentration(
        new_ticker_sector="Technology",
        current_sector_allocations={"Technology": 0.28},
        new_position_pct=0.05
    )
    assert passed == False

def test_mae_stop_triggers():
    """Input: current_mae=0.08, historical_mae=[0.01, ..., 0.05]. Expected: stop triggered"""
    historical_mae = pd.Series([0.01, 0.02, 0.03, 0.04, 0.045, 0.048, 0.049, 0.050, 0.052, 0.055])
    # 95th percentile is around 0.05365
    result = compute_mae_stop(ticker="ABC", current_adverse_excursion=0.08, historical_mae_series=historical_mae)
    assert result == True
