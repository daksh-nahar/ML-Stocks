import pytest
import numpy as np
import pandas as pd
from typing import List

from src.backtest.performance_attribution import (
    compute_signal_attribution,
    compute_regime_attribution,
    compute_holding_period_attribution,
    compute_mae_mfe_analysis,
    run_full_attribution,
    RegimeAttributionResult,
    SignalAttributionResult
)
from src.backtest.factor_analysis import run_factor_regression
from src.backtest.monte_carlo import bootstrap_daily_returns
from src.backtest.scenario_analysis import create_rate_shock_scenario

# Mock Objects
class MockTrade:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

def create_mock_trades() -> List[MockTrade]:
    trades = []
    # 50 momentum trades (positive return)
    for _ in range(50):
        trades.append(MockTrade(
            signal_type='momentum',
            net_return_pct=0.02,
            net_pnl=200,
            gross_return_pct=0.022,
            holding_days=5,
            total_cost_bps=20,
            regime_at_entry='bull_low_vol',
            max_adverse_excursion=0.01,
            max_favorable_excursion=0.03,
            entry_date='2024-01-01',
            exit_date='2024-01-05'
        ))
    # 50 mean_reversion trades (negative return)
    for _ in range(50):
        trades.append(MockTrade(
            signal_type='mean_reversion',
            net_return_pct=-0.01,
            net_pnl=-100,
            gross_return_pct=-0.008,
            holding_days=5,
            total_cost_bps=20,
            regime_at_entry='bear_high_vol',
            max_adverse_excursion=0.04,
            max_favorable_excursion=0.005,
            entry_date='2024-01-01',
            exit_date='2024-01-05'
        ))
    return trades

def create_holding_period_trades() -> List[MockTrade]:
    trades = []
    for _ in range(20):
        trades.append(MockTrade(holding_days=2, net_return_pct=0.005, net_pnl=50, max_adverse_excursion=0.01, max_favorable_excursion=0.01))
    for _ in range(20):
        trades.append(MockTrade(holding_days=5, net_return_pct=0.020, net_pnl=200, max_adverse_excursion=0.01, max_favorable_excursion=0.03)) # Optimal
    for _ in range(20):
        trades.append(MockTrade(holding_days=10, net_return_pct=0.010, net_pnl=100, max_adverse_excursion=0.01, max_favorable_excursion=0.02))
    return trades

def create_mock_factor_data(mkt_returns: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame(index=mkt_returns.index)
    df['MKT_RF'] = mkt_returns
    df['SMB'] = np.random.normal(0, 0.01, len(mkt_returns))
    df['HML'] = np.random.normal(0, 0.01, len(mkt_returns))
    df['RF'] = 0.0
    return df

class MockSnapshot:
    def __init__(self, date, vol_regime):
        self.date = date
        self.vol_regime = vol_regime

# TESTS

def test_signal_attribution_separates_types():
    trades = create_mock_trades()
    result = compute_signal_attribution(trades)
    assert result['momentum'].avg_net_return > 0
    assert result['mean_reversion'].avg_net_return < 0
    assert result['momentum'].signal_has_edge == True

def test_ttest_significance():
    # Perfect edge
    trades = [MockTrade(signal_type='sig1', net_return_pct=0.02, net_pnl=100, gross_return_pct=0.02, holding_days=5) for _ in range(30)]
    result = compute_signal_attribution(trades)
    assert result['sig1'].p_value < 0.001
    assert result['sig1'].is_significant == True

    # Random no edge
    np.random.seed(42)
    random_rets = np.random.normal(0, 0.03, 30)
    trades2 = [MockTrade(signal_type='sig2', net_return_pct=r, net_pnl=r*1000, gross_return_pct=r, holding_days=5) for r in random_rets]
    result2 = compute_signal_attribution(trades2)
    assert result2['sig2'].is_significant == False

def test_regime_attribution_recommendation():
    trades = []
    for _ in range(20):
        trades.append(MockTrade(regime_at_entry='crisis', net_return_pct=-0.018, net_pnl=-180, holding_days=5))
    res = compute_regime_attribution(trades)
    assert res['crisis'].recommendation == 'avoid'

def test_holding_period_optimal_detection():
    trades = create_holding_period_trades()
    res = compute_holding_period_attribution(trades)
    assert res['4-7d'].annualized_return > res['1-3d'].annualized_return
    assert res['4-7d'].annualized_return > res['8-14d'].annualized_return

def test_mae_optimal_stop_calculation():
    trades = create_mock_trades()
    res = compute_mae_mfe_analysis(trades)
    assert res['optimal_stop_pct'] > 0
    assert res['optimal_stop_pct'] < 0.10

def test_factor_regression_alpha():
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=252, freq='B')
    mkt_returns = pd.Series(np.random.normal(0.0004, 0.01, 252), index=dates)
    known_alpha = 0.0003
    strategy_returns = known_alpha + 0.8 * mkt_returns + np.random.normal(0, 0.005, 252)
    
    factors = create_mock_factor_data(mkt_returns)
    res = run_factor_regression(strategy_returns, factors)
    
    assert abs(res.alpha_daily - known_alpha) < 0.0005
    assert abs(res.beta_market - 0.8) < 0.1

def test_monte_carlo_probability_of_ruin():
    np.random.seed(42)
    bad_returns = pd.Series(np.random.normal(-0.002, 0.02, 252))
    mc = bootstrap_daily_returns(bad_returns, n_simulations=1000, initial_capital=100_000)
    assert mc.probability_of_ruin > 0.3

def test_monte_carlo_positive_edge_survives():
    np.random.seed(42)
    good_returns = pd.Series(np.random.normal(0.002, 0.01, 252))
    mc = bootstrap_daily_returns(good_returns, n_simulations=1000, initial_capital=100_000)
    assert mc.probability_of_ruin < 0.05
    assert mc.probability_of_profit > 0.85

def test_block_bootstrap_preserves_clusters():
    np.random.seed(42)
    n = 500
    phi = 0.5
    eps = np.random.normal(0, 0.01, n)
    ar1_returns = np.zeros(n)
    for i in range(1, n):
        ar1_returns[i] = phi * ar1_returns[i-1] + eps[i]
    rets = pd.Series(ar1_returns)
    
    mc_block = bootstrap_daily_returns(rets, n_simulations=500, method='block', block_size=10)
    mc_simple = bootstrap_daily_returns(rets, n_simulations=500, method='simple')
    
    # Using 'simple' directly randomises standard deviation, block maintains cluster volatility which typically expands total variance of endpoints
    assert np.std(mc_block.all_final_equities) >= np.std(mc_simple.all_final_equities) * 0.8

def test_scenario_modifies_features():
    df = pd.DataFrame({
        'ca_rate_direction_encoded': [0]*20,
        'vol_regime_encoded': [0]*20,
        'close': np.linspace(100, 110, 20)
    })
    mock_features = {'SPY': df}
    mod = create_rate_shock_scenario(mock_features, shock_magnitude=0.02)
    assert mod['SPY']['ca_rate_direction_encoded'].iloc[5] == -1
    assert mod['SPY']['vol_regime_encoded'].iloc[5] == 2

def test_full_attribution_recommendations():
    trades = create_mock_trades()
    snapshots = [MockSnapshot('2024-01-01', 0), MockSnapshot('2024-01-02', 1)]
    daily_rets = pd.Series(np.random.normal(0, 0.01, 20))
    
    rep = run_full_attribution(trades, snapshots, daily_rets)
    assert isinstance(rep.recommendations, list)
    assert len(rep.recommendations) >= 1
    assert rep.optimal_holding_days > 0
