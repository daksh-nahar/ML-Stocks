import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from src.backtest.transaction_costs import (
    compute_total_transaction_cost,
    SlippageModel,
    OrderType
)
from src.backtest.backtest_engine import BacktestEngine
from src.backtest.report_generator import generate_backtest_tearsheet

def test_zero_commission_alpaca():
    cost = compute_total_transaction_cost(
        ticker='AAPL', trade_date='2024-01-15',
        side='buy', signal_price=150.0,
        share_count=100,
        avg_daily_volume_shares=50_000_000,
        avg_daily_dollar_volume=7_500_000_000,
        realized_vol_daily=0.015,
        order_type=OrderType.LIMIT
    )
    assert cost.commission == 0.0
    assert cost.sec_fee == 0.0  # buy side, no SEC fee
    assert cost.total_cost_bps > 0  # spread/impact still exist

def test_sec_fee_on_sells():
    cost = compute_total_transaction_cost(
        ticker='AAPL', trade_date='2024-01-15',
        side='sell', signal_price=150.0,
        share_count=1000,
        avg_daily_volume_shares=50_000_000,
        avg_daily_dollar_volume=7_500_000_000,
        realized_vol_daily=0.015,
        order_type=OrderType.LIMIT
    )
    expected_sec = (150.0 * 1000) * 0.0000278
    assert abs(cost.sec_fee - expected_sec) < 0.01

def test_market_impact_square_root_law():
    # Double the order size, impact should ~= sqrt(2) * original
    cost_small = compute_total_transaction_cost(
        ticker='AAPL', trade_date='2024-01-15', side='buy', signal_price=150.0,
        share_count=1000, avg_daily_volume_shares=50_000_000,
        avg_daily_dollar_volume=7_500_000_000, realized_vol_daily=0.015,
        order_type=OrderType.LIMIT
    )
    cost_large = compute_total_transaction_cost(
        ticker='AAPL', trade_date='2024-01-15', side='buy', signal_price=150.0,
        share_count=4000, avg_daily_volume_shares=50_000_000,
        avg_daily_dollar_volume=7_500_000_000, realized_vol_daily=0.015,
        order_type=OrderType.LIMIT
    )
    # Impact ratio should be ~sqrt(4) = 2x, not 4x
    # cost_large.market_impact is total impact in dollars
    # per share it goes up by sqrt(4)=2, so total dollars is 4*2 = 8x
    # wait, the formula is: impact_per_share * share_count
    # impact_per_share scales by sqrt(Q). 
    # Q goes up 4x -> impact_per_share goes up 2x
    # total impact goes up 8x
    impact_ratio = cost_large.market_impact / max(cost_small.market_impact, 1e-9)
    assert 7.8 <= impact_ratio <= 8.2

def test_limit_order_cheaper_than_market():
    cost_market = compute_total_transaction_cost(
        ticker='AAPL', trade_date='2024-01-15', side='buy', signal_price=150.0,
        share_count=1000, avg_daily_volume_shares=50_000_000,
        avg_daily_dollar_volume=7_500_000_000, realized_vol_daily=0.015,
        order_type=OrderType.MARKET
    )
    cost_limit = compute_total_transaction_cost(
        ticker='AAPL', trade_date='2024-01-15', side='buy', signal_price=150.0,
        share_count=1000, avg_daily_volume_shares=50_000_000,
        avg_daily_dollar_volume=7_500_000_000, realized_vol_daily=0.015,
        order_type=OrderType.LIMIT
    )
    assert cost_limit.total_cost_dollars < cost_market.total_cost_dollars

def test_next_day_open_execution():
    cost = compute_total_transaction_cost(
        ticker='AAPL', trade_date='2024-01-15', side='buy', signal_price=100.0,
        share_count=100, avg_daily_volume_shares=50_000_000,
        avg_daily_dollar_volume=7_500_000_000, realized_vol_daily=0.015,
        order_type=OrderType.LIMIT
    )
    assert cost.execution_price > 100.0

def test_backtest_no_lookahead():
    future_access_detected = False
    
    def signal_gen_spy(data, positions):
        nonlocal future_access_detected
        if 'AAPL' in data and 'future_price' in data['AAPL'].columns:
            future_access_detected = True
        return []
        
    engine = BacktestEngine()
    
    df = pd.DataFrame({'open': [100, 101], 'close': [100.5, 102]}, index=['2024-01-01', '2024-01-02'])
    
    engine.run(signal_gen_spy, {'AAPL': df}, '2024-01-01', '2024-01-02')
    assert future_access_detected == False

def test_backtest_drawdown_waterfall():
    engine = BacktestEngine(initial_capital=100_000)
    engine.current_equity = 84_000   # 16% drawdown
    engine.peak_equity = 100_000
    
    signals = [{'ticker': 'AAPL', 'signal_score': 0.9}]
    n_exec, n_rej = engine.process_signals(signals, '2024-01-01', {'AAPL': 100.0}, {})
    
    assert n_exec == 0
    assert n_rej == 1

def test_backtest_equity_accounting():
    engine = BacktestEngine(initial_capital=100_000)
    engine.execute_entry(
        ticker='AAPL', 
        signal={'dollar_amount': 10000},
        entry_date='2024-01-01',
        entry_price=100.0,
        price_df=pd.DataFrame(),
        portfolio_equity=100_000
    )
    
    equity = engine.compute_portfolio_equity({'AAPL': 100.0})
    assert abs(equity - (engine.cash + engine.positions['AAPL'].shares * 100.0)) < 1.0

def test_transaction_costs_reduce_returns():
    df = pd.DataFrame({'open': [100, 100, 100, 110], 'close': [100, 100, 100, 110]}, 
                      index=['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04'])
    
    def signal_generator(data, pos):
        if '2024-01-02' in data['AAPL'].index and len(pos) == 0:
            return [{'ticker': 'AAPL', 'signal_score': 1.0}]
        return []
        
    zero_slippage = SlippageModel(
        execution_offset_bps=0,
        market_order_slippage_bps=0,
        limit_order_slippage_bps=0
    )
    
    engine_zero = BacktestEngine(slippage_model=zero_slippage)
    res_zero = engine_zero.run(signal_generator, {'AAPL': df}, '2024-01-02', '2024-01-04')
    
    engine_full = BacktestEngine()
    res_full = engine_full.run(signal_generator, {'AAPL': df}, '2024-01-02', '2024-01-04')
    
    assert res_zero.total_return > res_full.total_return
    assert res_full.total_cost_dollars > 0

def test_max_drawdown_computation():
    equity = pd.Series([100, 110, 105, 90, 95, 88, 100])
    engine = BacktestEngine()
    max_dd, duration = engine.compute_max_drawdown(equity)
    assert abs(max_dd - (-0.20)) < 0.01
    assert duration >= 4

def create_mock_backtest_result():
    from src.backtest.backtest_engine import BacktestResult, DailyPortfolioSnapshot, BacktestTrade
    from src.backtest.transaction_costs import TransactionCostBreakdown
    import pandas as pd
    
    eq = pd.Series([100, 105, 110], index=['2024-01-01', '2024-01-02', '2024-01-03'])
    ret = eq.pct_change().dropna()
    dd = (eq - eq.cummax()) / eq.cummax()
    
    return BacktestResult(
        total_return=0.10,
        cagr=0.10,
        sharpe_ratio=1.5,
        sortino_ratio=2.0,
        calmar_ratio=1.0,
        max_drawdown=-0.05,
        max_drawdown_duration_days=5,
        n_trades=10,
        win_rate=0.6,
        avg_win_pct=0.05,
        avg_loss_pct=-0.03,
        profit_factor=2.0,
        avg_holding_days=5,
        max_consecutive_wins=3,
        max_consecutive_losses=2,
        total_cost_dollars=500,
        total_cost_as_pct_gross=5.0,
        avg_cost_per_trade_bps=10.0,
        annual_cost_drag_pct=0.01,
        annualized_volatility=0.15,
        var_95=-0.02,
        var_99=-0.03,
        cvar_95=-0.04,
        equity_curve=eq,
        daily_returns=ret,
        drawdown_series=dd,
        daily_snapshots=[],
        all_trades=[],
        all_costs=[],
        start_date="2024-01-01",
        end_date="2024-01-03",
        initial_capital=100000,
        final_equity=110000,
        benchmark_return=0.05,
        alpha_vs_benchmark=0.05
    )

def test_html_tearsheet_generates(tmp_path):
    result = create_mock_backtest_result()
    path = tmp_path / "test_tearsheet.html"
    out = generate_backtest_tearsheet(result, output_path=str(path))
    
    assert Path(out).exists()
    assert Path(out).stat().st_size > 10_000
    html_content = Path(out).read_text()
    assert '<html>' in html_content
    assert 'base64' in html_content
