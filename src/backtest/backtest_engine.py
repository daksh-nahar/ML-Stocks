import numpy as np
import pandas as pd
import logging
from dataclasses import dataclass, field
from typing import Optional, Callable
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import json

from src.backtest.transaction_costs import (
    compute_total_transaction_cost,
    TransactionCostBreakdown,
    SlippageModel,
    OrderType,
    compute_portfolio_turnover_costs,
    BPS
)

logger = logging.getLogger(__name__)

@dataclass
class BacktestPosition:
    ticker: str
    entry_date: str
    entry_price: float
    shares: int
    dollar_value: float
    stop_price: float
    target_price: float
    signal_type: str
    vol_regime_at_entry: str
    regime_at_entry: str
    max_adverse_excursion: float = 0.0
    max_favorable_excursion: float = 0.0
    days_held: int = 0


@dataclass
class BacktestTrade:
    ticker: str
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    shares: int
    side: str

    gross_return_pct: float
    net_return_pct: float
    gross_pnl: float
    net_pnl: float

    entry_cost: TransactionCostBreakdown
    exit_cost: TransactionCostBreakdown
    total_cost_dollars: float
    total_cost_bps: float

    signal_type: str
    vol_regime_at_entry: str
    regime_at_entry: str
    holding_days: int
    exit_reason: str

    max_adverse_excursion: float
    max_favorable_excursion: float
    mae_as_pct_of_loss: float


@dataclass
class DailyPortfolioSnapshot:
    date: str
    cash: float
    positions_value: float
    total_equity: float
    n_positions: int
    daily_pnl: float
    daily_return_pct: float
    drawdown_pct: float
    deployed_pct: float

    daily_costs_dollars: float
    daily_costs_bps: float

    n_signals_today: int
    n_trades_executed: int
    n_trades_rejected: int


@dataclass
class BacktestResult:
    total_return: float
    cagr: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    max_drawdown_duration_days: int

    n_trades: int
    win_rate: float
    avg_win_pct: float
    avg_loss_pct: float
    profit_factor: float
    avg_holding_days: float
    max_consecutive_wins: int
    max_consecutive_losses: int

    total_cost_dollars: float
    total_cost_as_pct_gross: float
    avg_cost_per_trade_bps: float
    annual_cost_drag_pct: float

    annualized_volatility: float
    var_95: float
    var_99: float
    cvar_95: float

    equity_curve: pd.Series
    daily_returns: pd.Series
    drawdown_series: pd.Series
    daily_snapshots: list[DailyPortfolioSnapshot]
    all_trades: list[BacktestTrade]
    all_costs: list[TransactionCostBreakdown]

    start_date: str
    end_date: str
    initial_capital: float
    final_equity: float
    benchmark_return: float
    alpha_vs_benchmark: float


class BacktestEngine:
    """
    Production-grade backtesting engine.
    """

    def __init__(
        self,
        initial_capital: float = 100_000.0,
        slippage_model: Optional[SlippageModel] = None,
        default_order_type: OrderType = OrderType.LIMIT,
        max_positions: int = 20,
        risk_free_rate: float = 0.05,
        benchmark_ticker: str = "SPY"
    ):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.slippage_model = slippage_model or SlippageModel()
        self.default_order_type = default_order_type
        self.max_positions = max_positions
        self.risk_free_rate = risk_free_rate
        self.benchmark_ticker = benchmark_ticker

        self.positions: dict[str, BacktestPosition] = {}
        self.peak_equity: float = initial_capital
        self.current_equity: float = initial_capital

        self.daily_snapshots: list[DailyPortfolioSnapshot] = []
        self.completed_trades: list[BacktestTrade] = []
        self.all_costs: list[TransactionCostBreakdown] = []

        self.n_signals_total: int = 0
        self.n_trades_executed: int = 0
        self.n_trades_rejected: int = 0

    def compute_portfolio_equity(
        self,
        current_prices: dict[str, float]
    ) -> float:
        positions_value = sum(
            pos.shares * current_prices.get(pos.ticker, pos.entry_price)
            for pos in self.positions.values()
        )
        return self.cash + positions_value

    def check_stops_and_exits(
        self,
        current_date: str,
        current_prices: dict[str, float],
        price_histories: dict[str, pd.DataFrame],
        drawdown_level: int
    ) -> list[dict]:
        exits = []
        for ticker, pos in list(self.positions.items()):
            current_price = current_prices.get(ticker, pos.entry_price)
            
            # Update MAE / MFE
            current_return = (current_price - pos.entry_price) / pos.entry_price
            pos.max_favorable_excursion = max(pos.max_favorable_excursion, current_return)
            pos.max_adverse_excursion = max(pos.max_adverse_excursion, -current_return if current_return < 0 else 0)
            pos.days_held += 1
            
            exit_reason = None
            if current_price <= pos.stop_price:
                exit_reason = "atr_stop"
            elif current_price >= pos.target_price:
                exit_reason = "target_hit"
            elif pos.days_held > 20 and current_return < 0:
                exit_reason = "time_stop"
            elif drawdown_level >= 2 and current_return > 0:
                exit_reason = "drawdown_winner_close"
                
            if exit_reason:
                exits.append({
                    "ticker": ticker,
                    "exit_reason": exit_reason,
                    "exit_price": current_price
                })
        return exits

    def execute_exit(
        self,
        ticker: str,
        exit_reason: str,
        exit_price: float,
        exit_date: str,
        price_df: pd.DataFrame
    ) -> BacktestTrade:
        pos = self.positions[ticker]
        
        # We need historical vol, ADV etc. If not in price_df, mock them.
        adv = price_df['volume'].mean() if 'volume' in price_df.columns else 5_000_000
        adv_dollars = adv * exit_price
        
        # Calculate daily vol properly if close is available
        if 'close' in price_df.columns and len(price_df) > 1:
            rets = price_df['close'].pct_change().dropna()
            vol = rets.std()
        else:
            vol = 0.02
            
        exit_cost = compute_total_transaction_cost(
            ticker=ticker,
            trade_date=exit_date,
            side='sell',
            signal_price=exit_price,
            share_count=pos.shares,
            avg_daily_volume_shares=adv,
            avg_daily_dollar_volume=adv_dollars,
            realized_vol_daily=vol,
            roll_spread_pct=None,
            order_type=self.default_order_type,
            slippage_model=self.slippage_model
        )
        self.all_costs.append(exit_cost)
        
        gross_pnl = (exit_cost.execution_price - pos.entry_price) * pos.shares
        
        # We need the entry cost to compute net
        # We can find it in self.all_costs
        entry_cost_list = [c for c in self.all_costs if c.ticker == ticker and c.side == 'buy' and c.trade_date == pos.entry_date]
        entry_cost = entry_cost_list[-1] if entry_cost_list else None
        
        entry_cost_dollars = entry_cost.total_cost_dollars if entry_cost else 0.0
        
        net_pnl = gross_pnl - entry_cost_dollars - exit_cost.total_cost_dollars
        
        gross_ret = gross_pnl / pos.dollar_value
        net_ret = net_pnl / pos.dollar_value
        
        self.cash += (exit_cost.execution_price * pos.shares) - exit_cost.total_cost_dollars
        
        del self.positions[ticker]
        
        trade = BacktestTrade(
            ticker=ticker,
            entry_date=pos.entry_date,
            exit_date=exit_date,
            entry_price=pos.entry_price,
            exit_price=exit_cost.execution_price,
            shares=pos.shares,
            side='long',
            gross_return_pct=gross_ret,
            net_return_pct=net_ret,
            gross_pnl=gross_pnl,
            net_pnl=net_pnl,
            entry_cost=entry_cost,
            exit_cost=exit_cost,
            total_cost_dollars=entry_cost_dollars + exit_cost.total_cost_dollars,
            total_cost_bps=(entry_cost_dollars + exit_cost.total_cost_dollars) / pos.dollar_value * 10000,
            signal_type=pos.signal_type,
            vol_regime_at_entry=pos.vol_regime_at_entry,
            regime_at_entry=pos.regime_at_entry,
            holding_days=pos.days_held,
            exit_reason=exit_reason,
            max_adverse_excursion=pos.max_adverse_excursion,
            max_favorable_excursion=pos.max_favorable_excursion,
            mae_as_pct_of_loss=pos.max_adverse_excursion / abs(net_ret) if net_ret < 0 else 0.0
        )
        self.completed_trades.append(trade)
        return trade

    def execute_entry(
        self,
        ticker: str,
        signal: dict,
        entry_date: str,
        entry_price: float,
        price_df: pd.DataFrame,
        portfolio_equity: float
    ) -> Optional[BacktestPosition]:
        if ticker in self.positions or len(self.positions) >= self.max_positions:
            self.n_trades_rejected += 1
            return None
            
        dollar_amount = signal.get('dollar_amount', portfolio_equity * 0.05)
        if dollar_amount > self.cash:
            dollar_amount = self.cash
            
        share_count = int(dollar_amount / entry_price)
        if share_count < 1:
            self.n_trades_rejected += 1
            return None
            
        adv = signal.get('avg_volume_shares_21d', 5_000_000)
        adv_dollars = signal.get('avg_dollar_volume_21d', adv * entry_price)
        vol = signal.get('realized_vol_daily', 0.02)
        
        entry_cost = compute_total_transaction_cost(
            ticker=ticker,
            trade_date=entry_date,
            side='buy',
            signal_price=entry_price,
            share_count=share_count,
            avg_daily_volume_shares=adv,
            avg_daily_dollar_volume=adv_dollars,
            realized_vol_daily=vol,
            roll_spread_pct=signal.get('roll_spread_pct'),
            order_type=signal.get('order_type', self.default_order_type),
            slippage_model=self.slippage_model
        )
        
        actual_cost = entry_cost.execution_price * share_count + entry_cost.total_cost_dollars
        
        if actual_cost > self.cash:
            # Scale down
            share_count = int(self.cash / (entry_cost.execution_price * 1.01))
            if share_count < 1:
                self.n_trades_rejected += 1
                return None
            
            # Recompute with lower share count
            entry_cost = compute_total_transaction_cost(
                ticker=ticker, trade_date=entry_date, side='buy',
                signal_price=entry_price, share_count=share_count,
                avg_daily_volume_shares=adv, avg_daily_dollar_volume=adv_dollars,
                realized_vol_daily=vol, roll_spread_pct=signal.get('roll_spread_pct'),
                order_type=signal.get('order_type', self.default_order_type),
                slippage_model=self.slippage_model
            )
            actual_cost = entry_cost.execution_price * share_count + entry_cost.total_cost_dollars

        self.cash -= actual_cost
        self.all_costs.append(entry_cost)
        
        pos = BacktestPosition(
            ticker=ticker,
            entry_date=entry_date,
            entry_price=entry_cost.execution_price,
            shares=share_count,
            dollar_value=entry_cost.execution_price * share_count,
            stop_price=signal.get('stop_price', entry_price * 0.95),
            target_price=signal.get('target_price', entry_price * 1.10),
            signal_type=signal.get('signal_type', 'unknown'),
            vol_regime_at_entry=signal.get('vol_regime', 'normal'),
            regime_at_entry=signal.get('regime', 'neutral')
        )
        self.positions[ticker] = pos
        self.n_trades_executed += 1
        return pos

    def process_signals(
        self,
        signals: list[dict],
        current_date: str,
        current_prices: dict[str, float],
        price_histories: dict[str, pd.DataFrame]
    ) -> tuple[int, int]:
        
        if not signals:
            return 0, 0
            
        signals = sorted(signals, key=lambda x: x.get('signal_score', 0), reverse=True)
        
        current_dd = (self.peak_equity - self.current_equity) / self.peak_equity
        if current_dd >= 0.15:
            self.n_trades_rejected += len(signals)
            return 0, len(signals)
            
        size_multiplier = 1.0
        if current_dd >= 0.10:
            size_multiplier = 0.50
        elif current_dd >= 0.05:
            size_multiplier = 0.75
            
        n_exec = 0
        n_rej = 0
        
        for sig in signals:
            if current_dd >= 0.15 or len(self.positions) >= self.max_positions or self.cash <= 0:
                n_rej += 1
                self.n_trades_rejected += 1
                continue
                
            ticker = sig['ticker']
            if ticker in self.positions:
                n_rej += 1
                continue
                
            if 'dollar_amount' in sig:
                sig['dollar_amount'] *= size_multiplier
            else:
                sig['dollar_amount'] = (self.current_equity * 0.05) * size_multiplier
                
            entry_price = current_prices.get(ticker)
            if not entry_price:
                n_rej += 1
                continue
                
            pos = self.execute_entry(
                ticker, sig, current_date, entry_price, 
                price_histories.get(ticker, pd.DataFrame()), self.current_equity
            )
            
            if pos:
                n_exec += 1
            else:
                n_rej += 1
                
        return n_exec, n_rej

    def record_daily_snapshot(
        self,
        current_date: str,
        current_prices: dict[str, float],
        n_signals: int,
        n_executed: int,
        n_rejected: int,
        daily_costs: float
    ) -> DailyPortfolioSnapshot:
        total_equity = self.compute_portfolio_equity(current_prices)
        if total_equity > self.peak_equity:
            self.peak_equity = total_equity
            
        self.current_equity = total_equity
            
        drawdown_pct = (self.peak_equity - total_equity) / self.peak_equity
        positions_value = total_equity - self.cash
        
        yesterday_equity = self.daily_snapshots[-1].total_equity if self.daily_snapshots else self.initial_capital
        daily_pnl = total_equity - yesterday_equity
        daily_return_pct = daily_pnl / yesterday_equity if yesterday_equity > 0 else 0.0
        
        daily_costs_bps = (daily_costs / positions_value * 10000) if positions_value > 0 else 0.0
        
        snapshot = DailyPortfolioSnapshot(
            date=current_date,
            cash=self.cash,
            positions_value=positions_value,
            total_equity=total_equity,
            n_positions=len(self.positions),
            daily_pnl=daily_pnl,
            daily_return_pct=daily_return_pct,
            drawdown_pct=drawdown_pct,
            deployed_pct=positions_value / total_equity if total_equity > 0 else 0.0,
            daily_costs_dollars=daily_costs,
            daily_costs_bps=daily_costs_bps,
            n_signals_today=n_signals,
            n_trades_executed=n_executed,
            n_trades_rejected=n_rejected
        )
        self.daily_snapshots.append(snapshot)
        return snapshot

    def run(
        self,
        signal_generator: Callable,
        price_data: dict[str, pd.DataFrame],
        start_date: str,
        end_date: str,
        benchmark_data: Optional[pd.DataFrame] = None
    ) -> BacktestResult:
        
        # Collect all unique dates
        all_dates = set()
        for df in price_data.values():
            all_dates.update(df.index.astype(str).tolist())
        sorted_dates = sorted([d for d in all_dates if start_date <= d <= end_date])
        
        for i, today in enumerate(sorted_dates):
            yesterday = sorted_dates[i-1] if i > 0 else None
            
            # STEP 1: GET PRICES at OPEN for execution
            today_open_prices = {}
            today_close_prices = {}
            for ticker, df in price_data.items():
                if today in df.index:
                    today_open_prices[ticker] = float(df.loc[today, 'open'])
                    today_close_prices[ticker] = float(df.loc[today, 'close'])
                    
            if not today_open_prices:
                continue
                
            # STEP 2: CHECK EXITS
            drawdown_level = 0
            current_dd = (self.peak_equity - self.current_equity) / self.peak_equity if self.peak_equity > 0 else 0
            if current_dd >= 0.15: drawdown_level = 3
            elif current_dd >= 0.10: drawdown_level = 2
            elif current_dd >= 0.05: drawdown_level = 1
                
            exits = self.check_stops_and_exits(today, today_open_prices, price_data, drawdown_level)
            
            daily_costs = 0.0
            
            for ex in exits:
                tr = self.execute_exit(
                    ex['ticker'], ex['exit_reason'], ex['exit_price'], 
                    today, price_data.get(ex['ticker'])
                )
                daily_costs += tr.exit_cost.total_cost_dollars
                
            # STEP 3: GENERATE SIGNALS using data up to yesterday
            signals = []
            if yesterday:
                # We build a dict of data up to yesterday to pass to generator
                data_up_to_yesterday = {}
                for ticker, df in price_data.items():
                    data_up_to_yesterday[ticker] = df.loc[:yesterday]
                
                signals = signal_generator(data_up_to_yesterday, self.positions)
                self.n_signals_total += len(signals)
                
            # STEP 4: PROCESS SIGNALS
            n_exec, n_rej = self.process_signals(signals, today, today_open_prices, price_data)
            
            # Sum up new entry costs
            for cost in self.all_costs[-n_exec:]:
                if cost.trade_date == today and cost.side == 'buy':
                    daily_costs += cost.total_cost_dollars
                    
            # STEP 5 & 6: MARK TO MARKET & RECORD SNAPSHOT
            self.record_daily_snapshot(today, today_close_prices, len(signals), n_exec, n_rej, daily_costs)
            
            if i % 21 == 0:
                logger.info(f"{today} | Eq: ${self.current_equity:,.0f} | DD: {self.daily_snapshots[-1].drawdown_pct:.1%} | Pos: {len(self.positions)}")
                
        # POST-LOOP: Liquidate open positions
        if len(self.positions) > 0 and len(sorted_dates) > 0:
            last_date = sorted_dates[-1]
            last_close_prices = {t: float(df.loc[last_date, 'close']) for t, df in price_data.items() if last_date in df.index}
            for ticker in list(self.positions.keys()):
                self.execute_exit(ticker, "end_of_backtest", last_close_prices.get(ticker, self.positions[ticker].entry_price), last_date, price_data.get(ticker))
                
        return self.compute_backtest_metrics(benchmark_data)

    def compute_backtest_metrics(
        self,
        benchmark_data: Optional[pd.DataFrame] = None
    ) -> BacktestResult:
        if not self.daily_snapshots:
            raise ValueError("No daily snapshots found. Did the backtest run?")
            
        equity_curve = pd.Series(
            [s.total_equity for s in self.daily_snapshots],
            index=[s.date for s in self.daily_snapshots]
        )
        
        daily_returns = equity_curve.pct_change().dropna()
        
        total_return = (equity_curve.iloc[-1] - self.initial_capital) / self.initial_capital
        n_years = len(daily_returns) / 252.0 if len(daily_returns) > 0 else 1.0
        cagr = (1 + total_return) ** (1 / max(n_years, 0.001)) - 1
        
        annualized_vol = daily_returns.std() * np.sqrt(252) if len(daily_returns) > 1 else 0.0
        
        max_drawdown, max_dd_duration = self.compute_max_drawdown(equity_curve)
        
        var_95 = np.percentile(daily_returns, 5) if len(daily_returns) > 0 else 0.0
        var_99 = np.percentile(daily_returns, 1) if len(daily_returns) > 0 else 0.0
        cvar_95 = daily_returns[daily_returns <= var_95].mean() if len(daily_returns[daily_returns <= var_95]) > 0 else 0.0
        
        daily_rf = (1 + self.risk_free_rate) ** (1/252) - 1
        excess_returns = daily_returns - daily_rf
        
        sharpe_ratio = (excess_returns.mean() / excess_returns.std() * np.sqrt(252)) if excess_returns.std() > 0 else 0.0
        
        downside_returns = daily_returns[daily_returns < daily_rf]
        sortino_ratio = (excess_returns.mean() / downside_returns.std() * np.sqrt(252)) if downside_returns.std() > 0 else 0.0
        
        calmar_ratio = cagr / abs(max_drawdown) if abs(max_drawdown) > 0 else 0.0
        
        wins = [t for t in self.completed_trades if t.net_pnl > 0]
        losses = [t for t in self.completed_trades if t.net_pnl <= 0]
        
        win_rate = len(wins) / len(self.completed_trades) if self.completed_trades else 0.0
        avg_win = np.mean([t.net_return_pct for t in wins]) if wins else 0.0
        avg_loss = np.mean([t.net_return_pct for t in losses]) if losses else 0.0
        profit_factor = sum([t.net_pnl for t in wins]) / abs(sum([t.net_pnl for t in losses])) if sum([t.net_pnl for t in losses]) != 0 else float('inf')
        
        avg_holding_days = np.mean([t.holding_days for t in self.completed_trades]) if self.completed_trades else 0.0
        
        max_consec_wins = 0
        max_consec_losses = 0
        curr_wins = 0
        curr_losses = 0
        for t in self.completed_trades:
            if t.net_pnl > 0:
                curr_wins += 1
                curr_losses = 0
                max_consec_wins = max(max_consec_wins, curr_wins)
            else:
                curr_losses += 1
                curr_wins = 0
                max_consec_losses = max(max_consec_losses, curr_losses)
                
        total_costs = sum(t.total_cost_dollars for t in self.all_costs)
        gross_pnl = sum(t.gross_pnl for t in self.completed_trades)
        cost_as_pct_gross = total_costs / abs(gross_pnl) * 100 if gross_pnl != 0 else 0.0
        
        avg_cost_bps = np.mean([t.total_cost_bps for t in self.all_costs]) if self.all_costs else 0.0
        
        annual_cost_drag_pct = (total_costs / self.initial_capital) / max(n_years, 0.001)
        
        bench_ret = 0.0
        alpha = 0.0
        if benchmark_data is not None and len(benchmark_data) > 0:
            bench_start = benchmark_data['close'].iloc[0]
            bench_end = benchmark_data['close'].iloc[-1]
            bench_ret = (bench_end - bench_start) / bench_start
            bench_cagr = (1 + bench_ret) ** (1 / max(n_years, 0.001)) - 1
            alpha = cagr - bench_cagr
            
        drawdown_series = (equity_curve - equity_curve.cummax()) / equity_curve.cummax()
            
        return BacktestResult(
            total_return=total_return,
            cagr=cagr,
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            calmar_ratio=calmar_ratio,
            max_drawdown=max_drawdown,
            max_drawdown_duration_days=max_dd_duration,
            n_trades=len(self.completed_trades),
            win_rate=win_rate,
            avg_win_pct=avg_win,
            avg_loss_pct=avg_loss,
            profit_factor=profit_factor,
            avg_holding_days=avg_holding_days,
            max_consecutive_wins=max_consec_wins,
            max_consecutive_losses=max_consec_losses,
            total_cost_dollars=total_costs,
            total_cost_as_pct_gross=cost_as_pct_gross,
            avg_cost_per_trade_bps=avg_cost_bps,
            annual_cost_drag_pct=annual_cost_drag_pct,
            annualized_volatility=annualized_vol,
            var_95=var_95,
            var_99=var_99,
            cvar_95=cvar_95,
            equity_curve=equity_curve,
            daily_returns=daily_returns,
            drawdown_series=drawdown_series,
            daily_snapshots=self.daily_snapshots,
            all_trades=self.completed_trades,
            all_costs=self.all_costs,
            start_date=self.daily_snapshots[0].date if self.daily_snapshots else "",
            end_date=self.daily_snapshots[-1].date if self.daily_snapshots else "",
            initial_capital=self.initial_capital,
            final_equity=equity_curve.iloc[-1] if len(equity_curve) > 0 else self.initial_capital,
            benchmark_return=bench_ret,
            alpha_vs_benchmark=alpha
        )

    def compute_max_drawdown(
        self,
        equity_curve: pd.Series
    ) -> tuple[float, int]:
        rolling_max = equity_curve.cummax()
        drawdown = (equity_curve - rolling_max) / rolling_max
        max_drawdown = float(drawdown.min())
        
        # Max duration
        peak_date = None
        current_duration = 0
        max_duration = 0
        
        for i, (date, val) in enumerate(equity_curve.items()):
            if val >= rolling_max.iloc[i]:
                peak_date = date
                current_duration = 0
            else:
                current_duration += 1
                max_duration = max(max_duration, current_duration)
                
        return max_drawdown, max_duration
