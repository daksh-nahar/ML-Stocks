# src/trading/reports.py
"""
Performance reporting and analytics.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict

from src.trading.alpaca_client import AlpacaClient
from src.trading.portfolio import Portfolio
from src.trading.trade_logger import TradeLogger


class PerformanceReporter:
    """
    Generate performance reports and analytics.
    """
    
    def __init__(self, client: AlpacaClient = None):
        """
        Initialize performance reporter.
        
        Args:
            client: AlpacaClient instance (creates new if None)
        """
        self.client = client if client else AlpacaClient()
        self.portfolio = Portfolio(self.client)
        self.trade_logger = TradeLogger()
        self.reports_dir = Path("data/reports")
        self.reports_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_daily_report(self, save: bool = True) -> Dict:
        """
        Generate daily performance report.
        
        Args:
            save: Save report to file
            
        Returns:
            Dictionary with daily metrics
        """
        today = datetime.now().date()
        
        # Portfolio stats
        stats = self.portfolio.get_portfolio_stats()
        
        # Trade summary
        trade_summary = self.trade_logger.get_daily_summary()
        
        # Account info
        account = self.client.get_account()
        
        report = {
            'date': today,
            'portfolio_value': stats['portfolio_value'],
            'cash': stats['cash'],
            'cash_pct': stats['cash_pct'],
            'num_positions': stats['num_positions'],
            'total_unrealized_pl': stats['total_unrealized_pl'],
            'total_unrealized_plpc': stats['total_unrealized_plpc'],
            'num_trades_today': trade_summary['num_trades'],
            'num_buys_today': trade_summary['num_buys'],
            'num_sells_today': trade_summary['num_sells'],
            'total_bought_today': trade_summary['total_bought'],
            'total_sold_today': trade_summary['total_sold'],
            'daytrade_count': account['daytrade_count']
        }
        
        if save:
            # Save to CSV
            report_file = self.reports_dir / "daily_reports.csv"
            df = pd.DataFrame([report])
            
            if report_file.exists():
                df.to_csv(report_file, mode='a', header=False, index=False)
            else:
                df.to_csv(report_file, index=False)
        
        return report
    
    def print_daily_report(self):
        """Print daily report to console."""
        report = self.generate_daily_report(save=False)
        
        print("\n" + "="*80)
        print(f"DAILY PERFORMANCE REPORT - {report['date']}")
        print("="*80)
        
        print(f"\nPortfolio:")
        print(f"  Total Value: ${report['portfolio_value']:,.2f}")
        print(f"  Cash: ${report['cash']:,.2f} ({report['cash_pct']:.1f}%)")
        print(f"  Positions: {report['num_positions']}")
        print(f"  Unrealized P&L: ${report['total_unrealized_pl']:,.2f} ({report['total_unrealized_plpc']:+.2f}%)")
        
        print(f"\nToday's Activity:")
        print(f"  Total Trades: {report['num_trades_today']}")
        print(f"  Buys: {report['num_buys_today']} (${report['total_bought_today']:,.2f})")
        print(f"  Sells: {report['num_sells_today']} (${report['total_sold_today']:,.2f})")
        print(f"  Day Trades: {report['daytrade_count']}/3")
        
        # Show top positions
        if not self.portfolio.positions.empty:
            print(f"\nTop Positions:")
            top_positions = self.portfolio.get_position_summary().head(5)
            for _, row in top_positions.iterrows():
                pl_sign = "+" if row['unrealized_pl'] >= 0 else ""
                print(f"  {row['ticker']:8} | ${row['market_value']:>10,.2f} ({row['weight_pct']:>5.1f}%) | "
                      f"P&L: {pl_sign}${row['unrealized_pl']:>8.2f} ({pl_sign}{row['unrealized_plpc']:>6.2f}%)")
        
        print("="*80 + "\n")
    
    def calculate_portfolio_metrics(self) -> Dict:
        """
        Calculate portfolio performance metrics.
        
        Returns:
            Dictionary with metrics (Sharpe, max drawdown, etc.)
        """
        report_file = self.reports_dir / "daily_reports.csv"
        
        if not report_file.exists():
            return {'error': 'No report file found'}
        
        df = pd.read_csv(report_file, parse_dates=['date'])
        df = df.sort_values('date')
        
        if len(df) < 2:
            return {'error': 'Insufficient data for metrics (need at least 2 days)'}
        
        # Calculate daily returns
        df['returns'] = df['portfolio_value'].pct_change()
        
        # Total return
        total_return = (df['portfolio_value'].iloc[-1] / df['portfolio_value'].iloc[0]) - 1
        
        # Annualized return
        days = (df['date'].iloc[-1] - df['date'].iloc[0]).days
        annual_return = ((1 + total_return) ** (365 / max(days, 1))) - 1 if days > 0 else 0
        
        # Sharpe ratio (assuming 0% risk-free rate)
        sharpe = df['returns'].mean() / df['returns'].std() * np.sqrt(252) if df['returns'].std() > 0 else 0
        
        # Max drawdown
        cumulative = (1 + df['returns']).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # Win rate (from trades)
        trades = self.trade_logger.get_trade_history()
        if not trades.empty:
            # Calculate realized P&L from matching buy/sell pairs
            # (Simplified - assumes FIFO)
            win_rate = None  # Would need more complex logic for realized trades
        else:
            win_rate = None
        
        return {
            'total_return': total_return * 100,
            'annual_return': annual_return * 100,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown * 100,
            'current_value': df['portfolio_value'].iloc[-1],
            'start_value': df['portfolio_value'].iloc[0],
            'days_tracked': days,
            'avg_daily_return': df['returns'].mean() * 100,
            'volatility': df['returns'].std() * np.sqrt(252) * 100
        }
        
    def print_performance_metrics(self):
        """Print performance metrics to console."""
        metrics = self.calculate_portfolio_metrics()
        
        if not metrics or 'error' in metrics:
            print(f"[WARN]  {metrics.get('error', 'No metrics available')}")
            return
        
        print("\n" + "="*80)
        print("PORTFOLIO PERFORMANCE METRICS")
        print("="*80)
        print(f"Period: {metrics['days_tracked']} days")
        print(f"Start Value: ${metrics['start_value']:,.2f}")
        print(f"Current Value: ${metrics['current_value']:,.2f}")
        print(f"\nReturns:")
        print(f"  Total Return: {metrics['total_return']:+.2f}%")
        print(f"  Annualized Return: {metrics['annual_return']:+.2f}%")
        print(f"  Avg Daily Return: {metrics['avg_daily_return']:+.4f}%")
        print(f"\nRisk Metrics:")
        print(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
        print(f"  Max Drawdown: {metrics['max_drawdown']:.2f}%")
        print(f"  Volatility (Annual): {metrics['volatility']:.2f}%")
        print("="*80 + "\n")


if __name__ == "__main__":
    # Test reporter
    reporter = PerformanceReporter()
    reporter.print_daily_report()
    reporter.print_performance_metrics()
