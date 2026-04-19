# src/trading/trade_logger.py
"""
Trade journal and history tracking.
"""
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, List


class TradeLogger:
    """
    Logs all trades for analysis and record-keeping.
    """
    
    def __init__(self, log_file: str = "data/trades/trade_history.csv"):
        """
        Initialize trade logger.
        
        Args:
            log_file: Path to trade history CSV file
        """
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Create log file if it doesn't exist
        if not self.log_file.exists():
            self._create_empty_log()
    
    def _create_empty_log(self):
        """Create empty trade log with proper columns."""
        columns = [
            'timestamp', 'date', 'ticker', 'action', 'qty', 'price',
            'value', 'order_id', 'reason', 'portfolio_value', 
            'cash', 'num_positions'
        ]
        df = pd.DataFrame(columns=columns)
        df.to_csv(self.log_file, index=False)
    
    def log_trade(
        self,
        ticker: str,
        action: str,
        qty: int,
        price: float = None,
        order_id: str = None,
        reason: str = "",
        portfolio_value: float = None,
        cash: float = None,
        num_positions: int = None
    ):
        """
        Log a single trade.
        
        Args:
            ticker: Stock ticker
            action: 'BUY' or 'SELL'
            qty: Number of shares
            price: Execution price per share
            order_id: Alpaca order ID
            reason: Reason for trade (e.g., 'ML signal', 'stop loss')
            portfolio_value: Total portfolio value at time of trade
            cash: Available cash
            num_positions: Number of open positions
        """
        timestamp = datetime.now()
        trade_date = timestamp.date()
        
        value = qty * price if price is not None else None
        
        trade = {
            'timestamp': timestamp,
            'date': trade_date,
            'ticker': ticker,
            'action': action,
            'qty': qty,
            'price': price,
            'value': value,
            'order_id': order_id,
            'reason': reason,
            'portfolio_value': portfolio_value,
            'cash': cash,
            'num_positions': num_positions
        }
        
        # Append to CSV
        df = pd.DataFrame([trade])
        df.to_csv(self.log_file, mode='a', header=False, index=False)
    
    def log_buy(self, ticker: str, qty: int, **kwargs):
        """Log a buy trade."""
        self.log_trade(ticker, 'BUY', qty, **kwargs)
    
    def log_sell(self, ticker: str, qty: int, **kwargs):
        """Log a sell trade."""
        self.log_trade(ticker, 'SELL', qty, **kwargs)
    
    def get_trade_history(self) -> pd.DataFrame:
        """
        Load full trade history.
        
        Returns:
            DataFrame with all trades
        """
        if not self.log_file.exists():
            return pd.DataFrame()
        
        df = pd.read_csv(self.log_file, parse_dates=['timestamp', 'date'])
        return df
    
    def get_recent_trades(self, n: int = 10) -> pd.DataFrame:
        """
        Get recent trades.
        
        Args:
            n: Number of recent trades to return
            
        Returns:
            DataFrame with recent trades
        """
        df = self.get_trade_history()
        if df.empty:
            return df
        
        return df.tail(n)
    
    def get_trades_by_ticker(self, ticker: str) -> pd.DataFrame:
        """
        Get all trades for a specific ticker.
        
        Args:
            ticker: Stock ticker
            
        Returns:
            DataFrame with trades for ticker
        """
        df = self.get_trade_history()
        if df.empty:
            return df
        
        return df[df['ticker'] == ticker]
    
    def get_daily_summary(self, date: str = None) -> Dict:
        """
        Get summary of trades for a specific date.
        
        Args:
            date: Date string 'YYYY-MM-DD' (default: today)
            
        Returns:
            Dictionary with daily trade summary
        """
        if date is None:
            date = datetime.now().date()
        else:
            date = pd.to_datetime(date).date()
        
        df = self.get_trade_history()
        if df.empty:
            return {
                'date': date,
                'num_trades': 0,
                'num_buys': 0,
                'num_sells': 0,
                'total_bought': 0.0,
                'total_sold': 0.0
            }
        
        daily = df[df['date'] == date]
        
        buys = daily[daily['action'] == 'BUY']
        sells = daily[daily['action'] == 'SELL']
        
        return {
            'date': date,
            'num_trades': len(daily),
            'num_buys': len(buys),
            'num_sells': len(sells),
            'total_bought': buys['value'].sum() if not buys.empty else 0.0,
            'total_sold': sells['value'].sum() if not sells.empty else 0.0,
            'tickers_bought': buys['ticker'].tolist() if not buys.empty else [],
            'tickers_sold': sells['ticker'].tolist() if not sells.empty else []
        }

    def get_performance_metrics(self, window: int = 60) -> Dict:
        """
        Calculate win rate and payoff ratio from the last N round-trip trades.
        Assumes SELL actions realize profit/loss. This is an approximation.
        """
        df = self.get_trade_history()
        if df.empty or len(df[df['action'] == 'SELL']) < 5:
            # Return conservative defaults
            return {'win_rate': 0.55, 'payoff_ratio': 1.5}
            
        sells = df[df['action'] == 'SELL'].tail(window)
        
        # We need PnL for each sell. We can look at reason if it tracks it, or price difference.
        # Since log_trade doesn't explicitly store PnL per trade, we estimate it:
        # A simple heuristic: if reason contains 'target' or 'profit', it's a win. 
        # If it contains 'stop loss', it's a loss.
        # If neither, we look at unrealized_plpc if it was passed, else we fall back.
        
        win_count = 0
        loss_count = 0
        
        for _, row in sells.iterrows():
            reason = str(row['reason']).lower()
            if 'profit' in reason or 'target' in reason:
                win_count += 1
            elif 'stop loss' in reason or 'loss' in reason:
                loss_count += 1
                
        total_resolved = win_count + loss_count
        if total_resolved < 5:
            return {'win_rate': 0.55, 'payoff_ratio': 1.5}
            
        win_rate = win_count / total_resolved
        
        # Hard to compute exact payoff ratio without entry prices linked to exits.
        # We'll use a conservative default or 1.5 as we target 3:1 but maybe hit closer to 1.5:1.
        payoff_ratio = 1.5 
        
        return {
            'win_rate': min(max(win_rate, 0.4), 0.7), # clamp to reasonable bounds
            'payoff_ratio': payoff_ratio
        }

    def print_recent_trades(self, n: int = 10):
        """Print recent trades to console."""
        recent = self.get_recent_trades(n)
        
        if recent.empty:
            print("No trades in history")
            return
        
        print(f"\n{'='*80}")
        print(f"RECENT TRADES (Last {n})")
        print(f"{'='*80}")
        
        for _, trade in recent.iterrows():
            timestamp = trade['timestamp'].strftime('%Y-%m-%d %H:%M:%S')
            value_str = f"${trade['value']:,.2f}" if pd.notna(trade['value']) else "N/A"
            
            print(f"{timestamp} | {trade['action']:4} | {trade['ticker']:8} | "
                  f"Qty: {trade['qty']:>6.0f} | Value: {value_str:>12} | "
                  f"Reason: {trade['reason']}")
        
        print(f"{'='*80}\n")


if __name__ == "__main__":
    # Test trade logger
    logger = TradeLogger()
    
    # Log a test trade
    logger.log_buy(
        ticker="AAPL",
        qty=10,
        price=150.25,
        reason="ML signal (prob: 0.75)",
        portfolio_value=100000,
        cash=50000,
        num_positions=5
    )
    
    # Print recent trades
    logger.print_recent_trades()
    
    # Get daily summary
    summary = logger.get_daily_summary()
    print(f"\nDaily Summary: {summary}")
