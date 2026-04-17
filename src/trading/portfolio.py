# src/trading/portfolio.py
"""
Portfolio state management and tracking.
"""
import pandas as pd
from typing import Dict
from src.trading.alpaca_client import AlpacaClient
from src.utils.secrets import MAX_POSITION_SIZE_PCT, MAX_POSITIONS


class Portfolio:
    """
    Manages portfolio state and position sizing.
    """

    def __init__(self, client: AlpacaClient):
        """
        Initialize portfolio manager.

        Args:
            client: AlpacaClient instance
        """
        self.client = client
        self.account_info = None
        self.positions = None
        self.peak_equity = 0.0
        self.equity_history = []
        self.correlation_matrix = pd.DataFrame()
        self.sector_allocations = {}
        self.returns_history = {}
        self.mae_history = {}
        
        self.refresh()
        
        # Load peak equity if exists
        self._load_peak_equity()

    def _load_peak_equity(self):
        import json
        import os
        path = "data/portfolio/peak_equity.json"
        if os.path.exists(path):
            try:
                with open(path, "r") as f:
                    data = json.load(f)
                    self.peak_equity = data.get("peak_equity", self.get_portfolio_value())
            except Exception:
                self.peak_equity = self.get_portfolio_value()
        else:
            self.peak_equity = self.get_portfolio_value()

    def refresh(self):
        """Refresh account and position data from Alpaca."""
        self.account_info = self.client.get_account()
        self.positions = self.client.get_positions()

    def get_portfolio_value(self) -> float:
        """Get total portfolio value (cash + positions)."""
        return self.account_info['portfolio_value']

    def get_cash(self) -> float:
        """Get available cash."""
        return self.account_info['cash']

    def get_buying_power(self) -> float:
        """Get buying power."""
        return self.account_info['buying_power']

    def get_num_positions(self) -> int:
        """Get number of open positions."""
        return len(self.positions) if not self.positions.empty else 0

    def has_position(self, ticker: str) -> bool:
        """Check if we have a position in ticker."""
        if self.positions.empty:
            return False
        return ticker in self.positions['ticker'].values

    def get_position_value(self, ticker: str) -> float:
        """
        Get market value of position in ticker.

        Returns:
            Market value (0 if no position)
        """
        if self.positions.empty:
            return 0.0

        pos = self.positions[self.positions['ticker'] == ticker]
        if pos.empty:
            return 0.0

        return pos.iloc[0]['market_value']

    def calculate_position_size(self, ticker: str, target_pct: float = None) -> int:
        """
        Calculate number of shares to buy based on position sizing rules.

        Args:
            ticker: Stock ticker
            target_pct: Target position size as % of portfolio (default: MAX_POSITION_SIZE_PCT)

        Returns:
            Number of shares to buy (0 if cannot buy)
        """
        if target_pct is None:
            target_pct = MAX_POSITION_SIZE_PCT

        # Get latest price
        prices = self.client.get_latest_quotes([ticker])
        if ticker not in prices:
            print(f"Warning: Could not get price for {ticker}")
            return 0

        price = prices[ticker]

        # Calculate target dollar amount
        portfolio_value = self.get_portfolio_value()
        target_value = portfolio_value * (target_pct / 100.0)

        # Calculate shares
        shares = int(target_value / price)

        # Check if we have enough cash
        required_cash = shares * price
        if required_cash > self.get_buying_power():
            # Adjust shares to available buying power
            shares = int(self.get_buying_power() / price)

        return max(0, shares)

    def get_position_summary(self) -> pd.DataFrame:
        """
        Get summary of current positions.

        Returns:
            DataFrame with position details and performance
        """
        if self.positions.empty:
            return pd.DataFrame()

        summary = self.positions.copy()
        portfolio_value = self.get_portfolio_value()

        # Add position weight
        summary['weight_pct'] = (summary['market_value'] / portfolio_value) * 100

        return summary[['ticker', 'qty', 'avg_entry_price', 'current_price',
                       'market_value', 'weight_pct', 'unrealized_pl', 'unrealized_plpc']]

    def get_portfolio_stats(self) -> Dict:
        """
        Get portfolio statistics.

        Returns:
            Dictionary with portfolio stats
        """
        stats = {
            'portfolio_value': self.get_portfolio_value(),
            'cash': self.get_cash(),
            'buying_power': self.get_buying_power(),
            'num_positions': self.get_num_positions(),
            'cash_pct': (self.get_cash() / self.get_portfolio_value()) * 100 if self.get_portfolio_value() > 0 else 0,
            'total_unrealized_pl': 0.0,
            'total_unrealized_plpc': 0.0,
        }

        if not self.positions.empty:
            stats['total_unrealized_pl'] = self.positions['unrealized_pl'].sum()
            total_cost = (self.positions['avg_entry_price'] * self.positions['qty']).sum()
            stats['total_unrealized_plpc'] = (stats['total_unrealized_pl'] / total_cost) * 100 if total_cost > 0 else 0

        return stats

    def print_summary(self):
        """Print portfolio summary to console."""
        stats = self.get_portfolio_stats()

        print(f"\n{'='*60}")
        print("PORTFOLIO SUMMARY")
        print(f"{'='*60}")
        print(f"Total Value: ${stats['portfolio_value']:,.2f}")
        print(f"Cash: ${stats['cash']:,.2f} ({stats['cash_pct']:.1f}%)")
        print(f"Positions: {stats['num_positions']}")
        print(f"Unrealized P&L: ${stats['total_unrealized_pl']:,.2f} ({stats['total_unrealized_plpc']:+.2f}%)")

        if not self.positions.empty:
            print(f"\n{'Ticker':<10} {'Qty':>6} {'Entry':>10} {'Current':>10} {'Value':>12} {'P&L':>10}")
            print("-" * 60)
            for _, row in self.positions.iterrows():
                print(f"{row['ticker']:<10} {row['qty']:>6.0f} ${row['avg_entry_price']:>8.2f} "
                      f"${row['current_price']:>8.2f} ${row['market_value']:>10,.2f} "
                      f"${row['unrealized_pl']:>8.2f}")

        print(f"{'='*60}\n")

    def update_peak_equity(self, current_equity: float) -> None:
        """Update high-water mark."""
        import json
        from pathlib import Path
        
        if current_equity > self.peak_equity:
            self.peak_equity = current_equity
            
            path = Path("data/portfolio/peak_equity.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_suffix('.tmp')
            
            with open(tmp_path, "w") as f:
                json.dump({"peak_equity": self.peak_equity}, f)
            import os
            os.replace(tmp_path, path)

    def record_daily_equity(self, equity: float, date: str) -> None:
        """Append daily equity to history list."""
        import csv
        from pathlib import Path
        
        self.equity_history.append({"date": date, "equity": equity})
        
        path = Path("data/portfolio/equity_history.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        
        file_exists = path.exists()
        with open(path, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["date", "equity"])
            writer.writerow([date, equity])

    def update_correlation_matrix(self, price_history: dict[str, pd.Series]) -> None:
        """Recompute 63-day rolling correlation matrix."""
        from src.trading.correlation_monitor import compute_rolling_correlation_matrix
        self.correlation_matrix = compute_rolling_correlation_matrix(price_history)

    def update_sector_allocations(self, positions: dict[str, float], sector_map: dict[str, str]) -> None:
        """Compute current sector concentration."""
        total_val = self.get_portfolio_value()
        if total_val <= 0:
            self.sector_allocations = {}
            return
            
        allocs = {}
        for tk, val in positions.items():
            sec = sector_map.get(tk, "Unknown")
            allocs[sec] = allocs.get(sec, 0.0) + (val / total_val)
            
        self.sector_allocations = allocs

    def compute_current_drawdown(self) -> tuple[float, float]:
        """Returns (current_drawdown_pct, peak_equity)."""
        from src.trading.risk_manager import compute_current_drawdown
        current = self.get_portfolio_value()
        dd_pct, _ = compute_current_drawdown(current, self.peak_equity)
        return dd_pct, self.peak_equity

    def get_portfolio_risk_state(self) -> "PortfolioRiskState":
        """Assemble complete PortfolioRiskState dataclass."""
        from src.trading.risk_manager import PortfolioRiskState, compute_current_drawdown
        from src.trading.kelly_sizer import VolRegime
        
        current = self.get_portfolio_value()
        dd_pct, dd_level = compute_current_drawdown(current, self.peak_equity)
        
        # Calculate deployed pct
        if self.positions is not None and not self.positions.empty:
            deployed_val = self.positions['market_value'].sum()
        else:
            deployed_val = 0.0
        deployed_pct = deployed_val / current if current > 0 else 0.0
        
        # Average pairwise correlation
        avg_corr = 0.0
        if not self.correlation_matrix.empty and len(self.correlation_matrix.columns) > 1:
            import numpy as np
            mask = np.triu(np.ones_like(self.correlation_matrix, dtype=bool), k=1)
            vals = np.abs(self.correlation_matrix.values[mask])
            vals = vals[~np.isnan(vals)]
            if len(vals) > 0:
                avg_corr = float(np.mean(vals))
                
        state = PortfolioRiskState(
            total_equity=current,
            peak_equity=self.peak_equity,
            current_drawdown_pct=dd_pct,
            drawdown_level=dd_level,
            deployed_pct=deployed_pct,
            n_positions=self.get_num_positions(),
            sector_allocations=self.sector_allocations,
            daily_pnl_pct=0.0, # Will be set by daily tracking
            var_99_1d=0.0,     # Computed dynamically if needed
            avg_pairwise_corr=avg_corr,
            vol_regime=VolRegime.NORMAL # Default, should be injected by market regime detector
        )
        return state


if __name__ == "__main__":
    from src.trading.alpaca_client import AlpacaClient

    client = AlpacaClient()
    portfolio = Portfolio(client)
    portfolio.print_summary()
