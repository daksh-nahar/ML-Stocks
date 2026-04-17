# src/trading/position_manager.py
"""
Manage active positions and exits.
"""
import pandas as pd
from typing import List, Dict
from src.trading.alpaca_client import AlpacaClient
from src.trading.portfolio import Portfolio
from src.trading.risk_manager import RiskManager
from src.trading.order_executor import OrderExecutor


class PositionManager:
    """
    Monitor and manage active positions.
    """
    
    def __init__(
        self,
        client: AlpacaClient,
        portfolio: Portfolio,
        risk_manager: RiskManager,
        executor: OrderExecutor
    ):
        """
        Initialize position manager.
        
        Args:
            client: AlpacaClient instance
            portfolio: Portfolio instance
            risk_manager: RiskManager instance
            executor: OrderExecutor instance
        """
        self.client = client
        self.portfolio = portfolio
        self.risk_manager = risk_manager
        self.executor = executor
        
        self.position_entries = {}
        self.mae_log = {}
        self._load_state()

    def _load_state(self):
        import json
        import os
        from pathlib import Path
        path = "data/positions/open_positions.json"
        if os.path.exists(path):
            try:
                with open(path, "r") as f:
                    data = json.load(f)
                    self.position_entries = data.get("entries", {})
                    self.mae_log = data.get("mae_log", {})
            except Exception as e:
                print(f"Error loading positions state: {e}")

    def _save_state(self):
        import json
        from pathlib import Path
        path = Path("data/positions/open_positions.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix('.tmp')
        with open(tmp_path, "w") as f:
            json.dump({
                "entries": self.position_entries,
                "mae_log": self.mae_log
            }, f, default=str)
        import os
        os.replace(tmp_path, path)
    
    def check_and_process_exits(self) -> Dict:
        """
        Check positions for exit conditions and execute sells.
        
        Returns:
            Dictionary with exit summary
        """
        exit_results = {
            'stop_losses': [],
            'profit_targets': [],
            'total_exits': 0
        }
        
        # Process stop losses
        stop_loss_results = self.executor.process_stop_losses()
        exit_results['stop_losses'] = stop_loss_results
        exit_results['total_exits'] += len(stop_loss_results)
        
        # Fetch force-close tickers due to earnings
        try:
            from src.data.events import get_force_close_tickers
            force_close_tickers = get_force_close_tickers()
        except ImportError:
            force_close_tickers = []
            
        force_close_results = []
        if force_close_tickers and not self.portfolio.positions.empty:
            for _, pos in self.portfolio.positions.iterrows():
                if pos['ticker'] in force_close_tickers:
                    print(f"[WARN] FORCING CLOSE on {pos['ticker']} due to impending earnings.")
                    result = self.executor.execute_sell_order(
                        ticker=pos['ticker'],
                        shares=int(pos['qty']),
                        reason="Earnings force close"
                    )
                    if result['success']:
                        force_close_results.append(result)
                        exit_results['total_exits'] += 1

        exit_results['earnings_force_closes'] = force_close_results
        
        # Refresh portfolio after exits
        if stop_loss_results or force_close_results:
            self.portfolio.refresh()
        
        return exit_results
    
    def get_positions_needing_attention(self) -> pd.DataFrame:
        """
        Get positions that need attention (near stop loss, etc.).
        
        Returns:
            DataFrame with positions needing review
        """
        if self.portfolio.positions.empty:
            return pd.DataFrame()
        
        from src.utils.secrets import STOP_LOSS_PCT
        
        # Flag positions within 2% of stop loss
        warning_threshold = STOP_LOSS_PCT - 2.0
        
        attention = self.portfolio.positions[
            self.portfolio.positions['unrealized_plpc'] <= -warning_threshold
        ].copy()
        
        return attention
    
    def print_position_status(self):
        """Print detailed position status."""
        print("\n" + "="*60)
        print("POSITION STATUS")
        print("="*60)
        
        if self.portfolio.positions.empty:
            print("No open positions")
            print("="*60 + "\n")
            return
        
        # Show all positions
        self.portfolio.print_summary()
        
        # Show positions needing attention
        attention = self.get_positions_needing_attention()
        if not attention.empty:
            print("\n[WARN]  POSITIONS NEEDING ATTENTION:")
            for _, row in attention.iterrows():
                print(f"  {row['ticker']}: {row['unrealized_plpc']:.2f}% "
                      f"(Stop loss: -{self.risk_manager.stop_loss_pct}%)")
            print()

    def open_position(
        self,
        ticker: str,
        entry_price: float,
        stop_price: float,
        target_price: float,
        share_count: int,
        vol_regime: str,
        regime: str,
        sizing_output: "SizingOutput"
    ) -> None:
        """Record entry metadata when position opened."""
        import datetime
        self.position_entries[ticker] = {
            "entry_price": entry_price,
            "entry_date": datetime.datetime.now().isoformat(),
            "entry_regime": regime,
            "entry_vol_regime": vol_regime,
            "stop_price": stop_price,
            "target_price": target_price,
            "max_favorable_excursion": 0.0,
            "max_adverse_excursion": 0.0
        }
        self.mae_log[ticker] = []
        self._save_state()

    def update_position_excursions(
        self,
        ticker: str,
        current_price: float
    ) -> dict:
        """Update MAE and MFE for open position."""
        if ticker not in self.position_entries:
            return {}
            
        entry = self.position_entries[ticker]
        ep = entry["entry_price"]
        if ep <= 0:
            return entry
            
        current_mfe = (current_price - ep) / ep
        current_mae = (ep - current_price) / ep
        
        # Track running maximums
        if current_mfe > entry["max_favorable_excursion"]:
            entry["max_favorable_excursion"] = current_mfe
            
        if current_mae > entry["max_adverse_excursion"]:
            entry["max_adverse_excursion"] = current_mae
            
        if ticker in self.mae_log:
            self.mae_log[ticker].append(current_mae)
            
        self._save_state()
        return entry

    def close_position(
        self,
        ticker: str,
        exit_price: float,
        exit_reason: str
    ) -> dict:
        """Close position and record complete trade statistics."""
        import pandas as pd
        import datetime
        from pathlib import Path
        
        if ticker not in self.position_entries:
            return {}
            
        entry = self.position_entries.pop(ticker)
        if ticker in self.mae_log:
            del self.mae_log[ticker]
            
        self._save_state()
        
        ep = entry["entry_price"]
        ret_pct = (exit_price - ep) / ep if ep > 0 else 0.0
        
        trade_stat = {
            "ticker": ticker,
            "entry_price": ep,
            "exit_price": exit_price,
            "entry_date": entry["entry_date"],
            "exit_date": datetime.datetime.now().isoformat(),
            "return_pct": ret_pct,
            "max_adverse_excursion": entry["max_adverse_excursion"],
            "max_favorable_excursion": entry["max_favorable_excursion"],
            "exit_reason": exit_reason,
            "entry_regime": entry["entry_regime"],
            "entry_vol_regime": entry["entry_vol_regime"]
        }
        
        path = Path("data/trades/closed_trades.parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        
        df_new = pd.DataFrame([trade_stat])
        if path.exists():
            df_old = pd.read_parquet(path)
            df = pd.concat([df_old, df_new], ignore_index=True)
        else:
            df = df_new
            
        import os
        tmp_path = path.with_suffix('.tmp')
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)
        return trade_stat

    def get_historical_mae_series(self, ticker: str = "all") -> pd.Series:
        """Return historical MAE values for MAE stop computation."""
        import pandas as pd
        import os
        path = "data/trades/closed_trades.parquet"
        if not os.path.exists(path):
            return pd.Series(dtype=float)
            
        df = pd.read_parquet(path)
        if "max_adverse_excursion" not in df.columns:
            return pd.Series(dtype=float)
            
        if ticker != "all":
            df = df[df["ticker"] == ticker]
            
        return df["max_adverse_excursion"]

    def check_all_open_positions_for_exit(
        self,
        current_prices: dict[str, float],
        price_histories: dict[str, pd.Series],
        atr_histories: dict[str, pd.Series],
        portfolio_state: "PortfolioRiskState",
        risk_manager: "RiskManager"
    ) -> list[dict]:
        """Daily sweep: check every open position for exit signals."""
        import pandas as pd
        from src.trading.risk_manager import evaluate_exit
        
        exits = []
        for tk, entry in list(self.position_entries.items()):
            px = current_prices.get(tk)
            if px is None:
                continue
                
            self.update_position_excursions(tk, px)
            
            hist_mae = self.get_historical_mae_series()
            
            is_profitable = px > entry["entry_price"]
            
            should_exit, reason = evaluate_exit(
                ticker=tk,
                entry_price=entry["entry_price"],
                entry_date=pd.to_datetime(entry["entry_date"]),
                current_price=px,
                current_date=pd.Timestamp.now(),
                stop_price=entry["stop_price"],
                price_series=price_histories.get(tk, pd.Series()),
                atr_series=atr_histories.get(tk, pd.Series()),
                historical_mae=hist_mae,
                drawdown_level=portfolio_state.drawdown_level,
                is_profitable=is_profitable,
                entry_vol_regime=entry.get("entry_vol_regime", portfolio_state.vol_regime),
                current_vol_regime=portfolio_state.vol_regime
            )
            
            if should_exit:
                exits.append({
                    "ticker": tk,
                    "exit_reason": reason,
                    "exit_price": px
                })
                
        return exits


if __name__ == "__main__":
    # Test position manager
    from src.trading.alpaca_client import AlpacaClient
    
    client = AlpacaClient()
    portfolio = Portfolio(client)
    risk_mgr = RiskManager(portfolio)
    executor = OrderExecutor(client, portfolio, risk_mgr)
    pos_mgr = PositionManager(client, portfolio, risk_mgr, executor)
    
    pos_mgr.print_position_status()
