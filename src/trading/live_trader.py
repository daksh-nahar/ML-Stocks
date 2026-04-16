# src/trading/live_trader.py
"""
Main live trading orchestrator.
Generates ML predictions and executes paper trades.
"""
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime
from typing import List, Dict

from src.trading.alpaca_client import AlpacaClient
from src.trading.portfolio import Portfolio
from src.trading.risk_manager import RiskManager
from src.trading.order_executor import OrderExecutor
from src.trading.position_manager import PositionManager
from src.trading.trade_logger import TradeLogger
from src.data.events import filter_signals_for_earnings
from src.utils.secrets import ENABLE_LIVE_TRADING


class LiveTrader:
    """
    Orchestrates live paper trading based on ML model predictions.
    """
    
    def __init__(self, models_dir: str = "models", dry_run: bool = False):
        """
        Initialize live trader.
        
        Args:
            models_dir: Path to directory containing trained ML models
            dry_run: If True, don't execute actual trades (simulation only)
        """
        self.dry_run = dry_run
        
        # Load regime models
        print(f"Loading regime models from {models_dir}...")
        self.models = {}
        models_path = Path(models_dir)
        for regime in ["GLOBAL", "BULL", "BEAR", "HIGH_VOL", "SIDEWAYS"]:
            path = models_path / f"lgbm_model_{regime}.joblib"
            if path.exists():
                self.models[regime] = joblib.load(path)
                print(f"  Loaded {regime} model")
            else:
                if regime == "GLOBAL":
                    print(f"[WARN] GLOBAL model not found at {path}. System will fail if no models exist.")
        
        # Initialize trading components
        print("Initializing trading components...")
        self.client = AlpacaClient()
        self.portfolio = Portfolio(self.client)
        self.risk_manager = RiskManager(self.portfolio)
        self.executor = OrderExecutor(self.client, self.portfolio, self.risk_manager)
        self.position_manager = PositionManager(
            self.client, self.portfolio, self.risk_manager, self.executor
        )
        self.trade_logger = TradeLogger()
        
        print("[SUCCESS] Live trader initialized\n")
    
    def check_market_status(self) -> bool:
        """
        Check if market is open.
        
        Returns:
            True if market is open
        """
        market = self.client.get_market_hours()
        
        if market['is_open']:
            print("[SUCCESS] Market is OPEN")
            return True
        else:
            print(f"✗ Market is CLOSED")
            print(f"  Next open: {market['next_open']}")
            print(f"  Next close: {market['next_close']}")
            return False
    
    def generate_signals(self, df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
        """
        Generate trading signals from ML model based on current market regime.
        
        Args:
            df: DataFrame with features
            feature_cols: List of feature column names
            
        Returns:
            DataFrame with predictions and signals
        """
        print("Generating ML predictions...")
        
        # Get latest date
        latest_date = df['date'].max()
        df_latest = df[df['date'] == latest_date].copy()
        
        # Drop rows with missing features
        df_latest = df_latest.dropna(subset=feature_cols)
        
        if df_latest.empty:
            print("[WARN]  No valid data for predictions")
            return pd.DataFrame()
            
        # Determine regime
        if 'market_regime_label' in df_latest.columns:
            # Assuming regime is market-wide, take the mode or first valid
            regime = df_latest['market_regime_label'].mode()[0]
        else:
            regime = "GLOBAL"
            
        print(f"Detected Regime: {regime}")
        
        # Route to appropriate model
        if regime in self.models:
            model = self.models[regime]
        else:
            print(f"[WARN] Regime model for {regime} not found. Falling back to GLOBAL.")
            model = self.models["GLOBAL"]
        
        # Generate predictions
        # Since model is now a ConformalPredictor, predict_proba works identically
        df_latest['prob'] = model.predict_proba(df_latest[feature_cols])[:, 1]
        df_latest['signal'] = (df_latest['prob'] > 0.5).astype(int)
        
        # Get confidence scores (size of prediction set or interval)
        # Assuming conformal predictor returns a confidence score
        if hasattr(model, 'get_confidence'):
            df_latest['confidence'] = model.get_confidence(df_latest[feature_cols])
        else:
            df_latest['confidence'] = 1.0
        
        # Filter buy signals
        buy_signals = df_latest[df_latest['signal'] == 1].copy()
        buy_signals = buy_signals.sort_values('prob', ascending=False)
        
        print(f"[SUCCESS] Generated {len(buy_signals)} buy signals from {len(df_latest)} tickers")
        
        return buy_signals
    
    def execute_trading_session(self, df: pd.DataFrame, feature_cols: List[str]) -> Dict:
        """
        Execute full trading session.
        
        Args:
            df: DataFrame with features for all tickers
            feature_cols: List of feature column names
            
        Returns:
            Dictionary with session summary
        """
        session_start = datetime.now()
        
        print("\n" + "="*80)
        print(f"LIVE TRADING SESSION - {session_start.strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*80 + "\n")
        
        # Check if trading is enabled
        if not ENABLE_LIVE_TRADING and not self.dry_run:
            print("[WARN]  Live trading is DISABLED in .env file")
            print("   Set ENABLE_LIVE_TRADING=true to enable")
            return {'status': 'disabled'}
        
        # Check market status
        if not self.check_market_status():
            print("\n[WARN]  Cannot trade while market is closed")
            return {'status': 'market_closed'}
        
        # Display current portfolio state
        self.portfolio.print_summary()
        self.risk_manager.print_risk_summary()
        
        # Step 1: Process exits (stop losses, etc.)
        print("\n--- STEP 1: Processing Exit Conditions ---")
        exit_results = self.position_manager.check_and_process_exits()
        
        if exit_results['total_exits'] > 0:
            print(f"[SUCCESS] Processed {exit_results['total_exits']} exits")
            # Refresh portfolio after exits
            self.portfolio.refresh()
        else:
            print("No exits needed")
        
        # Step 2: Generate new buy signals
        print("\n--- STEP 2: Generating Buy Signals ---")
        buy_signals = self.generate_signals(df, feature_cols)
        
        # Filter signals for earnings
        buy_signals = filter_signals_for_earnings(buy_signals)

        if buy_signals.empty:
            print("No buy signals generated after earnings filtering")
            session_summary = {
                'status': 'completed',
                'exits': exit_results['total_exits'],
                'buys': 0,
                'signals_generated': 0
            }
            return session_summary

        # Display top signals
        print(f"\n--- TOP BUY SIGNALS ({len(buy_signals)} total) ---")
        top_n = min(10, len(buy_signals))
        for idx, row in buy_signals.head(top_n).iterrows():
            print(f"  {row['ticker']:8} | Probability: {row['prob']:.2%} | Confidence: {row['confidence']:.2f}")

        # Step 3: Execute buy orders
        print(f"\n--- STEP 3: Executing Buy Orders ---")

        if self.dry_run:
            print("🔵 DRY RUN MODE - No actual orders will be placed")

        # Prepare buy list
        buy_list = []
        for _, row in buy_signals.iterrows():
            buy_list.append({
                'ticker': row['ticker'],
                'prob': row['prob'],
                'confidence': row['confidence'],
                'shares': None  # Will be calculated by executor
            })
        
        # Execute orders
        if not self.dry_run:
            buy_results = self.executor.execute_buy_list(buy_list)
            
            # Create a lookup dictionary for probabilities
            ticker_to_prob = {b['ticker']: b['prob'] for b in buy_list}
            
            # Log trades
            for result in buy_results:
                if result['success']:
                    # Get price from latest quote
                    prices = self.client.get_latest_quotes([result['ticker']])
                    price = prices.get(result['ticker'], 0)
                    
                    prob_val = ticker_to_prob.get(result['ticker'], 0.0)
                    self.trade_logger.log_buy(
                        ticker=result['ticker'],
                        qty=result['shares'],
                        price=price,
                        order_id=result.get('order_id'),
                        reason=f"ML signal (prob: {prob_val:.2%})",
                        portfolio_value=self.portfolio.get_portfolio_value(),
                        cash=self.portfolio.get_cash(),
                        num_positions=self.portfolio.get_num_positions()
                    )
        else:
            buy_results = [{'success': False, 'ticker': b['ticker'], 'reason': 'dry run'} for b in buy_list]
            print(f"Would have attempted to buy {len(buy_list)} tickers")
        
        # Final portfolio status
        print("\n--- FINAL PORTFOLIO STATUS ---")
        self.portfolio.refresh()
        self.portfolio.print_summary()
        
        # Session summary
        successful_buys = sum(1 for r in buy_results if r['success'])
        
        session_summary = {
            'status': 'completed',
            'timestamp': session_start,
            'exits': exit_results['total_exits'],
            'signals_generated': len(buy_signals),
            'buy_attempts': len(buy_results),
            'successful_buys': successful_buys,
            'failed_buys': len(buy_results) - successful_buys,
            'portfolio_value': self.portfolio.get_portfolio_value(),
            'cash': self.portfolio.get_cash(),
            'num_positions': self.portfolio.get_num_positions()
        }
        
        print("\n" + "="*80)
        print("SESSION SUMMARY")
        print("="*80)
        print(f"Exits Processed: {session_summary['exits']}")
        print(f"Signals Generated: {session_summary['signals_generated']}")
        print(f"Buy Attempts: {session_summary['buy_attempts']}")
        print(f"Successful Buys: {session_summary['successful_buys']}")
        print(f"Failed Buys: {session_summary['failed_buys']}")
        print(f"Final Portfolio Value: ${session_summary['portfolio_value']:,.2f}")
        print(f"Final Cash: ${session_summary['cash']:,.2f}")
        print(f"Final Positions: {session_summary['num_positions']}")
        print("="*80 + "\n")
        
        return session_summary


if __name__ == "__main__":
    # Test live trader with dry run
    print("Testing Live Trader (Dry Run)...\n")
    
    # Load processed features
    features_path = Path("data/processed/features.parquet")
    if not features_path.exists():
        print("[FAIL] No processed features found. Run pipeline.py first.")
        exit(1)
    
    df = pd.read_parquet(features_path)
    
    # Load feature columns
    from src.models.train_lgbm import FEATURE_COLS
    
    # Initialize trader
    trader = LiveTrader(dry_run=True)
    
    # Run trading session
    summary = trader.execute_trading_session(df, FEATURE_COLS)
    
    print(f"\n[SUCCESS] Test completed")
