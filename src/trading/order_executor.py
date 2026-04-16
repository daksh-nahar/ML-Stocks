# src/trading/order_executor.py
"""
Order execution logic with retry and error handling.
"""
from typing import List, Dict
import time
from src.trading.alpaca_client import AlpacaClient
from src.trading.portfolio import Portfolio
from src.trading.risk_manager import RiskManager


class OrderExecutor:
    """
    Executes orders with validation and error handling.
    """
    
    def __init__(self, client: AlpacaClient, portfolio: Portfolio, risk_manager: RiskManager):
        """
        Initialize order executor.
        
        Args:
            client: AlpacaClient instance
            portfolio: Portfolio instance
            risk_manager: RiskManager instance
        """
        self.client = client
        self.portfolio = portfolio
        self.risk_manager = risk_manager
        self.execution_log = []
    
    def execute_buy_order(
        self, 
        ticker: str, 
        shares: int = None,
        confidence: float = 1.0,
        win_rate: float = 0.55,
        payoff_ratio: float = 1.5,
        use_limit: bool = False,
        limit_pct: float = 0.5
    ) -> Dict:
        """
        Execute a buy order with validation.
        
        Args:
            ticker: Stock ticker
            shares: Number of shares (None = calculate optimal size)
            use_limit: Use limit order instead of market
            limit_pct: Limit price as % above current price (for limit orders)
            
        Returns:
            Dictionary with execution details
        """
        result = {
            'ticker': ticker,
            'success': False,
            'order_id': None,
            'shares': 0,
            'reason': ''
        }
        
        # Calculate shares if not provided
        if shares is None:
            shares = self.risk_manager.get_optimal_position_size(
                ticker=ticker,
                confidence=confidence,
                win_rate=win_rate,
                payoff_ratio=payoff_ratio
            )
            if shares == 0:
                result['reason'] = "Could not calculate position size (or size is 0)"
                self.execution_log.append(result)
                return result
        
        # Validate order
        allowed, reason = self.risk_manager.validate_buy_order(ticker, shares)
        if not allowed:
            result['reason'] = f"Risk check failed: {reason}"
            self.execution_log.append(result)
            print(f"[FAIL] Order rejected: {ticker} - {reason}")
            return result
        
        # Execute order
        try:
            if use_limit:
                # Get current price and calculate limit
                prices = self.client.get_latest_quotes([ticker])
                current_price = prices[ticker]
                limit_price = current_price * (1 + limit_pct / 100)
                
                order = self.client.place_limit_order(
                    ticker=ticker,
                    qty=shares,
                    limit_price=limit_price,
                    side='buy'
                )
            else:
                order = self.client.place_market_order(
                    ticker=ticker,
                    qty=shares,
                    side='buy'
                )
            
            result['success'] = True
            result['order_id'] = order['order_id']
            result['shares'] = shares
            result['reason'] = 'Order executed'
            
            print(f"[PASS] BUY order executed: {ticker} x{shares}")
            
        except Exception as e:
            result['reason'] = f"Execution failed: {str(e)}"
            print(f"[FAIL] Order failed: {ticker} - {str(e)}")
        
        self.execution_log.append(result)
        return result
    
    def execute_sell_order(self, ticker: str, shares: int = None) -> Dict:
        """
        Execute a sell order (close position).
        
        Args:
            ticker: Stock ticker
            shares: Number of shares (None = close entire position)
            
        Returns:
            Dictionary with execution details
        """
        result = {
            'ticker': ticker,
            'success': False,
            'order_id': None,
            'shares': 0,
            'reason': ''
        }
        
        # Check if we have a position
        if not self.portfolio.has_position(ticker):
            result['reason'] = "No position to sell"
            self.execution_log.append(result)
            return result
        
        try:
            if shares is None:
                # Close entire position
                self.client.close_position(ticker)
                result['success'] = True
                result['reason'] = 'Position closed'
                print(f"[PASS] SELL order executed: {ticker} (full position)")
            else:
                order = self.client.place_market_order(
                    ticker=ticker,
                    qty=shares,
                    side='sell'
                )
                result['success'] = True
                result['order_id'] = order['order_id']
                result['shares'] = shares
                result['reason'] = 'Partial position sold'
                print(f"[PASS] SELL order executed: {ticker} x{shares}")
            
        except Exception as e:
            result['reason'] = f"Execution failed: {str(e)}"
            print(f"[FAIL] Sell order failed: {ticker} - {str(e)}")
        
        self.execution_log.append(result)
        return result
    
    def execute_buy_list(self, buy_signals: List[Dict]) -> List[Dict]:
        """
        Execute multiple buy orders from a list of signals.
        
        Args:
            buy_signals: List of dicts with 'ticker' and optional 'shares' keys
            
        Returns:
            List of execution results
        """
        results = []
        
        print(f"\n{'='*60}")
        print(f"EXECUTING {len(buy_signals)} BUY ORDERS")
        print(f"{'='*60}\n")
        
        
        try:
            from src.trading.trade_logger import TradeLogger
            perf = TradeLogger().get_performance_metrics()
            win_rate = perf['win_rate']
            payoff_ratio = perf['payoff_ratio']
        except Exception as e:
            print(f"Warning: Could not fetch performance metrics ({e}). Using defaults.")
            win_rate = 0.55
            payoff_ratio = 1.5

        for signal in buy_signals:
            ticker = signal['ticker']
            shares = signal.get('shares', None)
            confidence = signal.get('confidence', 1.0)
            
            result = self.execute_buy_order(
                ticker=ticker, 
                shares=shares,
                confidence=confidence,
                win_rate=win_rate,
                payoff_ratio=payoff_ratio
            )
            results.append(result)
            
            # Small delay between orders
            time.sleep(0.5)
            
            # Refresh portfolio after each order
            self.portfolio.refresh()
        
        # Summary
        successful = sum(1 for r in results if r['success'])
        failed = len(results) - successful
        
        print(f"\n{'='*60}")
        print(f"EXECUTION SUMMARY: {successful} successful, {failed} failed")
        print(f"{'='*60}\n")
        
        return results
    
    def process_stop_losses(self) -> List[Dict]:
        """
        Check and execute stop losses for positions.
        
        Returns:
            List of stop loss executions
        """
        stop_outs = self.risk_manager.check_stop_loss_triggers()
        
        if not stop_outs:
            return []
        
        print(f"\n[WARN]  Processing {len(stop_outs)} stop loss orders...")
        
        results = []
        for ticker in stop_outs.keys():
            result = self.execute_sell_order(ticker)
            results.append(result)
            time.sleep(0.5)
        
        return results
    
    def get_execution_summary(self) -> Dict:
        """
        Get summary of all executions.
        
        Returns:
            Dictionary with execution statistics
        """
        if not self.execution_log:
            return {
                'total_orders': 0,
                'successful': 0,
                'failed': 0,
                'success_rate': 0.0
            }
        
        successful = sum(1 for r in self.execution_log if r['success'])
        total = len(self.execution_log)
        
        return {
            'total_orders': total,
            'successful': successful,
            'failed': total - successful,
            'success_rate': (successful / total) * 100 if total > 0 else 0.0
        }


if __name__ == "__main__":
    # Test order executor
    from src.trading.alpaca_client import AlpacaClient
    
    client = AlpacaClient()
    portfolio = Portfolio(client)
    risk_mgr = RiskManager(portfolio)
    executor = OrderExecutor(client, portfolio, risk_mgr)
    
    # Test with a small buy
    result = executor.execute_buy_order("AAPL", shares=1)
    print(f"\nExecution result: {result}")
    
    # Print summary
    summary = executor.get_execution_summary()
    print(f"\nExecution Summary: {summary}")
