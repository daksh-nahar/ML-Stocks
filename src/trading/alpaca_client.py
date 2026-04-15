# src/trading/alpaca_client.py
"""
Alpaca brokerage client wrapper.
Provides a unified interface for interacting with the Alpaca API.
"""
import pandas as pd
from typing import List, Dict, Optional
from datetime import datetime

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from src.utils.secrets import ALPACA_API_KEY, ALPACA_SECRET_KEY, ALPACA_BASE_URL


class AlpacaClient:
    """
    Unified client for Alpaca Trading and Data APIs.
    """

    def __init__(self):
        """Initialize Alpaca clients."""
        self.trading_client = TradingClient(
            api_key=ALPACA_API_KEY,
            secret_key=ALPACA_SECRET_KEY,
            paper=True
        )
        self.data_client = StockHistoricalDataClient(
            api_key=ALPACA_API_KEY,
            secret_key=ALPACA_SECRET_KEY
        )
        print("[SUCCESS] Alpaca client initialized")

    # ── Account & Positions ──────────────────────────────────────────

    def get_account(self) -> Dict:
        """Get account information."""
        account = self.trading_client.get_account()
        return {
            'portfolio_value': float(account.portfolio_value),
            'cash': float(account.cash),
            'buying_power': float(account.buying_power),
            'equity': float(account.equity),
            'currency': account.currency,
            'daytrade_count': account.daytrade_count,
        }

    def get_positions(self) -> pd.DataFrame:
        """Get all current positions as a DataFrame."""
        positions = self.trading_client.get_all_positions()

        if not positions:
            return pd.DataFrame()

        rows = []
        for p in positions:
            rows.append({
                'ticker': p.symbol,
                'qty': float(p.qty),
                'avg_entry_price': float(p.avg_entry_price),
                'current_price': float(p.current_price),
                'market_value': float(p.market_value),
                'unrealized_pl': float(p.unrealized_pl),
                'unrealized_plpc': float(p.unrealized_plpc) * 100,
            })

        return pd.DataFrame(rows)

    def get_latest_quotes(self, tickers: List[str]) -> Dict[str, float]:
        """
        Get latest prices for tickers.

        Returns:
            Dictionary mapping ticker -> price
        """
        prices = {}
        for ticker in tickers:
            try:
                pos = self.trading_client.get_all_positions()
                for p in pos:
                    if p.symbol == ticker:
                        prices[ticker] = float(p.current_price)
                        break
            except Exception:
                pass
        return prices

    def get_market_hours(self) -> Dict:
        """Get market open/close status."""
        clock = self.trading_client.get_clock()
        return {
            'is_open': clock.is_open,
            'next_open': clock.next_open,
            'next_close': clock.next_close,
        }

    def get_orders(self, filter: Dict = None) -> list:
        """Get orders with optional filter."""
        status_filter = filter.get('status', 'all') if filter else 'all'
        orders = self.trading_client.get_orders(filter={'status': status_filter})
        return orders

    # ── Order Execution ──────────────────────────────────────────────

    def place_market_order(self, ticker: str, qty: int, side: str = 'buy') -> Dict:
        """
        Place a market order.

        Args:
            ticker: Stock ticker symbol
            qty: Number of shares
            side: 'buy' or 'sell'

        Returns:
            Order details
        """
        order_side = OrderSide.BUY if side.lower() == 'buy' else OrderSide.SELL

        order_data = MarketOrderRequest(
            symbol=ticker,
            qty=qty,
            side=order_side,
            time_in_force=TimeInForce.DAY
        )

        order = self.trading_client.submit_order(order_data)
        print(f"[SUCCESS] Market {side.upper()} order placed: {ticker} x{qty}")

        return {
            'order_id': str(order.id),
            'ticker': order.symbol,
            'qty': float(order.qty),
            'side': order.side,
            'type': order.type,
            'status': order.status,
            'submitted_at': order.submitted_at
        }

    def place_limit_order(self, ticker: str, qty: int, limit_price: float, side: str = 'buy') -> Dict:
        """
        Place a limit order.

        Args:
            ticker: Stock ticker symbol
            qty: Number of shares
            limit_price: Limit price
            side: 'buy' or 'sell'

        Returns:
            Order details
        """
        order_side = OrderSide.BUY if side.lower() == 'buy' else OrderSide.SELL

        order_data = LimitOrderRequest(
            symbol=ticker,
            qty=qty,
            side=order_side,
            time_in_force=TimeInForce.DAY,
            limit_price=limit_price
        )

        order = self.trading_client.submit_order(order_data)
        print(f"[SUCCESS] Limit {side.upper()} order placed: {ticker} x{qty} @ ${limit_price}")

        return {
            'order_id': str(order.id),
            'ticker': order.symbol,
            'qty': float(order.qty),
            'side': order.side,
            'type': order.type,
            'limit_price': float(order.limit_price),
            'status': order.status,
            'submitted_at': order.submitted_at
        }

    def cancel_order(self, order_id: str):
        """Cancel an order by ID."""
        self.trading_client.cancel_order_by_id(order_id)
        print(f"[SUCCESS] Order {order_id} cancelled")

    def cancel_all_orders(self):
        """Cancel all open orders."""
        self.trading_client.cancel_orders()
        print("[SUCCESS] All open orders cancelled")

    def close_position(self, ticker: str):
        """Close a position entirely."""
        self.trading_client.close_position(ticker)
        print(f"[SUCCESS] Position {ticker} closed")

    def close_all_positions(self):
        """Close all positions."""
        self.trading_client.close_all_positions(cancel_orders=True)
        print("[SUCCESS] All positions closed")

    # ── Historical Data ──────────────────────────────────────────────

    def get_historical_bars(
        self,
        tickers: List[str],
        start_date: str,
        end_date: Optional[str] = None,
        timeframe: str = '1Day'
    ) -> pd.DataFrame:
        """
        Fetch historical OHLCV data from Alpaca.

        Args:
            tickers: List of ticker symbols
            start_date: Start date 'YYYY-MM-DD'
            end_date: End date 'YYYY-MM-DD' (default: today)
            timeframe: Bar timeframe ('1Day', '1Hour', '1Min')

        Returns:
            DataFrame with columns: ticker, date, open, high, low, close, volume
        """
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')

        timeframe_map = {
            '1Day': TimeFrame.Day,
            '1Hour': TimeFrame.Hour,
            '1Min': TimeFrame.Minute,
        }
        tf = timeframe_map.get(timeframe, TimeFrame.Day)

        request_params = StockBarsRequest(
            symbol_or_symbols=tickers,
            start=datetime.strptime(start_date, '%Y-%m-%d'),
            end=datetime.strptime(end_date, '%Y-%m-%d').replace(hour=23, minute=59, second=59),
            timeframe=tf
        )

        bars = self.data_client.get_stock_bars(request_params)

        rows = []
        for bar in bars.data.values():
            for b in bar:
                rows.append({
                    'ticker': b.symbol,
                    'date': b.timestamp,
                    'open': float(b.open),
                    'high': float(b.high),
                    'low': float(b.low),
                    'close': float(b.close),
                    'volume': int(b.volume),
                })

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        df['date'] = pd.to_datetime(df['date']).dt.tz_localize(None)
        return df.sort_values(['ticker', 'date']).reset_index(drop=True)


if __name__ == "__main__":
    client = AlpacaClient()
    account = client.get_account()
    print(f"\nAccount Info:")
    print(f"  Portfolio Value: ${account['portfolio_value']:,.2f}")
    print(f"  Cash: ${account['cash']:,.2f}")
    print(f"  Buying Power: ${account['buying_power']:,.2f}")
