import numpy as np
import pandas as pd
import logging
from dataclasses import dataclass
from typing import Optional
from enum import Enum

logger = logging.getLogger(__name__)

class OrderType(Enum):
    MARKET = "market"
    LIMIT  = "limit"
    VWAP   = "vwap"

# COMMISSION STRUCTURE
# Alpaca is commission-free for US equities
COMMISSION_PER_SHARE      = 0.0000   
SEC_FEE_RATE              = 0.0000278  # $27.80 per $1M sold (sells only)
FINRA_TAF_PER_SHARE       = 0.000145   # $0.000145/share sold, max $7.27
FINRA_TAF_MAX             = 7.27

# SPREAD COST DEFAULTS
DEFAULT_SPREAD_BPS_LARGE_CAP = 5.0    # 0.05% for large cap
DEFAULT_SPREAD_BPS_MID_CAP   = 10.0   # 0.10% for mid cap
DEFAULT_SPREAD_BPS_SMALL_CAP = 25.0   # 0.25% for small cap

# MARKET IMPACT (Almgren-Chriss Model)
IMPACT_COEFFICIENT        = 0.10      # gamma in Almgren-Chriss
IMPACT_EXPONENT           = 0.50      # square root law exponent

# SLIPPAGE ASSUMPTIONS
MARKET_ORDER_SLIPPAGE_BPS = 5.0       # 0.05% additional for market orders
LIMIT_ORDER_SLIPPAGE_BPS  = 2.0       # 0.02% for limit orders
LARGE_ORDER_SLIPPAGE_BPS  = 15.0      # extra 0.15% if order > 0.5% ADV
EXECUTION_PRICE_OFFSET_BPS = 10.0     # next-day open + 0.10% conservative

# BASIS POINTS CONVERSION
BPS = 0.0001


@dataclass
class TransactionCostBreakdown:
    """
    Granular breakdown of all transaction costs for one trade.
    """
    ticker: str
    trade_date: str
    side: str                       # 'buy' or 'sell'
    order_type: OrderType

    # Trade parameters
    signal_price: float             # price when signal fired (close)
    execution_price: float          # assumed actual fill price
    share_count: int
    trade_value: float              # execution_price * share_count

    # Cost components (all in dollars)
    commission: float               # regulatory commissions
    sec_fee: float                  # SEC fee (sells only)
    finra_taf: float               # FINRA TAF (sells only)
    spread_cost: float              # half-spread cost
    market_impact: float            # Almgren-Chriss impact
    slippage: float                 # execution slippage
    implementation_shortfall: float # total execution shortfall

    # Cost summary
    total_cost_dollars: float
    total_cost_bps: float           # total cost in basis points
    round_trip_cost_bps: float      # estimated full round-trip cost

    # ADV metrics
    order_as_pct_adv: float         # trade_size / avg_daily_volume
    liquidity_bucket: str           # 'large_cap', 'mid_cap', 'small_cap'


@dataclass
class SlippageModel:
    """
    Configuration for slippage assumptions.
    Allows easy tuning of pessimism level for scenario analysis.
    """
    execution_offset_bps: float = EXECUTION_PRICE_OFFSET_BPS
    market_order_slippage_bps: float = MARKET_ORDER_SLIPPAGE_BPS
    limit_order_slippage_bps: float = LIMIT_ORDER_SLIPPAGE_BPS
    large_order_threshold_pct_adv: float = 0.005  # 0.5% of ADV
    large_order_extra_slippage_bps: float = LARGE_ORDER_SLIPPAGE_BPS
    use_next_open: bool = True      # True = execute at next day open


def compute_commission(
    share_count: int,
    trade_value: float,
    side: str
) -> tuple[float, float, float]:
    """
    Compute regulatory transaction fees.
    """
    commission = share_count * COMMISSION_PER_SHARE

    if side == 'sell':
        sec_fee = trade_value * SEC_FEE_RATE
        finra_taf = min(share_count * FINRA_TAF_PER_SHARE, FINRA_TAF_MAX)
    else:
        sec_fee = 0.0
        finra_taf = 0.0

    return commission, sec_fee, finra_taf


def compute_spread_cost(
    trade_value: float,
    roll_spread_pct: Optional[float],
    avg_dollar_volume_21d: float
) -> tuple[float, str]:
    """
    Compute bid-ask spread cost.
    """
    if avg_dollar_volume_21d >= 100_000_000:
        bucket = 'large_cap'
        default_spread_bps = DEFAULT_SPREAD_BPS_LARGE_CAP
    elif avg_dollar_volume_21d >= 10_000_000:
        bucket = 'mid_cap'
        default_spread_bps = DEFAULT_SPREAD_BPS_MID_CAP
    else:
        bucket = 'small_cap'
        default_spread_bps = DEFAULT_SPREAD_BPS_SMALL_CAP

    if roll_spread_pct is not None and roll_spread_pct > 0:
        spread_pct = roll_spread_pct
    else:
        spread_pct = default_spread_bps * BPS

    spread_cost = 0.5 * spread_pct * trade_value
    return spread_cost, bucket


def compute_market_impact(
    trade_value: float,
    share_count: int,
    avg_daily_volume_shares: float,
    avg_daily_dollar_volume: float,
    realized_vol_daily: float,
    execution_price: float,
    order_type: OrderType
) -> float:
    """
    Compute market impact using Almgren-Chriss square-root model.
    """
    if avg_daily_volume_shares <= 0:
        avg_daily_volume_shares = max(
            1.0,
            avg_daily_dollar_volume / max(execution_price, 1.0)
        )

    participation_rate = share_count / max(avg_daily_volume_shares, 1.0)

    impact_per_share = (
        realized_vol_daily *
        IMPACT_COEFFICIENT *
        (participation_rate ** IMPACT_EXPONENT) *
        execution_price
    )

    impact_type_multiplier = {
        OrderType.MARKET: 1.00,
        OrderType.LIMIT:  0.50,
        OrderType.VWAP:   0.30,
    }.get(order_type, 1.00)

    market_impact = impact_per_share * share_count * impact_type_multiplier
    return max(0.0, market_impact)


def compute_slippage(
    signal_price: float,
    trade_value: float,
    order_as_pct_adv: float,
    order_type: OrderType,
    slippage_model: SlippageModel,
    side: str
) -> tuple[float, float]:
    """
    Compute execution slippage versus signal price.
    """
    timing_offset_bps = slippage_model.execution_offset_bps

    type_slippage_bps = {
        OrderType.MARKET: slippage_model.market_order_slippage_bps,
        OrderType.LIMIT:  slippage_model.limit_order_slippage_bps,
        OrderType.VWAP:   slippage_model.limit_order_slippage_bps,
    }.get(order_type, slippage_model.market_order_slippage_bps)

    large_order_bps = (
        slippage_model.large_order_extra_slippage_bps
        if order_as_pct_adv > slippage_model.large_order_threshold_pct_adv
        else 0.0
    )

    total_slippage_bps = timing_offset_bps + type_slippage_bps + large_order_bps
    slippage_dollars = trade_value * total_slippage_bps * BPS

    direction = 1 if side == 'buy' else -1
    execution_price = signal_price * (1 + direction * total_slippage_bps * BPS)

    return slippage_dollars, execution_price


def compute_total_transaction_cost(
    ticker: str,
    trade_date: str,
    side: str,
    signal_price: float,
    share_count: int,
    avg_daily_volume_shares: float,
    avg_daily_dollar_volume: float,
    realized_vol_daily: float,
    roll_spread_pct: Optional[float] = None,
    order_type: OrderType = OrderType.LIMIT,
    slippage_model: Optional[SlippageModel] = None
) -> TransactionCostBreakdown:
    """
    MASTER COST FUNCTION.
    """
    if slippage_model is None:
        slippage_model = SlippageModel()
        
    order_as_pct_adv = share_count / max(avg_daily_volume_shares, 1.0)
    
    trade_value_approx = signal_price * share_count

    # 1. Slippage & Execution Price
    slippage_dollars, execution_price = compute_slippage(
        signal_price=signal_price,
        trade_value=trade_value_approx,
        order_as_pct_adv=order_as_pct_adv,
        order_type=order_type,
        slippage_model=slippage_model,
        side=side
    )
    
    trade_value = execution_price * share_count

    # 2. Commission
    commission, sec_fee, finra_taf = compute_commission(share_count, trade_value, side)

    # 3. Spread Cost
    spread_cost, liquidity_bucket = compute_spread_cost(
        trade_value, roll_spread_pct, avg_daily_dollar_volume
    )

    # 4. Market Impact
    market_impact = compute_market_impact(
        trade_value, share_count, avg_daily_volume_shares, 
        avg_daily_dollar_volume, realized_vol_daily, 
        execution_price, order_type
    )

    # 5. Summarize
    implementation_shortfall = slippage_dollars + market_impact
    total_cost_dollars = commission + sec_fee + finra_taf + spread_cost + implementation_shortfall
    
    total_cost_bps = (total_cost_dollars / max(trade_value, 1.0)) * 10000
    round_trip_cost_bps = total_cost_bps * 2.0
    
    logger.debug(
        f"{ticker} {side} | spread={spread_cost:.2f} | impact={market_impact:.2f} | "
        f"slippage={slippage_dollars:.2f} | total={total_cost_dollars:.2f} ({total_cost_bps:.1f}bps)"
    )

    return TransactionCostBreakdown(
        ticker=ticker,
        trade_date=trade_date,
        side=side,
        order_type=order_type,
        signal_price=signal_price,
        execution_price=execution_price,
        share_count=share_count,
        trade_value=trade_value,
        commission=commission,
        sec_fee=sec_fee,
        finra_taf=finra_taf,
        spread_cost=spread_cost,
        market_impact=market_impact,
        slippage=slippage_dollars,
        implementation_shortfall=implementation_shortfall,
        total_cost_dollars=total_cost_dollars,
        total_cost_bps=total_cost_bps,
        round_trip_cost_bps=round_trip_cost_bps,
        order_as_pct_adv=order_as_pct_adv,
        liquidity_bucket=liquidity_bucket
    )


def compute_portfolio_turnover_costs(
    trades: list[TransactionCostBreakdown]
) -> dict:
    """
    Aggregate transaction costs across all trades in a period.
    """
    if not trades:
        return {
            'total_cost_dollars': 0.0,
            'avg_cost_bps': 0.0,
            'total_spread_cost': 0.0,
            'total_impact_cost': 0.0,
            'total_slippage_cost': 0.0,
            'cost_by_side': {'buy': 0.0, 'sell': 0.0},
            'cost_by_order_type': {},
            'annual_cost_drag_pct': 0.0,
            'n_trades': 0,
            'avg_trade_size_dollars': 0.0
        }
        
    total_cost_dollars = sum(t.total_cost_dollars for t in trades)
    total_trade_value = sum(t.trade_value for t in trades)
    avg_cost_bps = (total_cost_dollars / total_trade_value) * 10000 if total_trade_value > 0 else 0.0
    
    cost_by_side = {'buy': 0.0, 'sell': 0.0}
    for t in trades:
        cost_by_side[t.side] += t.total_cost_dollars
        
    cost_by_order_type = {}
    for t in trades:
        cost_by_order_type[t.order_type.value] = cost_by_order_type.get(t.order_type.value, 0.0) + t.total_cost_dollars

    # Simplistic approximation for annual_cost_drag_pct without knowing total equity and full timeline
    # Usually we get total equity passed in, but we return raw total here and compute drag externally if needed
    
    return {
        'total_cost_dollars': total_cost_dollars,
        'avg_cost_bps': avg_cost_bps,
        'total_spread_cost': sum(t.spread_cost for t in trades),
        'total_impact_cost': sum(t.market_impact for t in trades),
        'total_slippage_cost': sum(t.slippage for t in trades),
        'cost_by_side': cost_by_side,
        'cost_by_order_type': cost_by_order_type,
        'annual_cost_drag_pct': 0.0, # Computed externally based on average equity
        'n_trades': len(trades),
        'avg_trade_size_dollars': total_trade_value / len(trades) if trades else 0.0
    }
