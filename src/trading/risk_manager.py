import pandas as pd
import numpy as np
import logging
import os
from dataclasses import dataclass
from typing import Optional
from enum import Enum
from pathlib import Path
from datetime import datetime

from src.trading.kelly_sizer import (
    compute_position_size, SizingInput, SizingOutput,
    VolRegime, SignalType, compute_win_loss_stats
)
from src.trading.correlation_monitor import (
    compute_avg_correlation_to_portfolio
)

logger = logging.getLogger(__name__)

# DRAWDOWN WATERFALL CONSTANTS
class DrawdownLevel(Enum):
    NORMAL   = 0    # DD < 5%:  full trading
    LEVEL_1  = 1    # DD 5-10%: 25% size reduction
    LEVEL_2  = 2    # DD 10-15%: 50% reduction, close winners
    LEVEL_3  = 3    # DD 15-20%: HALT all new trades
    LEVEL_4  = 4    # DD > 20%:  FULL STOP, close everything

DD_THRESHOLDS = {
    DrawdownLevel.NORMAL:  0.05,
    DrawdownLevel.LEVEL_1: 0.10,
    DrawdownLevel.LEVEL_2: 0.15,
    DrawdownLevel.LEVEL_3: 0.20,
}

DD_SIZE_MULTIPLIERS = {
    DrawdownLevel.NORMAL:  1.00,
    DrawdownLevel.LEVEL_1: 0.75,
    DrawdownLevel.LEVEL_2: 0.50,
    DrawdownLevel.LEVEL_3: 0.00,
    DrawdownLevel.LEVEL_4: 0.00,
}

MAX_SECTOR_ALLOCATION_PCT = 0.30
MIN_AVG_DOLLAR_VOLUME_21D = 5_000_000
MIN_PRICE_FILTER          = 5.00
MAX_ROLL_SPREAD_PCT       = 0.005


@dataclass
class RiskDecision:
    ticker: str
    approved: bool
    rejection_reason: str
    sizing_output: Optional[SizingOutput]
    drawdown_level: DrawdownLevel
    liquidity_passed: bool
    sector_check_passed: bool
    stop_price: float
    target_price: float
    risk_reward_ratio: float


@dataclass
class PortfolioRiskState:
    total_equity: float
    peak_equity: float
    current_drawdown_pct: float
    drawdown_level: DrawdownLevel
    deployed_pct: float
    n_positions: int
    sector_allocations: dict[str, float]
    daily_pnl_pct: float
    var_99_1d: float
    avg_pairwise_corr: float
    vol_regime: VolRegime


def compute_current_drawdown(
    current_equity: float,
    peak_equity: float
) -> tuple[float, DrawdownLevel]:
    """
    Compute current drawdown from peak equity.
    """
    if current_equity >= peak_equity:
        return 0.0, DrawdownLevel.NORMAL
    
    dd_pct = (peak_equity - current_equity) / peak_equity
    
    if dd_pct >= 0.20:
        level = DrawdownLevel.LEVEL_4
    elif dd_pct >= 0.15:
        level = DrawdownLevel.LEVEL_3
    elif dd_pct >= 0.10:
        level = DrawdownLevel.LEVEL_2
    elif dd_pct >= 0.05:
        level = DrawdownLevel.LEVEL_1
    else:
        level = DrawdownLevel.NORMAL
    
    return dd_pct, level


def get_drawdown_size_multiplier(drawdown_level: DrawdownLevel) -> float:
    return DD_SIZE_MULTIPLIERS[drawdown_level]


def should_close_winners(drawdown_level: DrawdownLevel) -> bool:
    return drawdown_level.value >= DrawdownLevel.LEVEL_2.value


def handle_level_4_emergency(
    portfolio_state: PortfolioRiskState,
    alert_func: callable
) -> None:
    """
    EMERGENCY PROTOCOL: 20%+ drawdown detected.
    """
    halt_path = Path("trading/halt.flag")
    halt_path.parent.mkdir(parents=True, exist_ok=True)
    
    import os
    tmp_halt = halt_path.with_suffix('.tmp')
    with open(tmp_halt, "w") as f:
        f.write(f"HALT INITIATED AT {datetime.now().isoformat()}\n")
        f.write(f"DRAWDOWN: {portfolio_state.current_drawdown_pct:.2%}\n")
    os.replace(tmp_halt, halt_path)
        
    try:
        alert_func("EMERGENCY: LEVEL 4 DRAWDOWN REACHED. ALL TRADING HALTED.")
    except Exception as e:
        logger.error(f"Failed to send emergency alert: {e}")
        
    emergency_dir = Path("monitoring/emergency/")
    emergency_dir.mkdir(parents=True, exist_ok=True)
    report_file = emergency_dir / f"emergency_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    
    import json
    import os
    tmp_report = report_file.with_suffix('.tmp')
    with open(tmp_report, "w") as f:
        json.dump(portfolio_state.__dict__, f, default=str)
    os.replace(tmp_report, report_file)
        
    logger.critical("LEVEL 4 DRAWDOWN REACHED. SYSTEM HALT INITIATED.")
    raise SystemExit("Level 4 Drawdown Emergency Halt")


def compute_atr_stop(
    entry_price: float,
    atr_14: float,
    signal_type: SignalType,
    vol_regime: VolRegime
) -> tuple[float, float]:
    """
    Compute ATR-based dynamic stop-loss price.
    """
    if signal_type == SignalType.MOMENTUM:
        mults = {
            VolRegime.LOW: 2.0,
            VolRegime.NORMAL: 2.5,
            VolRegime.HIGH: 3.5,
            VolRegime.CRISIS: 4.0
        }
    else: # MEAN_REVERT, etc.
        mults = {
            VolRegime.LOW: 1.5,
            VolRegime.NORMAL: 1.5,
            VolRegime.HIGH: 2.5,
            VolRegime.CRISIS: 3.0
        }
        
    multiplier = mults.get(vol_regime, 2.5)
    
    initial_stop_price = entry_price - (multiplier * atr_14)
    first_trail_trigger_price = entry_price + (1.0 * atr_14)
    
    return initial_stop_price, first_trail_trigger_price


def compute_chandelier_exit(
    price_series: pd.Series,
    atr_series: pd.Series,
    window: int = 22,
    multiplier: float = 3.0
) -> pd.Series:
    """
    Compute Chandelier Exit trailing stop for open positions.
    """
    rolling_high = price_series.rolling(window, min_periods=1).max()
    chandelier_stop = rolling_high - (multiplier * atr_series)
    return chandelier_stop


def compute_time_stop(
    entry_date: pd.Timestamp,
    entry_price: float,
    current_date: pd.Timestamp,
    current_price: float,
) -> tuple[bool, str]:
    """
    Time-based stop loss.
    """
    days_held = (current_date - entry_date).days
    ret = (current_price - entry_price) / (entry_price + 1e-9)
    
    if days_held > 20 and ret < 0:
        return True, "time_stop_20d"
        
    if days_held > 10 and ret < -0.02:
        return False, "review_10d"
        
    return False, "hold"


def compute_mae_stop(
    ticker: str,
    current_adverse_excursion: float,
    historical_mae_series: pd.Series,
    percentile_threshold: float = 0.95
) -> bool:
    """
    Maximum Adverse Excursion (MAE) stop.
    """
    if historical_mae_series.empty or len(historical_mae_series) < 10:
        return False
        
    threshold_mae = historical_mae_series.quantile(percentile_threshold)
    if current_adverse_excursion > threshold_mae:
        logger.info(f"{ticker} triggered MAE stop ({current_adverse_excursion:.3f} > {threshold_mae:.3f})")
        return True
    return False


def check_liquidity(
    ticker: str,
    current_price: float,
    avg_dollar_volume_21d: float,
    roll_spread_pct: float
) -> tuple[bool, str]:
    """
    Liquidity filter. Must pass ALL three checks.
    """
    if avg_dollar_volume_21d < MIN_AVG_DOLLAR_VOLUME_21D:
        return False, f"low_volume: {avg_dollar_volume_21d:,.0f} < {MIN_AVG_DOLLAR_VOLUME_21D:,.0f}"
        
    if current_price < MIN_PRICE_FILTER:
        return False, f"low_price: {current_price:.2f} < {MIN_PRICE_FILTER}"
        
    if roll_spread_pct > MAX_ROLL_SPREAD_PCT:
        return False, f"wide_spread: {roll_spread_pct:.3%} > {MAX_ROLL_SPREAD_PCT:.3%}"
        
    return True, ""


def check_sector_concentration(
    new_ticker_sector: str,
    current_sector_allocations: dict[str, float],
    new_position_pct: float,
    total_portfolio_pct: float = 1.0
) -> tuple[bool, str]:
    """
    Sector concentration check.
    """
    current_alloc = current_sector_allocations.get(new_ticker_sector, 0.0)
    projected = current_alloc + new_position_pct
    
    if projected > MAX_SECTOR_ALLOCATION_PCT:
        return False, f"sector_limit_breach: {projected:.1%} > {MAX_SECTOR_ALLOCATION_PCT:.1%}"
        
    return True, ""


def compute_portfolio_var(
    holdings_returns: dict[str, pd.Series],
    position_weights: dict[str, float],
    confidence_level: float = 0.99
) -> float:
    """
    Compute portfolio-level Value at Risk (VaR).
    """
    if not holdings_returns or not position_weights:
        return 0.0
        
    tickers = [t for t in holdings_returns.keys() if t in position_weights]
    if not tickers:
        return 0.0
        
    df = pd.DataFrame(holdings_returns).fillna(0.0)
    w = np.array([position_weights[t] for t in tickers])
    cov_matrix = df[tickers].cov()
    
    port_var = w.T @ cov_matrix @ w
    port_vol = np.sqrt(port_var)
    
    import scipy.stats as stats
    z_score = stats.norm.ppf(confidence_level)
    
    var_99_1d = z_score * port_vol
    return float(var_99_1d)


def evaluate_trade(
    ticker: str,
    signal_score: float,
    signal_type: SignalType,
    current_price: float,
    atr_14: float,
    roll_spread_pct: float,
    avg_dollar_volume_21d: float,
    realized_vol_21d: float,
    sector: str,
    portfolio_state: PortfolioRiskState,
    historical_returns: pd.Series,
    holdings_price_history: dict[str, pd.Series],
    is_high_confidence: bool,
    win_probability: float
) -> RiskDecision:
    """
    MASTER RISK FUNCTION - Called for every candidate trade.
    """
    # GATE 1 & 2
    if portfolio_state.drawdown_level in [DrawdownLevel.LEVEL_3, DrawdownLevel.LEVEL_4]:
        return RiskDecision(ticker, False, f"drawdown_level_{portfolio_state.drawdown_level.name}", None, portfolio_state.drawdown_level, False, False, 0.0, 0.0, 0.0)
        
    if os.path.exists("trading/halt.flag"):
        return RiskDecision(ticker, False, "halt_file", None, portfolio_state.drawdown_level, False, False, 0.0, 0.0, 0.0)
        
    # GATE 3
    liq_pass, liq_reason = check_liquidity(ticker, current_price, avg_dollar_volume_21d, roll_spread_pct)
    if not liq_pass:
        return RiskDecision(ticker, False, f"liquidity_failed: {liq_reason}", None, portfolio_state.drawdown_level, False, False, 0.0, 0.0, 0.0)
        
    # GATE 6 - Compute sizes to test limits
    win_prob, avg_win, avg_loss = compute_win_loss_stats(historical_returns)
    
    # Check avg correlation
    holdings_returns = {}
    for tk, px_series in holdings_price_history.items():
        holdings_returns[tk] = px_series.pct_change()
        
    # Dummy series for new ticker just for length
    new_ticker_ret = pd.Series(0.0, index=next(iter(holdings_returns.values())).index) if holdings_returns else pd.Series()
    avg_corr = compute_avg_correlation_to_portfolio(ticker, new_ticker_ret, holdings_returns)
    
    sizing_input = SizingInput(
        ticker=ticker,
        win_probability=win_probability,
        expected_win_return=avg_win,
        expected_loss_return=avg_loss,
        realized_vol_21d=realized_vol_21d,
        portfolio_value=portfolio_state.total_equity,
        current_deployed_pct=portfolio_state.deployed_pct,
        vol_regime=portfolio_state.vol_regime,
        avg_corr_to_portfolio=avg_corr,
        is_high_confidence=is_high_confidence,
        signal_type=signal_type,
        current_price=current_price
    )
    
    sizing = compute_position_size(sizing_input)
    if not sizing.approved:
        return RiskDecision(ticker, False, sizing.rejection_reason, sizing, portfolio_state.drawdown_level, True, False, 0.0, 0.0, 0.0)
        
    # GATE 4
    sec_pass, sec_reason = check_sector_concentration(sector, portfolio_state.sector_allocations, sizing.portfolio_pct)
    if not sec_pass:
        return RiskDecision(ticker, False, sec_reason, sizing, portfolio_state.drawdown_level, True, False, 0.0, 0.0, 0.0)
        
    # GATE 5 - VaR Check
    test_weights = portfolio_state.sector_allocations.copy() # Approximate weight dict just for VaR test
    test_weights[ticker] = sizing.portfolio_pct
    test_holdings = holdings_returns.copy()
    test_holdings[ticker] = pd.Series(0.01, index=next(iter(holdings_returns.values())).index) if holdings_returns else pd.Series()
    var_99 = compute_portfolio_var(test_holdings, test_weights)
    if var_99 > 0.03:
        return RiskDecision(ticker, False, f"var_limit_breach: {var_99:.2%}", sizing, portfolio_state.drawdown_level, True, True, 0.0, 0.0, 0.0)
        
    # GATE 7
    dd_mult = get_drawdown_size_multiplier(portfolio_state.drawdown_level)
    final_dollar = sizing.dollar_amount * dd_mult
    final_shares = int(final_dollar / (current_price + 1e-9))
    if (final_dollar / portfolio_state.total_equity) < 0.005:
        return RiskDecision(ticker, False, "size_below_minimum_after_dd_mult", sizing, portfolio_state.drawdown_level, True, True, 0.0, 0.0, 0.0)
        
    sizing.dollar_amount = final_dollar
    sizing.share_count = max(1, final_shares)
    sizing.portfolio_pct = final_dollar / portfolio_state.total_equity
    
    # GATE 8
    stop_price, _ = compute_atr_stop(current_price, atr_14, signal_type, portfolio_state.vol_regime)
    stop_dist = current_price - stop_price
    target_price = current_price + (stop_dist * 2.0)
    
    rr = (target_price - current_price) / (current_price - stop_price + 1e-9)
    if rr < 1.5:
        return RiskDecision(ticker, False, f"poor_risk_reward: {rr:.2f} < 1.5", sizing, portfolio_state.drawdown_level, True, True, stop_price, target_price, rr)
        
    logger.info(f"Trade Approved: {ticker} | {sizing.share_count} shares | Stop: ${stop_price:.2f}")
    return RiskDecision(ticker, True, "", sizing, portfolio_state.drawdown_level, True, True, stop_price, target_price, rr)


def evaluate_exit(
    ticker: str,
    entry_price: float,
    entry_date: pd.Timestamp,
    current_price: float,
    current_date: pd.Timestamp,
    stop_price: float,
    price_series: pd.Series,
    atr_series: pd.Series,
    historical_mae: pd.Series,
    drawdown_level: DrawdownLevel,
    is_profitable: bool,
    entry_vol_regime: VolRegime,
    current_vol_regime: VolRegime
) -> tuple[bool, str]:
    """
    MASTER EXIT EVALUATION
    """
    # 1. ATR Stop
    if current_price <= stop_price:
        return True, "atr_stop_triggered"
        
    # 2. Chandelier
    if len(price_series) > 0 and len(atr_series) > 0:
        chand = compute_chandelier_exit(price_series, atr_series)
        if len(chand) > 0 and current_price < chand.iloc[-1]:
            return True, "chandelier_exit_triggered"
            
    # 3. MAE Stop
    current_mae = (entry_price - price_series.min()) / (entry_price + 1e-9) if len(price_series) > 0 else 0.0
    if compute_mae_stop(ticker, current_mae, historical_mae):
        return True, "mae_stop_triggered"
        
    # 4. Time Stop
    should_exit, reason = compute_time_stop(entry_date, entry_price, current_date, current_price)
    if should_exit:
        return True, reason
        
    # 5. Drawdown
    if is_profitable and should_close_winners(drawdown_level):
        return True, "drawdown_winner_close"
        
    # 6. Regime Change
    if entry_vol_regime != current_vol_regime:
        return False, "regime_change_partial_exit" # handled by PM
        
    return False, "hold"
