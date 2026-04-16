import pandas as pd
import numpy as np
import logging
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

logger = logging.getLogger(__name__)

class VolRegime(Enum):
    LOW    = "low_vol"
    NORMAL = "normal_vol"
    HIGH   = "high_vol"
    CRISIS = "crisis"

class SignalType(Enum):
    MOMENTUM      = "momentum"
    MEAN_REVERT   = "mean_reversion"
    REGIME        = "regime"
    CROSS_ASSET   = "cross_asset"

# KELLY SCALING FACTORS BY VOLATILITY REGIME
# Never use full Kelly in live trading.
# These fractions are derived from empirical research showing
# fractional Kelly maximizes long-run geometric growth while
# keeping drawdowns psychologically manageable.
KELLY_SCALING = {
    VolRegime.LOW:    0.25,   # quarter Kelly
    VolRegime.NORMAL: 0.20,   # fifth Kelly
    VolRegime.HIGH:   0.10,   # tenth Kelly
    VolRegime.CRISIS: 0.05,   # twentieth Kelly
}

# PORTFOLIO HEAT LIMITS
# Maximum fraction of total capital deployed simultaneously
MAX_PORTFOLIO_HEAT        = 0.80   # never >80% deployed
MAX_SINGLE_POSITION_PCT   = 0.08   # never >8% in one stock
MIN_SINGLE_POSITION_PCT   = 0.005  # never <0.5% (not worth costs)
TARGET_DAILY_VOL_PER_POS  = 0.01   # 1% daily vol per position

# CORRELATION PENALTY THRESHOLDS
CORR_REDUCE_THRESHOLD     = 0.70   # 40% size reduction
CORR_SKIP_THRESHOLD       = 0.85   # skip trade entirely


@dataclass
class SizingInput:
    """
    All inputs required to compute a position size.
    Passed as single object to keep function signatures clean.
    """
    ticker: str
    win_probability: float        # from conformal predictor [0,1]
    expected_win_return: float    # avg win return (positive float)
    expected_loss_return: float   # avg loss return (positive float, represents magnitude of loss)
    realized_vol_21d: float       # annualized volatility [0,1]
    portfolio_value: float        # total account equity in dollars
    current_deployed_pct: float   # fraction of capital in positions
    vol_regime: VolRegime         # current vol regime enum
    avg_corr_to_portfolio: float  # avg correlation to existing holds
    is_high_confidence: bool      # from conformal predictor
    signal_type: SignalType       # what kind of signal drove this
    current_price: float          # latest close price


@dataclass
class SizingOutput:
    """
    Complete position sizing result with full audit trail.
    Every decision documented for post-trade analysis.
    """
    ticker: str
    approved: bool                # False = do not trade
    rejection_reason: str         # if not approved, why
    dollar_amount: float          # dollar value to allocate
    share_count: int              # shares to buy/sell
    portfolio_pct: float          # fraction of total portfolio
    
    # Intermediate calculations (for audit trail)
    full_kelly_fraction: float
    fractional_kelly: float
    kelly_scaling_factor: float
    vol_scalar: float
    correlation_penalty_applied: bool
    confidence_penalty_applied: bool
    heat_check_passed: bool
    
    # Risk parameters for this position
    suggested_stop_distance_pct: float
    suggested_atr_stop: float
    max_loss_dollar: float


def compute_full_kelly(
    win_probability: float,
    expected_win_return: float,
    expected_loss_return: float
) -> float:
    """
    Compute the full Kelly Criterion fraction.
    
    Formula: f* = (p*b - q) / b
    Where:
      p = win probability
      q = 1 - p (loss probability)
      b = expected_win_return / expected_loss_return
          (the payoff ratio, how much you win vs how much you risk)
    """
    if win_probability <= 0.0 or expected_loss_return <= 0.0:
        return 0.0
    
    win_probability = min(0.99, max(0.01, win_probability))
    loss_probability = 1.0 - win_probability
    
    payoff_ratio = expected_win_return / expected_loss_return
    
    kelly = (win_probability * payoff_ratio - loss_probability) / payoff_ratio
    
    # Clamp to valid range
    kelly = max(0.0, min(1.0, kelly))
    
    logger.debug(
        f"Kelly calc: p={win_probability:.3f}, "
        f"b={payoff_ratio:.3f}, "
        f"q={loss_probability:.3f}, "
        f"f*={kelly:.4f}"
    )
    return kelly


def apply_fractional_kelly(
    full_kelly: float,
    vol_regime: VolRegime,
    is_high_confidence: bool
) -> tuple[float, float]:
    """
    Scale full Kelly down to safe fractional Kelly.
    """
    base_scale = KELLY_SCALING[vol_regime]
    
    confidence_multiplier = 1.0 if is_high_confidence else 0.5
    
    final_scale = base_scale * confidence_multiplier
    fractional = full_kelly * final_scale
    
    logger.debug(
        f"Fractional Kelly: full={full_kelly:.4f}, "
        f"regime_scale={base_scale:.2f}, "
        f"confidence_mult={confidence_multiplier:.1f}, "
        f"final={fractional:.4f}"
    )
    return fractional, final_scale


def apply_volatility_normalization(
    fractional_kelly: float,
    realized_vol_21d: float,
    portfolio_value: float,
    target_daily_vol: float = TARGET_DAILY_VOL_PER_POS
) -> tuple[float, float]:
    """
    Normalize position size to target equal risk contribution
    rather than equal dollar allocation.
    """
    if realized_vol_21d <= 0:
        logger.warning("Zero volatility detected, using 0.15 default")
        realized_vol_21d = 0.15
    
    daily_vol = realized_vol_21d / np.sqrt(252)
    vol_scalar = target_daily_vol / daily_vol
    
    # Cap vol scalar to prevent extreme adjustments
    vol_scalar = max(0.1, min(2.0, vol_scalar))
    
    vol_adjusted = fractional_kelly * vol_scalar
    
    logger.debug(
        f"Vol normalization: daily_vol={daily_vol:.4f}, "
        f"scalar={vol_scalar:.3f}, "
        f"adjusted={vol_adjusted:.4f}"
    )
    return vol_adjusted, vol_scalar


def apply_correlation_penalty(
    position_fraction: float,
    avg_corr_to_portfolio: float
) -> tuple[float, bool, str]:
    """
    Reduce or reject position based on correlation to
    existing portfolio holdings.
    """
    if avg_corr_to_portfolio >= CORR_SKIP_THRESHOLD:
        logger.info(
            f"Position rejected: correlation {avg_corr_to_portfolio:.2f} "
            f"exceeds skip threshold {CORR_SKIP_THRESHOLD}"
        )
        return 0.0, True, f"corr={avg_corr_to_portfolio:.2f} > {CORR_SKIP_THRESHOLD}"
    
    if avg_corr_to_portfolio >= CORR_REDUCE_THRESHOLD:
        adjusted = position_fraction * 0.60  # 40% reduction
        logger.debug(
            f"Position reduced 40%: correlation {avg_corr_to_portfolio:.2f}"
        )
        return adjusted, True, f"corr_penalty_40pct"
    
    return position_fraction, False, ""


def apply_portfolio_heat_check(
    position_fraction: float,
    current_deployed_pct: float,
    portfolio_value: float
) -> tuple[float, bool]:
    """
    Ensure total portfolio deployment never exceeds heat limit.
    """
    remaining_capacity = MAX_PORTFOLIO_HEAT - current_deployed_pct
    
    if remaining_capacity <= 0:
        logger.warning(
            f"Portfolio at max heat ({current_deployed_pct:.1%}). "
            f"Rejecting new position."
        )
        return 0.0, False
    
    if position_fraction > remaining_capacity:
        logger.info(
            f"Position trimmed from {position_fraction:.3f} to "
            f"{remaining_capacity:.3f} due to heat limit"
        )
        position_fraction = remaining_capacity
    
    # Check minimum viable position size
    if position_fraction < MIN_SINGLE_POSITION_PCT:
        logger.info(
            f"Position fraction {position_fraction:.4f} below "
            f"minimum {MIN_SINGLE_POSITION_PCT}. Rejecting."
        )
        return 0.0, False
    
    return position_fraction, True


def compute_position_size(sizing_input: SizingInput) -> SizingOutput:
    """
    MASTER POSITION SIZING FUNCTION
    
    Executes the complete 5-step Kelly sizing pipeline:
    """
    inp = sizing_input
    
    # STEP 1: Full Kelly
    full_kelly = compute_full_kelly(
        win_probability=inp.win_probability,
        expected_win_return=inp.expected_win_return,
        expected_loss_return=inp.expected_loss_return
    )
    
    # Reject immediately if no statistical edge
    if full_kelly <= 0.001:
        return SizingOutput(
            ticker=inp.ticker,
            approved=False,
            rejection_reason="kelly_zero_no_edge",
            dollar_amount=0.0,
            share_count=0,
            portfolio_pct=0.0,
            full_kelly_fraction=full_kelly,
            fractional_kelly=0.0,
            kelly_scaling_factor=0.0,
            vol_scalar=0.0,
            correlation_penalty_applied=False,
            confidence_penalty_applied=not inp.is_high_confidence,
            heat_check_passed=False,
            suggested_stop_distance_pct=0.0,
            suggested_atr_stop=0.0,
            max_loss_dollar=0.0
        )
    
    # STEP 2: Fractional Kelly
    frac_kelly, scale_factor = apply_fractional_kelly(
        full_kelly=full_kelly,
        vol_regime=inp.vol_regime,
        is_high_confidence=inp.is_high_confidence
    )
    
    # STEP 3: Volatility Normalization
    vol_adjusted, vol_scalar = apply_volatility_normalization(
        fractional_kelly=frac_kelly,
        realized_vol_21d=inp.realized_vol_21d,
        portfolio_value=inp.portfolio_value
    )
    
    # STEP 4: Correlation Penalty
    corr_adjusted, corr_penalty, corr_reason = apply_correlation_penalty(
        position_fraction=vol_adjusted,
        avg_corr_to_portfolio=inp.avg_corr_to_portfolio
    )
    
    # Reject if correlation is too high
    if corr_adjusted <= 0.0:
        return SizingOutput(
            ticker=inp.ticker,
            approved=False,
            rejection_reason=f"correlation_rejected_{corr_reason}",
            dollar_amount=0.0,
            share_count=0,
            portfolio_pct=0.0,
            full_kelly_fraction=full_kelly,
            fractional_kelly=frac_kelly,
            kelly_scaling_factor=scale_factor,
            vol_scalar=vol_scalar,
            correlation_penalty_applied=True,
            confidence_penalty_applied=not inp.is_high_confidence,
            heat_check_passed=False,
            suggested_stop_distance_pct=0.0,
            suggested_atr_stop=0.0,
            max_loss_dollar=0.0
        )
    
    # STEP 5: Portfolio Heat Check
    heat_adjusted, heat_passed = apply_portfolio_heat_check(
        position_fraction=corr_adjusted,
        current_deployed_pct=inp.current_deployed_pct,
        portfolio_value=inp.portfolio_value
    )
    
    if not heat_passed or heat_adjusted <= 0.0:
        return SizingOutput(
            ticker=inp.ticker,
            approved=False,
            rejection_reason="portfolio_heat_limit_reached",
            dollar_amount=0.0,
            share_count=0,
            portfolio_pct=0.0,
            full_kelly_fraction=full_kelly,
            fractional_kelly=frac_kelly,
            kelly_scaling_factor=scale_factor,
            vol_scalar=vol_scalar,
            correlation_penalty_applied=corr_penalty,
            confidence_penalty_applied=not inp.is_high_confidence,
            heat_check_passed=False,
            suggested_stop_distance_pct=0.0,
            suggested_atr_stop=0.0,
            max_loss_dollar=0.0
        )
    
    # STEP 6: Hard Caps
    final_fraction = max(
        MIN_SINGLE_POSITION_PCT,
        min(MAX_SINGLE_POSITION_PCT, heat_adjusted)
    )
    
    # STEP 7: Convert to dollars and shares
    dollar_amount = final_fraction * inp.portfolio_value
    share_count = max(1, int(dollar_amount / (inp.current_price + 1e-9)))
    
    # Compute suggested stop parameters
    daily_vol = inp.realized_vol_21d / np.sqrt(252)
    stop_distance_pct = 2.5 * daily_vol  # 2.5 sigma stop
    atr_stop_price = inp.current_price * (1 - stop_distance_pct)
    max_loss = dollar_amount * stop_distance_pct
    
    logger.info(
        f"Position approved: {inp.ticker} | "
        f"${dollar_amount:,.0f} ({final_fraction:.2%}) | "
        f"Kelly: {full_kelly:.3f} → {final_fraction:.4f} | "
        f"Stop: {stop_distance_pct:.2%}"
    )
    
    return SizingOutput(
        ticker=inp.ticker,
        approved=True,
        rejection_reason="",
        dollar_amount=dollar_amount,
        share_count=share_count,
        portfolio_pct=final_fraction,
        full_kelly_fraction=full_kelly,
        fractional_kelly=frac_kelly,
        kelly_scaling_factor=scale_factor,
        vol_scalar=vol_scalar,
        correlation_penalty_applied=corr_penalty,
        confidence_penalty_applied=not inp.is_high_confidence,
        heat_check_passed=True,
        suggested_stop_distance_pct=stop_distance_pct,
        suggested_atr_stop=atr_stop_price,
        max_loss_dollar=max_loss
    )


def compute_win_loss_stats(
    historical_returns: pd.Series,
    lookback: int = 63
) -> tuple[float, float, float]:
    """
    Compute win probability and win/loss return statistics
    from historical trade returns for Kelly inputs.
    """
    recent = historical_returns.tail(lookback).dropna()
    
    if len(recent) < 10:
        logger.warning(
            f"Insufficient history ({len(recent)} obs). "
            f"Using conservative defaults."
        )
        return 0.50, 0.015, 0.010
    
    wins  = recent[recent > 0]
    losses = recent[recent < 0]
    
    win_prob = len(wins) / len(recent)
    avg_win  = wins.mean() if len(wins) > 0 else 0.010
    avg_loss = abs(losses.mean()) if len(losses) > 0 else 0.010
    
    # Sanity bounds
    win_prob = max(0.30, min(0.75, win_prob))
    avg_win  = max(0.005, min(0.10, avg_win))
    avg_loss = max(0.005, min(0.10, avg_loss))
    
    return win_prob, avg_win, avg_loss
