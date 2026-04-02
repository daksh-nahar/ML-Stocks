import numpy as np
import pandas as pd
import logging
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from scipy import stats
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

ATTRIBUTION_OUTPUT_DIR = Path("backtest_results/attribution/")

@dataclass
class SignalAttributionResult:
    """
    Performance attribution broken down by signal type.
    Answers: which signals generate alpha and which destroy it?
    """
    signal_type: str
    n_trades: int
    win_rate: float
    avg_gross_return: float
    avg_net_return: float
    total_net_pnl: float
    sharpe_ratio: float
    avg_holding_days: float
    avg_cost_bps: float
    profit_factor: float

    # Statistical significance
    t_statistic: float
    p_value: float
    is_significant: bool        # p_value < 0.05
    signal_has_edge: bool       # significant AND positive return

    # Regime breakdown within signal
    regime_performance: dict    # {regime: avg_return}


@dataclass
class RegimeAttributionResult:
    """
    Performance attribution broken down by market regime.
    Answers: when does this strategy work and when does it fail?
    """
    regime: str
    n_trades: int
    win_rate: float
    avg_net_return: float
    sharpe_ratio: float
    total_pnl: float
    pct_of_all_trades: float

    # Regime-specific stats
    avg_holding_days: float
    best_trade_return: float
    worst_trade_return: float

    # Recommendation
    recommendation: str    # 'trade_normally', 'reduce_size', 'avoid'


@dataclass
class HoldingPeriodAttributionResult:
    """
    Performance attribution broken down by holding period.
    Answers: what is the optimal holding period for this strategy?
    """
    bucket_label: str          # '1-3d', '4-7d', '8-14d', '15-21d', '21d+'
    min_days: int
    max_days: int
    n_trades: int
    win_rate: float
    avg_net_return: float
    annualized_return: float    # avg_net_return * (252 / avg_hold_days)
    sharpe_ratio: float
    profit_factor: float


@dataclass
class FullAttributionReport:
    """
    Complete performance attribution combining all dimensions.
    """
    # Signal attribution
    by_signal_type: dict[str, SignalAttributionResult]
    best_signal: str
    worst_signal: str
    signals_to_eliminate: list[str]  # negative edge, significant

    # Regime attribution
    by_regime: dict[str, RegimeAttributionResult]
    best_regime: str
    worst_regime: str
    regimes_to_avoid: list[str]

    # Holding period attribution
    by_holding_period: dict[str, HoldingPeriodAttributionResult]
    optimal_holding_days: int

    # Aggregate metrics
    total_trades: int
    overall_win_rate: float
    gross_return_total: float
    net_return_total: float
    cost_drag_total_pct: float

    # Recommendations (auto-generated natural language)
    recommendations: list[str]

    # Generated date
    report_date: str


def compute_signal_attribution(
    trades: list,
    min_trades_per_signal: int = 10
) -> dict[str, SignalAttributionResult]:
    """
    Compute performance attribution by signal type.
    """
    if not trades:
        return {}

    signal_types = set(getattr(t, 'signal_type', 'unknown') for t in trades)
    results = {}

    for sig_type in signal_types:
        sig_trades = [t for t in trades if getattr(t, 'signal_type', 'unknown') == sig_type]
        if len(sig_trades) < min_trades_per_signal:
            continue

        returns = [t.net_return_pct for t in sig_trades]
        win_rate = np.mean([1 if r > 0 else 0 for r in returns])
        avg_gross = np.mean([getattr(t, 'gross_return_pct', t.net_return_pct) for t in sig_trades])
        avg_net = np.mean(returns)
        total_pnl = sum(t.net_pnl for t in sig_trades)
        wins_pnl = sum(t.net_pnl for t in sig_trades if t.net_pnl > 0)
        loss_pnl = sum(t.net_pnl for t in sig_trades if t.net_pnl <= 0)
        profit_factor = float(wins_pnl / abs(loss_pnl)) if loss_pnl != 0 else float('inf')
        
        avg_hold = np.mean([t.holding_days for t in sig_trades])
        avg_cost = np.mean([getattr(t, 'total_cost_bps', 0) for t in sig_trades])
        
        ret_std = np.std(returns) if len(returns) > 1 else 0
        if ret_std > 0 and avg_hold > 0:
            sharpe = (avg_net / ret_std) * np.sqrt(252 / avg_hold)
        else:
            sharpe = 0.0

        if len(returns) > 1:
            t_stat, p_val = stats.ttest_1samp(returns, popmean=0)
        else:
            t_stat, p_val = 0.0, 1.0

        is_sig = bool(p_val < 0.05)
        has_edge = bool(is_sig and avg_net > 0)

        regimes = set(getattr(t, 'regime_at_entry', 'unknown') for t in sig_trades)
        regime_perf = {}
        for r in regimes:
            r_rets = [t.net_return_pct for t in sig_trades if getattr(t, 'regime_at_entry', 'unknown') == r]
            regime_perf[r] = float(np.mean(r_rets)) if r_rets else 0.0

        results[sig_type] = SignalAttributionResult(
            signal_type=sig_type,
            n_trades=len(sig_trades),
            win_rate=float(win_rate),
            avg_gross_return=float(avg_gross),
            avg_net_return=float(avg_net),
            total_net_pnl=float(total_pnl),
            sharpe_ratio=float(sharpe),
            avg_holding_days=float(avg_hold),
            avg_cost_bps=float(avg_cost),
            profit_factor=profit_factor,
            t_statistic=float(t_stat),
            p_value=float(p_val),
            is_significant=is_sig,
            signal_has_edge=has_edge,
            regime_performance=regime_perf
        )

    # Logging table
    logger.info(f"{'Signal Type':<15} | {'N':<4} | {'WR%':<5} | {'Avg Net':<8} | {'Sharpe':<6} | Edge?")
    for s_type, res in results.items():
        edge_str = "YES" if res.signal_has_edge else ("NO (neg)" if res.avg_net_return < 0 else "NO")
        logger.info(f"{s_type:<15} | {res.n_trades:<4} | {res.win_rate*100:4.1f}% | {res.avg_net_return*100:+7.2f}% | {res.sharpe_ratio:6.2f} | {edge_str}")

    return results

def identify_signals_to_eliminate(
    signal_attribution: dict[str, SignalAttributionResult]
) -> list[str]:
    eliminate = []
    for sig_type, res in signal_attribution.items():
        if res.avg_net_return < 0 and res.is_significant:
            eliminate.append(sig_type)
        elif res.avg_net_return > 0 and not res.is_significant and res.n_trades >= 30:
            eliminate.append(sig_type)
        elif res.avg_cost_bps > (res.avg_net_return * 100 * 0.5 * 100): # net_return * 10000 / 2
            eliminate.append(sig_type)
    return eliminate

def compute_regime_attribution(
    trades: list,
    min_trades_per_regime: int = 5
) -> dict[str, RegimeAttributionResult]:
    if not trades:
        return {}

    regimes = set(getattr(t, 'regime_at_entry', 'unknown') for t in trades)
    results = {}
    total_trades_count = len(trades)

    logger.info(f"{'Regime':<15} | {'N':<4} | {'WR%':<5} | {'Avg Net':<8} | {'Sharpe':<6} | Recommendation")

    for regime in regimes:
        reg_trades = [t for t in trades if getattr(t, 'regime_at_entry', 'unknown') == regime]
        n_trades = len(reg_trades)
        if n_trades < min_trades_per_regime:
            continue

        returns = [t.net_return_pct for t in reg_trades]
        win_rate = np.mean([1 if r > 0 else 0 for r in returns])
        avg_net = np.mean(returns)
        total_pnl = sum(t.net_pnl for t in reg_trades)
        avg_hold = np.mean([t.holding_days for t in reg_trades])
        
        ret_std = np.std(returns) if n_trades > 1 else 0
        if ret_std > 0 and avg_hold > 0:
            sharpe = (avg_net / ret_std) * np.sqrt(252 / avg_hold)
        else:
            sharpe = 0.0

        if sharpe > 1.0 and win_rate > 0.55:
            rec = 'trade_normally'
        elif sharpe > 0.5 and win_rate > 0.45:
            rec = 'trade_reduced_size'
        elif sharpe < 0 or win_rate < 0.40:
            rec = 'avoid'
        else:
            rec = 'trade_cautiously'

        results[regime] = RegimeAttributionResult(
            regime=regime,
            n_trades=n_trades,
            win_rate=float(win_rate),
            avg_net_return=float(avg_net),
            sharpe_ratio=float(sharpe),
            total_pnl=float(total_pnl),
            pct_of_all_trades=float(n_trades / total_trades_count),
            avg_holding_days=float(avg_hold),
            best_trade_return=float(max(returns)),
            worst_trade_return=float(min(returns)),
            recommendation=rec
        )
        
        logger.info(f"{regime:<15} | {n_trades:<4} | {win_rate*100:4.1f}% | {avg_net*100:+7.2f}% | {sharpe:6.2f} | {rec}")

    return results

def compute_regime_transition_analysis(
    trades: list,
    daily_snapshots: list
) -> dict:
    if not trades or not daily_snapshots:
        return {}

    transition_dates = set()
    for i in range(1, len(daily_snapshots)):
        prev = getattr(daily_snapshots[i-1], 'vol_regime', None)
        curr = getattr(daily_snapshots[i], 'vol_regime', None)
        if prev is not None and curr is not None and prev != curr:
            transition_dates.add(pd.to_datetime(daily_snapshots[i].date))

    trans_trades = []
    non_trans_trades = []
    
    for t in trades:
        entry_date = pd.to_datetime(t.entry_date)
        is_trans = False
        for td in transition_dates:
            if abs((entry_date - td).days) <= 5:
                is_trans = True
                break
        if is_trans:
            trans_trades.append(t)
        else:
            non_trans_trades.append(t)

    def get_stats(tr_list):
        if not tr_list: return 0.0, 0.0, 0.0
        rets = [x.net_return_pct for x in tr_list]
        wr = np.mean([1 if r > 0 else 0 for r in rets])
        ar = np.mean(rets)
        std = np.std(rets) if len(rets) > 1 else 0
        ah = np.mean([x.holding_days for x in tr_list])
        sh = (ar / std) * np.sqrt(252 / ah) if std > 0 and ah > 0 else 0
        return float(wr), float(ar), float(sh)

    t_wr, t_ar, t_sh = get_stats(trans_trades)
    nt_wr, nt_ar, nt_sh = get_stats(non_trans_trades)

    risk_score = (nt_sh - t_sh) / nt_sh if nt_sh > 0 else 0.0
    rec = "add regime transition filter" if risk_score > 0.50 else "no filter needed"

    return {
        'n_transition_trades': len(trans_trades),
        'transition_win_rate': t_wr,
        'transition_avg_return': t_ar,
        'non_transition_win_rate': nt_wr,
        'non_transition_avg_return': nt_ar,
        'transition_risk_score': float(risk_score),
        'recommendation': rec
    }

def compute_holding_period_attribution(
    trades: list
) -> dict[str, HoldingPeriodAttributionResult]:
    buckets = {
        '1-3d': (1, 3),
        '4-7d': (4, 7),
        '8-14d': (8, 14),
        '15-21d': (15, 21),
        '21d+': (22, 9999)
    }
    
    results = {}
    logger.info(f"{'Bucket':<8} | {'N':<4} | {'WR%':<5} | {'Avg Net':<8} | {'Ann. Ret':<8} | Sharpe")

    for label, (b_min, b_max) in buckets.items():
        b_trades = [t for t in trades if b_min <= t.holding_days <= b_max]
        if not b_trades: continue
        
        returns = [t.net_return_pct for t in b_trades]
        win_rate = np.mean([1 if r > 0 else 0 for r in returns])
        avg_net = np.mean(returns)
        avg_hold = np.mean([t.holding_days for t in b_trades])
        
        wins_pnl = sum(t.net_pnl for t in b_trades if t.net_pnl > 0)
        loss_pnl = sum(t.net_pnl for t in b_trades if t.net_pnl <= 0)
        profit_factor = float(wins_pnl / abs(loss_pnl)) if loss_pnl != 0 else float('inf')

        ret_std = np.std(returns) if len(returns) > 1 else 0
        sharpe = (avg_net / ret_std) * np.sqrt(252 / avg_hold) if ret_std > 0 and avg_hold > 0 else 0.0
        
        ann_ret = (1 + avg_net) ** (252 / avg_hold) - 1 if avg_hold > 0 else 0.0

        results[label] = HoldingPeriodAttributionResult(
            bucket_label=label,
            min_days=b_min,
            max_days=b_max,
            n_trades=len(b_trades),
            win_rate=float(win_rate),
            avg_net_return=float(avg_net),
            annualized_return=float(ann_ret),
            sharpe_ratio=float(sharpe),
            profit_factor=profit_factor
        )
        logger.info(f"{label:<8} | {len(b_trades):<4} | {win_rate*100:4.1f}% | {avg_net*100:+7.2f}% | {ann_ret*100:+7.1f}% | {sharpe:6.2f}")

    return results

def compute_signal_decay_analysis(
    trades: list
) -> dict:
    if not trades: return {}
    
    max_days = min(21, max((int(t.holding_days) for t in trades), default=21))
    alpha_curve = []
    
    for k in range(1, max_days + 1):
        # Approximate return at day k by scaling if actual daily track not available
        # Ideally we have daily MTM per trade, but we will use average daily return * k
        rets_at_k = [ (t.net_return_pct / t.holding_days) * k for t in trades if t.holding_days >= k ]
        if rets_at_k:
            alpha_curve.append(float(np.mean(rets_at_k)))
        else:
            alpha_curve.append(0.0)

    if not alpha_curve:
        return {}

    peak_val = max(alpha_curve)
    peak_day = alpha_curve.index(peak_val) + 1
    
    hl_day = max_days
    for i in range(peak_day, len(alpha_curve)):
        if alpha_curve[i] < 0.5 * peak_val:
            hl_day = i + 1
            break

    urgency = 'patient'
    if hl_day < 5: urgency = 'same_day'
    elif hl_day < 10: urgency = 'next_day'
    
    return {
        'alpha_curve': alpha_curve,
        'alpha_halflife_days': hl_day,
        'peak_alpha_day': peak_day,
        'alpha_decay_rate': float(np.log(2) / hl_day) if hl_day > 0 else 0.0,
        'execution_urgency': urgency,
        'recommendation': f"Execute {urgency} since alpha half-life is {hl_day} days"
    }

def compute_mae_mfe_analysis(trades: list) -> dict:
    if not trades: return {}
    
    mae_array = [getattr(t, 'max_adverse_excursion', 0.0) for t in trades]
    mfe_array = [getattr(t, 'max_favorable_excursion', 0.0) for t in trades]
    
    winning_mae = [mae for t, mae in zip(trades, mae_array) if t.net_pnl > 0]
    losing_mae = [mae for t, mae in zip(trades, mae_array) if t.net_pnl <= 0]
    
    if not winning_mae: winning_mae = [0.0]
    if not losing_mae: losing_mae = [0.0]

    opt_stop = np.percentile(winning_mae, 90)
    opt_target = np.percentile(mfe_array, 75)
    
    effs = []
    for t, mfe in zip(trades, mfe_array):
        if mfe > 0:
            effs.append(t.net_return_pct / mfe)
        else:
            effs.append(0.0)
            
    return {
        'mae_percentiles': {p: float(np.percentile(mae_array, p)) for p in [10, 25, 50, 75, 90, 95]},
        'mfe_percentiles': {p: float(np.percentile(mfe_array, p)) for p in [10, 25, 50, 75, 90, 95]},
        'winning_mae_95th': float(np.percentile(winning_mae, 95)),
        'losing_mae_median': float(np.percentile(losing_mae, 50)),
        'optimal_stop_pct': float(opt_stop),
        'optimal_target_pct': float(opt_target),
        'avg_trade_efficiency': float(np.mean(effs)),
        'mae_mfe_correlation': float(np.corrcoef(mae_array, mfe_array)[0, 1]) if len(mae_array) > 1 else 0.0,
        'recommendation_stop': f"Set stop loss at {opt_stop*100:.1f}%",
        'recommendation_target': f"Set profit target at {opt_target*100:.1f}%"
    }

def run_full_attribution(
    trades: list,
    daily_snapshots: list,
    daily_returns: pd.Series,
    output_dir: str = "backtest_results/attribution/"
) -> FullAttributionReport:
    """MASTER ATTRIBUTION FUNCTION."""
    ATTRIBUTION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    sig_attr = compute_signal_attribution(trades)
    to_elim = identify_signals_to_eliminate(sig_attr)
    reg_attr = compute_regime_attribution(trades)
    hp_attr = compute_holding_period_attribution(trades)
    decay = compute_signal_decay_analysis(trades)
    mae_mfe = compute_mae_mfe_analysis(trades)
    
    recs = []
    if to_elim:
        recs.append(f"ELIMINATE signals: {to_elim}. These have statistically negative edge.")
    for reg, res in reg_attr.items():
        if res.recommendation == 'avoid':
            recs.append(f"AVOID trading in '{reg}' regime. Win rate: {res.win_rate:.1%}, Avg return: {res.avg_net_return:.2%}")
            
    opt_hp = 0
    best_hp = ""
    max_ann = -999
    for label, res in hp_attr.items():
        if res.annualized_return > max_ann and res.sharpe_ratio > 0.5:
            max_ann = res.annualized_return
            opt_hp = int(np.mean([res.min_days, min(252, res.max_days)]))
            best_hp = label
            
    if opt_hp > 0:
        recs.append(f"OPTIMAL holding period: {opt_hp} days ({best_hp}). Consider tightening exits after {opt_hp} days.")
        
    if decay.get('alpha_halflife_days', 999) < 5:
        recs.append("URGENT: Alpha decays within 5 days. Prioritize same-day or next-morning execution.")
        
    gross_total = sum(getattr(t, 'gross_return_pct', t.net_return_pct) for t in trades)
    net_total = sum(t.net_return_pct for t in trades)
    cost_drag = gross_total - net_total if gross_total > net_total else 0.0
    
    best_sig = max(sig_attr.keys(), key=lambda k: sig_attr[k].sharpe_ratio) if sig_attr else ""
    worst_sig = min(sig_attr.keys(), key=lambda k: sig_attr[k].sharpe_ratio) if sig_attr else ""
    best_reg = max(reg_attr.keys(), key=lambda k: reg_attr[k].sharpe_ratio) if reg_attr else ""
    worst_reg = min(reg_attr.keys(), key=lambda k: reg_attr[k].sharpe_ratio) if reg_attr else ""
    avoid_regs = [k for k, v in reg_attr.items() if v.recommendation == 'avoid']

    report = FullAttributionReport(
        by_signal_type=sig_attr,
        best_signal=best_sig,
        worst_signal=worst_sig,
        signals_to_eliminate=to_elim,
        by_regime=reg_attr,
        best_regime=best_reg,
        worst_regime=worst_reg,
        regimes_to_avoid=avoid_regs,
        by_holding_period=hp_attr,
        optimal_holding_days=opt_hp,
        total_trades=len(trades),
        overall_win_rate=float(np.mean([1 if t.net_pnl > 0 else 0 for t in trades])) if trades else 0.0,
        gross_return_total=float(gross_total),
        net_return_total=float(net_total),
        cost_drag_total_pct=float(cost_drag),
        recommendations=recs,
        report_date=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    )
    
    # Save JSON
    out_file = ATTRIBUTION_OUTPUT_DIR / f"attribution_{pd.Timestamp.now().strftime('%Y%m%d')}.json"
    
    class DataclassEncoder(json.JSONEncoder):
        def default(self, o):
            if hasattr(o, '__dict__'): return o.__dict__
            return super().default(o)
            
    with open(out_file, 'w') as f:
        json.dump(report, f, indent=2, cls=DataclassEncoder)
        
    return report
