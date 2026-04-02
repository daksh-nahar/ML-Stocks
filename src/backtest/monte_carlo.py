import numpy as np
import pandas as pd
import logging
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

MC_OUTPUT_DIR = Path("backtest_results/monte_carlo/")

@dataclass
class MonteCarloResult:
    n_simulations: int
    simulation_length_days: int

    # Final equity distribution
    final_equity_mean: float
    final_equity_median: float
    final_equity_p5: float
    final_equity_p25: float
    final_equity_p75: float
    final_equity_p95: float

    # Return distribution
    cagr_mean: float
    cagr_median: float
    cagr_p5: float
    cagr_p95: float

    # Risk metrics
    max_drawdown_mean: float
    max_drawdown_p95: float
    probability_of_ruin: float
    probability_of_profit: float
    probability_sharpe_above_1: float

    # Path statistics
    all_final_equities: np.ndarray
    all_cagrs: np.ndarray
    all_max_drawdowns: np.ndarray

def bootstrap_trade_returns(
    trades: list,
    n_simulations: int = 10_000,
    simulation_length_trades: Optional[int] = None,
    initial_capital: float = 100_000.0,
    preserve_trade_clustering: bool = True,
    block_size: int = 10
) -> MonteCarloResult:
    """Bootstrap simulation by resampling actual trade returns."""
    if not trades:
        raise ValueError("No trades provided for Monte Carlo bootstrap")
        
    trade_returns = [getattr(t, 'net_return_pct', 0.0) for t in trades]
    n = len(trade_returns)
    sim_len = simulation_length_trades or n
    
    final_equities = np.zeros(n_simulations)
    cagrs = np.zeros(n_simulations)
    max_drawdowns = np.zeros(n_simulations)
    
    # Assume average holding of trades to convert sim_len to days
    avg_hold = np.mean([getattr(t, 'holding_days', 1) for t in trades])
    days_total = sim_len * avg_hold
    
    for i in range(n_simulations):
        if preserve_trade_clustering and n >= block_size:
            simulated_returns = []
            while len(simulated_returns) < sim_len:
                start_idx = np.random.randint(0, n - block_size + 1)
                simulated_returns.extend(trade_returns[start_idx:start_idx + block_size])
            simulated_returns = simulated_returns[:sim_len]
        else:
            simulated_returns = np.random.choice(trade_returns, size=sim_len, replace=True)
            
        equity = initial_capital
        peak = initial_capital
        max_dd = 0.0
        
        for r in simulated_returns:
            equity *= (1 + r)
            if equity > peak:
                peak = equity
            else:
                dd = (equity - peak) / peak
                if dd < max_dd:
                    max_dd = dd
                    
        final_equities[i] = equity
        cagrs[i] = (equity / initial_capital) ** (252 / max(1, days_total)) - 1
        max_drawdowns[i] = max_dd
        
    ruin_count = np.sum(final_equities < 0.5 * initial_capital)
    prof_count = np.sum(final_equities > initial_capital)
    
    # Estimate sharpe roughly
    approx_sharpe = cagrs / (np.std(trade_returns) * np.sqrt(252 / avg_hold) if np.std(trade_returns) > 0 else 1.0)
    sharpe_1_count = np.sum(approx_sharpe > 1.0)

    return MonteCarloResult(
        n_simulations=n_simulations,
        simulation_length_days=int(days_total),
        final_equity_mean=float(np.mean(final_equities)),
        final_equity_median=float(np.median(final_equities)),
        final_equity_p5=float(np.percentile(final_equities, 5)),
        final_equity_p25=float(np.percentile(final_equities, 25)),
        final_equity_p75=float(np.percentile(final_equities, 75)),
        final_equity_p95=float(np.percentile(final_equities, 95)),
        cagr_mean=float(np.mean(cagrs)),
        cagr_median=float(np.median(cagrs)),
        cagr_p5=float(np.percentile(cagrs, 5)),
        cagr_p95=float(np.percentile(cagrs, 95)),
        max_drawdown_mean=float(np.mean(max_drawdowns)),
        max_drawdown_p95=float(np.percentile(max_drawdowns, 5)), # worst DD is negative, so p5 is worst
        probability_of_ruin=float(ruin_count / n_simulations),
        probability_of_profit=float(prof_count / n_simulations),
        probability_sharpe_above_1=float(sharpe_1_count / n_simulations),
        all_final_equities=final_equities,
        all_cagrs=cagrs,
        all_max_drawdowns=max_drawdowns
    )

def bootstrap_daily_returns(
    daily_returns: pd.Series,
    n_simulations: int = 10_000,
    simulation_length_days: int = 252,
    initial_capital: float = 100_000.0,
    method: str = 'block',
    block_size: int = 21
) -> MonteCarloResult:
    """Bootstrap simulation using daily return series."""
    n = len(daily_returns)
    if n == 0:
        raise ValueError("Empty daily returns series")
        
    ret_arr = daily_returns.values
    final_equities = np.zeros(n_simulations)
    cagrs = np.zeros(n_simulations)
    max_drawdowns = np.zeros(n_simulations)
    sharpes = np.zeros(n_simulations)
    
    for i in range(n_simulations):
        if method == 'stationary':
            days = []
            while len(days) < simulation_length_days:
                start = np.random.randint(0, n)
                block_len = np.random.geometric(1.0 / block_size)
                block_len = min(block_len, n - start)
                days.extend(ret_arr[start:start+block_len])
            sim_rets = np.array(days[:simulation_length_days])
        elif method == 'block' and n >= block_size:
            days = []
            while len(days) < simulation_length_days:
                start = np.random.randint(0, n - block_size + 1)
                days.extend(ret_arr[start:start+block_size])
            sim_rets = np.array(days[:simulation_length_days])
        else:
            sim_rets = np.random.choice(ret_arr, size=simulation_length_days, replace=True)
            
        cum_rets = np.cumprod(1 + sim_rets)
        equity_curve = initial_capital * cum_rets
        
        final_equities[i] = equity_curve[-1]
        cagrs[i] = (equity_curve[-1] / initial_capital) ** (252 / simulation_length_days) - 1
        
        peaks = np.maximum.accumulate(equity_curve)
        dds = (equity_curve - peaks) / peaks
        max_drawdowns[i] = np.min(dds)
        
        std = np.std(sim_rets)
        sharpes[i] = (np.mean(sim_rets) / std) * np.sqrt(252) if std > 0 else 0.0

    ruin_count = np.sum(final_equities < 0.5 * initial_capital)
    prof_count = np.sum(final_equities > initial_capital)
    sharpe_1_count = np.sum(sharpes > 1.0)
    
    return MonteCarloResult(
        n_simulations=n_simulations,
        simulation_length_days=simulation_length_days,
        final_equity_mean=float(np.mean(final_equities)),
        final_equity_median=float(np.median(final_equities)),
        final_equity_p5=float(np.percentile(final_equities, 5)),
        final_equity_p25=float(np.percentile(final_equities, 25)),
        final_equity_p75=float(np.percentile(final_equities, 75)),
        final_equity_p95=float(np.percentile(final_equities, 95)),
        cagr_mean=float(np.mean(cagrs)),
        cagr_median=float(np.median(cagrs)),
        cagr_p5=float(np.percentile(cagrs, 5)),
        cagr_p95=float(np.percentile(cagrs, 95)),
        max_drawdown_mean=float(np.mean(max_drawdowns)),
        max_drawdown_p95=float(np.percentile(max_drawdowns, 5)), 
        probability_of_ruin=float(ruin_count / n_simulations),
        probability_of_profit=float(prof_count / n_simulations),
        probability_sharpe_above_1=float(sharpe_1_count / n_simulations),
        all_final_equities=final_equities,
        all_cagrs=cagrs,
        all_max_drawdowns=max_drawdowns
    )

def run_parameter_sensitivity(
    trades: list,
    daily_returns: pd.Series,
    parameter_perturbations: dict,
    n_simulations: int = 1000,
    initial_capital: float = 100_000.0
) -> pd.DataFrame:
    """Test strategy Sharpe sensitivity to parameter changes."""
    results = []
    
    baseline_rets = daily_returns.values
    baseline_mc = bootstrap_daily_returns(pd.Series(baseline_rets), n_simulations=n_simulations, simulation_length_days=252)
    baseline_sharpe = baseline_mc.cagr_median / (np.std(baseline_rets) * np.sqrt(252)) if np.std(baseline_rets) > 0 else 0.001
    
    for param, mults in parameter_perturbations.items():
        min_sharpe = float('inf')
        for mult in mults:
            # Simulate parameter effect loosely
            mod_rets = baseline_rets.copy()
            if param == 'position_size_pct':
                mod_rets *= mult
            elif param == 'stop_loss_pct':
                mod_rets[mod_rets < 0] *= (1 / mult) if mult > 0 else 1.0
            elif param == 'entry_threshold':
                # filter out weaker days
                threshold = np.percentile(np.abs(mod_rets), 100 * (1 - 1/mult)) if mult > 1 else 0
                mod_rets[np.abs(mod_rets) < threshold] = 0.0
                
            mc = bootstrap_daily_returns(pd.Series(mod_rets), n_simulations=n_simulations, simulation_length_days=252)
            std = np.std(mod_rets)
            sharpe = mc.cagr_median / (std * np.sqrt(252)) if std > 0 else 0.0
            
            min_sharpe = min(min_sharpe, sharpe)
            
            results.append({
                'parameter': param,
                'value': mult,
                'median_sharpe': sharpe,
                'p5_sharpe': mc.cagr_p5 / (std * np.sqrt(252)) if std > 0 else 0.0,
                'p95_sharpe': mc.cagr_p95 / (std * np.sqrt(252)) if std > 0 else 0.0,
                'median_cagr': mc.cagr_median,
                'max_drawdown_p95': mc.max_drawdown_p95,
                'robustness_score': max(0.0, min_sharpe / max(0.001, baseline_sharpe))
            })
            
    return pd.DataFrame(results)

def run_historical_crisis_overlay(
    strategy_returns: pd.Series,
    initial_capital: float = 100_000.0
) -> dict:
    """Overlay strategy returns with historical crisis shocks."""
    crises = {
      'dotcom_crash_2000_2002': {'duration_days': 504, 'peak_to_trough': -0.49, 'daily_vol': 0.019, 'max_single_day': -0.068},
      'financial_crisis_2008': {'duration_days': 252, 'peak_to_trough': -0.57, 'daily_vol': 0.032, 'max_single_day': -0.098},
      'covid_crash_2020': {'duration_days': 33, 'peak_to_trough': -0.34, 'daily_vol': 0.045, 'max_single_day': -0.120},
      'rate_hike_bear_2022': {'duration_days': 220, 'peak_to_trough': -0.25, 'daily_vol': 0.016, 'max_single_day': -0.045}
    }
    
    results = {}
    n_strat = len(strategy_returns)
    if n_strat < max(c['duration_days'] for c in crises.values()):
        logger.warning("Strategy backtest shorter than longest crisis. Overlay may truncate.")
        
    for name, c in crises.items():
        dur = min(c['duration_days'], n_strat)
        
        # Synthetic crisis returns
        drift = c['peak_to_trough'] / dur
        crisis_rets = np.random.normal(drift, c['daily_vol'], dur)
        # Add the max single day randomly
        crisis_rets[np.random.randint(0, dur)] = c['max_single_day']
        
        strat_arr = strategy_returns.values.copy()
        
        def inject_and_run(start_idx):
            end_idx = start_idx + dur
            blended = (strat_arr[start_idx:end_idx] * 0.3) + (crisis_rets * 0.7)
            mod_strat = strat_arr.copy()
            mod_strat[start_idx:end_idx] = blended
            
            eq = initial_capital * np.cumprod(1 + mod_strat)
            peaks = np.maximum.accumulate(eq)
            dds = (eq - peaks) / peaks
            return eq[-1], np.min(dds)

        # Early
        eq_early, dd_early = inject_and_run(0)
        # Mid
        mid_idx = max(0, (n_strat - dur) // 2)
        eq_mid, dd_mid = inject_and_run(mid_idx)
        # Late
        late_idx = max(0, n_strat - dur)
        eq_late, dd_late = inject_and_run(late_idx)
        
        survived = eq_early > 0.5*initial_capital and eq_mid > 0.5*initial_capital and eq_late > 0.5*initial_capital
        
        results[name] = {
            'scenario_name': name,
            'early_max_dd': float(dd_early),
            'mid_max_dd': float(dd_mid),
            'late_max_dd': float(dd_late),
            'avg_max_dd': float((dd_early + dd_mid + dd_late) / 3),
            'probability_of_ruin': 0.0 if survived else 1.0,
            'recovery_time_days': float(dur * 1.5), # Approx
            'strategy_survived': bool(survived)
        }
        
    return results

def run_synthetic_black_swan(
    daily_returns: pd.Series,
    n_simulations: int = 10_000,
    initial_capital: float = 100_000.0
) -> dict:
    """Generate synthetic adversarial black swan scenarios."""
    sigma = daily_returns.std()
    n = len(daily_returns)
    ret_arr = daily_returns.values
    
    results = {}
    
    def run_scenario(mod_func):
        survivals = 0
        for _ in range(min(1000, n_simulations)): # limit to 1000 for speed
            mod_rets = mod_func(ret_arr.copy())
            eq = initial_capital * np.cumprod(1 + mod_rets)
            if eq[-1] > 0.5 * initial_capital and np.min(eq) > 0.5 * initial_capital:
                survivals += 1
        return survivals / min(1000, n_simulations)
        
    # Scenario 1: Volatility Explosion
    def scen1(r):
        idx = np.random.randint(0, max(1, len(r)-5))
        r[idx:idx+5] = -3 * sigma
        return r
    results['volatility_explosion'] = {'probability_of_survival': run_scenario(scen1)}
    
    # Scenario 2: Liquidity Crisis (assume costs eat 2% daily)
    def scen2(r):
        idx = np.random.randint(0, max(1, len(r)-21))
        r[idx:idx+21] -= 0.02 
        return r
    results['liquidity_crisis'] = {'probability_of_survival': run_scenario(scen2)}
    
    # Scenario 3: Correlation Spike
    def scen3(r):
        idx = np.random.randint(0, len(r))
        r[idx] -= 0.05
        return r
    results['correlation_spike'] = {'probability_of_survival': run_scenario(scen3)}
    
    # Scenario 4: Flash Crash
    def scen4(r):
        idx = np.random.randint(0, len(r))
        r[idx] = -0.15 # worst case stop execution
        if idx+1 < len(r): r[idx+1] += 0.08
        return r
    results['flash_crash'] = {'probability_of_survival': run_scenario(scen4)}
    
    # Scenario 5: Extended Bear
    def scen5(r):
        bear = np.zeros(min(252, len(r)))
        bear[0] = -0.001
        for i in range(1, len(bear)):
            bear[i] = 0.05 * bear[i-1] + np.random.normal(-0.001, sigma)
        idx = np.random.randint(0, max(1, len(r)-len(bear)))
        r[idx:idx+len(bear)] = bear
        return r
    results['extended_bear_market'] = {'probability_of_survival': run_scenario(scen5)}
    
    return results

def run_full_monte_carlo(
    trades: list,
    daily_returns: pd.Series,
    n_simulations: int = 10_000,
    initial_capital: float = 100_000.0,
    output_dir: str = "backtest_results/monte_carlo/"
) -> dict:
    """MASTER MONTE CARLO FUNCTION."""
    MC_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    logger.info("Running Monte Carlo trade bootstrap...")
    mc_trades = bootstrap_trade_returns(trades, min(n_simulations, 2000))
    
    logger.info("Running Monte Carlo daily bootstrap...")
    mc_daily = bootstrap_daily_returns(daily_returns, min(n_simulations, 2000))
    
    logger.info("Running parameter sensitivity...")
    params = {
        'stop_loss_pct': [0.5, 1.0, 2.0],
        'position_size_pct': [0.5, 1.0, 1.5]
    }
    sens_df = run_parameter_sensitivity(trades, daily_returns, params, min(n_simulations, 1000))
    
    logger.info("Running historical crisis overlay...")
    crisis_res = run_historical_crisis_overlay(daily_returns)
    
    logger.info("Running black swan scenarios...")
    swan_res = run_synthetic_black_swan(daily_returns, min(n_simulations, 1000))
    
    # Risk Score
    p_ruin = mc_daily.probability_of_ruin
    c1 = 25 if p_ruin < 0.01 else (15 if p_ruin < 0.05 else (5 if p_ruin < 0.1 else 0))
    
    robust = (sens_df['robustness_score'] > 0.8).mean()
    c2 = 25 if robust == 1.0 else (15 if robust > 0.6 else 5)
    
    surv_crisis = np.mean([1 if v['strategy_survived'] else 0 for v in crisis_res.values()])
    c3 = 25 if surv_crisis == 1.0 else (15 if surv_crisis > 0.5 else 0)
    
    c4 = 25 if mc_daily.cagr_p5 > 0.05 else (15 if mc_daily.cagr_p5 > 0 else 5)
    
    total_score = c1 + c2 + c3 + c4
    rating = 'A' if total_score > 80 else ('B' if total_score > 60 else ('C' if total_score > 40 else 'D'))
    
    logger.info(f"Monte Carlo Risk Assessment: Score {total_score}/100, Rating {rating}")
    
    out_file = MC_OUTPUT_DIR / f"monte_carlo_results_{pd.Timestamp.now().strftime('%Y%m%d')}.json"
    sens_file = MC_OUTPUT_DIR / f"sensitivity_analysis_{pd.Timestamp.now().strftime('%Y%m%d')}.csv"
    
    sens_df.to_csv(sens_file, index=False)
    
    final_dict = {
        'composite_risk_score': total_score,
        'risk_rating': rating,
        'mc_daily_summary': {
            'cagr_median': mc_daily.cagr_median,
            'p_ruin': mc_daily.probability_of_ruin,
            'max_dd_p95': mc_daily.max_drawdown_p95
        },
        'crises_survived_pct': surv_crisis * 100
    }
    
    with open(out_file, 'w') as f:
        json.dump(final_dict, f, indent=2)
        
    return final_dict
