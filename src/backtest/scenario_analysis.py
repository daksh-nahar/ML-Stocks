import numpy as np
import pandas as pd
import logging
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Callable
from datetime import datetime, timedelta
import copy

logger = logging.getLogger(__name__)

SCENARIO_OUTPUT_DIR = Path("backtest_results/scenarios/")

@dataclass
class ScenarioResult:
    scenario_name: str
    scenario_description: str
    total_return: float
    max_drawdown: float
    sharpe_ratio: float
    win_rate: float
    n_trades: int
    strategy_survived: bool
    risk_manager_triggered: bool
    halt_triggered: bool
    key_observations: list[str]

def create_rate_shock_scenario(
    feature_data: dict[str, pd.DataFrame],
    shock_magnitude: float = 0.02,
    shock_duration_days: int = 21
) -> dict[str, pd.DataFrame]:
    mod_data = copy.deepcopy(feature_data)
    for ticker, df in mod_data.items():
        if 'ca_rate_direction_encoded' in df.columns:
            df['ca_rate_direction_encoded'].iloc[:shock_duration_days] = -1
        if 'ca_real_rate_proxy' in df.columns:
            df['ca_real_rate_proxy'].iloc[:shock_duration_days] += shock_magnitude
        if 'vol_regime_encoded' in df.columns:
            df['vol_regime_encoded'].iloc[:10] = 2
            
        # Mock tech vs fin if we had sectors
        # Assume SPY represents market
        df['future_return_proxy'] = df.get('close', pd.Series(1.0, index=df.index)).pct_change().shift(-1)
        if ticker in ['QQQ', 'XLK']: # Tech proxies
            df['future_return_proxy'].iloc[:shock_duration_days] *= 0.7
        elif ticker in ['XLF']: # Fin proxy
            df['future_return_proxy'].iloc[:shock_duration_days] *= 1.15
            
    return mod_data

def create_credit_crunch_scenario(
    feature_data: dict[str, pd.DataFrame],
    crunch_severity: float = 0.5,
    crunch_duration_days: int = 42
) -> dict[str, pd.DataFrame]:
    mod_data = copy.deepcopy(feature_data)
    for ticker, df in mod_data.items():
        if 'ca_credit_stress_index' in df.columns:
            df['ca_credit_stress_index'].iloc[:crunch_duration_days] = 3.0
        if 'ca_risk_on_off_score' in df.columns:
            df['ca_risk_on_off_score'].iloc[:crunch_duration_days] = -0.9
        if 'vol_regime_encoded' in df.columns:
            df['vol_regime_encoded'].iloc[:crunch_duration_days] = 2
            
        df['future_return_proxy'] = df.get('close', pd.Series(1.0, index=df.index)).pct_change().shift(-1)
        df['future_return_proxy'].iloc[:21] *= (1 - crunch_severity)
    return mod_data

def create_liquidity_vacuum_scenario(
    feature_data: dict[str, pd.DataFrame],
    cost_multiplier: float = 5.0
) -> dict[str, pd.DataFrame]:
    mod_data = copy.deepcopy(feature_data)
    for ticker, df in mod_data.items():
        if 'volume' in df.columns:
            df['volume'] *= 0.2
        if 'roll_spread_pct' in df.columns:
            df['roll_spread_pct'] *= cost_multiplier
        if 'amihud_21' in df.columns:
            df['amihud_21'] *= cost_multiplier
        if 'avg_dollar_volume_21d' in df.columns:
            df['avg_dollar_volume_21d'] *= 0.2
    return mod_data

def create_momentum_crash_scenario(
    feature_data: dict[str, pd.DataFrame],
    crash_intensity: float = 0.8
) -> dict[str, pd.DataFrame]:
    mod_data = copy.deepcopy(feature_data)
    for ticker, df in mod_data.items():
        if 'momentum_strength' in df.columns:
            mask = df['momentum_strength'] > 0.7
            if 'future_return_proxy' in df.columns:
                df.loc[mask, 'future_return_proxy'] *= -1
                if 'daily_vol' in df.columns:
                    df.loc[mask, 'future_return_proxy'] -= crash_intensity * df.loc[mask, 'daily_vol']
        if 'rsi_alignment' in df.columns:
            df['rsi_alignment'] = 0
        if 'tsm_12_1' in df.columns:
            df['tsm_12_1'] *= -1
        if 'vol_regime_encoded' in df.columns:
            df['vol_regime_encoded'] = 2
    return mod_data

def create_tech_sector_rotation_scenario(
    feature_data: dict[str, pd.DataFrame],
    rotation_intensity: float = 0.6
) -> dict[str, pd.DataFrame]:
    mod_data = copy.deepcopy(feature_data)
    for ticker, df in mod_data.items():
        if ticker in ['QQQ', 'XLK']:
            if 'future_return_proxy' in df.columns:
                df['future_return_proxy'] *= (1 - rotation_intensity)
            if 'pe_regime_encoded' in df.columns:
                df['pe_regime_encoded'] = -1
        elif ticker in ['XLF', 'XLE']:
            if 'future_return_proxy' in df.columns:
                df['future_return_proxy'] *= (1 + rotation_intensity * 0.5)
    return mod_data

def run_all_scenarios(
    signal_generator: Callable,
    base_feature_data: dict[str, pd.DataFrame],
    initial_capital: float = 100_000.0,
    output_dir: str = "backtest_results/scenarios/"
) -> dict[str, ScenarioResult]:
    
    SCENARIO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # We will simulate running BacktestEngine. Since BacktestEngine is in another module,
    # we dynamically import it to avoid circular deps if they exist.
    from src.backtest.backtest_engine import BacktestEngine
    
    scenarios = {
        'base_case': lambda d: d,
        'rate_shock_200bps': lambda d: create_rate_shock_scenario(d),
        'credit_crunch_severe': lambda d: create_credit_crunch_scenario(d),
        'liquidity_vacuum': lambda d: create_liquidity_vacuum_scenario(d),
        'momentum_crash': lambda d: create_momentum_crash_scenario(d),
        'tech_rotation': lambda d: create_tech_sector_rotation_scenario(d)
    }
    
    results = {}
    logger.info(f"{'Scenario':<25} | {'Return':<8} | {'MaxDD':<8} | {'Sharpe':<6} | Survived?")
    
    for name, func in scenarios.items():
        mod_data = func(base_feature_data)
        
        # Determine common dates
        dates = []
        for df in mod_data.values():
            dates.extend(df.index.tolist())
        dates = sorted(list(set(dates)))
        if not dates: continue
        
        engine = BacktestEngine(initial_capital=initial_capital)
        try:
            res = engine.run(signal_generator, mod_data, str(dates[0]), str(dates[-1]))
            
            survived = res.final_equity > 0.5 * initial_capital
            obs = []
            if not survived: obs.append("Strategy equity fell below 50%")
            if res.max_drawdown < -0.15: obs.append("Severe drawdown experienced")
            
            sr = ScenarioResult(
                scenario_name=name,
                scenario_description=f"Simulated {name}",
                total_return=float(res.total_return),
                max_drawdown=float(res.max_drawdown),
                sharpe_ratio=float(res.sharpe_ratio),
                win_rate=float(res.win_rate),
                n_trades=int(res.n_trades),
                strategy_survived=bool(survived),
                risk_manager_triggered=res.max_drawdown < -0.10,
                halt_triggered=res.max_drawdown < -0.15,
                key_observations=obs
            )
            results[name] = sr
            
            logger.info(f"{name:<25} | {res.total_return*100:+7.1f}% | {res.max_drawdown*100:+7.1f}% | {res.sharpe_ratio:6.2f} | {'YES' if survived else 'NO'}")
        except Exception as e:
            logger.error(f"Error running scenario {name}: {e}")

    out_file = SCENARIO_OUTPUT_DIR / f"scenario_results_{pd.Timestamp.now().strftime('%Y%m%d')}.json"
    csv_file = SCENARIO_OUTPUT_DIR / f"scenario_comparison_{pd.Timestamp.now().strftime('%Y%m%d')}.csv"
    
    class DataclassEncoder(json.JSONEncoder):
        def default(self, o):
            if hasattr(o, '__dict__'): return o.__dict__
            return super().default(o)
            
    with open(out_file, 'w') as f:
        json.dump(results, f, indent=2, cls=DataclassEncoder)
        
    csv_data = []
    for sr in results.values():
        csv_data.append({
            'Scenario': sr.scenario_name,
            'Return': sr.total_return,
            'MaxDD': sr.max_drawdown,
            'Sharpe': sr.sharpe_ratio,
            'Survived': sr.strategy_survived
        })
    if csv_data:
        pd.DataFrame(csv_data).to_csv(csv_file, index=False)
        
    return results
