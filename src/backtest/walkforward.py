import pandas as pd
import numpy as np

# Configurable constants for backtest
SPREAD_BPS = 3
BASE_SLIPPAGE_BPS = 5
SHORT_BORROW_RATE_ANNUAL = 0.005
COMMISSION_PER_TRADE = 0.0
FED_FUNDS_RATE = 0.0525

def simulate_backtest(
    df: pd.DataFrame,
    model,
    feature_cols: list,
    initial_capital: float = 100000.0,
    signal_threshold: float = 0.5,
):
    """
    Walk-forward backtest simulation with realistic transaction cost modeling.
    """
    # 1. Prepare data and get predictions
    df = df.sort_values(["ticker", "date"]).copy()
    
    # We must have the 'y' column to filter valid rows, though for OOS we might just use feature_cols.
    # Let's ensure no NaNs in features
    df = df.dropna(subset=feature_cols).copy()
    
    if len(df) == 0:
        raise ValueError("DataFrame is empty after dropping missing features.")

    if hasattr(model, "predict_proba"):
        df["prob"] = model.predict_proba(df[feature_cols])[:, 1]
    else:
        df["prob"] = model.predict(df[feature_cols])

    df["signal"] = (df["prob"] > signal_threshold).astype(int)

    # 2. Execution Delay: Enter at NEXT bar's open, exit at NEXT bar's close (1-day hold)
    g = df.groupby("ticker")
    df["next_open"] = g["open"].shift(-1)
    df["next_close"] = g["close"].shift(-1)
    
    # Drop rows where we can't execute (e.g. today is the last day in dataset)
    df = df.dropna(subset=["next_open", "next_close"]).copy()

    # Raw gross return = Next Close / Next Open - 1
    df["exec_ret_1d"] = (df["next_close"] / df["next_open"]) - 1.0

    # 3. Simulate capital allocation & slippage day by day, or vectorised per day
    daily_stats = []
    
    # We group by date. The date here is the 'signal' date. 
    # The execution happens exactly on the following day.
    dates = sorted(df["date"].unique())
    
    capital = initial_capital
    
    for date in dates:
        day_df = df[df["date"] == date].copy()
        
        buys = day_df[day_df["signal"] == 1].copy()
        
        # Idle cash gets federal funds rate per day
        idle_cash = capital
        cash_interest = idle_cash * (FED_FUNDS_RATE / 252)
        
        if len(buys) == 0:
            daily_stats.append({
                "date": date,
                "gross_return": 0.0,
                "total_spread_cost": 0.0,
                "total_slippage_cost": 0.0,
                "total_borrow_cost": 0.0,
                "cash_interest_earned": cash_interest,
                "net_return": (cash_interest / capital) if capital > 0 else 0.0,
                "capital": capital + cash_interest,
                "bench_ret": day_df["exec_ret_1d"].mean() if not day_df.empty else 0.0,
                "trades": 0
            })
            capital += cash_interest
            continue
            
        # We have buys. Assume equal weight allocation.
        alloc_per_trade = capital / len(buys)
        
        # 4. Realistic friction
        spread_fraction = SPREAD_BPS / 10000.0
        base_slip_fraction = BASE_SLIPPAGE_BPS / 10000.0
        
        # Volume-based slippage scaling
        # If order size > 1% of avg daily volume, slippage *= 1.5
        # Since avg_dollar_vol_20d might not be in all dataframes, we fallback to close * volume
        if "avg_dollar_vol_20d" in buys.columns:
            adv = buys["avg_dollar_vol_20d"]
        else:
            adv = buys["close"] * buys["volume"]
            
        is_large_order = (alloc_per_trade / (adv + 1)) > 0.01
        
        slippage_fraction = np.where(is_large_order, base_slip_fraction * 1.5, base_slip_fraction)
        
        # Costs apply on ENTRY and EXIT (x2 for round trip, except we calc one way cost and double it here, or apply to both side exactly)
        # Entry cost = spread + slippage + commission
        trade_costs = (spread_fraction + slippage_fraction) * 2
        trade_costs_dollars = trade_costs * alloc_per_trade + (COMMISSION_PER_TRADE * 2)
        
        borrow_cost = 0.0 # Long only strategy per user spec unless stated otherwise.
        
        gross_profit_dollars = (buys["exec_ret_1d"] * alloc_per_trade).sum()
        total_trade_costs = trade_costs_dollars.sum()
        
        # Assume all deployed capital acts as margin/cash utilization
        invested_cash = alloc_per_trade * len(buys)
        idle_cash = capital - invested_cash
        cash_interest = idle_cash * (FED_FUNDS_RATE / 252)
        
        net_profit_dollars = gross_profit_dollars - total_trade_costs + cash_interest - borrow_cost
        
        daily_ret = net_profit_dollars / capital
        
        # Benchmark = return of all available universe
        bench_ret = day_df["exec_ret_1d"].mean()
        
        capital += net_profit_dollars
        
        
        # Determine day's regime if available
        day_regime = "UNKNOWN"
        if "market_regime_label" in day_df.columns:
            # Most common regime label for the day
            day_regime = day_df["market_regime_label"].mode()[0]
        
        daily_stats.append({
            "date": date,
            "regime": day_regime,
            "gross_return": gross_profit_dollars / (capital - net_profit_dollars + 1e-8),
            "total_spread_cost": float(np.sum(spread_fraction * alloc_per_trade * 2)),
            "total_slippage_cost": float(np.sum(slippage_fraction * alloc_per_trade * 2)),
            "total_borrow_cost": borrow_cost,
            "cash_interest_earned": cash_interest,
            "net_return": daily_ret,
            "capital": capital,
            "bench_ret": bench_ret,
            "trades": len(buys)
        })

    stats_df = pd.DataFrame(daily_stats)
    stats_df = stats_df.set_index("date")
    
    # Add cum prod
    stats_df["cum_strat"] = (1 + stats_df["net_return"]).cumprod()
    stats_df["cum_bench"] = (1 + stats_df["bench_ret"]).cumprod()
    
    # Rename for pipeline compatibility
    stats_df = stats_df.rename(columns={"net_return": "strat_ret"})

    return stats_df, df


def compute_max_drawdown(cum_returns: pd.Series) -> float:
    """
    Compute maximum drawdown from a cumulative returns series.
    """
    rolling_max = cum_returns.cummax()
    drawdown = (cum_returns - rolling_max) / rolling_max
    return float(drawdown.min())


def print_performance(stats: pd.DataFrame):
    total_ret = stats["cum_strat"].iloc[-1] - 1
    bench_ret = stats["cum_bench"].iloc[-1] - 1

    std = stats["strat_ret"].std()
    sharpe = (stats["strat_ret"].mean() / std * np.sqrt(252)) if std > 0 else float('nan')
    max_dd = compute_max_drawdown(stats["cum_strat"])
    win_rate = (stats["strat_ret"] > 0).mean()

    # Aggregated costs across trading days
    tot_spread = stats["total_spread_cost"].sum()
    tot_slip = stats["total_slippage_cost"].sum()
    tot_interest = stats["cash_interest_earned"].sum()
    gross_ret_compound = (1 + stats["gross_return"]).cumprod().iloc[-1] - 1

    print(f"\n{'='*60}")
    print("BACKTEST PERFORMANCE (Realistic Friction)")
    print(f"{'='*60}")
    print(f"  Gross Return          : {gross_ret_compound:>10.2%}")
    print(f"  Total Spread Cost     : ${tot_spread:>9.2f}")
    print(f"  Total Slippage Cost   : ${tot_slip:>9.2f}")
    print(f"  Cash Interest Earned  : ${tot_interest:>9.2f}")
    print(f"  Strategy Net Return   : {total_ret:>10.2%}")
    print(f"  Benchmark Return      : {bench_ret:>10.2%}")
    print(f"  Annualised Sharpe     : {sharpe:>10.2f}")
    print(f"  Maximum Drawdown      : {max_dd:>10.2%}")
    print(f"  Daily Win Rate        : {win_rate:>10.2%}")
    
    # Per-regime performance
    if "regime" in stats.columns and not stats["regime"].eq("UNKNOWN").all():
        print(f"\n{'='*60}")
        print("REGIME-SPECIFIC PERFORMANCE")
        print(f"{'='*60}")
        
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            
            for regime in stats["regime"].unique():
                regime_df = stats[stats["regime"] == regime]
                if len(regime_df) == 0: continue
                
                days = len(regime_df)
                ret_sum = regime_df["strat_ret"].sum()
                mean_ret = regime_df["strat_ret"].mean()
                daily_std = regime_df["strat_ret"].std()
                r_sharpe = (mean_ret / daily_std * np.sqrt(252)) if pd.notnull(daily_std) and daily_std > 0 else float('nan')
                r_win = (regime_df["strat_ret"] > 0).mean()
                
                print(f"  [{regime:8}] Days: {days:4d} | Sum Ret: {ret_sum:>7.2%} | Win: {r_win:>6.2%} | Sharpe: {r_sharpe:>5.2f}")
    
    print(f"{'='*60}\n")


from src.backtest.transaction_costs import SlippageModel, OrderType
from src.backtest.backtest_engine import BacktestEngine, BacktestResult

def run_walkforward_with_costs(
    feature_data: dict[str, pd.DataFrame],
    signal_generator: callable,
    n_splits: int = 5,
    initial_capital: float = 100_000.0,
    slippage_model: Optional[SlippageModel] = None,
    order_type: OrderType = OrderType.LIMIT,
    output_dir: str = "backtest_results/"
) -> list[BacktestResult]:
    """
    Run walk-forward backtest with full transaction cost model.
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Identify complete date range across all tickers
    all_dates = set()
    for df in feature_data.values():
        all_dates.update(df.index.astype(str).tolist())
    sorted_dates = sorted(list(all_dates))
    
    if len(sorted_dates) == 0:
        return []
        
    # Create simple time-series split
    total_days = len(sorted_dates)
    fold_size = total_days // (n_splits + 1)
    
    results = []
    
    for i in range(n_splits):
        train_end_idx = fold_size * (i + 1)
        test_end_idx = fold_size * (i + 2)
        if i == n_splits - 1:
            test_end_idx = total_days
            
        test_start_date = sorted_dates[train_end_idx]
        test_end_date = sorted_dates[test_end_idx - 1]
        
        print(f"Running Fold {i+1}/{n_splits}: {test_start_date} to {test_end_date}")
        
        engine = BacktestEngine(
            initial_capital=initial_capital,
            slippage_model=slippage_model,
            default_order_type=order_type
        )
        
        res = engine.run(
            signal_generator=signal_generator,
            price_data=feature_data,
            start_date=test_start_date,
            end_date=test_end_date
        )
        results.append(res)
        
        # Save to disk
        fold_dir = os.path.join(output_dir, f"fold_{i+1}")
        os.makedirs(fold_dir, exist_ok=True)
        res.equity_curve.to_csv(os.path.join(fold_dir, "equity_curve.csv"))
        
        trades_df = pd.DataFrame([vars(t) for t in res.all_trades])
        trades_df.to_csv(os.path.join(fold_dir, "trades.csv"), index=False)
        
        import json
        metrics = {
            "total_return": res.total_return,
            "cagr": res.cagr,
            "sharpe_ratio": res.sharpe_ratio,
            "max_drawdown": res.max_drawdown,
            "win_rate": res.win_rate,
            "total_costs": res.total_cost_dollars
        }
        with open(os.path.join(fold_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
            
    # Aggregate walkforward summary
    summary = {
        "n_folds": n_splits,
        "avg_cagr": np.mean([r.cagr for r in results]),
        "avg_sharpe": np.mean([r.sharpe_ratio for r in results]),
        "avg_max_drawdown": np.mean([r.max_drawdown for r in results]),
        "total_costs": sum(r.total_cost_dollars for r in results),
        "total_trades": sum(r.n_trades for r in results)
    }
    with open(os.path.join(output_dir, "walkforward_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
        
    return results


def run_sensitivity_analysis(
    feature_data: dict[str, pd.DataFrame],
    signal_generator: callable,
    base_slippage_model: SlippageModel,
    parameter_grid: dict,
    start_date: str,
    end_date: str
) -> pd.DataFrame:
    """
    Test strategy robustness under different cost assumptions.
    """
    import itertools
    keys = list(parameter_grid.keys())
    values = list(parameter_grid.values())
    combinations = list(itertools.product(*values))
    
    results_list = []
    
    for combo in combinations:
        params = dict(zip(keys, combo))
        print(f"Running scenario: {params}")
        
        sm = SlippageModel(
            execution_offset_bps=params.get('execution_offset_bps', base_slippage_model.execution_offset_bps),
            market_order_slippage_bps=params.get('market_order_slippage_bps', base_slippage_model.market_order_slippage_bps),
            limit_order_slippage_bps=params.get('limit_order_slippage_bps', base_slippage_model.limit_order_slippage_bps)
        )
        
        engine = BacktestEngine(
            initial_capital=100_000.0,
            slippage_model=sm
        )
        
        res = engine.run(
            signal_generator=signal_generator,
            price_data=feature_data,
            start_date=start_date,
            end_date=end_date
        )
        
        results_list.append({
            "params": str(params),
            "sharpe": res.sharpe_ratio,
            "cagr": res.cagr,
            "max_dd": res.max_drawdown,
            "n_trades": res.n_trades,
            "total_costs_bps": res.avg_cost_per_trade_bps * res.n_trades if res.n_trades else 0,
            "break_even_cost_bps": res.avg_cost_per_trade_bps + (res.cagr * 10000 / (res.n_trades if res.n_trades > 0 else 1)) 
        })
        
    return pd.DataFrame(results_list)
