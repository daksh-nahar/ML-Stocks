import pandas as pd
import numpy as np
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from io import BytesIO
import base64

logger = logging.getLogger(__name__)

def fig_to_base64(fig: plt.Figure) -> str:
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_base64

def plot_equity_curve(
    equity_curve: pd.Series,
    benchmark_equity: Optional[pd.Series],
    drawdown_series: pd.Series
) -> str:
    fig = plt.figure(figsize=(12, 8), facecolor='#1a1a2e')
    gs = gridspec.GridSpec(2, 1, height_ratios=[7, 3])
    
    ax1 = plt.subplot(gs[0])
    ax1.set_facecolor('#1a1a2e')
    ax1.plot(equity_curve.index, equity_curve.values, color='#00d4ff', linewidth=2, label='Strategy')
    if benchmark_equity is not None:
        ax1.plot(benchmark_equity.index, benchmark_equity.values, color='#888888', linewidth=1, label='Benchmark')
        
    ax1.fill_between(drawdown_series.index, equity_curve.values, equity_curve.cummax().values, 
                     where=(drawdown_series < 0), color='#ff4444', alpha=0.3, label='Underwater')
                     
    ax1.set_ylabel('Portfolio Value ($)', color='#e0e0e0')
    ax1.tick_params(colors='#e0e0e0')
    ax1.grid(color='#2d2d44', linestyle='--', alpha=0.5)
    ax1.legend(facecolor='#1a1a2e', edgecolor='#2d2d44', labelcolor='#e0e0e0')
    
    ax2 = plt.subplot(gs[1], sharex=ax1)
    ax2.set_facecolor('#1a1a2e')
    ax2.fill_between(drawdown_series.index, drawdown_series.values * 100, 0, color='#ff4444', alpha=0.4)
    ax2.axhline(-5, color='#ffaa00', linestyle='--', alpha=0.5)
    ax2.axhline(-10, color='#ff4444', linestyle='--', alpha=0.5)
    ax2.set_ylabel('Drawdown (%)', color='#e0e0e0')
    ax2.tick_params(colors='#e0e0e0')
    ax2.grid(color='#2d2d44', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    return fig_to_base64(fig)

def plot_monthly_returns_heatmap(daily_returns: pd.Series) -> str:
    daily_returns.index = pd.to_datetime(daily_returns.index)
    monthly = daily_returns.resample('ME').apply(lambda x: (1 + x).prod() - 1)
    
    df = pd.DataFrame({'return': monthly})
    df['year'] = df.index.year
    df['month'] = df.index.month
    
    pivot = df.pivot(index='year', columns='month', values='return')
    
    for m in range(1, 13):
        if m not in pivot.columns:
            pivot[m] = np.nan
    pivot = pivot[[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]]
    pivot.columns = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    fig, ax = plt.subplots(figsize=(10, pivot.shape[0] * 0.8), facecolor='#1a1a2e')
    ax.set_facecolor('#1a1a2e')
    
    im = ax.imshow(pivot.values * 100, cmap='RdYlGn', aspect='auto', vmin=-10, vmax=10)
    
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels(pivot.columns, color='#e0e0e0')
    ax.set_yticklabels(pivot.index, color='#e0e0e0')
    
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.iloc[i, j]
            if not np.isnan(val):
                text = ax.text(j, i, f"{val*100:.1f}%", ha="center", va="center", 
                               color="black" if abs(val) < 0.05 else "white", fontweight='bold')
                               
    plt.tight_layout()
    return fig_to_base64(fig)

def plot_return_distribution(daily_returns: pd.Series, benchmark_returns: Optional[pd.Series] = None) -> str:
    fig, ax = plt.subplots(figsize=(8, 6), facecolor='#1a1a2e')
    ax.set_facecolor('#1a1a2e')
    
    ax.hist(daily_returns * 100, bins=50, color='#00d4ff', alpha=0.7, density=True, label='Strategy')
    
    if benchmark_returns is not None:
        ax.hist(benchmark_returns * 100, bins=50, color='#888888', alpha=0.5, density=True, label='Benchmark')
        
    mean = daily_returns.mean() * 100
    std = daily_returns.std() * 100
    
    x = np.linspace(mean - 4*std, mean + 4*std, 100)
    p = np.exp(-0.5 * ((x - mean) / std)**2) / (std * np.sqrt(2 * np.pi))
    ax.plot(x, p, 'k--', color='#888888', linewidth=2, label='Normal Dist')
    
    ax.axvline(mean, color='white', linestyle='dashed', linewidth=1)
    ax.axvline(mean - 2*std, color='#ffaa00', linestyle='dashed', linewidth=1)
    
    from scipy.stats import kurtosis
    kurt = kurtosis(daily_returns)
    ax.set_title(f"Return Distribution\nExcess Kurtosis: {kurt:.2f} (fat tails)", color='#e0e0e0')
    
    ax.tick_params(colors='#e0e0e0')
    ax.grid(color='#2d2d44', linestyle='--', alpha=0.5)
    ax.legend(facecolor='#1a1a2e', edgecolor='#2d2d44', labelcolor='#e0e0e0')
    
    return fig_to_base64(fig)

def plot_rolling_metrics(daily_returns: pd.Series, window: int = 63) -> str:
    fig = plt.figure(figsize=(12, 10), facecolor='#1a1a2e')
    gs = gridspec.GridSpec(3, 1)
    
    # Sharpe
    ax1 = plt.subplot(gs[0])
    ax1.set_facecolor('#1a1a2e')
    roll_mean = daily_returns.rolling(window).mean()
    roll_std = daily_returns.rolling(window).std()
    roll_sharpe = (roll_mean / roll_std) * np.sqrt(252)
    ax1.plot(roll_sharpe.index, roll_sharpe.values, color='#00d4ff')
    ax1.axhline(1.0, color='#00ff88', linestyle='--')
    ax1.fill_between(roll_sharpe.index, roll_sharpe.values, 0, where=(roll_sharpe < 0), color='#ff4444', alpha=0.3)
    ax1.set_ylabel('Rolling Sharpe', color='#e0e0e0')
    ax1.tick_params(colors='#e0e0e0')
    
    # Vol
    ax2 = plt.subplot(gs[1], sharex=ax1)
    ax2.set_facecolor('#1a1a2e')
    roll_vol = roll_std * np.sqrt(252) * 100
    ax2.plot(roll_vol.index, roll_vol.values, color='#ffaa00')
    ax2.axhline(15.0, color='#888888', linestyle='--')
    ax2.fill_between(roll_vol.index, roll_vol.values, 25.0, where=(roll_vol > 25.0), color='#ffaa00', alpha=0.3)
    ax2.set_ylabel('Rolling Vol (%)', color='#e0e0e0')
    ax2.tick_params(colors='#e0e0e0')
    
    # Win Rate
    ax3 = plt.subplot(gs[2], sharex=ax1)
    ax3.set_facecolor('#1a1a2e')
    roll_win = (daily_returns > 0).rolling(window).mean() * 100
    ax3.plot(roll_win.index, roll_win.values, color='#00ff88')
    ax3.axhline(50.0, color='#888888', linestyle='--')
    ax3.fill_between(roll_win.index, roll_win.values, 55.0, where=(roll_win > 55.0), color='#00ff88', alpha=0.3)
    ax3.set_ylabel('Rolling Win Rate (%)', color='#e0e0e0')
    ax3.tick_params(colors='#e0e0e0')
    
    for ax in [ax1, ax2, ax3]:
        ax.grid(color='#2d2d44', linestyle='--', alpha=0.5)
        
    plt.tight_layout()
    return fig_to_base64(fig)

def plot_trade_analysis(all_trades: list) -> str:
    fig, axs = plt.subplots(2, 2, figsize=(14, 10), facecolor='#1a1a2e')
    
    if not all_trades:
        return fig_to_base64(fig)
        
    df = pd.DataFrame([vars(t) for t in all_trades])
    
    # 1. Boxplot by exit reason
    ax = axs[0, 0]
    ax.set_facecolor('#1a1a2e')
    reasons = df['exit_reason'].unique()
    data = [df[df['exit_reason'] == r]['net_return_pct'] * 100 for r in reasons]
    bp = ax.boxplot(data, labels=reasons, patch_artist=True)
    for box in bp['boxes']: box.set_facecolor('#00d4ff')
    for median in bp['medians']: median.set_color('white')
    ax.set_title('Returns by Exit Reason', color='#e0e0e0')
    ax.tick_params(colors='#e0e0e0')
    ax.grid(color='#2d2d44', linestyle='--', alpha=0.5)
    
    # 2. Scatter holding period
    ax = axs[0, 1]
    ax.set_facecolor('#1a1a2e')
    colors = ['#00ff88' if r > 0 else '#ff4444' for r in df['net_return_pct']]
    ax.scatter(df['holding_days'], df['net_return_pct'] * 100, c=colors, alpha=0.6)
    z = np.polyfit(df['holding_days'], df['net_return_pct'] * 100, 1)
    p = np.poly1d(z)
    ax.plot(df['holding_days'], p(df['holding_days']), "w--", alpha=0.5)
    ax.set_title('P&L vs Holding Period', color='#e0e0e0')
    ax.tick_params(colors='#e0e0e0')
    ax.grid(color='#2d2d44', linestyle='--', alpha=0.5)
    
    # 3. MAE scatter
    ax = axs[1, 0]
    ax.set_facecolor('#1a1a2e')
    ax.scatter(df['max_adverse_excursion'] * 100, df['net_return_pct'] * 100, c=colors, alpha=0.6)
    ax.set_title('MAE vs Final P&L', color='#e0e0e0')
    ax.set_xlabel('Max Adverse Excursion (%)', color='#e0e0e0')
    ax.tick_params(colors='#e0e0e0')
    ax.grid(color='#2d2d44', linestyle='--', alpha=0.5)
    
    # 4. Cum PnL per trade
    ax = axs[1, 1]
    ax.set_facecolor('#1a1a2e')
    ax.plot(range(1, len(df)+1), df['net_pnl'].cumsum(), color='#00d4ff', linewidth=2)
    ax.set_title('Cumulative P&L Over Trade Sequence', color='#e0e0e0')
    ax.tick_params(colors='#e0e0e0')
    ax.grid(color='#2d2d44', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    return fig_to_base64(fig)

def plot_cost_analysis(all_costs: list, equity_curve: pd.Series) -> str:
    fig = plt.figure(figsize=(12, 10), facecolor='#1a1a2e')
    gs = gridspec.GridSpec(3, 1)
    
    if not all_costs:
        return fig_to_base64(fig)
        
    df = pd.DataFrame([vars(c) for c in all_costs])
    df['trade_date'] = pd.to_datetime(df['trade_date'])
    df['month'] = df['trade_date'].dt.to_period('M')
    
    # 1. Stacked bars
    ax1 = plt.subplot(gs[0])
    ax1.set_facecolor('#1a1a2e')
    grouped = df.groupby('month')[['commission', 'spread_cost', 'market_impact', 'slippage']].sum()
    grouped.plot(kind='bar', stacked=True, ax=ax1, color=['#888888', '#00d4ff', '#ffaa00', '#ff4444'])
    ax1.set_title('Cost Components Monthly', color='#e0e0e0')
    ax1.tick_params(colors='#e0e0e0')
    ax1.legend(facecolor='#1a1a2e', edgecolor='#2d2d44', labelcolor='#e0e0e0')
    
    # 2. Drag
    ax2 = plt.subplot(gs[1])
    ax2.set_facecolor('#1a1a2e')
    daily_cost = df.groupby('trade_date')['total_cost_dollars'].sum()
    daily_cost = daily_cost.reindex(equity_curve.index).fillna(0)
    gross_equity = equity_curve + daily_cost.cumsum()
    ax2.plot(gross_equity.index, gross_equity.values, color='#00ff88', label='Gross')
    ax2.plot(equity_curve.index, equity_curve.values, color='#00d4ff', label='Net')
    ax2.fill_between(equity_curve.index, equity_curve.values, gross_equity.values, color='#ff4444', alpha=0.3)
    ax2.set_title(f'Cost Drag: ${daily_cost.sum():,.0f}', color='#e0e0e0')
    ax2.tick_params(colors='#e0e0e0')
    ax2.legend(facecolor='#1a1a2e', edgecolor='#2d2d44', labelcolor='#e0e0e0')
    
    # 3. Cost distribution
    ax3 = plt.subplot(gs[2])
    ax3.set_facecolor('#1a1a2e')
    ax3.hist(df['total_cost_bps'], bins=50, color='#ffaa00', alpha=0.7)
    ax3.axvline(df['total_cost_bps'].mean(), color='white', linestyle='dashed', linewidth=2)
    ax3.axvline(20, color='#ff4444', linestyle='dashed', linewidth=2, label='20 bps Target')
    ax3.set_title('Cost Per Trade (bps)', color='#e0e0e0')
    ax3.tick_params(colors='#e0e0e0')
    
    for ax in [ax1, ax2, ax3]:
        ax.grid(color='#2d2d44', linestyle='--', alpha=0.5)
        
    plt.tight_layout()
    return fig_to_base64(fig)


def build_metrics_table_html(result: "BacktestResult") -> str:
    color_ret = "color: #00ff88;" if result.total_return > 0 else "color: #ff4444;"
    color_alpha = "color: #00ff88;" if result.alpha_vs_benchmark > 0 else "color: #ff4444;"
    
    html = f"""
    <div style="display: flex; gap: 2rem;">
        <div style="flex: 1;">
            <h3 style="color: #e0e0e0;">Returns & Risk</h3>
            <table style="width: 100%; border-collapse: collapse; color: #e0e0e0;">
                <tr style="border-bottom: 1px solid #2d2d44;"><td>Total Return</td><td style="{color_ret}">{result.total_return*100:.2f}%</td></tr>
                <tr style="border-bottom: 1px solid #2d2d44;"><td>CAGR</td><td style="{color_ret}">{result.cagr*100:.2f}%</td></tr>
                <tr style="border-bottom: 1px solid #2d2d44;"><td>Alpha</td><td style="{color_alpha}">{result.alpha_vs_benchmark*100:.2f}%</td></tr>
                <tr style="border-bottom: 1px solid #2d2d44;"><td>Max Drawdown</td><td style="color: #ff4444;">{result.max_drawdown*100:.2f}%</td></tr>
                <tr style="border-bottom: 1px solid #2d2d44;"><td>Max DD Duration</td><td>{result.max_drawdown_duration_days} days</td></tr>
                <tr style="border-bottom: 1px solid #2d2d44;"><td>Sharpe Ratio</td><td>{result.sharpe_ratio:.2f}</td></tr>
                <tr style="border-bottom: 1px solid #2d2d44;"><td>Sortino Ratio</td><td>{result.sortino_ratio:.2f}</td></tr>
                <tr style="border-bottom: 1px solid #2d2d44;"><td>Calmar Ratio</td><td>{result.calmar_ratio:.2f}</td></tr>
            </table>
        </div>
        <div style="flex: 1;">
            <h3 style="color: #e0e0e0;">Trades & Costs</h3>
            <table style="width: 100%; border-collapse: collapse; color: #e0e0e0;">
                <tr style="border-bottom: 1px solid #2d2d44;"><td>Total Trades</td><td>{result.n_trades}</td></tr>
                <tr style="border-bottom: 1px solid #2d2d44;"><td>Win Rate</td><td>{result.win_rate*100:.2f}%</td></tr>
                <tr style="border-bottom: 1px solid #2d2d44;"><td>Avg Win</td><td style="color: #00ff88;">+{result.avg_win_pct*100:.2f}%</td></tr>
                <tr style="border-bottom: 1px solid #2d2d44;"><td>Avg Loss</td><td style="color: #ff4444;">{result.avg_loss_pct*100:.2f}%</td></tr>
                <tr style="border-bottom: 1px solid #2d2d44;"><td>Avg Cost/Trade (bps)</td><td>{result.avg_cost_per_trade_bps:.2f}</td></tr>
                <tr style="border-bottom: 1px solid #2d2d44;"><td>Total Costs ($)</td><td>${result.total_cost_dollars:,.2f}</td></tr>
                <tr style="border-bottom: 1px solid #2d2d44;"><td>Cost % Gross PnL</td><td>{result.total_cost_as_pct_gross:.2f}%</td></tr>
                <tr style="border-bottom: 1px solid #2d2d44;"><td>Annual Cost Drag</td><td>{result.annual_cost_drag_pct*100:.2f}%</td></tr>
            </table>
        </div>
    </div>
    """
    return html

def build_trade_table_html(all_trades: list, max_rows: int = 50) -> str:
    html = """
    <table style="width: 100%; border-collapse: collapse; color: #e0e0e0; font-size: 0.9rem; text-align: left;">
        <tr style="border-bottom: 2px solid #2d2d44; background: #2d2d44;">
            <th>In</th><th>Out</th><th>Ticker</th><th>Days</th><th>Entry</th><th>Exit</th><th>Net%</th><th>Net$</th><th>Reason</th><th>Cost(bps)</th>
        </tr>
    """
    for t in reversed(all_trades[-max_rows:]):
        color = "#00ff88" if t.net_pnl > 0 else "#ff4444"
        bg = "#1f2a2e" if t.net_pnl > 0 else "#2e1a1a"
        html += f"""
        <tr style="border-bottom: 1px solid #2d2d44; background: {bg};">
            <td>{t.entry_date}</td><td>{t.exit_date}</td><td><b>{t.ticker}</b></td><td>{t.holding_days}</td>
            <td>${t.entry_price:.2f}</td><td>${t.exit_price:.2f}</td><td style="color: {color};">{t.net_return_pct*100:.2f}%</td>
            <td style="color: {color};">${t.net_pnl:.2f}</td><td>{t.exit_reason}</td><td>{t.total_cost_bps:.1f}</td>
        </tr>
        """
    html += "</table>"
    return html

def generate_backtest_tearsheet(
    result: "BacktestResult",
    strategy_name: str = "ML Stocks Strategy",
    output_path: str = "backtest_results/tearsheet.html"
) -> str:
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    eq_b64 = plot_equity_curve(result.equity_curve, None, result.drawdown_series)
    hm_b64 = plot_monthly_returns_heatmap(result.daily_returns)
    dist_b64 = plot_return_distribution(result.daily_returns)
    roll_b64 = plot_rolling_metrics(result.daily_returns)
    trade_b64 = plot_trade_analysis(result.all_trades)
    cost_b64 = plot_cost_analysis(result.all_costs, result.equity_curve)
    
    metrics_html = build_metrics_table_html(result)
    trades_html = build_trade_table_html(result.all_trades)
    
    color_ret = "#00ff88" if result.total_return > 0 else "#ff4444"
    
    html = f"""
    <html>
      <head>
        <title>{strategy_name} - Tearsheet</title>
        <style>
          body {{ font-family: 'Inter', system-ui, sans-serif; background: #0a0a1a; color: #e0e0e0; margin: 0; padding: 20px; }}
          .card {{ background: #1a1a2e; border: 1px solid #2d2d44; border-radius: 8px; padding: 20px; margin-bottom: 20px; box-shadow: 0 4px 6px rgba(0,0,0,0.3); }}
          .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; margin-bottom: 20px; }}
          .metric {{ text-align: center; }}
          .metric-val {{ font-size: 24px; font-weight: bold; margin-top: 10px; }}
          img {{ width: 100%; height: auto; display: block; border-radius: 4px; }}
          h1, h2, h3 {{ color: #ffffff; margin-top: 0; }}
          td, th {{ padding: 8px; }}
        </style>
      </head>
      <body>
        <h1>{strategy_name}</h1>
        <p style="color: #888888;">{result.start_date} to {result.end_date} | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        
        <div class="grid">
            <div class="card metric">
                <div style="color: #888888;">Total Return</div>
                <div class="metric-val" style="color: {color_ret};">{result.total_return*100:.2f}%</div>
            </div>
            <div class="card metric">
                <div style="color: #888888;">Sharpe Ratio</div>
                <div class="metric-val" style="color: #00d4ff;">{result.sharpe_ratio:.2f}</div>
            </div>
            <div class="card metric">
                <div style="color: #888888;">Max Drawdown</div>
                <div class="metric-val" style="color: #ff4444;">{result.max_drawdown*100:.2f}%</div>
            </div>
            <div class="card metric">
                <div style="color: #888888;">Win Rate</div>
                <div class="metric-val" style="color: #00ff88;">{result.win_rate*100:.2f}%</div>
            </div>
        </div>
        
        <div class="card">
            <h2>Equity Curve & Drawdown</h2>
            <img src="data:image/png;base64,{eq_b64}" />
        </div>
        
        <div class="card">
            {metrics_html}
        </div>
        
        <div class="card">
            <h2>Monthly Returns</h2>
            <img src="data:image/png;base64,{hm_b64}" />
        </div>
        
        <div class="card">
            <h2>Rolling Metrics</h2>
            <img src="data:image/png;base64,{roll_b64}" />
        </div>
        
        <div style="display: flex; gap: 20px;">
            <div class="card" style="flex: 1;">
                <h2>Return Distribution</h2>
                <img src="data:image/png;base64,{dist_b64}" />
            </div>
            <div class="card" style="flex: 2;">
                <h2>Trade Analysis</h2>
                <img src="data:image/png;base64,{trade_b64}" />
            </div>
        </div>
        
        <div class="card">
            <h2>Cost Analysis</h2>
            <img src="data:image/png;base64,{cost_b64}" />
        </div>
        
        <div class="card">
            <h2>Recent Trades (Top 50)</h2>
            <div style="overflow-x: auto;">
                {trades_html}
            </div>
        </div>
        
      </body>
    </html>
    """
    
    with open(output_path, "w") as f:
        f.write(html)
        
    logger.info(f"Tearsheet generated: {output_path}")
    return output_path


def generate_walkforward_summary_report(
    fold_results: list["BacktestResult"],
    output_path: str = "backtest_results/walkforward_summary.html"
) -> str:
    # Just basic wrapper for multi-fold summary based on spec
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    html = "<html><body style='background:#0a0a1a; color:#e0e0e0; font-family:sans-serif;'>"
    html += "<h1>Walkforward Summary</h1>"
    html += "<table border=1 style='border-collapse:collapse;'>"
    html += "<tr><th>Fold</th><th>Return</th><th>Sharpe</th><th>MaxDD</th><th>Costs</th></tr>"
    for i, r in enumerate(fold_results):
        html += f"<tr><td>{i+1}</td><td>{r.total_return*100:.2f}%</td><td>{r.sharpe_ratio:.2f}</td><td>{r.max_drawdown*100:.2f}%</td><td>{r.total_cost_dollars:,.0f}</td></tr>"
    html += "</table></body></html>"
    
    with open(output_path, "w") as f:
        f.write(html)
    return output_path
