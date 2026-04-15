import pandas as pd
import numpy as np
import logging
import json
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

CORRELATION_LOOKBACK         = 63   # days for rolling correlation
MAX_AVG_PAIRWISE_CORR        = 0.65 # portfolio-wide average
CLUSTER_CORR_THRESHOLD       = 0.80 # pairs considered clustered
MIN_POSITIONS_FOR_CHECK      = 3    # skip check below 3 positions
TRIM_AMOUNT_ON_CLUSTER       = 0.30 # trim 30% of clustered positions

@dataclass
class CorrelationReport:
    """
    Complete correlation analysis output.
    Logged daily regardless of trading decisions.
    """
    date: str
    n_positions: int
    avg_pairwise_correlation: float
    max_pairwise_correlation: float
    correlation_matrix: dict          # serializable form
    clustered_pairs: list[tuple]      # (ticker_a, ticker_b, corr)
    portfolio_is_concentrated: bool
    recommended_trims: list[str]      # tickers to reduce
    effective_n_positions: float      # 1/HHI of correlations


def compute_rolling_correlation_matrix(
    price_history: dict[str, pd.Series],
    lookback: int = CORRELATION_LOOKBACK
) -> pd.DataFrame:
    """
    Compute rolling correlation matrix for all holdings.
    """
    if not price_history:
        return pd.DataFrame()
        
    df = pd.DataFrame(price_history)
    if df.empty or len(df.columns) < 2:
        return pd.DataFrame(1.0, index=df.columns, columns=df.columns) if not df.empty else pd.DataFrame()
        
    # Align to common index, compute returns, take last lookback rows
    returns = df.pct_change().tail(lookback)
    
    # Compute correlation
    corr = returns.corr(method='pearson')
    
    # Fill diagonal and clip
    np.fill_diagonal(corr.values, 1.0)
    corr = corr.clip(-1.0, 1.0)
    
    return corr


def compute_avg_correlation_to_portfolio(
    new_ticker: str,
    new_ticker_returns: pd.Series,
    existing_holdings: dict[str, pd.Series],
    lookback: int = CORRELATION_LOOKBACK
) -> float:
    """
    Compute average correlation of a NEW ticker to all
    existing portfolio holdings.
    """
    if not existing_holdings:
        return 0.0
        
    corrs = []
    new_ret = new_ticker_returns.tail(lookback)
    
    for tk, ret_series in existing_holdings.items():
        if tk == new_ticker:
            continue
        ex_ret = ret_series.tail(lookback)
        
        # align
        aligned = pd.concat([new_ret, ex_ret], axis=1).dropna()
        if len(aligned) > 10:
            c = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])
            if pd.notna(c):
                corrs.append(abs(c)) # absolute correlation for asymmetric assets
                
    if not corrs:
        return 0.0
        
    return float(np.mean(corrs))


def detect_correlation_clusters(
    corr_matrix: pd.DataFrame,
    threshold: float = CLUSTER_CORR_THRESHOLD
) -> list[tuple[str, str, float]]:
    """
    Identify pairs of holdings with dangerously high correlation.
    """
    clusters = []
    if corr_matrix.empty:
        return clusters
        
    cols = corr_matrix.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c = corr_matrix.iloc[i, j]
            if pd.notna(c) and abs(c) >= threshold:
                clusters.append((cols[i], cols[j], float(abs(c))))
                
    # sort descending
    clusters.sort(key=lambda x: x[2], reverse=True)
    return clusters


def compute_effective_n_positions(
    corr_matrix: pd.DataFrame,
    position_weights: dict[str, float]
) -> float:
    """
    Compute effective number of independent positions.
    """
    if corr_matrix.empty or not position_weights:
        return 0.0
        
    tickers = [t for t in corr_matrix.columns if t in position_weights]
    if not tickers:
        return 0.0
        
    w = np.array([position_weights[t] for t in tickers])
    # Normalize weights to sum to 1 for this subset
    if w.sum() > 0:
        w = w / w.sum()
    else:
        return 0.0
        
    corr_sub = corr_matrix.loc[tickers, tickers].values
    
    # port_var = w.T @ corr @ w
    port_var = w.T @ corr_sub @ w
    
    if port_var > 0:
        return 1.0 / port_var
    return float(len(tickers))


def recommend_trims(
    clustered_pairs: list[tuple[str, str, float]],
    position_returns: dict[str, float],
    position_sizes: dict[str, float]
) -> list[str]:
    """
    Given a list of highly correlated pairs, recommend which
    ticker in each pair to trim (not close entirely).
    """
    trims = set()
    
    for tk_a, tk_b, corr in clustered_pairs:
        if len(trims) >= 2:
            break
            
        ret_a = position_returns.get(tk_a, 0.0)
        ret_b = position_returns.get(tk_b, 0.0)
        
        # Trim the weaker performer
        if ret_a < ret_b:
            trims.add(tk_a)
        else:
            trims.add(tk_b)
            
    return list(trims)


def run_daily_correlation_check(
    holdings_price_history: dict[str, pd.Series],
    position_weights: dict[str, float],
    position_returns_21d: dict[str, float],
    report_dir: str = "monitoring/correlation/"
) -> CorrelationReport:
    """
    MASTER FUNCTION - Run full daily correlation analysis.
    """
    Path(report_dir).mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    
    n_pos = len(holdings_price_history)
    
    if n_pos < MIN_POSITIONS_FOR_CHECK:
        report = CorrelationReport(
            date=today,
            n_positions=n_pos,
            avg_pairwise_correlation=0.0,
            max_pairwise_correlation=0.0,
            correlation_matrix={},
            clustered_pairs=[],
            portfolio_is_concentrated=False,
            recommended_trims=[],
            effective_n_positions=float(n_pos)
        )
        return report
        
    corr_matrix = compute_rolling_correlation_matrix(holdings_price_history)
    effective_n = compute_effective_n_positions(corr_matrix, position_weights)
    clusters = detect_correlation_clusters(corr_matrix)
    
    # compute avg and max pairwise
    if len(corr_matrix.columns) > 1:
        # upper triangle without diagonal
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        vals = np.abs(corr_matrix.values[mask])
        vals = vals[~np.isnan(vals)]
        if len(vals) > 0:
            avg_corr = float(np.mean(vals))
            max_corr = float(np.max(vals))
        else:
            avg_corr = 0.0
            max_corr = 0.0
    else:
        avg_corr = 0.0
        max_corr = 0.0
        
    is_concentrated = (avg_corr > MAX_AVG_PAIRWISE_CORR) or (len(clusters) >= 2)
    
    trims = []
    if is_concentrated:
        trims = recommend_trims(clusters, position_returns_21d, position_weights)
        
    report = CorrelationReport(
        date=today,
        n_positions=n_pos,
        avg_pairwise_correlation=avg_corr,
        max_pairwise_correlation=max_corr,
        correlation_matrix=corr_matrix.to_dict(),
        clustered_pairs=clusters,
        portfolio_is_concentrated=is_concentrated,
        recommended_trims=trims,
        effective_n_positions=effective_n
    )
    
    # Save report
    report_file = os.path.join(report_dir, f"corr_report_{today}.json")
    try:
        import os
        tmp_file = f"{report_file}.tmp"
        with open(tmp_file, 'w') as f:
            json.dump(report.__dict__, f, indent=2)
        os.replace(tmp_file, report_file)
    except Exception as e:
        logger.warning(f"Could not save correlation report: {e}")
        
    logger.info(
        f"Correlation Check: {n_pos} pos, Eff. N: {effective_n:.1f}, "
        f"Avg Corr: {avg_corr:.2f}, Concentrated: {is_concentrated}"
    )
        
    return report
