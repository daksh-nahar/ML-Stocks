import pytest
import pandas as pd
from tests.test_features import generate_single_ticker_data
from src.features.make_features import make_features


def test_no_lookahead_bias():
    """
    Simulates walk-forward execution to guarantee there is ZERO
    future data leakage (lookahead bias) in the feature generation.
    """
    df = generate_single_ticker_data(num_days=300, seed=42)

    # 1. Compute features over full timeline
    full_features = make_features(df, ticker="FULL")

    # 2. Slice off the last 5 days
    dates = sorted(df.index)
    last_train_date = dates[-6]
    df_slice = df.loc[:last_train_date].copy()

    # 3. Compute features up to T-5 (simulate live execution at time T-5)
    slice_features = make_features(df_slice, ticker="SLICE")

    # Extract the exact row for T-5 from BOTH runs
    t_minus_5_full = full_features.loc[[last_train_date]]
    t_minus_5_slice = slice_features.loc[[last_train_date]]

    assert len(t_minus_5_full) > 0, "No features generated for evaluation date."
    assert len(t_minus_5_full) == len(t_minus_5_slice), "Mismatched row counts."

    # Compare every feature column
    check_cols = [c for c in t_minus_5_full.columns if c not in ["date", "ticker"]]

    for col in check_cols:
        full_val = t_minus_5_full[col].values
        slice_val = t_minus_5_slice[col].values

        pd.testing.assert_series_equal(
            pd.Series(full_val),
            pd.Series(slice_val),
            check_exact=False,
            atol=1e-5,
            rtol=1e-5,
            obj=f"Lookahead leak detected in feature: {col}",
        )
