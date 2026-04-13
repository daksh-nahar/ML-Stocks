import pandas as pd
import numpy as np

# Regimes mapping
REGIME_MAP = {
    0: 'BULL',
    1: 'BEAR',
    2: 'HIGH_VOL',
    3: 'SIDEWAYS'
}

def detect_regime(df: pd.DataFrame) -> pd.DataFrame:
    """
    Classify the current market regime based on SPY and VIX thresholds.
    BULL: SPY 50d SMA > 200d SMA AND VIX < 20
    BEAR: SPY 50d SMA < 200d SMA AND VIX > 25
    HIGH_VOL: VIX > 30 (overrides bull/bear)
    SIDEWAYS: everything else
    
    Returns DataFrame with new columns:
        - market_regime_label (str)
        - market_regime (int: 0=BULL, 1=BEAR, 2=HIGH_VOL, 3=SIDEWAYS)
        - regime_BULL (int: one-hot)
        - regime_BEAR (int: one-hot)
        - regime_HIGH_VOL (int: one-hot)
        - regime_SIDEWAYS (int: one-hot)
    """
    df = df.copy()

    # Need 'spy_50d_above_200d' and 'vix_level'
    # If they are missing, fallback to SIDEWAYS
    if 'spy_50d_above_200d' not in df.columns or 'vix_level' not in df.columns:
        df['market_regime'] = 3
        df['market_regime_label'] = 'SIDEWAYS'
        df['regime_BULL'] = 0
        df['regime_BEAR'] = 0
        df['regime_HIGH_VOL'] = 0
        df['regime_SIDEWAYS'] = 1
        return df

    # Define conditions mapping
    is_bull = (df['spy_50d_above_200d'] == 1) & (df['vix_level'] < 20)
    is_bear = (df['spy_50d_above_200d'] == 0) & (df['vix_level'] > 25)
    is_high_vol = df['vix_level'] > 30

    # Ordered assignment (later operations override earlier ones)
    df['market_regime'] = 3 # Default SIDEWAYS
    df.loc[is_bull, 'market_regime'] = 0
    df.loc[is_bear, 'market_regime'] = 1
    # HIGH_VOL overrides bull and bear
    df.loc[is_high_vol, 'market_regime'] = 2

    # Map back to string
    df['market_regime_label'] = df['market_regime'].map(REGIME_MAP)

    # One hot encoding
    df['regime_BULL'] = (df['market_regime'] == 0).astype(int)
    df['regime_BEAR'] = (df['market_regime'] == 1).astype(int)
    df['regime_HIGH_VOL'] = (df['market_regime'] == 2).astype(int)
    df['regime_SIDEWAYS'] = (df['market_regime'] == 3).astype(int)

    return df
