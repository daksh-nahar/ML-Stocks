import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath('src'))
from features.make_features import make_features
from features.feature_registry import FEATURE_COLUMNS

# Generate dummy data
dates = pd.date_range("2010-01-01", periods=1000, freq="B")
np.random.seed(42)
returns = np.random.normal(0, 0.01, 1000)
prices = 100 * np.exp(np.cumsum(returns))
df = pd.DataFrame({
    "open": prices * np.random.uniform(0.99, 1.01, 1000),
    "high": prices * np.random.uniform(1.0, 1.02, 1000),
    "low": prices * np.random.uniform(0.98, 1.0, 1000),
    "close": prices,
    "volume": np.random.uniform(1e5, 1e6, 1000)
}, index=dates)

try:
    df_out = make_features(df, "DUMMY")
    missing_cols = set(FEATURE_COLUMNS) - set(df_out.columns)
    if missing_cols:
        print(f"FAILED: Missing columns {missing_cols}")
    else:
        print("SUCCESS! Output shape:", df_out.shape)
        print("NaN count:", df_out.isna().sum().sum())
except Exception as e:
    import traceback
    traceback.print_exc()
