import pandas as pd
from pathlib import Path
import logging

from src.data.run_fetch import main as run_fetch
from src.features.make_features import make_features
from src.models.prepare_dataset import add_target_nextday
from src.models.train_lgbm import train_eval as train_lgbm
from src.features.feature_registry import FEATURE_COLS
from src.models.train_xgb import train_eval as train_xgb
from src.backtest.walkforward import simulate_backtest, print_performance
from src.backtest.monte_carlo import validate_backtest, print_validation_report
from src.utils.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, MODELS_DIR
from src.utils.config import ensure_dirs
import argparse

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_pipeline(model_type="lgbm", tune_hyperparams=False):
    ensure_dirs()  # Create all data/model directories explicitly
    # 1. Fetch Data
    logger.info("Step 1: Fetching data...")
    # run_fetch()
    
    # Try new partitioned storage first, fall back to legacy flat file
    df_raw = None
    try:
        from src.data.storage import StorageManager
        sm = StorageManager()
        df_raw = sm.read_bars(layer="raw")
        if not df_raw.empty:
            logger.info(f"Loaded {len(df_raw)} rows from partitioned storage")
            # Rename columns for compatibility if needed
            if "date" in df_raw.columns:
                df_raw["date"] = pd.to_datetime(df_raw["date"]).dt.tz_localize(None)
    except Exception as e:
        logger.debug(f"Partitioned read failed, trying legacy: {e}")

    if df_raw is None or df_raw.empty:
        raw_path = RAW_DATA_DIR / "ohlcv_latest"
        if not raw_path.exists():
            logger.error("Raw data not found. Fetching might have failed.")
            return
        df_raw = pd.read_parquet(raw_path)

    # 2. Load and Make Features
    logger.info("Step 2: Engineering features...")
    df_features = make_features(df_raw)
    
    # 3. Prepare Dataset (Add Target)
    logger.info("Step 3: Preparing dataset (adding target)...")
    df_ready = add_target_nextday(df_features)
    
    # Save processed data
    processed_dir = PROCESSED_DATA_DIR
    processed_dir.mkdir(parents=True, exist_ok=True)
    processed_path = processed_dir / "features.parquet"
    df_ready.dropna(subset=["y"]).to_parquet(processed_path, index=False)
    logger.info(f"Processed data saved to {processed_path}")

    # 4. Train Model
    logger.info(f"Step 4: Training and evaluating {model_type} model...")
    # Prevent Data Leakage: Chronological split
    df_ready = df_ready.sort_values(by="date")
    unique_dates = df_ready['date'].unique()
    split_idx = int(len(unique_dates) * 0.8)
    split_date = unique_dates[split_idx]
    
    df_train = df_ready[df_ready['date'] <= split_date]
    df_test = df_ready[df_ready['date'] > split_date]
    
    logger.info(f"Training on dates up to {pd.to_datetime(split_date).strftime('%Y-%m-%d')}. Backtesting on OOS data.")

    if model_type == "xgb":
        model = train_xgb(df_train)
    else:
        models = train_lgbm(df_train, tune_hyperparams=tune_hyperparams)
        # Use GLOBAL model for backtest
        model = models.get("GLOBAL") if isinstance(models, dict) else models

    
    # 5. Backtest
    logger.info("Step 5: Running backtest simulation (Out-of-sample)...")
    backtest_stats, df_signals = simulate_backtest(df_test, model, FEATURE_COLS)
    print_performance(backtest_stats)

    # 6. Monte Carlo Validation
    logger.info("Step 6: Monte Carlo statistical validation...")
    mc_results = validate_backtest(backtest_stats)
    print_validation_report(mc_results)

    # 7. Generate Buy List for the latest date
    logger.info("Step 7: Generating Buy List for the latest date...")
    latest_date = df_signals['date'].max()
    buy_list = df_signals[
        (df_signals['date'] == latest_date) & 
        (df_signals['signal'] == 1)
    ]

    print(f"\n--- {model_type.upper()} BUY LIST FOR {latest_date.date()} ---")
    if buy_list.empty:
        print("No buy signals generated for the latest date.")
    else:
        for _, row in buy_list.iterrows():
            print(f"TICKER: {row['ticker']:10} | Probability: {row['prob']:.2%}")
    print("------------------------------------------\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="lgbm", choices=["lgbm", "xgb"], help="Model type to use")
    parser.add_argument("--tune", action="store_true", help="Enable hyperparameter tuning with Optuna")
    args = parser.parse_args()
    
    # Standard backtest mode
    run_pipeline(model_type=args.model, tune_hyperparams=args.tune)
