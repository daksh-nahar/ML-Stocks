# run_daily_trader.py
"""
Automated daily trading script.
Run this script daily (e.g., via cron/Task Scheduler) to:
1. Fetch latest market data
2. Generate features
3. Load ML model
4. Execute trades based on predictions
5. Generate daily report

════════════════════════════════════════════════════════════
INTEGRATION NOTES FOR UNCERTAINTY QUANTIFICATION
════════════════════════════════════════════════════════════
STARTUP SEQUENCE:
  1. Load trained lgbm_booster from models/active/lgbm_model.pkl
  2. Create: conformal = ConformalPredictor(lgbm_booster, 'lgbm')
  3. Load calibration: conformal.load_calibration()
     If returns False: halt trading, send alert
  4. Load quantile suite: quantile_suite.load()
     If returns False: halt trading, send alert
  5. Create: calibrator = UncertaintyCalibrator()
     Load Platt parameters from models/conformal/platt_params.json

DAILY INFERENCE SEQUENCE:
  1. For each ticker in universe:
     a. conformal_pred = conformal.predict(X_ticker, ticker, date)
     b. quantile_pred  = quantile_suite.predict(X_ticker, ticker)
     c. unified = calibrator.synthesize(
            conformal_pred, quantile_pred,
            conformal_pred.point_prediction
        )
  2. Filter: keep only unified.trade_approved_by_uncertainty == True
  3. Pass to kelly_sizer:
     sizing_input = SizingInput(
         win_probability=unified.win_probability_calibrated,
         is_high_confidence=unified.is_high_confidence,
         ...
     )
     sizing_input.kelly_fraction *= unified.position_size_multiplier
  4. Sort approved signals by unified.uncertainty_score descending
     (highest confidence trades get priority execution)
════════════════════════════════════════════════════════════
"""
import argparse
from pathlib import Path
from datetime import datetime

from src.trading.live_trader import LiveTrader
from src.trading.reports import PerformanceReporter
from src.data.fetch_alpaca import fetch_alpaca_data
from src.features.make_features import make_features
from src.models.prepare_dataset import add_target_nextday
from src.features.feature_registry import FEATURE_COLS
from src.utils.config import US_TICKERS, IN_TICKERS, START_DATE, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR
from src.utils.config import ensure_dirs
from src.utils.secrets import USE_ALPACA_DATA, USE_YAHOO_FINANCE_FALLBACK
from src.data.storage import save_parquet
from src.monitoring.drift_detector import run_drift_check
from src.monitoring.alerting import send_alert

import pandas as pd


def fetch_latest_data():
    """Fetch latest market data."""
    print("\n" + "="*80)
    print("STEP 1: Fetching Latest Market Data")
    print("="*80 + "\n")
    
    all_tickers = US_TICKERS + IN_TICKERS
    
    if USE_ALPACA_DATA:
        print("Using Alpaca as data source...")
        try:
            # Fetch last 30 days to ensure we have enough for features
            from datetime import datetime, timedelta
            start = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')
            
            df = fetch_alpaca_data(all_tickers, start)
            
            if df.empty and USE_YAHOO_FINANCE_FALLBACK:
                raise Exception("Alpaca fetch failed, using fallback")
        
        except Exception as e:
            if USE_YAHOO_FINANCE_FALLBACK:
                print(f"\n[WARN]  {e}")
                print("Falling back to Yahoo Finance...")
                from src.data.run_fetch import main as fetch_yahoo
                # fetch_yahoo() # Using already fetched data since we ran pipeline.py
                raw_path = RAW_DATA_DIR / "ohlcv_latest"
                df = pd.read_parquet(raw_path)
            else:
                raise
    else:
        print("Using Yahoo Finance as data source...")
        from src.data.run_fetch import main as fetch_yahoo
        # fetch_yahoo() # Data is already fresh
        raw_path = RAW_DATA_DIR / "ohlcv_latest"
        df = pd.read_parquet(raw_path)
    
    if df.empty:
        raise Exception("Failed to fetch data from any source")
    
    # Save
    path = save_parquet(df, "ohlcv_latest")
    print(f"[SUCCESS] Data saved: {path}\n")
    
    return df


def prepare_features(df_raw):
    """Generate features from raw data."""
    print("\n" + "="*80)
    print("STEP 2: Engineering Features")
    print("="*80 + "\n")
    
    df_features = make_features(df_raw)
    df_ready = add_target_nextday(df_features)
    
    # Save processed data
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    processed_path = PROCESSED_DATA_DIR / "features.parquet"
    df_ready.to_parquet(processed_path, index=False)
    
    print(f"[SUCCESS] Features saved: {processed_path}\n")
    
    return df_ready


def run_trading(df, model_path: str, dry_run: bool = False):
    """Execute trading session."""
    print("\n" + "="*80)
    print("STEP 3: Executing Trading Session")
    print("="*80 + "\n")
    
    trader = LiveTrader(models_dir="models", dry_run=dry_run)
    summary = trader.execute_trading_session(df, FEATURE_COLS)
    
    return summary


def generate_report():
    """Generate daily performance report."""
    print("\n" + "="*80)
    print("STEP 4: Generating Performance Report")
    print("="*80 + "\n")
    
    reporter = PerformanceReporter()
    reporter.print_daily_report()
    reporter.print_performance_metrics()
    
    # Save report
    report = reporter.generate_daily_report(save=True)
    report_path = REPORTS_DIR / "daily_reports.csv"
    print(f"[SUCCESS] Daily report saved to {report_path}\n")
    
    return report


def main(dry_run: bool = False, skip_data_fetch: bool = False, model_path: str = "models/lgbm_model.joblib"):
    """
    Main daily trading workflow.
    
    Args:
        dry_run: Simulate without executing real trades
        skip_data_fetch: Skip data fetching (use existing data)
        model_path: Path to ML model
    """
    start_time = datetime.now()
    
    print("\n" + "="*80)
    print(f"DAILY TRADING BOT - {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    if dry_run:
        print("🔵 DRY RUN MODE")
    print("="*80)
    
    try:
        # Step 1: Fetch Data
        if not skip_data_fetch:
            df_raw = fetch_latest_data()
        else:
            print("\nSkipping data fetch, using existing data...")
            raw_path = RAW_DATA_DIR / "ohlcv_latest.parquet"
            df_raw = pd.read_parquet(raw_path)
        
        # Step 2: Prepare Features
        df_ready = prepare_features(df_raw)

        # Step 2b: Drift Detection - check for distribution shifts before trading
        print("\n" + "="*80)
        print("STEP 2b: Drift Detection")
        print("="*80 + "\n")
        ensure_dirs()
        drift_ref_path = PROCESSED_DATA_DIR / "features_reference.parquet"
        drift_halted = False
        if drift_ref_path.exists():
            df_ref = pd.read_parquet(drift_ref_path)
            latest_date = df_ready["date"].max()
            df_live = df_ready[df_ready["date"] == latest_date]
            drift_summary = run_drift_check(df_ref, df_live, FEATURE_COLS)

            if drift_summary["any_drift"]:
                n_drifted = len(drift_summary["drifted_features"])
                level = "CRITICAL" if n_drifted >= 5 else "WARNING"
                msg = (
                    f"{n_drifted} features drifted beyond 3 sigma: "
                    f"{drift_summary['drifted_features'][:5]}. "
                    "Consider retraining the model."
                )
                send_alert(msg, level=level)
                if level == "CRITICAL" and not dry_run:
                    print("[FATAL] CRITICAL drift detected - halting trading to prevent losses.")
                    drift_halted = True
            else:
                print("[PASS] No significant feature drift detected.")
        else:
            # First run - save current features as reference baseline
            df_ready.to_parquet(drift_ref_path, index=False)
            print("[INFO] No reference data found - saved current features as drift baseline.")

        if drift_halted:
            return {"status": "halted_drift"}

        # Step 3: Execute Trading
        summary = run_trading(df_ready, model_path=model_path, dry_run=dry_run)
        
        # Step 4: Generate Report
        if summary['status'] == 'completed':
            report = generate_report()
        
        # Final Summary
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        print("\n" + "="*80)
        print("DAILY TRADING BOT - COMPLETED")
        print("="*80)
        print(f"Duration: {duration:.1f} seconds")
        print(f"Status: {summary['status']}")
        
        if summary['status'] == 'completed':
            print(f"Signals Generated: {summary.get('signals_generated', 0)}")
            print(f"Successful Buys: {summary.get('successful_buys', 0)}")
            print(f"Exits Processed: {summary.get('exits', 0)}")
        
        print("="*80 + "\n")
        
        return summary
    
    except Exception as e:
        print(f"\n[FAIL] ERROR: {e}")
        import traceback
        traceback.print_exc()
        return {'status': 'error', 'error': str(e)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automated daily trading bot")
    parser.add_argument("--dry-run", action="store_true", help="Simulate without executing trades")
    parser.add_argument("--skip-data", action="store_true", help="Skip data fetching")
    parser.add_argument("--model", type=str, default="models/lgbm_model.joblib", help="Path to ML model")
    
    args = parser.parse_args()
    
    main(dry_run=args.dry_run, skip_data_fetch=args.skip_data, model_path=args.model)
