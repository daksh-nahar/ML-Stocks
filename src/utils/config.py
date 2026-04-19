from pathlib import Path

# Project Structure
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = DATA_DIR / "reports"
TRADES_DIR = DATA_DIR / "trades"

# New data layer directories
ALTERNATIVE_DATA_DIR = DATA_DIR / "alternative"
LINEAGE_DIR = DATA_DIR / "lineage"
FEATURES_DIR = DATA_DIR / "features"

def ensure_dirs():
    """Explicitly create all project data directories. Call from entry points only."""
    for d in [
        RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, TRADES_DIR,
        ALTERNATIVE_DATA_DIR, LINEAGE_DIR, FEATURES_DIR,
        ALTERNATIVE_DATA_DIR / "earnings",
        ALTERNATIVE_DATA_DIR / "options",
        ALTERNATIVE_DATA_DIR / "fundamentals",
        ALTERNATIVE_DATA_DIR / "macro",
        DATA_DIR / "raw" / "bars",
        DATA_DIR / "processed" / "bars",
    ]:
        d.mkdir(parents=True, exist_ok=True)

# Top US Tech & S&P 500 Heavyweights
US_TICKERS = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "BRK-B", "LLY", "AVGO",
    "JPM", "XOM", "UNH", "V", "PG", "COST", "JNJ", "HD", "MA", "ABBV"
]

MACRO_TICKERS = [
    # Equities
    "SPY", "QQQ", "IWM", "MDY", "XLF", "XLE", "XLK", "XLV", "XLI", "XLY", "XLP",
    # Fixed Income
    "TLT", "IEF", "SHY", "HYG", "LQD", "EMB",
    # Commodities
    "GLD", "SLV", "USO", "DBA",
    # Volatility
    "VXX", "^VIX",
    # Currency
    "UUP", "FXE", "FXY"
]

# Top Nifty 50 Components
IN_TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "BHARTIARTL.NS",
    "SBIN.NS", "HINDUNILVR.NS", "ITC.NS", "LT.NS", "BAJFINANCE.NS", "AXISBANK.NS",
    "MARUTI.NS", "KOTAKBANK.NS", "SUNPHARMA.NS", "ULTRACEMCO.NS",
    "TITAN.NS", "ADANIENT.NS", "ONGC.NS"
]

START_DATE = "2015-01-01"  # Extended history for better training

