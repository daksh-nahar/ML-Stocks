# src/utils/secrets.py
"""
Environment variable loader for secure credential management.
"""
import os
from pathlib import Path
from dotenv import load_dotenv
from typing import Optional

# Load .env file from project root
project_root = Path(__file__).parent.parent.parent
env_path = project_root / ".env"

if env_path.exists():
    load_dotenv(env_path)
else:
    print(f"Warning: .env file not found at {env_path}")


def get_env(key: str, default: Optional[str] = None, required: bool = False) -> str:
    """
    Get environment variable with optional default and validation.
    
    Args:
        key: Environment variable name
        default: Default value if not found
        required: Raise error if not found and no default
        
    Returns:
        Environment variable value
        
    Raises:
        ValueError: If required variable is missing
    """
    value = os.getenv(key, default)
    
    if value is None and required:
        raise ValueError(f"Required environment variable '{key}' is not set. Please check your .env file.")
    
    return value


# Alpaca Configuration
ALPACA_API_KEY = get_env("ALPACA_API_KEY", required=True)
ALPACA_SECRET_KEY = get_env("ALPACA_SECRET_KEY", required=True)
ALPACA_BASE_URL = get_env("ALPACA_BASE_URL", default="https://paper-api.alpaca.markets")

# Trading Configuration
ENABLE_LIVE_TRADING = get_env("ENABLE_LIVE_TRADING", default="false").lower() == "true"
MAX_POSITION_SIZE_PCT = float(get_env("MAX_POSITION_SIZE_PCT", default="10.0"))
MAX_POSITIONS = int(get_env("MAX_POSITIONS", default="20"))
STOP_LOSS_PCT = float(get_env("STOP_LOSS_PCT", default="5.0"))
DAILY_LOSS_LIMIT_PCT = float(get_env("DAILY_LOSS_LIMIT_PCT", default="2.0"))

# Data Source Configuration
USE_ALPACA_DATA = get_env("USE_ALPACA_DATA", default="true").lower() == "true"
USE_YAHOO_FINANCE_FALLBACK = get_env("USE_YAHOO_FINANCE_FALLBACK", default="true").lower() == "true"

# Polygon.io (optional – Tier 2 data source)
POLYGON_API_KEY = get_env("POLYGON_API_KEY", default=None)

# FRED API (optional – economic calendar data)
FRED_API_KEY = get_env("FRED_API_KEY", default=None)

# SEC EDGAR User-Agent (optional – insider transactions)
SEC_EDGAR_USER_AGENT = get_env("SEC_EDGAR_USER_AGENT", default="MLStocks/1.0 (contact@example.com)")

# Notification Settings
ENABLE_EMAIL_ALERTS = get_env("ENABLE_EMAIL_ALERTS", default="false").lower() == "true"
NOTIFICATION_EMAIL = get_env("NOTIFICATION_EMAIL", default=None)


def validate_config():
    """Validate that all required configuration is present."""
    errors = []
    
    if not ALPACA_API_KEY:
        errors.append("ALPACA_API_KEY is required")
    if not ALPACA_SECRET_KEY:
        errors.append("ALPACA_SECRET_KEY is required")
    
    if ENABLE_EMAIL_ALERTS and not NOTIFICATION_EMAIL:
        errors.append("NOTIFICATION_EMAIL is required when ENABLE_EMAIL_ALERTS is true")
    
    if errors:
        raise ValueError(f"Configuration errors:\n" + "\n".join(f"  - {e}" for e in errors))
    
    print("[SUCCESS] Configuration validated successfully")

    # Report optional data sources
    if POLYGON_API_KEY:
        print("  Polygon.io: configured")
    else:
        print("  Polygon.io: not configured (Tier 2 data unavailable)")
    
    if FRED_API_KEY:
        print("  FRED API: configured")
    else:
        print("  FRED API: not configured (economic calendar unavailable)")


if __name__ == "__main__":
    # Test configuration loading
    validate_config()
    print(f"\nAlpaca API Key: {ALPACA_API_KEY[:10]}...")
    print(f"Base URL: {ALPACA_BASE_URL}")
    print(f"Live Trading Enabled: {ENABLE_LIVE_TRADING}")
    print(f"Max Positions: {MAX_POSITIONS}")
    print(f"Max Position Size: {MAX_POSITION_SIZE_PCT}%")
    print(f"Stop Loss: {STOP_LOSS_PCT}%")
    print(f"Daily Loss Limit: {DAILY_LOSS_LIMIT_PCT}%")
