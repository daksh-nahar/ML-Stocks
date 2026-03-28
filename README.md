# ML Stocks

Machine Learning project for **stock market analysis, backtesting, and live paper trading** — built to production-grade standards.

## 🚀 Features

- 📊 **ML-Based Stock Prediction**: Train LightGBM/XGBoost models on historical data
- 📈 **Advanced Technical Indicators**: MACD, RSI, Bollinger Bands, ATR, VWAP, Stochastic, OBV, and more
- 🌐 **Regime-Aware Modeling**: Automatic low/mid/high volatility market regime detection
- 🔄 **Realistic Walk-Forward Backtesting**: Commission + slippage cost modeling, max drawdown, win rate
- 🤖 **Automated Paper Trading**: Execute trades on Alpaca based on ML predictions
- 📉 **Multi-Layer Risk Management**: Position sizing, stop-loss, daily loss limits
- 🧠 **SHAP Explainability**: Top feature contributions saved per model training run
- 📦 **MLflow Model Versioning**: Every training run tracked with params, metrics, and artifacts
- 🔍 **Drift Detection**: Feature + prediction distribution monitoring before each trading session
- 🚨 **Alerting**: Console warnings + optional email alerts on drift or anomalies
- 📁 **Trade Logging & Reporting**: Full audit trail for every trade

## Project Structure

```
ml-stocks/
├── src/
│   ├── data/          # Data acquisition (Yahoo Finance & Alpaca)
│   ├── features/      # Feature engineering + feature registry
│   ├── models/        # Model training (LGBM, XGBoost), regime detector
│   ├── backtest/      # Walk-forward backtesting with cost modeling
│   ├── trading/       # Live trading (Alpaca integration), risk manager
│   ├── monitoring/    # Drift detection + alerting
│   └── utils/         # Configuration, secrets
├── tests/             # Pytest test suite (23+ tests, no API calls)
├── data/              # Data storage (gitignored)
├── models/            # Trained ML models (gitignored)
├── notebooks/         # Exploration and research
├── pipeline.py        # Main training/backtesting pipeline
├── run_daily_trader.py # Automated daily trading bot
└── pyproject.toml     # Canonical dependency manifest
```

## Setup

1. **Create and activate virtual environment**:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate    # Windows
   source .venv/bin/activate # macOS/Linux
   ```

2. **Install dependencies**:
   ```bash
   pip install -e ".[dev]"
   ```

3. **Configure credentials** — copy `.env.example` to `.env` and fill in:
   ```
   ALPACA_API_KEY=your_key_here
   ALPACA_SECRET_KEY=your_secret_here
   ALPACA_BASE_URL=https://paper-api.alpaca.markets
   ENABLE_LIVE_TRADING=true
   # Optional alerting
   ALERT_SMTP_HOST=smtp.gmail.com
   ALERT_SMTP_PORT=587
   ALERT_SMTP_USER=you@gmail.com
   ALERT_SMTP_PASS=your_app_password
   ALERT_EMAIL_TO=alerts@yourdomain.com
   ```

## Usage

### Train Model & Backtest
```bash
# Default (LGBM) — includes regime detection, SHAP, MLflow logging
python pipeline.py

# With XGBoost
python pipeline.py --model xgb

# With Optuna hyperparameter tuning
python pipeline.py --tune
```

### Live Paper Trading
```bash
# Dry run (simulation, no orders placed)
python pipeline.py --live-trade --dry-run

# Live paper trading (real orders on Alpaca paper endpoint)
python pipeline.py --live-trade
```

### Automated Daily Trading
```bash
# Full workflow: fetch data → drift check → features → execute trades → report
python run_daily_trader.py

python run_daily_trader.py --dry-run      # Simulation
python run_daily_trader.py --skip-data    # Use existing data
```

### Run Tests
```bash
pytest tests/ -v
```

### MLflow UI
```bash
mlflow ui
# Open http://127.0.0.1:5000 to browse experiment runs
```

### Performance Dashboard
```bash
python -m src.trading.dashboard
# Open data/reports/dashboard.html
```

## Risk Management

Multiple safety layers are enforced before every trade:

| Guard | Default | Customisable |
|---|---|---|
| Max position size | 10% of portfolio | `.env` |
| Max simultaneous positions | 20 | `.env` |
| Stop loss per position | -5% | `.env` |
| Daily loss halt | -2% | `.env` |
| Drift detection halt | ≥5 features > 3σ | `drift_detector.py` |

## Configuration

- **Tickers & dates**: `src/utils/config.py`
- **Risk limits**: `.env`
- **Drift thresholds**: `src/monitoring/drift_detector.py`
- **Alert channels**: `.env`

## Disclaimer

⚠️ **This is for educational purposes only.** The system uses Alpaca's paper trading (virtual money). Always test thoroughly before considering any real trading. Past performance does not guarantee future results.

## License

MIT License — See LICENSE file for details.
