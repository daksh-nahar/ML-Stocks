# tests/test_quality_checker.py
"""
Unit tests for DataQualityChecker with synthetic corrupt data.

Tests every critical and warning check with deliberately crafted
data that triggers each validation rule.
"""
import numpy as np
import pandas as pd
import pytest

from src.data.quality_checker import DataQualityChecker, QualityReport


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def clean_df() -> pd.DataFrame:
    """Generate a clean OHLCV dataset that passes all checks."""
    dates = pd.bdate_range("2022-01-03", periods=600, freq="B")
    np.random.seed(42)

    # Simulate a random walk for realistic prices
    returns = np.random.normal(0.0005, 0.015, len(dates))
    prices = 100 * np.cumprod(1 + returns)

    df = pd.DataFrame(
        {
            "ticker": "TEST",
            "date": dates,
            "open": prices * (1 + np.random.uniform(-0.005, 0.005, len(dates))),
            "high": prices * (1 + np.random.uniform(0.001, 0.02, len(dates))),
            "low": prices * (1 - np.random.uniform(0.001, 0.02, len(dates))),
            "close": prices,
            "volume": np.random.randint(100_000, 10_000_000, len(dates)),
        }
    )
    # Ensure high >= open, close, low
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1) * 1.001
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1) * 0.999
    return df


@pytest.fixture
def checker() -> DataQualityChecker:
    return DataQualityChecker(mode="training")


@pytest.fixture
def deploy_checker() -> DataQualityChecker:
    return DataQualityChecker(mode="deploy")


# ---------------------------------------------------------------------------
# Test: Clean data passes
# ---------------------------------------------------------------------------

class TestCleanData:
    def test_clean_data_passes(self, checker: DataQualityChecker, clean_df: pd.DataFrame):
        report = checker.validate(clean_df)
        assert report.passed is True
        assert report.score > 0.8
        assert len(report.critical_failures) == 0

    def test_empty_df_fails(self, checker: DataQualityChecker):
        report = checker.validate(pd.DataFrame())
        assert report.passed is False
        assert report.score == 0.0

    def test_none_df_fails(self, checker: DataQualityChecker):
        report = checker.validate(None)
        assert report.passed is False

    def test_missing_columns_fails(self, checker: DataQualityChecker):
        df = pd.DataFrame({"ticker": ["AAPL"], "date": ["2023-01-01"]})
        report = checker.validate(df)
        assert report.passed is False
        assert any("Missing required columns" in f for f in report.critical_failures)


# ---------------------------------------------------------------------------
# Test: Check 1 — OHLCV sanity
# ---------------------------------------------------------------------------

class TestOHLCVSanity:
    def test_high_less_than_low(self, checker: DataQualityChecker, clean_df: pd.DataFrame):
        df = clean_df.copy()
        # Inject 5 rows where high < low
        df.loc[0:4, "high"] = df.loc[0:4, "low"] - 1.0
        report = checker.validate(df)
        assert report.rows_rejected >= 5
        assert any("high < low" in f for f in report.critical_failures)

    def test_negative_close(self, checker: DataQualityChecker, clean_df: pd.DataFrame):
        df = clean_df.copy()
        df.loc[10, "close"] = -5.0
        report = checker.validate(df)
        assert report.rows_rejected >= 1

    def test_zero_close(self, checker: DataQualityChecker, clean_df: pd.DataFrame):
        df = clean_df.copy()
        df.loc[10, "close"] = 0.0
        report = checker.validate(df)
        assert report.rows_rejected >= 1

    def test_negative_volume(self, checker: DataQualityChecker, clean_df: pd.DataFrame):
        df = clean_df.copy()
        df.loc[10, "volume"] = -100
        report = checker.validate(df)
        assert report.rows_rejected >= 1


# ---------------------------------------------------------------------------
# Test: Check 2 — Timestamp integrity
# ---------------------------------------------------------------------------

class TestTimestampIntegrity:
    def test_duplicate_timestamps(self, checker: DataQualityChecker, clean_df: pd.DataFrame):
        df = clean_df.copy()
        # Duplicate first row
        dup = df.iloc[0:1].copy()
        df = pd.concat([df, dup], ignore_index=True)
        report = checker.validate(df)
        assert any("duplicate" in f.lower() for f in report.critical_failures)

    def test_future_timestamps(self, checker: DataQualityChecker, clean_df: pd.DataFrame):
        df = clean_df.copy()
        df.loc[0, "date"] = pd.Timestamp("2099-01-01")
        report = checker.validate(df)
        assert any("future" in f.lower() for f in report.critical_failures)


# ---------------------------------------------------------------------------
# Test: Check 3 — Corporate action detection
# ---------------------------------------------------------------------------

class TestCorporateActions:
    def test_unadjusted_split_detection(self, checker: DataQualityChecker, clean_df: pd.DataFrame):
        df = clean_df.copy()
        # Inject a -50% overnight drop (simulated unadjusted split)
        idx = 100
        df.loc[df.index[idx], "close"] = df.loc[df.index[idx - 1], "close"] * 0.45
        report = checker.validate(df)
        assert any("corporate action" in f.lower() for f in report.critical_failures)
        assert report.rows_flagged > 0


# ---------------------------------------------------------------------------
# Test: Check 4 — Price continuity
# ---------------------------------------------------------------------------

class TestPriceContinuity:
    def test_frozen_prices(self, checker: DataQualityChecker, clean_df: pd.DataFrame):
        df = clean_df.copy()
        # Set 10 consecutive identical closes, keeping OHLCV sanity
        frozen_price = 150.0
        df.loc[df.index[50:60], "close"] = frozen_price
        df.loc[df.index[50:60], "open"] = frozen_price
        df.loc[df.index[50:60], "high"] = frozen_price + 1.0
        df.loc[df.index[50:60], "low"] = frozen_price - 1.0
        report = checker.validate(df)
        assert any("frozen" in f.lower() for f in report.critical_failures)

    def test_zero_volume_days(self, checker: DataQualityChecker, clean_df: pd.DataFrame):
        df = clean_df.copy()
        df.loc[df.index[20:23], "volume"] = 0
        report = checker.validate(df)
        assert any("zero-volume" in f.lower() for f in report.critical_failures)


# ---------------------------------------------------------------------------
# Test: Check 5 — Minimum history
# ---------------------------------------------------------------------------

class TestMinHistory:
    def test_insufficient_training_history(self, checker: DataQualityChecker):
        dates = pd.bdate_range("2023-01-03", periods=100, freq="B")
        df = pd.DataFrame(
            {
                "ticker": "SHORT",
                "date": dates,
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.5,
                "volume": 1_000_000,
            }
        )
        report = checker.validate(df)
        assert any("trading days" in f for f in report.critical_failures)

    def test_sufficient_deploy_history(self, deploy_checker: DataQualityChecker):
        dates = pd.bdate_range("2023-01-03", periods=100, freq="B")
        df = pd.DataFrame(
            {
                "ticker": "OK",
                "date": dates,
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.5,
                "volume": 1_000_000,
            }
        )
        report = deploy_checker.validate(df)
        # 100 days > 63 minimum for deploy mode
        assert not any("trading days" in f for f in report.critical_failures)


# ---------------------------------------------------------------------------
# Test: Check 6 — Volume anomalies
# ---------------------------------------------------------------------------

class TestVolumeAnomalies:
    def test_volume_spike(self, checker: DataQualityChecker, clean_df: pd.DataFrame):
        df = clean_df.copy()
        # Inject extreme volume spike
        df.loc[df.index[200], "volume"] = df["volume"].mean() * 100
        report = checker.validate(df)
        assert any("volume spike" in w.lower() for w in report.warnings)


# ---------------------------------------------------------------------------
# Test: Check 7 — Spread sanity
# ---------------------------------------------------------------------------

class TestSpreadSanity:
    def test_wide_intraday_range(self, checker: DataQualityChecker, clean_df: pd.DataFrame):
        df = clean_df.copy()
        # Make a bar with 50% intraday range
        idx = 100
        df.loc[df.index[idx], "high"] = df.loc[df.index[idx], "close"] * 1.5
        df.loc[df.index[idx], "low"] = df.loc[df.index[idx], "close"] * 0.5
        report = checker.validate(df)
        assert any("intraday range" in w.lower() for w in report.warnings)


# ---------------------------------------------------------------------------
# Test: Check 9 — Statistical outliers
# ---------------------------------------------------------------------------

class TestStatisticalOutliers:
    def test_outlier_detection(self, checker: DataQualityChecker, clean_df: pd.DataFrame):
        df = clean_df.copy()
        # Inject an extreme price outlier
        df.loc[df.index[100], "close"] = df["close"].median() * 50
        # Also fix high to keep OHLCV sanity
        df.loc[df.index[100], "high"] = df.loc[df.index[100], "close"] * 1.01
        report = checker.validate(df)
        assert any("outlier" in w.lower() for w in report.warnings)


# ---------------------------------------------------------------------------
# Test: Check 10 — Cross-source consistency
# ---------------------------------------------------------------------------

class TestCrossSource:
    def test_price_divergence(self, checker: DataQualityChecker, clean_df: pd.DataFrame):
        primary = clean_df.copy()
        secondary = clean_df.copy()
        # Coerce dates to UTC so cross-source index intersection works
        # (validate() coerces primary dates to UTC internally)
        secondary["date"] = pd.to_datetime(secondary["date"], utc=True)
        # Diverge close prices by 1% (exceeds 0.1% tolerance)
        secondary["close"] = secondary["close"] * 1.01
        report = checker.validate(primary, cross_source_df=secondary)
        assert any("cross-source" in w.lower() for w in report.warnings)

    def test_no_divergence(self, checker: DataQualityChecker, clean_df: pd.DataFrame):
        primary = clean_df.copy()
        secondary = clean_df.copy()
        secondary["date"] = pd.to_datetime(secondary["date"], utc=True)
        # Identical data → no warning
        report = checker.validate(primary, cross_source_df=secondary)
        assert not any("cross-source" in w.lower() for w in report.warnings)


# ---------------------------------------------------------------------------
# Test: Score computation
# ---------------------------------------------------------------------------

class TestScoring:
    def test_perfect_score(self, checker: DataQualityChecker, clean_df: pd.DataFrame):
        report = checker.validate(clean_df)
        assert report.score > 0.7

    def test_zero_score_on_empty(self, checker: DataQualityChecker):
        report = checker.validate(pd.DataFrame())
        assert report.score == 0.0

    def test_score_degrades_with_warnings(self, checker: DataQualityChecker, clean_df: pd.DataFrame):
        # Clean score
        clean_report = checker.validate(clean_df)

        # Inject many volume spikes → lots of warnings
        df = clean_df.copy()
        spike_indices = df.index[50:70]
        df.loc[spike_indices, "volume"] = df["volume"].mean() * 100
        warned_report = checker.validate(df)

        # Score should be lower with warnings
        assert warned_report.score <= clean_report.score

    def test_summary_string(self, checker: DataQualityChecker, clean_df: pd.DataFrame):
        report = checker.validate(clean_df)
        summary = report.summary()
        assert "Quality Report" in summary
        assert "PASSED" in summary or "FAILED" in summary
