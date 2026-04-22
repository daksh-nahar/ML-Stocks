# tests/test_data_orchestrator.py
"""
Unit tests for DataOrchestrator, CircuitBreaker, and source telemetry.

Uses mock data sources to test tier fallthrough, quality rejection,
circuit breaker state transitions, and batch fetching.
"""
import numpy as np
import pandas as pd
import pytest
import time

from src.data.data_orchestrator import (
    CircuitBreaker,
    DataOrchestrator,
    DataResult,
    DataUnavailableError,
    SourceTelemetry,
)
from src.data.quality_checker import DataQualityChecker


# ---------------------------------------------------------------------------
# Mock data sources
# ---------------------------------------------------------------------------

class MockSuccessSource:
    """A data source that always succeeds with clean data."""

    name = "mock_success"

    def fetch(self, symbol, start, end, timeframe="1Day"):
        dates = pd.bdate_range(start, end)
        if len(dates) == 0:
            dates = pd.bdate_range(start, periods=100)
        n = min(len(dates), 100)
        dates = dates[:n]
        # Generate varied prices to avoid frozen-price quality check failure
        np.random.seed(hash(symbol) % 2**31)
        returns = np.random.normal(0.0005, 0.01, n)
        prices = 100.0 * np.cumprod(1 + returns)
        highs = prices * (1 + np.abs(np.random.normal(0.005, 0.003, n)))
        lows = prices * (1 - np.abs(np.random.normal(0.005, 0.003, n)))
        opens = lows + (highs - lows) * np.random.uniform(0.2, 0.8, n)
        return pd.DataFrame(
            {
                "ticker": symbol,
                "date": dates,
                "open": opens,
                "high": highs,
                "low": lows,
                "close": prices,
                "volume": np.random.randint(500_000, 5_000_000, n),
            }
        )


class MockFailSource:
    """A data source that always raises an error."""

    name = "mock_fail"

    def fetch(self, symbol, start, end, timeframe="1Day"):
        raise ConnectionError(f"Mock connection error for {symbol}")


class MockEmptySource:
    """A data source that returns empty data."""

    name = "mock_empty"

    def fetch(self, symbol, start, end, timeframe="1Day"):
        return pd.DataFrame()


class MockBadQualitySource:
    """A data source that returns data failing quality checks."""

    name = "mock_bad_quality"

    def fetch(self, symbol, start, end, timeframe="1Day"):
        # Return data with high < low → fails OHLCV sanity
        dates = pd.bdate_range(start, periods=100)
        return pd.DataFrame(
            {
                "ticker": symbol,
                "date": dates,
                "open": 100.0,
                "high": 50.0,  # high < low → corrupt
                "low": 99.0,
                "close": 100.0,
                "volume": 1_000_000,
            }
        )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def success_source():
    return MockSuccessSource()


@pytest.fixture
def fail_source():
    return MockFailSource()


# ---------------------------------------------------------------------------
# CircuitBreaker tests
# ---------------------------------------------------------------------------

class TestCircuitBreaker:
    def test_starts_closed(self):
        cb = CircuitBreaker()
        assert cb.state == "CLOSED"
        assert cb.is_available()

    def test_opens_after_threshold(self):
        cb = CircuitBreaker(failure_threshold=3)
        for i in range(3):
            cb.record_failure(Exception(f"fail {i}"))
        assert cb.state == "OPEN"
        assert not cb.is_available()

    def test_stays_closed_under_threshold(self):
        cb = CircuitBreaker(failure_threshold=3)
        cb.record_failure(Exception("fail 1"))
        cb.record_failure(Exception("fail 2"))
        assert cb.state == "CLOSED"
        assert cb.is_available()

    def test_resets_on_success(self):
        cb = CircuitBreaker(failure_threshold=2)
        cb.record_failure(Exception("fail 1"))
        cb.record_success()
        cb.record_failure(Exception("fail 2"))
        # Should not be open because success reset the count
        assert cb.state == "CLOSED"

    def test_half_open_after_cooldown(self):
        cb = CircuitBreaker(failure_threshold=1, cooldown_seconds=0.1)
        cb.record_failure(Exception("fail"))
        assert cb.state == "OPEN"
        time.sleep(0.15)
        assert cb.state == "HALF_OPEN"
        assert cb.is_available()

    def test_manual_reset(self):
        cb = CircuitBreaker(failure_threshold=1)
        cb.record_failure(Exception("fail"))
        assert cb.state == "OPEN"
        cb.reset()
        assert cb.state == "CLOSED"


# ---------------------------------------------------------------------------
# Source telemetry tests
# ---------------------------------------------------------------------------

class TestSourceTelemetry:
    def test_record_success(self):
        tel = SourceTelemetry()
        tel.record_success("test_source", 1, 100.0)
        summary = tel.summary()
        assert summary["test_source"]["successes"] == 1
        assert summary["test_source"]["avg_latency_ms"] == 100.0

    def test_record_failure(self):
        tel = SourceTelemetry()
        tel.record_failure("test_source", "some error", 50.0)
        summary = tel.summary()
        assert summary["test_source"]["failures"] == 1
        assert summary["test_source"]["last_error"] == "some error"

    def test_multiple_records(self):
        tel = SourceTelemetry()
        tel.record_success("src_a", 1, 100.0)
        tel.record_success("src_a", 1, 200.0)
        tel.record_failure("src_b", "timeout", 300.0)
        summary = tel.summary()
        assert summary["src_a"]["successes"] == 2
        assert summary["src_a"]["avg_latency_ms"] == 150.0
        assert summary["src_b"]["failures"] == 1


# ---------------------------------------------------------------------------
# DataOrchestrator tests
# ---------------------------------------------------------------------------

class TestDataOrchestrator:
    def test_first_source_succeeds(self, success_source):
        orch = DataOrchestrator(
            sources=[success_source],
            quality_checker=DataQualityChecker(mode="deploy"),
        )
        result = orch.fetch_bars("TEST", "2023-01-01", "2023-06-01")
        assert isinstance(result, DataResult)
        assert result.source == "mock_success"
        assert result.tier_used == 1
        assert not result.data.empty

    def test_skip_quality_check(self, success_source):
        orch = DataOrchestrator(
            sources=[success_source],
            quality_checker=DataQualityChecker(mode="deploy"),
        )
        result = orch.fetch_bars("TEST", "2023-01-01", "2023-06-01", skip_quality=True)
        assert result.quality_score == 1.0

    def test_tier_fallthrough(self):
        """First source fails → falls through to second source."""
        orch = DataOrchestrator(
            sources=[MockFailSource(), MockSuccessSource()],
            quality_checker=DataQualityChecker(mode="deploy"),
        )
        result = orch.fetch_bars("TEST", "2023-01-01", "2023-06-01")
        assert result.source == "mock_success"
        assert result.tier_used == 2

    def test_all_sources_fail_raises(self):
        """All sources fail → DataUnavailableError."""
        orch = DataOrchestrator(
            sources=[MockFailSource()],
            quality_checker=DataQualityChecker(mode="deploy"),
        )
        with pytest.raises(DataUnavailableError):
            orch.fetch_bars("TEST", "2023-01-01", "2023-06-01")

    def test_empty_source_falls_through(self):
        """Empty result triggers fallthrough."""
        orch = DataOrchestrator(
            sources=[MockEmptySource(), MockSuccessSource()],
            quality_checker=DataQualityChecker(mode="deploy"),
        )
        result = orch.fetch_bars("TEST", "2023-01-01", "2023-06-01")
        assert result.source == "mock_success"
        assert result.tier_used == 2

    def test_circuit_breaker_skips_open_source(self):
        """Open circuit breaker causes source to be skipped."""
        fail = MockFailSource()
        success = MockSuccessSource()
        orch = DataOrchestrator(
            sources=[fail, success],
            quality_checker=DataQualityChecker(mode="deploy"),
        )

        # Manually open the circuit breaker for fail source
        orch.circuit_breakers["mock_fail"]._state = "OPEN"
        orch.circuit_breakers["mock_fail"]._last_failure_time = time.time()

        result = orch.fetch_bars("TEST", "2023-01-01", "2023-06-01")
        # Should skip tier 1 and go directly to tier 2
        assert result.source == "mock_success"

    def test_telemetry_recorded(self, success_source):
        orch = DataOrchestrator(
            sources=[success_source],
            quality_checker=DataQualityChecker(mode="deploy"),
        )
        orch.fetch_bars("TEST", "2023-01-01", "2023-06-01")
        tel = orch.get_telemetry()
        assert "mock_success" in tel
        assert tel["mock_success"]["successes"] == 1

    def test_batch_fetch(self, success_source):
        orch = DataOrchestrator(
            sources=[success_source],
            quality_checker=DataQualityChecker(mode="deploy"),
        )
        results = orch.fetch_batch(
            ["SYM1", "SYM2", "SYM3"], "2023-01-01", "2023-06-01"
        )
        assert len(results) == 3
        assert all(isinstance(r, DataResult) for r in results.values())

    def test_circuit_breaker_states(self):
        orch = DataOrchestrator(
            sources=[MockSuccessSource(), MockFailSource()],
            quality_checker=DataQualityChecker(mode="deploy"),
        )
        states = orch.get_circuit_breaker_states()
        assert states["mock_success"] == "CLOSED"
        assert states["mock_fail"] == "CLOSED"
