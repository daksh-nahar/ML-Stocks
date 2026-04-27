# tests/test_storage.py
"""
Unit tests for StorageManager.

Tests partitioned parquet write/read round-trips,
lineage JSON creation, LRU cache, and legacy migration.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.storage import StorageManager, LineageRecord


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_data_dir(tmp_path) -> Path:
    """Create a temporary data directory for test isolation."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    return data_dir


@pytest.fixture
def storage(tmp_data_dir) -> StorageManager:
    return StorageManager(data_dir=tmp_data_dir)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Generate sample OHLCV data spanning two years."""
    dates = pd.bdate_range("2022-01-03", "2023-12-29", freq="B")
    np.random.seed(42)
    prices = 150 + np.cumsum(np.random.normal(0, 1, len(dates)))
    prices = np.abs(prices)  # Ensure positive

    return pd.DataFrame(
        {
            "ticker": "AAPL",
            "date": dates,
            "open": prices + np.random.uniform(-0.5, 0.5, len(dates)),
            "high": prices + np.abs(np.random.normal(1, 0.5, len(dates))),
            "low": prices - np.abs(np.random.normal(1, 0.5, len(dates))),
            "close": prices,
            "volume": np.random.randint(10_000_000, 100_000_000, len(dates)),
        }
    )


@pytest.fixture
def multi_symbol_df(sample_df) -> pd.DataFrame:
    """OHLCV for multiple symbols."""
    msft = sample_df.copy()
    msft["ticker"] = "MSFT"
    msft["close"] = msft["close"] * 2
    return pd.concat([sample_df, msft], ignore_index=True)


# ---------------------------------------------------------------------------
# Write / Read round-trip
# ---------------------------------------------------------------------------

class TestWriteRead:
    def test_save_and_read_roundtrip(self, storage, sample_df):
        """Write then read should return equivalent data."""
        storage.save_bars(sample_df, layer="raw")
        result = storage.read_bars(symbols=["AAPL"], layer="raw")

        assert not result.empty
        assert "ticker" in result.columns
        assert result["ticker"].unique().tolist() == ["AAPL"]
        assert len(result) == len(sample_df)

    def test_partitioned_directory_structure(self, storage, sample_df, tmp_data_dir):
        """Verify Hive-style partition directories are created."""
        storage.save_bars(sample_df, layer="raw")
        bars_dir = tmp_data_dir / "raw" / "bars"
        assert bars_dir.exists()

        # Check for symbol partition
        aapl_dir = bars_dir / "symbol=AAPL"
        assert aapl_dir.exists()

        # Check for year partitions
        year_dirs = list(aapl_dir.glob("year=*"))
        assert len(year_dirs) >= 1

    def test_multi_symbol_roundtrip(self, storage, multi_symbol_df):
        """Read back multiple symbols."""
        storage.save_bars(multi_symbol_df, layer="raw")
        result = storage.read_bars(symbols=["AAPL", "MSFT"], layer="raw")
        assert set(result["ticker"].unique()) == {"AAPL", "MSFT"}

    def test_read_all_symbols(self, storage, multi_symbol_df):
        """Read all symbols when no filter specified."""
        storage.save_bars(multi_symbol_df, layer="raw")
        result = storage.read_bars(layer="raw")
        assert set(result["ticker"].unique()) == {"AAPL", "MSFT"}

    def test_read_nonexistent_symbol(self, storage, sample_df):
        storage.save_bars(sample_df, layer="raw")
        result = storage.read_bars(symbols=["NONEXIST"], layer="raw")
        assert result.empty

    def test_empty_df_returns_zero(self, storage):
        count = storage.save_bars(pd.DataFrame(), layer="raw")
        assert count == 0


# ---------------------------------------------------------------------------
# Date range filtering
# ---------------------------------------------------------------------------

class TestDateFiltering:
    def test_date_range_filter(self, storage, sample_df):
        storage.save_bars(sample_df, layer="raw")
        result = storage.read_bars(
            symbols=["AAPL"],
            start="2023-01-01",
            end="2023-06-30",
            layer="raw",
        )
        assert not result.empty
        assert result["date"].min() >= pd.Timestamp("2023-01-01", tz="UTC")
        assert result["date"].max() <= pd.Timestamp("2023-06-30", tz="UTC")


# ---------------------------------------------------------------------------
# Alternative data storage
# ---------------------------------------------------------------------------

class TestAlternativeData:
    def test_save_and_read_alternative(self, storage):
        df = pd.DataFrame(
            {
                "ticker": ["AAPL"],
                "next_earnings_date": ["2024-04-25"],
                "days_to_earnings": [10],
            }
        )
        storage.save_alternative(df, "earnings", "AAPL")
        result = storage.read_alternative("earnings", "AAPL")
        assert not result.empty
        assert result.iloc[0]["ticker"] == "AAPL"

    def test_read_nonexistent_alternative(self, storage):
        result = storage.read_alternative("earnings", "NONEXIST")
        assert result.empty


# ---------------------------------------------------------------------------
# Lineage tracking
# ---------------------------------------------------------------------------

class TestLineage:
    def test_save_lineage_creates_json(self, storage, tmp_data_dir):
        record = LineageRecord(
            symbol="AAPL",
            date_fetched="2024-01-15T14:30:00Z",
            source_tier=1,
            source_name="alpaca",
            date_range_start="2020-01-01",
            date_range_end="2024-01-15",
            rows=1006,
            quality_score=0.98,
            quality_warnings=["1 volume anomaly"],
            adjustment_type="split_and_dividend",
            checksum_md5="abc123",
        )
        path = storage.save_lineage(record)
        assert path.exists()
        assert path.suffix == ".json"

        with open(path) as f:
            data = json.load(f)
        assert data["symbol"] == "AAPL"
        assert data["source_tier"] == 1
        assert data["rows"] == 1006


# ---------------------------------------------------------------------------
# LRU cache
# ---------------------------------------------------------------------------

class TestLRUCache:
    def test_cache_hit(self, storage, sample_df):
        storage.save_bars(sample_df, layer="raw")
        # First read populates cache
        result1 = storage.read_bars(symbols=["AAPL"], layer="raw")
        # Second read should hit cache
        result2 = storage.read_bars(symbols=["AAPL"], layer="raw")
        assert len(result1) == len(result2)

    def test_cache_eviction(self, storage):
        storage.MAX_CACHE_SYMBOLS = 2

        # Create 3 symbols
        for sym in ["A", "B", "C"]:
            dates = pd.bdate_range("2023-01-03", periods=10)
            df = pd.DataFrame(
                {
                    "ticker": sym,
                    "date": dates,
                    "open": 100.0,
                    "high": 101.0,
                    "low": 99.0,
                    "close": 100.0,
                    "volume": 1_000_000,
                }
            )
            storage.save_bars(df, layer="raw")
            storage.read_bars(symbols=[sym], layer="raw")

        # "A" should have been evicted
        assert "A" not in storage._cache
        assert "B" in storage._cache
        assert "C" in storage._cache

    def test_cache_clear(self, storage, sample_df):
        storage.save_bars(sample_df, layer="raw")
        storage.read_bars(symbols=["AAPL"], layer="raw")
        assert len(storage._cache) > 0
        storage.clear_cache()
        assert len(storage._cache) == 0


# ---------------------------------------------------------------------------
# Checksum
# ---------------------------------------------------------------------------

class TestChecksum:
    def test_deterministic_checksum(self, sample_df):
        h1 = StorageManager.compute_checksum(sample_df)
        h2 = StorageManager.compute_checksum(sample_df)
        assert h1 == h2

    def test_different_data_different_checksum(self, sample_df):
        h1 = StorageManager.compute_checksum(sample_df)
        modified = sample_df.copy()
        modified.loc[0, "close"] = 999.99
        h2 = StorageManager.compute_checksum(modified)
        assert h1 != h2


# ---------------------------------------------------------------------------
# Feature versioning
# ---------------------------------------------------------------------------

class TestFeatureStorage:
    def test_save_and_read_features(self, storage):
        df = pd.DataFrame(
            {"feature_a": [1.0, 2.0], "feature_b": [3.0, 4.0]}
        )
        storage.save_features(df, "AAPL", version="v001")
        result = storage.read_features("AAPL", version="v001")
        assert not result.empty
        assert len(result) == 2

    def test_feature_versioning(self, storage):
        df_v1 = pd.DataFrame({"feature_a": [1.0]})
        df_v2 = pd.DataFrame({"feature_a": [2.0], "feature_b": [3.0]})

        storage.save_features(df_v1, "AAPL", version="v001")
        storage.save_features(df_v2, "AAPL", version="v002")

        r1 = storage.read_features("AAPL", "v001")
        r2 = storage.read_features("AAPL", "v002")

        assert len(r1.columns) == 1
        assert len(r2.columns) == 2
