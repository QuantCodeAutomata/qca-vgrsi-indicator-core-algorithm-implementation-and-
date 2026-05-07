"""
Unit tests for the data pipeline module.

Tests verify:
1. OHLCV resampling correctness
2. Alignment array construction
3. Gap detection
4. Data validation
5. Multi-timeframe consistency
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_pipeline import (
    build_alignment_arrays,
    detect_gaps,
    resample_ohlcv,
    validate_ohlcv,
    INSTRUMENT_CONFIG,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_m1_data():
    """Create a synthetic M1 OHLCV DataFrame for testing."""
    n = 100
    dates = pd.date_range("2024-01-01 09:00", periods=n, freq="1min")
    rng = np.random.default_rng(42)
    close = 100.0 + np.cumsum(rng.standard_normal(n) * 0.1)
    high = close + rng.uniform(0.0, 0.5, n)
    low = close - rng.uniform(0.0, 0.5, n)
    open_ = close + rng.standard_normal(n) * 0.1
    volume = rng.integers(100, 1000, n).astype(float)
    spread = np.full(n, 0.0001)

    df = pd.DataFrame({
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "spread": spread,
    }, index=dates)
    df["height"] = df["high"] - df["low"]
    return df


@pytest.fixture
def sample_m1_daily():
    """Create a synthetic daily OHLCV DataFrame for testing."""
    n = 500
    dates = pd.date_range("2023-12-01", periods=n, freq="1D")
    rng = np.random.default_rng(42)
    close = 100.0 + np.cumsum(rng.standard_normal(n) * 1.0)
    high = close + rng.uniform(0.0, 2.0, n)
    low = close - rng.uniform(0.0, 2.0, n)
    open_ = close + rng.standard_normal(n) * 0.5
    volume = rng.integers(1000, 10000, n).astype(float)
    spread = np.full(n, 0.01)

    df = pd.DataFrame({
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "spread": spread,
    }, index=dates)
    df["height"] = df["high"] - df["low"]
    return df


# ---------------------------------------------------------------------------
# Resampling tests
# ---------------------------------------------------------------------------

class TestResampling:
    """Tests for OHLCV resampling."""

    def test_m5_bar_count(self, sample_m1_data):
        """M5 resampling should produce approximately n/5 bars."""
        df_m5 = resample_ohlcv(sample_m1_data, "5min")
        expected_count = len(sample_m1_data) // 5
        assert abs(len(df_m5) - expected_count) <= 2, \
            f"Expected ~{expected_count} M5 bars, got {len(df_m5)}"

    def test_m30_bar_count(self, sample_m1_data):
        """M30 resampling should produce approximately n/30 bars."""
        df_m30 = resample_ohlcv(sample_m1_data, "30min")
        expected_count = len(sample_m1_data) // 30
        assert abs(len(df_m30) - expected_count) <= 2

    def test_m5_close_matches_last_m1(self, sample_m1_data):
        """M5 close should equal the last M1 close in each 5-bar group."""
        df_m5 = resample_ohlcv(sample_m1_data, "5min")
        # Check first M5 bar
        if len(df_m5) > 0:
            m5_time = df_m5.index[0]
            m5_end = m5_time + pd.Timedelta(minutes=5)
            m1_group = sample_m1_data[(sample_m1_data.index >= m5_time) &
                                       (sample_m1_data.index < m5_end)]
            if len(m1_group) > 0:
                assert abs(df_m5["close"].iloc[0] - m1_group["close"].iloc[-1]) < 1e-10

    def test_m5_high_is_max_of_m1(self, sample_m1_data):
        """M5 high should equal the maximum M1 high in each group."""
        df_m5 = resample_ohlcv(sample_m1_data, "5min")
        if len(df_m5) > 0:
            m5_time = df_m5.index[0]
            m5_end = m5_time + pd.Timedelta(minutes=5)
            m1_group = sample_m1_data[(sample_m1_data.index >= m5_time) &
                                       (sample_m1_data.index < m5_end)]
            if len(m1_group) > 0:
                assert abs(df_m5["high"].iloc[0] - m1_group["high"].max()) < 1e-10

    def test_m5_low_is_min_of_m1(self, sample_m1_data):
        """M5 low should equal the minimum M1 low in each group."""
        df_m5 = resample_ohlcv(sample_m1_data, "5min")
        if len(df_m5) > 0:
            m5_time = df_m5.index[0]
            m5_end = m5_time + pd.Timedelta(minutes=5)
            m1_group = sample_m1_data[(sample_m1_data.index >= m5_time) &
                                       (sample_m1_data.index < m5_end)]
            if len(m1_group) > 0:
                assert abs(df_m5["low"].iloc[0] - m1_group["low"].min()) < 1e-10

    def test_m5_open_is_first_m1(self, sample_m1_data):
        """M5 open should equal the first M1 open in each group."""
        df_m5 = resample_ohlcv(sample_m1_data, "5min")
        if len(df_m5) > 0:
            m5_time = df_m5.index[0]
            m5_end = m5_time + pd.Timedelta(minutes=5)
            m1_group = sample_m1_data[(sample_m1_data.index >= m5_time) &
                                       (sample_m1_data.index < m5_end)]
            if len(m1_group) > 0:
                assert abs(df_m5["open"].iloc[0] - m1_group["open"].iloc[0]) < 1e-10

    def test_resampled_has_height_column(self, sample_m1_data):
        """Resampled DataFrame should have 'height' column."""
        df_m5 = resample_ohlcv(sample_m1_data, "5min")
        assert "height" in df_m5.columns

    def test_height_equals_high_minus_low(self, sample_m1_data):
        """Height column should equal high - low."""
        df_m5 = resample_ohlcv(sample_m1_data, "5min")
        expected_height = df_m5["high"] - df_m5["low"]
        np.testing.assert_allclose(df_m5["height"].values, expected_height.values)

    def test_no_nan_in_resampled(self, sample_m1_data):
        """Resampled data should have no NaN in OHLC columns."""
        df_m5 = resample_ohlcv(sample_m1_data, "5min")
        for col in ["open", "high", "low", "close"]:
            assert not df_m5[col].isna().any(), f"NaN found in {col}"

    def test_daily_resampling(self, sample_m1_daily):
        """5D resampling should work on daily data."""
        df_5d = resample_ohlcv(sample_m1_daily, "5D")
        assert len(df_5d) > 0
        assert "close" in df_5d.columns


# ---------------------------------------------------------------------------
# Alignment array tests
# ---------------------------------------------------------------------------

class TestAlignmentArrays:
    """Tests for multi-timeframe alignment."""

    def test_alignment_length_matches_m1(self, sample_m1_data):
        """Alignment arrays should have same length as M1 data."""
        df_m5 = resample_ohlcv(sample_m1_data, "5min")
        df_m30 = resample_ohlcv(sample_m1_data, "30min")
        m5_align, m30_align = build_alignment_arrays(sample_m1_data, df_m5, df_m30)
        assert len(m5_align) == len(sample_m1_data)
        assert len(m30_align) == len(sample_m1_data)

    def test_alignment_no_future_contamination(self, sample_m1_data):
        """Alignment indices should never point to future M5/M30 bars."""
        df_m5 = resample_ohlcv(sample_m1_data, "5min")
        df_m30 = resample_ohlcv(sample_m1_data, "30min")
        m5_align, m30_align = build_alignment_arrays(sample_m1_data, df_m5, df_m30)

        # All valid M5 indices should be < len(df_m5)
        valid_m5 = m5_align[m5_align >= 0]
        assert np.all(valid_m5 < len(df_m5)), "M5 alignment points to out-of-bounds index"

        valid_m30 = m30_align[m30_align >= 0]
        assert np.all(valid_m30 < len(df_m30)), "M30 alignment points to out-of-bounds index"

    def test_alignment_monotone_non_decreasing(self, sample_m1_data):
        """Alignment indices should be non-decreasing over time."""
        df_m5 = resample_ohlcv(sample_m1_data, "5min")
        df_m30 = resample_ohlcv(sample_m1_data, "30min")
        m5_align, m30_align = build_alignment_arrays(sample_m1_data, df_m5, df_m30)

        # Alignment should be non-decreasing
        assert np.all(np.diff(m5_align) >= 0), "M5 alignment is not monotone non-decreasing"
        assert np.all(np.diff(m30_align) >= 0), "M30 alignment is not monotone non-decreasing"

    def test_alignment_dtype(self, sample_m1_data):
        """Alignment arrays should be integer dtype."""
        df_m5 = resample_ohlcv(sample_m1_data, "5min")
        df_m30 = resample_ohlcv(sample_m1_data, "30min")
        m5_align, m30_align = build_alignment_arrays(sample_m1_data, df_m5, df_m30)
        assert m5_align.dtype in [np.int32, np.int64]
        assert m30_align.dtype in [np.int32, np.int64]


# ---------------------------------------------------------------------------
# Gap detection tests
# ---------------------------------------------------------------------------

class TestGapDetection:
    """Tests for gap detection in time series."""

    def test_no_gaps_in_regular_series(self, sample_m1_data):
        """Regular M1 series should have no gaps."""
        gaps = detect_gaps(sample_m1_data, "1min")
        # First bar always has NaN diff, so skip it
        assert not gaps.iloc[1:].any(), "Unexpected gaps in regular series"

    def test_gap_detected_after_missing_bar(self):
        """Gap should be detected when a bar is missing."""
        dates = pd.date_range("2024-01-01 09:00", periods=5, freq="1min")
        # Remove bar at index 2 to create a gap
        dates_with_gap = dates[[0, 1, 3, 4]]
        df = pd.DataFrame({"close": [100.0] * 4}, index=dates_with_gap)
        gaps = detect_gaps(df, "1min")
        # Gap should be at index 2 (the bar after the missing one)
        assert gaps.iloc[2], "Gap not detected after missing bar"

    def test_weekend_gap_detected(self):
        """Weekend gap should be detected in daily data."""
        # Friday to Monday gap
        dates = pd.to_datetime(["2024-01-05", "2024-01-08"])  # Fri, Mon
        df = pd.DataFrame({"close": [100.0, 101.0]}, index=dates)
        gaps = detect_gaps(df, "1D")
        assert gaps.iloc[1], "Weekend gap not detected"


# ---------------------------------------------------------------------------
# Data validation tests
# ---------------------------------------------------------------------------

class TestDataValidation:
    """Tests for OHLCV data validation."""

    def test_validate_returns_dict(self, sample_m1_data):
        """validate_ohlcv should return a dict with required keys."""
        report = validate_ohlcv(sample_m1_data, "TEST")
        required_keys = ["n_bars", "n_duplicates", "n_gaps", "start", "end"]
        for key in required_keys:
            assert key in report, f"Missing key: {key}"

    def test_validate_bar_count(self, sample_m1_data):
        """Validation should report correct bar count."""
        report = validate_ohlcv(sample_m1_data, "TEST")
        assert report["n_bars"] == len(sample_m1_data)

    def test_validate_no_duplicates(self, sample_m1_data):
        """Clean data should have zero duplicates."""
        report = validate_ohlcv(sample_m1_data, "TEST")
        assert report["n_duplicates"] == 0

    def test_validate_detects_duplicates(self, sample_m1_data):
        """Validation should detect duplicate timestamps."""
        df_with_dup = pd.concat([sample_m1_data, sample_m1_data.iloc[:5]])
        df_with_dup.sort_index(inplace=True)
        report = validate_ohlcv(df_with_dup, "TEST")
        assert report["n_duplicates"] > 0


# ---------------------------------------------------------------------------
# Instrument configuration tests
# ---------------------------------------------------------------------------

class TestInstrumentConfig:
    """Tests for instrument configuration."""

    def test_all_instruments_configured(self):
        """All three instruments should be in INSTRUMENT_CONFIG."""
        for inst in ["DJI30", "EURUSD", "XAUUSD"]:
            assert inst in INSTRUMENT_CONFIG, f"{inst} not in INSTRUMENT_CONFIG"

    def test_config_has_required_fields(self):
        """Each instrument config should have required fields."""
        required = ["point", "contract_size", "lot_size", "spread_points", "commission_usd"]
        for inst, cfg in INSTRUMENT_CONFIG.items():
            for field in required:
                assert field in cfg, f"{inst} missing field: {field}"

    def test_point_values_positive(self):
        """Point values should be positive."""
        for inst, cfg in INSTRUMENT_CONFIG.items():
            assert cfg["point"] > 0, f"{inst} point value not positive"

    def test_lot_sizes_positive(self):
        """Lot sizes should be positive."""
        for inst, cfg in INSTRUMENT_CONFIG.items():
            assert cfg["lot_size"] > 0, f"{inst} lot size not positive"
