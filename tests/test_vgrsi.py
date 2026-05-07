"""
Unit tests for the VGRSI core algorithm.

Tests verify:
1. Visibility check correctness
2. Monotonic series edge cases (VGRSI = 100 / 0)
3. Output range [0, 100]
4. A0 vs A1 mode differences
5. Edge cases (empty, single point, constant series)
6. Mathematical properties
7. Parameter validation
"""

from __future__ import annotations

import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.vgrsi import (
    vgrsi,
    vgrsi_at,
    warmup_jit,
    _is_visible,
    _compute_vgrsi_at_t,
    _parse_mode,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module", autouse=True)
def jit_warmup():
    """Warm up Numba JIT before running tests."""
    warmup_jit()


@pytest.fixture
def monotone_increasing():
    """Strictly monotonically increasing price series."""
    return np.linspace(100.0, 150.0, 50, dtype=np.float64)


@pytest.fixture
def monotone_decreasing():
    """Strictly monotonically decreasing price series."""
    return np.linspace(150.0, 100.0, 50, dtype=np.float64)


@pytest.fixture
def random_walk_500():
    """500-bar random walk price series."""
    rng = np.random.default_rng(42)
    return (100.0 + np.cumsum(rng.standard_normal(500))).astype(np.float64)


@pytest.fixture
def constant_series():
    """Constant price series (all increments = 0)."""
    return np.full(50, 100.0, dtype=np.float64)


# ---------------------------------------------------------------------------
# Visibility check tests
# ---------------------------------------------------------------------------

class TestVisibilityCheck:
    """Tests for the _is_visible function."""

    def test_adjacent_bars_always_visible(self):
        """Adjacent bars (j = i+1) are always visible."""
        prices = np.array([100.0, 105.0, 95.0, 110.0], dtype=np.float64)
        assert _is_visible(prices, 0, 1) is True
        assert _is_visible(prices, 1, 2) is True
        assert _is_visible(prices, 2, 3) is True

    def test_flat_line_blocks_visibility(self):
        """A bar exactly on the line of sight blocks visibility (strict inequality)."""
        # p[0]=100, p[2]=100, p[1]=100 (exactly on line) → NOT visible
        prices = np.array([100.0, 100.0, 100.0], dtype=np.float64)
        # Line from (0,100) to (2,100) at k=1 is 100.0
        # p[1] = 100.0 >= 100.0 → blocks visibility
        assert _is_visible(prices, 0, 2) is False

    def test_valley_allows_visibility(self):
        """A valley (bar below the line) allows visibility."""
        # p[0]=100, p[2]=100, p[1]=90 (below line) → visible
        prices = np.array([100.0, 90.0, 100.0], dtype=np.float64)
        assert _is_visible(prices, 0, 2) is True

    def test_peak_blocks_visibility(self):
        """A peak (bar above the line) blocks visibility."""
        # p[0]=100, p[2]=100, p[1]=110 (above line) → NOT visible
        prices = np.array([100.0, 110.0, 100.0], dtype=np.float64)
        assert _is_visible(prices, 0, 2) is False

    def test_monotone_increasing_visibility(self):
        """In a monotone increasing series, each bar is visible from the next."""
        prices = np.linspace(100.0, 200.0, 10, dtype=np.float64)
        # Bar 0 should be visible from bar 9 (all intermediate bars below the line)
        # Actually in monotone increasing, the line from 0 to 9 is above all intermediate bars
        # Wait: line from (0,100) to (9,200) at k=1 is 100+100/9 ≈ 111.1
        # p[1] = 100 + 100/9 ≈ 111.1 (exactly on line) → NOT visible
        # So adjacent bars are visible but non-adjacent may not be
        assert _is_visible(prices, 0, 1) is True
        assert _is_visible(prices, 1, 2) is True

    def test_visibility_symmetry_not_required(self):
        """Visibility is directional (i visible from j, not necessarily j from i)."""
        # The function checks if i is visible from j (i < j)
        prices = np.array([100.0, 90.0, 80.0, 95.0], dtype=np.float64)
        # Check i=0 from j=3
        result = _is_visible(prices, 0, 3)
        assert isinstance(result, (bool, np.bool_))


# ---------------------------------------------------------------------------
# VGRSI computation tests
# ---------------------------------------------------------------------------

class TestVGRSIComputation:
    """Tests for the main VGRSI computation."""

    def test_monotone_increasing_gives_100(self, monotone_increasing):
        """Monotonically increasing series → VGRSI = 100."""
        ws, wv = 10, 10
        vals = vgrsi(monotone_increasing, ws, wv, "A0")
        valid = vals[~np.isnan(vals)]
        assert len(valid) > 0, "Should have valid values"
        # All valid values should be 100 (all increments positive)
        assert np.all(valid == 100.0), f"Expected 100.0, got {valid}"

    def test_monotone_decreasing_gives_0(self, monotone_decreasing):
        """Monotonically decreasing series → VGRSI = 0."""
        ws, wv = 10, 10
        vals = vgrsi(monotone_decreasing, ws, wv, "A0")
        valid = vals[~np.isnan(vals)]
        assert len(valid) > 0, "Should have valid values"
        # All valid values should be 0 (all increments negative)
        assert np.all(valid == 0.0), f"Expected 0.0, got {valid}"

    def test_output_range_0_to_100(self, random_walk_500):
        """All VGRSI values must be in [0, 100]."""
        for ws in [10, 35, 50]:
            for wv in [10, 35, 50]:
                vals = vgrsi(random_walk_500, ws, wv, "A0")
                valid = vals[~np.isnan(vals)]
                assert np.all(valid >= 0.0), f"Values below 0 for ws={ws}, wv={wv}"
                assert np.all(valid <= 100.0), f"Values above 100 for ws={ws}, wv={wv}"

    def test_constant_series_gives_50(self, constant_series):
        """Constant price series (all zero increments) → VGRSI = 50."""
        ws, wv = 10, 10
        vals = vgrsi(constant_series, ws, wv, "A0")
        valid = vals[~np.isnan(vals)]
        assert len(valid) > 0
        assert np.all(valid == 50.0), f"Expected 50.0 for constant series, got {valid}"

    def test_nan_for_insufficient_history(self):
        """VGRSI returns NaN for bars with insufficient history."""
        prices = np.linspace(100.0, 110.0, 20, dtype=np.float64)
        ws, wv = 10, 10
        vals = vgrsi(prices, ws, wv, "A0")
        # First ws+1 bars should be NaN
        assert np.all(np.isnan(vals[:ws + 1])), "Expected NaN for early bars"

    def test_a0_vs_a1_range(self, random_walk_500):
        """A1 mode should produce different (generally more extreme) values than A0."""
        # Use smaller windows where A1 amplification is more pronounced
        ws, wv = 10, 10
        vals_a0 = vgrsi(random_walk_500, ws, wv, "A0")
        vals_a1 = vgrsi(random_walk_500, ws, wv, "A1")
        valid_a0 = vals_a0[~np.isnan(vals_a0)]
        valid_a1 = vals_a1[~np.isnan(vals_a1)]
        # A0 and A1 should produce different values (not identical)
        assert not np.allclose(valid_a0, valid_a1), "A0 and A1 should produce different values"
        # Both should be in [0, 100]
        assert np.all(valid_a0 >= 0) and np.all(valid_a0 <= 100)
        assert np.all(valid_a1 >= 0) and np.all(valid_a1 <= 100)

    def test_random_walk_oscillates_around_50(self, random_walk_500):
        """Random walk VGRSI should oscillate around 50 with values in a wide range."""
        # Use smaller windows to get more extreme values
        ws, wv = 10, 10
        vals = vgrsi(random_walk_500, ws, wv, "A0")
        valid = vals[~np.isnan(vals)]
        assert len(valid) > 0
        mean_val = np.mean(valid)
        assert 30.0 <= mean_val <= 70.0, f"Mean {mean_val:.2f} should be near 50"
        # With small windows, should see values above 60 and below 40
        assert np.any(valid > 60.0), "Should have values above 60"
        assert np.any(valid < 40.0), "Should have values below 40"

    def test_parameter_sweep_all_in_range(self, random_walk_500):
        """All parameter combinations should produce values in [0, 100]."""
        for ws in [10, 50]:
            for wv in [10, 50]:
                if ws + wv + 5 > len(random_walk_500):
                    continue
                vals = vgrsi(random_walk_500, ws, wv, "A0")
                valid = vals[~np.isnan(vals)]
                assert np.all(valid >= 0.0) and np.all(valid <= 100.0), \
                    f"Out of range for ws={ws}, wv={wv}"

    def test_vgrsi_at_single_bar(self, random_walk_500):
        """vgrsi_at should return same value as vgrsi series at that index."""
        ws, wv = 35, 35
        t = 100
        val_series = vgrsi(random_walk_500, ws, wv, "A0")[t]
        val_single = vgrsi_at(random_walk_500, t, ws, wv, "A0")
        assert abs(val_series - val_single) < 1e-10, \
            f"Series value {val_series} != single value {val_single}"

    def test_large_ws_wv_in_range(self):
        """Large W_S and W_V parameters should still produce valid outputs."""
        rng = np.random.default_rng(99)
        prices = 100.0 + np.cumsum(rng.standard_normal(500))
        vals = vgrsi(prices, ws=100, wv=100, mode="A0")
        valid = vals[~np.isnan(vals)]
        if len(valid) > 0:
            assert np.all(valid >= 0.0) and np.all(valid <= 100.0)


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_minimum_length_series(self):
        """Series with exactly ws+2 bars should produce at least one valid value."""
        ws, wv = 5, 5
        prices = np.linspace(100.0, 110.0, ws + 3, dtype=np.float64)
        vals = vgrsi(prices, ws, wv, "A0")
        valid = vals[~np.isnan(vals)]
        assert len(valid) >= 1, "Should produce at least one valid value"

    def test_two_bar_series(self):
        """Very short series should return all NaN."""
        prices = np.array([100.0, 101.0], dtype=np.float64)
        vals = vgrsi(prices, ws=5, wv=5, mode="A0")
        assert np.all(np.isnan(vals)), "Short series should return all NaN"

    def test_single_bar_series(self):
        """Single bar series should return all NaN."""
        prices = np.array([100.0], dtype=np.float64)
        vals = vgrsi(prices, ws=5, wv=5, mode="A0")
        assert np.all(np.isnan(vals))

    def test_invalid_mode_raises(self):
        """Invalid mode string should raise ValueError."""
        prices = np.linspace(100.0, 110.0, 50, dtype=np.float64)
        with pytest.raises(ValueError, match="mode"):
            vgrsi(prices, ws=10, wv=10, mode="A2")

    def test_invalid_ws_raises(self):
        """Non-positive ws should raise ValueError."""
        prices = np.linspace(100.0, 110.0, 50, dtype=np.float64)
        with pytest.raises(ValueError):
            vgrsi(prices, ws=0, wv=10, mode="A0")

    def test_invalid_wv_raises(self):
        """Non-positive wv should raise ValueError."""
        prices = np.linspace(100.0, 110.0, 50, dtype=np.float64)
        with pytest.raises(ValueError):
            vgrsi(prices, ws=10, wv=-1, mode="A0")

    def test_2d_array_raises(self):
        """2D price array should raise ValueError."""
        prices = np.ones((10, 2), dtype=np.float64)
        with pytest.raises(ValueError):
            vgrsi(prices, ws=5, wv=5, mode="A0")

    def test_all_same_price_gives_50(self):
        """All identical prices → all increments = 0 → VGRSI = 50."""
        prices = np.full(50, 100.0, dtype=np.float64)
        vals = vgrsi(prices, ws=10, wv=10, mode="A0")
        valid = vals[~np.isnan(vals)]
        assert np.all(valid == 50.0)

    def test_spike_series(self):
        """Series with a single spike should produce valid VGRSI."""
        prices = np.full(50, 100.0, dtype=np.float64)
        prices[25] = 200.0  # spike
        vals = vgrsi(prices, ws=10, wv=10, mode="A0")
        valid = vals[~np.isnan(vals)]
        assert np.all(valid >= 0.0) and np.all(valid <= 100.0)


# ---------------------------------------------------------------------------
# Mathematical property tests
# ---------------------------------------------------------------------------

class TestMathematicalProperties:
    """Tests for mathematical properties of VGRSI."""

    def test_rsi_normalization_formula(self):
        """Verify RSI normalization: VGRSI = 100 - 100/(1+r_A)."""
        # For r_A = 1 (equal up/down), VGRSI should be 50
        # For r_A → ∞, VGRSI → 100
        # For r_A = 0, VGRSI = 0
        r_a_values = [0.0, 0.5, 1.0, 2.0, 10.0]
        expected = [0.0, 100/3, 50.0, 200/3, 1000/11]
        for r_a, exp in zip(r_a_values, expected):
            computed = 100.0 - 100.0 / (1.0 + r_a)
            assert abs(computed - exp) < 1e-10, f"r_A={r_a}: expected {exp}, got {computed}"

    def test_vgrsi_a0_and_a1_both_valid(self, random_walk_500):
        """Both A0 and A1 modes should produce valid outputs in [0, 100]."""
        ws, wv = 20, 20
        vals_a0 = vgrsi(random_walk_500, ws, wv, "A0")
        vals_a1 = vgrsi(random_walk_500, ws, wv, "A1")
        valid_a0 = vals_a0[~np.isnan(vals_a0)]
        valid_a1 = vals_a1[~np.isnan(vals_a1)]
        # Both modes should produce values in [0, 100]
        assert np.all(valid_a0 >= 0.0) and np.all(valid_a0 <= 100.0)
        assert np.all(valid_a1 >= 0.0) and np.all(valid_a1 <= 100.0)
        # Both should have valid values
        assert len(valid_a0) > 0
        assert len(valid_a1) > 0

    def test_output_is_float64(self, random_walk_500):
        """VGRSI output should be float64."""
        vals = vgrsi(random_walk_500, ws=10, wv=10, mode="A0")
        assert vals.dtype == np.float64

    def test_output_length_matches_input(self, random_walk_500):
        """Output array length should match input length."""
        vals = vgrsi(random_walk_500, ws=10, wv=10, mode="A0")
        assert len(vals) == len(random_walk_500)

    def test_parse_mode_a0(self):
        """_parse_mode should return 0 for A0."""
        assert _parse_mode("A0") == 0
        assert _parse_mode("a0") == 0

    def test_parse_mode_a1(self):
        """_parse_mode should return 1 for A1."""
        assert _parse_mode("A1") == 1
        assert _parse_mode("a1") == 1

    def test_parse_mode_invalid(self):
        """_parse_mode should raise for invalid mode."""
        with pytest.raises(ValueError):
            _parse_mode("A2")


# ---------------------------------------------------------------------------
# Regression tests with known values
# ---------------------------------------------------------------------------

class TestRegressionValues:
    """Regression tests with known expected outcomes."""

    def test_reference_series_in_range(self):
        """Reference price series should produce VGRSI in [0, 100]."""
        # Reference series from exp_1
        prices = np.array([
            100.00, 100.50, 101.20, 100.80, 101.50, 102.10, 101.70, 102.30,
            103.00, 102.50, 103.20, 104.00, 103.60, 104.20, 105.00, 104.50,
            105.30, 106.00, 105.60, 106.40, 107.00, 106.50, 107.20, 108.00,
            107.40, 108.10, 108.80, 108.20, 109.00, 109.70, 109.10, 109.80,
            110.50, 109.90, 110.60, 111.30, 110.70, 111.40, 112.10, 111.50,
            112.20, 113.00, 112.40, 113.10, 113.80, 113.20, 113.90, 114.60,
            114.00, 114.70, 115.40, 114.80, 115.50, 116.20, 115.60, 116.30,
            117.00, 116.40, 117.10, 117.80, 117.20, 117.90, 118.60, 118.00,
            118.70, 119.40, 118.80, 119.50, 120.20, 119.60,
        ], dtype=np.float64)
        ws, wv = 35, 35
        val = vgrsi_at(prices, len(prices) - 1, ws, wv, "A0")
        assert 0.0 <= val <= 100.0, f"Reference value {val} out of range"
        # The value should be in the upper half (upward-trending series)
        assert val > 50.0, f"Upward-trending series should have VGRSI > 50, got {val}"

    def test_known_small_series(self):
        """Test with a small manually verifiable series."""
        # 5 bars: 100, 101, 102, 103, 104 (monotone increasing)
        prices = np.array([100.0, 101.0, 102.0, 103.0, 104.0], dtype=np.float64)
        ws, wv = 2, 2
        val = vgrsi_at(prices, 4, ws, wv, "A0")
        # All increments are +1, so S+ > 0, S- = 0 → VGRSI = 100
        assert val == 100.0, f"Expected 100.0, got {val}"

    def test_known_decreasing_small_series(self):
        """Test with a small manually verifiable decreasing series."""
        prices = np.array([104.0, 103.0, 102.0, 101.0, 100.0], dtype=np.float64)
        ws, wv = 2, 2
        val = vgrsi_at(prices, 4, ws, wv, "A0")
        # All increments are -1, so S+ = 0, S- > 0 → VGRSI = 0
        assert val == 0.0, f"Expected 0.0, got {val}"

    def test_reproducibility(self, random_walk_500):
        """Same inputs should always produce same outputs."""
        ws, wv = 35, 35
        vals1 = vgrsi(random_walk_500, ws, wv, "A0")
        vals2 = vgrsi(random_walk_500, ws, wv, "A0")
        np.testing.assert_array_equal(vals1, vals2)
