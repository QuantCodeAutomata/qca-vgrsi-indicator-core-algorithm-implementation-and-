"""
Unit tests for the portfolio analysis module.

Tests verify:
1. T-test computation
2. Bonferroni correction
3. Bootstrap CI
4. Summary table generation
5. Combined portfolio aggregation
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.portfolio import (
    compute_instrument_summary,
    ttest_daily_pnl,
    bonferroni_correction,
    bootstrap_total_profit_ci,
    build_summary_table,
    combine_daily_pnl,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def profitable_trades_df():
    """DataFrame of profitable trades."""
    rng = np.random.default_rng(42)
    n = 100
    pnls = rng.uniform(10.0, 100.0, n)  # all positive
    directions = ["long" if i % 2 == 0 else "short" for i in range(n)]
    return pd.DataFrame({
        "net_pnl_usd": pnls,
        "direction": directions,
        "entry_price": rng.uniform(100.0, 200.0, n),
        "exit_price": rng.uniform(100.0, 200.0, n),
    })


@pytest.fixture
def window_metrics_list():
    """List of per-window metrics."""
    rng = np.random.default_rng(42)
    return [
        {
            "n_trades": int(rng.integers(5, 20)),
            "n_long": int(rng.integers(2, 10)),
            "n_short": int(rng.integers(2, 10)),
            "sharpe": float(rng.uniform(1.0, 5.0)),
            "max_dd_pct": float(rng.uniform(5.0, 25.0)),
            "total_profit": float(rng.uniform(100.0, 1000.0)),
        }
        for _ in range(20)
    ]


# ---------------------------------------------------------------------------
# T-test tests
# ---------------------------------------------------------------------------

class TestTTest:
    """Tests for t-test computation."""

    def test_positive_pnl_rejects_h0(self):
        """Consistently positive P&L should reject H0 (mean=0)."""
        daily_pnl = np.full(100, 50.0)  # constant positive P&L
        result = ttest_daily_pnl(daily_pnl, "TEST")
        # With zero variance, t-stat is infinite → p-value = 0
        assert result["reject_h0_5pct"] or result["p_value"] < 0.05

    def test_zero_pnl_does_not_reject_h0(self):
        """Zero P&L series should not reject H0."""
        daily_pnl = np.zeros(100)
        result = ttest_daily_pnl(daily_pnl, "TEST")
        # All zeros → t-stat = 0, p-value = 1.0
        assert not result["reject_h0_5pct"]

    def test_result_has_required_keys(self):
        """T-test result should have required keys."""
        daily_pnl = np.random.randn(50)
        result = ttest_daily_pnl(daily_pnl, "TEST")
        assert "t_stat" in result
        assert "p_value" in result
        assert "reject_h0_5pct" in result

    def test_p_value_in_range(self):
        """P-value should be in [0, 1]."""
        rng = np.random.default_rng(42)
        daily_pnl = rng.standard_normal(100)
        result = ttest_daily_pnl(daily_pnl, "TEST")
        assert 0.0 <= result["p_value"] <= 1.0

    def test_short_series_returns_nan(self):
        """Single-element series should return NaN."""
        result = ttest_daily_pnl(np.array([100.0]), "TEST")
        assert np.isnan(result["t_stat"])


# ---------------------------------------------------------------------------
# Bonferroni correction tests
# ---------------------------------------------------------------------------

class TestBonferroniCorrection:
    """Tests for Bonferroni multiple testing correction."""

    def test_adjusted_alpha(self):
        """Adjusted alpha should be alpha / n_tests."""
        p_values = [0.01, 0.02, 0.03]
        result = bonferroni_correction(p_values, alpha=0.05)
        assert abs(result["adjusted_alpha"] - 0.05 / 3) < 1e-10

    def test_significant_p_values_rejected(self):
        """Very small p-values should be rejected after correction."""
        p_values = [0.001, 0.001, 0.001]
        result = bonferroni_correction(p_values, alpha=0.05)
        assert all(result["reject"])

    def test_large_p_values_not_rejected(self):
        """Large p-values should not be rejected."""
        p_values = [0.5, 0.6, 0.7]
        result = bonferroni_correction(p_values, alpha=0.05)
        assert not any(result["reject"])

    def test_result_length_matches_input(self):
        """Result arrays should have same length as input."""
        p_values = [0.01, 0.05, 0.10]
        result = bonferroni_correction(p_values)
        assert len(result["reject"]) == 3


# ---------------------------------------------------------------------------
# Bootstrap CI tests
# ---------------------------------------------------------------------------

class TestBootstrapCI:
    """Tests for bootstrap confidence interval computation."""

    def test_ci_lower_less_than_upper(self):
        """Lower CI bound should be less than upper bound."""
        rng = np.random.default_rng(42)
        daily_pnl = rng.standard_normal(100) + 10.0  # positive mean
        ci_low, ci_high = bootstrap_total_profit_ci(daily_pnl, n_bootstrap=500, seed=42)
        assert ci_low < ci_high

    def test_ci_contains_true_mean_for_positive_series(self):
        """95% CI should contain the true total profit for a positive series."""
        daily_pnl = np.full(100, 10.0)  # constant positive
        ci_low, ci_high = bootstrap_total_profit_ci(daily_pnl, n_bootstrap=500, seed=42)
        true_total = 1000.0
        assert ci_low <= true_total <= ci_high

    def test_ci_lower_positive_for_strongly_positive_series(self):
        """Lower CI bound should be positive for a strongly positive P&L series."""
        daily_pnl = np.full(100, 50.0)  # strongly positive
        ci_low, ci_high = bootstrap_total_profit_ci(daily_pnl, n_bootstrap=500, seed=42)
        assert ci_low > 0.0

    def test_short_series_fallback(self):
        """Short series should use fallback bootstrap."""
        daily_pnl = np.array([10.0, 20.0, 15.0])
        ci_low, ci_high = bootstrap_total_profit_ci(daily_pnl, n_bootstrap=100, seed=42)
        assert ci_low < ci_high


# ---------------------------------------------------------------------------
# Summary table tests
# ---------------------------------------------------------------------------

class TestSummaryTable:
    """Tests for summary table generation."""

    def test_table_has_correct_columns(self, profitable_trades_df, window_metrics_list):
        """Summary table should have all required columns."""
        summary = compute_instrument_summary(profitable_trades_df, window_metrics_list, "TEST")
        table = build_summary_table([summary])
        required_cols = ["Instrument", "Total_profit_USD", "Total_trades", "Sharpe_mean"]
        for col in required_cols:
            assert col in table.columns, f"Missing column: {col}"

    def test_table_row_count(self, profitable_trades_df, window_metrics_list):
        """Table should have one row per instrument."""
        summaries = [
            compute_instrument_summary(profitable_trades_df, window_metrics_list, inst)
            for inst in ["DJI30", "EURUSD", "XAUUSD"]
        ]
        table = build_summary_table(summaries)
        assert len(table) == 3

    def test_total_profit_correct(self, profitable_trades_df, window_metrics_list):
        """Total profit in table should match sum of trade P&Ls."""
        summary = compute_instrument_summary(profitable_trades_df, window_metrics_list, "TEST")
        table = build_summary_table([summary])
        expected_profit = profitable_trades_df["net_pnl_usd"].sum()
        assert abs(table["Total_profit_USD"].iloc[0] - expected_profit) < 0.01


# ---------------------------------------------------------------------------
# Instrument summary tests
# ---------------------------------------------------------------------------

class TestInstrumentSummary:
    """Tests for per-instrument summary computation."""

    def test_empty_trades_returns_zero_profit(self, window_metrics_list):
        """Empty trades DataFrame should return zero profit."""
        empty_df = pd.DataFrame(columns=["net_pnl_usd", "direction"])
        summary = compute_instrument_summary(empty_df, window_metrics_list, "TEST")
        assert summary["total_profit"] == 0.0

    def test_long_short_split(self, profitable_trades_df, window_metrics_list):
        """Long and short profits should sum to total profit."""
        summary = compute_instrument_summary(profitable_trades_df, window_metrics_list, "TEST")
        total = summary["total_profit"]
        long_plus_short = summary["long_profit"] + summary["short_profit"]
        assert abs(total - long_plus_short) < 1e-6

    def test_sharpe_mean_in_range(self, profitable_trades_df, window_metrics_list):
        """Mean Sharpe should be within the range of window Sharpes."""
        summary = compute_instrument_summary(profitable_trades_df, window_metrics_list, "TEST")
        sharpes = [m["sharpe"] for m in window_metrics_list]
        assert min(sharpes) <= summary["sharpe_mean"] <= max(sharpes)


# ---------------------------------------------------------------------------
# Combined portfolio tests
# ---------------------------------------------------------------------------

class TestCombinedPortfolio:
    """Tests for combined portfolio aggregation."""

    def test_combined_pnl_is_sum(self):
        """Combined daily P&L should be sum of individual series."""
        dates = pd.date_range("2024-01-01", periods=10, freq="1D")
        pnl1 = pd.Series(np.ones(10) * 100.0, index=dates)
        pnl2 = pd.Series(np.ones(10) * 200.0, index=dates)
        pnl3 = pd.Series(np.ones(10) * 50.0, index=dates)
        combined = combine_daily_pnl({"A": pnl1, "B": pnl2, "C": pnl3})
        assert np.all(combined.values == 350.0)

    def test_combined_pnl_inner_join(self):
        """Combined P&L should use inner join (only common dates)."""
        dates1 = pd.date_range("2024-01-01", periods=5, freq="1D")
        dates2 = pd.date_range("2024-01-03", periods=5, freq="1D")
        pnl1 = pd.Series(np.ones(5) * 100.0, index=dates1)
        pnl2 = pd.Series(np.ones(5) * 200.0, index=dates2)
        combined = combine_daily_pnl({"A": pnl1, "B": pnl2})
        # Only 3 common dates (Jan 3, 4, 5)
        assert len(combined) == 3
