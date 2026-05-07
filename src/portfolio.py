"""
Combined Portfolio Analysis and Cross-Asset Performance Comparison.

Aggregates results from all three instrument walk-forward experiments,
performs statistical significance testing, bootstrap confidence intervals,
and buy-and-hold benchmark comparison.

Uses:
- scipy.stats for t-tests (Context7 confirmed)
- arch.bootstrap for block bootstrap (Context7 confirmed)
- statsmodels for multiple testing correction (Context7 confirmed)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.stats as stats

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Per-instrument summary
# ---------------------------------------------------------------------------


def compute_instrument_summary(
    trades_df: pd.DataFrame,
    window_metrics: List[Dict],
    instrument: str,
) -> Dict[str, Any]:
    """
    Compute comprehensive per-instrument performance statistics.

    Parameters
    ----------
    trades_df : pd.DataFrame
        Trade log from walk-forward simulation.
    window_metrics : list of dict
        Per-window metrics from walk-forward loop.
    instrument : str
        Instrument name.

    Returns
    -------
    dict
        Summary statistics matching the paper's Table 1 format.
    """
    if trades_df.empty:
        return {"instrument": instrument, "total_profit": 0.0, "total_trades": 0}

    pnls = trades_df["net_pnl_usd"].values
    long_mask = trades_df["direction"] == "long"
    short_mask = trades_df["direction"] == "short"

    long_pnls = trades_df.loc[long_mask, "net_pnl_usd"].values
    short_pnls = trades_df.loc[short_mask, "net_pnl_usd"].values

    # Per-window trade counts
    all_counts = [m["n_trades"] for m in window_metrics]
    long_counts = [m["n_long"] for m in window_metrics]
    short_counts = [m["n_short"] for m in window_metrics]
    sharpes = [m["sharpe"] for m in window_metrics]
    max_dds = [m["max_dd_pct"] for m in window_metrics]

    return {
        "instrument": instrument,
        "total_profit": float(np.sum(pnls)),
        "total_trades": len(trades_df),
        "long_profit": float(np.sum(long_pnls)) if len(long_pnls) > 0 else 0.0,
        "short_profit": float(np.sum(short_pnls)) if len(short_pnls) > 0 else 0.0,
        "n_long": int(np.sum(long_mask)),
        "n_short": int(np.sum(short_mask)),
        # Per-window all-trade stats
        "all_min": int(np.min(all_counts)) if all_counts else 0,
        "all_max": int(np.max(all_counts)) if all_counts else 0,
        "all_mean": float(np.mean(all_counts)) if all_counts else 0.0,
        # Per-window long stats
        "long_min": int(np.min(long_counts)) if long_counts else 0,
        "long_max": int(np.max(long_counts)) if long_counts else 0,
        "long_mean": float(np.mean(long_counts)) if long_counts else 0.0,
        # Per-window short stats
        "short_min": int(np.min(short_counts)) if short_counts else 0,
        "short_max": int(np.max(short_counts)) if short_counts else 0,
        "short_mean": float(np.mean(short_counts)) if short_counts else 0.0,
        # Risk metrics
        "sharpe_mean": float(np.mean(sharpes)) if sharpes else 0.0,
        "max_dd_mean": float(np.mean(max_dds)) if max_dds else 0.0,
    }


# ---------------------------------------------------------------------------
# Statistical significance testing
# ---------------------------------------------------------------------------


def ttest_daily_pnl(
    daily_pnl: np.ndarray,
    instrument: str,
) -> Dict[str, float]:
    """
    One-sample t-test: H0: mean daily P&L = 0.

    Parameters
    ----------
    daily_pnl : np.ndarray
        Daily P&L series.
    instrument : str
        Instrument name for logging.

    Returns
    -------
    dict
        Keys: t_stat, p_value, reject_h0 (at alpha=0.05).
    """
    if len(daily_pnl) < 2:
        return {"t_stat": np.nan, "p_value": np.nan, "reject_h0": False}
    t_stat, p_value = stats.ttest_1samp(daily_pnl, popmean=0.0)
    return {
        "instrument": instrument,
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "reject_h0_5pct": bool(p_value < 0.05),
    }


def bonferroni_correction(
    p_values: List[float],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Apply Bonferroni correction for multiple testing.

    Parameters
    ----------
    p_values : list of float
        Raw p-values from individual tests.
    alpha : float
        Family-wise error rate.

    Returns
    -------
    dict
        Keys: adjusted_alpha, reject (list of bool), p_values_corrected.
    """
    try:
        from statsmodels.stats.multitest import multipletests
        reject, p_corrected, _, _ = multipletests(p_values, method="bonferroni", alpha=alpha)
        return {
            "adjusted_alpha": alpha / len(p_values),
            "reject": list(reject),
            "p_values_corrected": list(p_corrected),
        }
    except ImportError:
        adjusted_alpha = alpha / len(p_values)
        reject = [p < adjusted_alpha for p in p_values]
        return {
            "adjusted_alpha": adjusted_alpha,
            "reject": reject,
            "p_values_corrected": p_values,
        }


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------


def bootstrap_total_profit_ci(
    daily_pnl: np.ndarray,
    n_bootstrap: int = 10_000,
    block_size: int = 5,
    seed: int = 42,
    confidence: float = 0.95,
) -> Tuple[float, float]:
    """
    Compute bootstrap confidence interval for total profit using block bootstrap.

    Uses StationaryBootstrap from arch library for time-series-aware resampling.
    # Using arch StationaryBootstrap — Context7 confirmed

    Parameters
    ----------
    daily_pnl : np.ndarray
        Daily P&L series.
    n_bootstrap : int
        Number of bootstrap resamples.
    block_size : int
        Block length for stationary bootstrap.
    seed : int
        Random seed.
    confidence : float
        Confidence level (default 0.95).

    Returns
    -------
    Tuple[float, float]
        (lower_bound, upper_bound) of the CI.
    """
    if len(daily_pnl) < block_size * 2:
        # Fallback to simple bootstrap
        rng = np.random.default_rng(seed)
        boot_totals = [
            float(rng.choice(daily_pnl, size=len(daily_pnl), replace=True).sum())
            for _ in range(n_bootstrap)
        ]
        alpha = (1 - confidence) / 2
        return (
            float(np.percentile(boot_totals, alpha * 100)),
            float(np.percentile(boot_totals, (1 - alpha) * 100)),
        )

    try:
        from arch.bootstrap import StationaryBootstrap

        def total_profit_fn(x: np.ndarray) -> float:
            return float(x.sum())

        bs = StationaryBootstrap(block_size, daily_pnl, seed=seed)
        boot_results = bs.apply(total_profit_fn, n_bootstrap)
        alpha = (1 - confidence) / 2
        return (
            float(np.percentile(boot_results, alpha * 100)),
            float(np.percentile(boot_results, (1 - alpha) * 100)),
        )
    except Exception as exc:
        logger.warning("arch bootstrap failed (%s), using simple bootstrap", exc)
        rng = np.random.default_rng(seed)
        boot_totals = [
            float(rng.choice(daily_pnl, size=len(daily_pnl), replace=True).sum())
            for _ in range(n_bootstrap)
        ]
        alpha = (1 - confidence) / 2
        return (
            float(np.percentile(boot_totals, alpha * 100)),
            float(np.percentile(boot_totals, (1 - alpha) * 100)),
        )


# ---------------------------------------------------------------------------
# Buy-and-hold benchmark
# ---------------------------------------------------------------------------


def compute_bah_benchmark(
    instrument: str,
    start: str = "2024-01-01",
    end: str = "2026-01-01",
) -> Dict[str, float]:
    """
    Compute buy-and-hold benchmark P&L for an instrument.

    Parameters
    ----------
    instrument : str
        Instrument key.
    start, end : str
        Analysis period dates.

    Returns
    -------
    dict
        Keys: bah_pnl_usd, initial_price, final_price, return_pct.
    """
    from src.data_pipeline import INSTRUMENT_CONFIG, download_data_yfinance

    cfg = INSTRUMENT_CONFIG[instrument]
    ticker = cfg["yfinance_ticker"]

    try:
        df = download_data_yfinance(ticker, start, end, interval="1d")
        if df.empty or len(df) < 2:
            return {"bah_pnl_usd": 0.0, "initial_price": 0.0, "final_price": 0.0, "return_pct": 0.0}

        initial_price = float(df["close"].iloc[0])
        final_price = float(df["close"].iloc[-1])
        price_change = final_price - initial_price

        # P&L for the same notional as VGRSI strategy
        lot_size = cfg["lot_size"]
        contract_size = cfg["contract_size"]
        point = cfg["point"]
        # point_value = price_change / point * point * lot_size * contract_size
        bah_pnl = price_change * lot_size * contract_size

        return_pct = (final_price - initial_price) / initial_price * 100.0

        return {
            "instrument": instrument,
            "bah_pnl_usd": float(bah_pnl),
            "initial_price": initial_price,
            "final_price": final_price,
            "return_pct": float(return_pct),
        }
    except Exception as exc:
        logger.warning("BAH benchmark failed for %s: %s", instrument, exc)
        return {"instrument": instrument, "bah_pnl_usd": 0.0, "initial_price": 0.0,
                "final_price": 0.0, "return_pct": 0.0}


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------


def build_summary_table(
    summaries: List[Dict[str, Any]],
) -> pd.DataFrame:
    """
    Build the paper's Table 1 format summary DataFrame.

    Parameters
    ----------
    summaries : list of dict
        Per-instrument summary dicts from compute_instrument_summary().

    Returns
    -------
    pd.DataFrame
        Summary table with instruments as rows.
    """
    rows = []
    for s in summaries:
        rows.append({
            "Instrument": s.get("instrument", ""),
            "All_min": s.get("all_min", 0),
            "All_max": s.get("all_max", 0),
            "All_mean": round(s.get("all_mean", 0.0), 1),
            "Long_min": s.get("long_min", 0),
            "Long_max": s.get("long_max", 0),
            "Long_mean": round(s.get("long_mean", 0.0), 1),
            "Short_min": s.get("short_min", 0),
            "Short_max": s.get("short_max", 0),
            "Short_mean": round(s.get("short_mean", 0.0), 1),
            "Sharpe_mean": round(s.get("sharpe_mean", 0.0), 2),
            "MaxDD_mean_%": round(s.get("max_dd_mean", 0.0), 1),
            "Total_trades": s.get("total_trades", 0),
            "Trades_per_day": round(s.get("trades_per_day", 0.0), 1) if "trades_per_day" in s else 0.0,
            "Total_profit_USD": round(s.get("total_profit", 0.0), 2),
            "Long_profit_USD": round(s.get("long_profit", 0.0), 2),
            "Short_profit_USD": round(s.get("short_profit", 0.0), 2),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Combined portfolio
# ---------------------------------------------------------------------------


def combine_daily_pnl(
    daily_pnl_series: Dict[str, pd.Series],
) -> pd.Series:
    """
    Combine daily P&L series from multiple instruments into a portfolio.

    Parameters
    ----------
    daily_pnl_series : dict
        Mapping of instrument → daily P&L Series with DatetimeIndex.

    Returns
    -------
    pd.Series
        Combined daily P&L (inner join on dates).
    """
    df = pd.DataFrame(daily_pnl_series)
    df.dropna(how="any", inplace=True)
    return df.sum(axis=1)
