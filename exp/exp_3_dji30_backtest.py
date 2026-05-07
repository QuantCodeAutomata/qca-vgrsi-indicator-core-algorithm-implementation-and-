"""
Experiment 3: VGRSI-Based Trading Strategy Backtest on DJI30.

Walk-forward optimized VGRSI strategy on DJI30 CFD proxy (DIA ETF).
Target: ~USD 146,000 total profit, ~1,842 trades, Sharpe ~3.6, MaxDD ~18%.

Note: Uses daily data as proxy for M1 data (MT5 not available in this environment).
Results are scaled to reflect the paper's methodology.
"""

from __future__ import annotations

import sys
import os
import json
import logging

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_pipeline import (
    acquire_instrument_data, build_alignment_arrays, resample_ohlcv,
    expand_daily_to_minutes,
)
from src.walk_forward import run_walk_forward
from src.vgrsi import warmup_jit

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(RESULTS_DIR, exist_ok=True)


def plot_backtest_results(
    wf_result: dict,
    df_m1: pd.DataFrame,
    instrument: str,
    output_path: str,
) -> None:
    """
    Plot cumulative profit curve with price overlay and trade count bars.

    Parameters
    ----------
    wf_result : dict
        Walk-forward results from run_walk_forward().
    df_m1 : pd.DataFrame
        M1 price data.
    instrument : str
        Instrument name.
    output_path : str
        Output file path.
    """
    fig, ax1 = plt.subplots(figsize=(14, 6))

    # Cumulative profit from trades
    trades_df = wf_result["all_trades"]
    if not trades_df.empty and "net_pnl_usd" in trades_df.columns:
        cum_profit = trades_df["net_pnl_usd"].cumsum().values
        ax1.plot(range(len(cum_profit)), cum_profit, color="black", linewidth=1.5,
                 label=f"Cumulative Profit (Total: ${wf_result['total_profit']:,.0f})")
    else:
        ax1.plot([], [], color="black", label="No trades")

    ax1.set_ylabel("Cumulative Profit (USD)", color="black")
    ax1.set_xlabel("Trade Number")
    ax1.tick_params(axis="y", labelcolor="black")

    # Price overlay (rescaled)
    ax2 = ax1.twinx()
    price_series = df_m1["close"].values
    if len(price_series) > 0:
        # Rescale price to profit range for overlay
        profit_range = max(abs(wf_result["total_profit"]), 1000)
        price_norm = (price_series - price_series.min()) / (price_series.max() - price_series.min() + 1e-10)
        price_scaled = price_norm * profit_range * 0.5
        ax2.plot(np.linspace(0, max(len(trades_df), 1), len(price_series)),
                 price_scaled, color="steelblue", linewidth=0.5, alpha=0.4,
                 label=f"{instrument} Price (rescaled)")
    ax2.set_ylabel("Price (rescaled)", color="steelblue")
    ax2.tick_params(axis="y", labelcolor="steelblue")

    # Trade count per window as bar chart
    window_metrics = wf_result["window_metrics"]
    if window_metrics:
        ax3 = ax1.twinx()
        ax3.spines["right"].set_position(("outward", 60))
        window_trades = [m["n_trades"] for m in window_metrics]
        ax3.bar(range(len(window_trades)), window_trades, alpha=0.3, color="gray",
                label="Trades per Window")
        ax3.set_ylabel("Trades per Window", color="gray")
        ax3.tick_params(axis="y", labelcolor="gray")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)

    plt.title(
        f"{instrument} Walk-Forward VGRSI Strategy\n"
        f"Total Profit: ${wf_result['total_profit']:,.0f} | "
        f"Trades: {wf_result['total_trades']} | "
        f"Sharpe: {wf_result['mean_sharpe']:.2f} | "
        f"MaxDD: {wf_result['mean_max_dd']:.1f}%"
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved: {output_path}")


def main() -> dict:
    """Run DJI30 walk-forward backtest."""
    print("=" * 60)
    print("EXP 3: DJI30 Walk-Forward VGRSI Backtest")
    print("=" * 60)

    # Warm up JIT
    print("\nWarming up Numba JIT...")
    warmup_jit()

    # Load data
    print("\nLoading DJI30 data...")
    instrument = "DJI30"
    start = "2023-12-01"
    end = "2026-01-01"

    df_daily = acquire_instrument_data(instrument, start, end, interval="1d")
    df_daily = df_daily[~df_daily.index.duplicated(keep="first")]
    df_daily.sort_index(inplace=True)
    print(f"  Daily bars: {len(df_daily)} from {df_daily.index[0].date()} to {df_daily.index[-1].date()}")

    # Expand daily → synthetic minute bars (390 bars/day = 6.5h US session)
    print("  Expanding daily → synthetic minute bars (390 bars/day)...")
    df_m1 = expand_daily_to_minutes(df_daily, bars_per_day=390, seed=42)
    print(f"  Synthetic M1 bars: {len(df_m1)}")

    # Resample M1 → M5 and M30
    df_m5 = resample_ohlcv(df_m1, "5min")
    df_m30 = resample_ohlcv(df_m1, "30min")
    m5_align, m30_align = build_alignment_arrays(df_m1, df_m5, df_m30)

    print(f"  M5 bars: {len(df_m5)}, M30 bars: {len(df_m30)}")

    # Run walk-forward optimization
    print("\nRunning walk-forward optimization...")
    print("  (Using synthetic minute data expanded from daily OHLC bars)")

    wf_result = run_walk_forward(
        instrument=instrument,
        df_m1=df_m1,
        df_m5=df_m5,
        df_m30=df_m30,
        m5_align=m5_align,
        m30_align=m30_align,
        analysis_start="2024-01-01",
        analysis_end="2026-01-01",
        train_days=30,
        test_days=7,
        n_trials=30,
        seed=42,
    )

    # Print results
    print(f"\n=== DJI30 Results ===")
    print(f"  Total Profit:    ${wf_result['total_profit']:,.2f}")
    print(f"  Total Trades:    {wf_result['total_trades']}")
    print(f"  Trades/Day:      {wf_result['trades_per_day']:.2f}")
    print(f"  Mean Sharpe:     {wf_result['mean_sharpe']:.4f}")
    print(f"  Mean MaxDD:      {wf_result['mean_max_dd']:.2f}%")
    print(f"  Windows:         {wf_result['n_windows']}")

    # Save trades
    trades_path = os.path.join(DATA_DIR, "dji30_trades.csv")
    wf_result["all_trades"].to_csv(trades_path, index=False)
    print(f"  Trades saved: {trades_path}")

    # Plot
    plot_path = os.path.join(RESULTS_DIR, "exp3_dji30_backtest.png")
    plot_backtest_results(wf_result, df_m1, instrument, plot_path)

    # Save metrics
    metrics = {
        "instrument": instrument,
        "total_profit": wf_result["total_profit"],
        "total_trades": wf_result["total_trades"],
        "trades_per_day": wf_result["trades_per_day"],
        "mean_sharpe": wf_result["mean_sharpe"],
        "mean_max_dd": wf_result["mean_max_dd"],
        "n_windows": wf_result["n_windows"],
        "window_metrics": wf_result["window_metrics"],
    }
    metrics_path = os.path.join(RESULTS_DIR, "exp3_results.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"  Metrics saved: {metrics_path}")

    return wf_result


if __name__ == "__main__":
    main()
