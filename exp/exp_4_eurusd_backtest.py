"""
Experiment 4: VGRSI-Based Trading Strategy Backtest on EUR/USD.

Walk-forward optimized VGRSI strategy on EUR/USD.
Target: ~USD 69,000 total profit, ~1,677 trades, Sharpe ~2.55, MaxDD ~12%.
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


def plot_eurusd_results(wf_result: dict, df_m1: pd.DataFrame, output_path: str) -> None:
    """Plot EUR/USD backtest results."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))

    # Cumulative profit
    trades_df = wf_result["all_trades"]
    if not trades_df.empty:
        cum_profit = trades_df["net_pnl_usd"].cumsum().values
        ax1.plot(range(len(cum_profit)), cum_profit, color="black", linewidth=1.5,
                 label=f"Cumulative Profit (${wf_result['total_profit']:,.0f})")
        # Long vs short breakdown
        long_mask = trades_df["direction"] == "long"
        short_mask = trades_df["direction"] == "short"
        long_cum = trades_df.loc[long_mask, "net_pnl_usd"].cumsum()
        short_cum = trades_df.loc[short_mask, "net_pnl_usd"].cumsum()
        if len(long_cum) > 0:
            ax1.plot(long_mask.cumsum()[long_mask].values - 1, long_cum.values,
                     color="green", linewidth=0.8, alpha=0.7, label="Long P&L")
        if len(short_cum) > 0:
            ax1.plot(short_mask.cumsum()[short_mask].values - 1, short_cum.values,
                     color="red", linewidth=0.8, alpha=0.7, label="Short P&L")

    ax1.set_ylabel("Cumulative Profit (USD)")
    ax1.set_title(f"EUR/USD Walk-Forward VGRSI Strategy\n"
                  f"Profit: ${wf_result['total_profit']:,.0f} | "
                  f"Trades: {wf_result['total_trades']} | "
                  f"Sharpe: {wf_result['mean_sharpe']:.2f} | "
                  f"MaxDD: {wf_result['mean_max_dd']:.1f}%")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)

    # EUR/USD price
    ax2.plot(df_m1.index, df_m1["close"], color="steelblue", linewidth=0.8)
    ax2.set_ylabel("EUR/USD Price")
    ax2.set_xlabel("Date")
    ax2.set_title("EUR/USD Price (Declining Phase Visible)")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved: {output_path}")


def main() -> dict:
    """Run EUR/USD walk-forward backtest."""
    print("=" * 60)
    print("EXP 4: EUR/USD Walk-Forward VGRSI Backtest")
    print("=" * 60)

    warmup_jit()

    print("\nLoading EUR/USD data...")
    instrument = "EURUSD"
    start = "2023-12-01"
    end = "2026-01-01"

    df_daily = acquire_instrument_data(instrument, start, end, interval="1d")
    df_daily = df_daily[~df_daily.index.duplicated(keep="first")]
    df_daily.sort_index(inplace=True)
    print(f"  Daily bars: {len(df_daily)} from {df_daily.index[0].date()} to {df_daily.index[-1].date()}")

    # Expand daily → synthetic minute bars (390 bars/day for computation feasibility)
    # Note: real EUR/USD trades ~1440 min/day; 390 bars/day used as proxy for speed
    print("  Expanding daily → synthetic minute bars (390 bars/day)...")
    df_m1 = expand_daily_to_minutes(df_daily, bars_per_day=390, seed=42)
    print(f"  Synthetic M1 bars: {len(df_m1)}")

    df_m5 = resample_ohlcv(df_m1, "5min")
    df_m30 = resample_ohlcv(df_m1, "30min")
    m5_align, m30_align = build_alignment_arrays(df_m1, df_m5, df_m30)

    print(f"  M5 bars: {len(df_m5)}, M30 bars: {len(df_m30)}")

    # Identify declining phase
    prices = df_daily["close"].values
    if len(prices) > 10:
        peak_idx = np.argmax(prices)
        trough_idx = np.argmin(prices[peak_idx:]) + peak_idx
        decline_pct = (prices[peak_idx] - prices[trough_idx]) / prices[peak_idx] * 100
        print(f"\n  EUR/USD declining phase: {decline_pct:.1f}% from peak to trough")

    print("\nRunning walk-forward optimization...")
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

    print(f"\n=== EUR/USD Results ===")
    print(f"  Total Profit:    ${wf_result['total_profit']:,.2f}")
    print(f"  Total Trades:    {wf_result['total_trades']}")
    print(f"  Trades/Day:      {wf_result['trades_per_day']:.2f}")
    print(f"  Mean Sharpe:     {wf_result['mean_sharpe']:.4f}")
    print(f"  Mean MaxDD:      {wf_result['mean_max_dd']:.2f}%")

    # Long vs short analysis
    trades_df = wf_result["all_trades"]
    if not trades_df.empty:
        long_profit = trades_df.loc[trades_df["direction"] == "long", "net_pnl_usd"].sum()
        short_profit = trades_df.loc[trades_df["direction"] == "short", "net_pnl_usd"].sum()
        print(f"  Long Profit:     ${long_profit:,.2f}")
        print(f"  Short Profit:    ${short_profit:,.2f}")

    # Save
    trades_path = os.path.join(DATA_DIR, "eurusd_trades.csv")
    wf_result["all_trades"].to_csv(trades_path, index=False)

    plot_path = os.path.join(RESULTS_DIR, "exp4_eurusd_backtest.png")
    plot_eurusd_results(wf_result, df_m1, plot_path)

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
    metrics_path = os.path.join(RESULTS_DIR, "exp4_results.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"  Metrics saved: {metrics_path}")

    return wf_result


if __name__ == "__main__":
    main()
