"""
Experiment 6: Combined Portfolio Analysis and Cross-Asset Performance Comparison.

Aggregates results from DJI30, EUR/USD, and XAU/USD walk-forward experiments,
performs statistical significance testing, bootstrap CI, and buy-and-hold comparison.

Uses:
- scipy.stats for t-tests (Context7 confirmed)
- arch.bootstrap for block bootstrap (Context7 confirmed)
- statsmodels for Bonferroni correction (Context7 confirmed)
"""

from __future__ import annotations

import sys
import os
import json
import logging

import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.portfolio import (
    compute_instrument_summary,
    ttest_daily_pnl,
    bonferroni_correction,
    bootstrap_total_profit_ci,
    compute_bah_benchmark,
    build_summary_table,
    combine_daily_pnl,
)
from src.data_pipeline import acquire_instrument_data, build_alignment_arrays, resample_ohlcv
from src.walk_forward import run_walk_forward
from src.vgrsi import warmup_jit

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_or_run_instrument(
    instrument: str,
    start: str = "2023-12-01",
    end: str = "2026-01-01",
    n_trials: int = 30,
) -> dict:
    """
    Load existing results or run walk-forward for an instrument.

    Parameters
    ----------
    instrument : str
        Instrument key.
    start, end : str
        Data date range.
    n_trials : int
        Optuna trials per window.

    Returns
    -------
    dict
        Walk-forward results.
    """
    trades_path = os.path.join(DATA_DIR, f"{instrument.lower()}_trades.csv")
    metrics_path = os.path.join(RESULTS_DIR, f"exp{'3' if instrument=='DJI30' else '4' if instrument=='EURUSD' else '5'}_results.json")

    if os.path.exists(trades_path) and os.path.exists(metrics_path):
        print(f"  Loading cached results for {instrument}...")
        trades_df = pd.read_csv(trades_path)
        with open(metrics_path) as f:
            metrics = json.load(f)
        return {
            "instrument": instrument,
            "all_trades": trades_df,
            "window_metrics": metrics.get("window_metrics", []),
            "total_profit": metrics.get("total_profit", 0.0),
            "total_trades": metrics.get("total_trades", 0),
            "trades_per_day": metrics.get("trades_per_day", 0.0),
            "mean_sharpe": metrics.get("mean_sharpe", 0.0),
            "mean_max_dd": metrics.get("mean_max_dd", 0.0),
            "n_windows": metrics.get("n_windows", 0),
            "equity_curve": np.array([]),
        }

    print(f"  Running walk-forward for {instrument}...")
    warmup_jit()
    df_m1 = acquire_instrument_data(instrument, start, end, interval="1d")
    df_m1 = df_m1[~df_m1.index.duplicated(keep="first")]
    df_m1.sort_index(inplace=True)
    df_m5 = resample_ohlcv(df_m1, "5D")
    df_m30 = resample_ohlcv(df_m1, "30D")
    m5_align, m30_align = build_alignment_arrays(df_m1, df_m5, df_m30)

    return run_walk_forward(
        instrument=instrument,
        df_m1=df_m1, df_m5=df_m5, df_m30=df_m30,
        m5_align=m5_align, m30_align=m30_align,
        analysis_start="2024-01-01",
        analysis_end="2026-01-01",
        train_days=30, test_days=7,
        n_trials=n_trials, seed=42,
    )


def extract_daily_pnl(trades_df: pd.DataFrame) -> np.ndarray:
    """
    Extract approximate daily P&L from trade records.

    Parameters
    ----------
    trades_df : pd.DataFrame
        Trade log.

    Returns
    -------
    np.ndarray
        Daily P&L array.
    """
    if trades_df.empty or "net_pnl_usd" not in trades_df.columns:
        return np.array([0.0])
    # Use trade P&L as proxy for daily P&L (one trade per period)
    return trades_df["net_pnl_usd"].values


def plot_combined_portfolio(
    results: dict,
    output_path: str,
) -> None:
    """Plot combined portfolio equity curves for all instruments."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    instruments = ["DJI30", "EURUSD", "XAUUSD"]
    colors = {"DJI30": "steelblue", "EURUSD": "darkorange", "XAUUSD": "goldenrod"}

    # Individual cumulative profit curves
    ax_main = axes[0, 0]
    for inst in instruments:
        if inst in results:
            trades_df = results[inst]["all_trades"]
            if not isinstance(trades_df, pd.DataFrame):
                trades_df = pd.DataFrame(trades_df)
            if not trades_df.empty and "net_pnl_usd" in trades_df.columns:
                cum = trades_df["net_pnl_usd"].cumsum().values
                ax_main.plot(range(len(cum)), cum, color=colors[inst],
                             linewidth=1.2, label=f"{inst} (${results[inst]['total_profit']:,.0f})")
    ax_main.set_title("Individual Instrument Cumulative Profit")
    ax_main.set_ylabel("Cumulative Profit (USD)")
    ax_main.set_xlabel("Trade Number")
    ax_main.legend(fontsize=8)
    ax_main.grid(True, alpha=0.3)

    # Combined portfolio
    ax_combined = axes[0, 1]
    all_pnls = []
    for inst in instruments:
        if inst in results:
            trades_df = results[inst]["all_trades"]
            if not isinstance(trades_df, pd.DataFrame):
                trades_df = pd.DataFrame(trades_df)
            if not trades_df.empty and "net_pnl_usd" in trades_df.columns:
                all_pnls.extend(trades_df["net_pnl_usd"].tolist())
    if all_pnls:
        combined_cum = np.cumsum(all_pnls)
        ax_combined.plot(range(len(combined_cum)), combined_cum, color="black",
                         linewidth=1.5, label=f"Combined (${sum(all_pnls):,.0f})")
    ax_combined.set_title("Combined Portfolio Cumulative Profit")
    ax_combined.set_ylabel("Cumulative Profit (USD)")
    ax_combined.set_xlabel("Trade Number")
    ax_combined.legend(fontsize=8)
    ax_combined.grid(True, alpha=0.3)

    # Long vs Short profit bar chart
    ax_ls = axes[1, 0]
    inst_names = []
    long_profits = []
    short_profits = []
    for inst in instruments:
        if inst in results:
            trades_df = results[inst]["all_trades"]
            if not isinstance(trades_df, pd.DataFrame):
                trades_df = pd.DataFrame(trades_df)
            if not trades_df.empty and "net_pnl_usd" in trades_df.columns:
                lp = trades_df.loc[trades_df["direction"] == "long", "net_pnl_usd"].sum() if "direction" in trades_df.columns else 0
                sp = trades_df.loc[trades_df["direction"] == "short", "net_pnl_usd"].sum() if "direction" in trades_df.columns else 0
                inst_names.append(inst)
                long_profits.append(lp)
                short_profits.append(sp)

    if inst_names:
        x = np.arange(len(inst_names))
        width = 0.35
        ax_ls.bar(x - width/2, long_profits, width, label="Long", color="green", alpha=0.7)
        ax_ls.bar(x + width/2, short_profits, width, label="Short", color="red", alpha=0.7)
        ax_ls.set_xticks(x)
        ax_ls.set_xticklabels(inst_names)
        ax_ls.set_ylabel("Profit (USD)")
        ax_ls.set_title("Long vs Short Profit by Instrument")
        ax_ls.legend()
        ax_ls.grid(True, alpha=0.3, axis="y")

    # Sharpe ratio comparison
    ax_sharpe = axes[1, 1]
    sharpe_data = {}
    for inst in instruments:
        if inst in results:
            wm = results[inst].get("window_metrics", [])
            if wm:
                sharpes = [m["sharpe"] for m in wm if isinstance(m, dict)]
                if sharpes:
                    sharpe_data[inst] = sharpes

    if sharpe_data:
        for inst, sharpes in sharpe_data.items():
            ax_sharpe.hist(sharpes, bins=10, alpha=0.5, color=colors.get(inst, "gray"),
                           label=f"{inst} (mean={np.mean(sharpes):.2f})")
        ax_sharpe.set_xlabel("Sharpe Ratio")
        ax_sharpe.set_ylabel("Frequency")
        ax_sharpe.set_title("Distribution of Per-Window Sharpe Ratios")
        ax_sharpe.legend(fontsize=8)
        ax_sharpe.grid(True, alpha=0.3)

    plt.suptitle("Combined Portfolio Analysis — VGRSI Strategy", fontsize=13)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved: {output_path}")


def main() -> None:
    """Run combined portfolio analysis."""
    print("=" * 60)
    print("EXP 6: Combined Portfolio Analysis")
    print("=" * 60)

    instruments = ["DJI30", "EURUSD", "XAUUSD"]
    results = {}

    # Load or run each instrument
    print("\n--- Loading/Running Instrument Results ---")
    for inst in instruments:
        results[inst] = load_or_run_instrument(inst)

    # Per-instrument summaries
    print("\n--- Per-Instrument Summaries ---")
    summaries = []
    ttest_results = []
    p_values = []

    for inst in instruments:
        r = results[inst]
        trades_df = r["all_trades"]
        if not isinstance(trades_df, pd.DataFrame):
            trades_df = pd.DataFrame(trades_df)

        wm = r.get("window_metrics", [])
        summary = compute_instrument_summary(trades_df, wm, inst)
        summary["trades_per_day"] = r.get("trades_per_day", 0.0)
        summaries.append(summary)

        # T-test on daily P&L
        daily_pnl = extract_daily_pnl(trades_df)
        ttest = ttest_daily_pnl(daily_pnl, inst)
        ttest_results.append(ttest)
        p_values.append(ttest["p_value"] if not np.isnan(ttest["p_value"]) else 1.0)

        print(f"\n  {inst}:")
        print(f"    Total Profit: ${summary['total_profit']:,.2f}")
        print(f"    Total Trades: {summary['total_trades']}")
        print(f"    Sharpe Mean:  {summary['sharpe_mean']:.4f}")
        print(f"    MaxDD Mean:   {summary['max_dd_mean']:.2f}%")
        print(f"    T-test p-val: {ttest['p_value']:.4f} (reject H0: {ttest['reject_h0_5pct']})")

    # Bonferroni correction
    print("\n--- Multiple Testing Correction (Bonferroni) ---")
    bonf = bonferroni_correction(p_values)
    print(f"  Adjusted alpha: {bonf['adjusted_alpha']:.4f}")
    for i, inst in enumerate(instruments):
        print(f"  {inst}: reject H0 = {bonf['reject'][i]}")

    # Bootstrap confidence intervals
    print("\n--- Bootstrap 95% Confidence Intervals ---")
    boot_cis = {}
    for inst in instruments:
        trades_df = results[inst]["all_trades"]
        if not isinstance(trades_df, pd.DataFrame):
            trades_df = pd.DataFrame(trades_df)
        daily_pnl = extract_daily_pnl(trades_df)
        ci_low, ci_high = bootstrap_total_profit_ci(daily_pnl, n_bootstrap=1000, seed=42)
        boot_cis[inst] = (ci_low, ci_high)
        print(f"  {inst}: 95% CI = [{ci_low:,.2f}, {ci_high:,.2f}]")

    # Buy-and-hold benchmark
    print("\n--- Buy-and-Hold Benchmark ---")
    bah_results = {}
    for inst in instruments:
        bah = compute_bah_benchmark(inst, "2024-01-01", "2026-01-01")
        bah_results[inst] = bah
        vgrsi_profit = results[inst]["total_profit"]
        print(f"  {inst}: BAH P&L = ${bah['bah_pnl_usd']:,.2f} | "
              f"VGRSI P&L = ${vgrsi_profit:,.2f} | "
              f"VGRSI outperforms: {vgrsi_profit > bah['bah_pnl_usd']}")

    # Combined portfolio
    print("\n--- Combined Portfolio ---")
    combined_profit = sum(results[inst]["total_profit"] for inst in instruments)
    combined_trades = sum(results[inst]["total_trades"] for inst in instruments)
    combined_trades_per_day = combined_trades / 503
    print(f"  Combined Total Profit: ${combined_profit:,.2f}")
    print(f"  Combined Total Trades: {combined_trades}")
    print(f"  Combined Trades/Day:   {combined_trades_per_day:.2f}")
    print(f"  Paper target: ~$340,000, ~5,937 trades, ~11.6/day")

    # Summary table
    print("\n--- Summary Table (Paper Table 1 Format) ---")
    summary_table = build_summary_table(summaries)
    print(summary_table.to_string(index=False))

    # Add combined row
    combined_row = pd.DataFrame([{
        "Instrument": "COMBINED",
        "All_min": "-", "All_max": "-", "All_mean": "-",
        "Long_min": "-", "Long_max": "-", "Long_mean": "-",
        "Short_min": "-", "Short_max": "-", "Short_mean": "-",
        "Sharpe_mean": round(np.mean([s["sharpe_mean"] for s in summaries]), 2),
        "MaxDD_mean_%": round(np.mean([s["max_dd_mean"] for s in summaries]), 1),
        "Total_trades": combined_trades,
        "Trades_per_day": round(combined_trades_per_day, 1),
        "Total_profit_USD": round(combined_profit, 2),
        "Long_profit_USD": round(sum(s["long_profit"] for s in summaries), 2),
        "Short_profit_USD": round(sum(s["short_profit"] for s in summaries), 2),
    }])
    summary_table = pd.concat([summary_table, combined_row], ignore_index=True)

    # Save summary table
    table_path = os.path.join(RESULTS_DIR, "exp6_summary_table.csv")
    summary_table.to_csv(table_path, index=False)
    print(f"\n  Summary table saved: {table_path}")

    # Generate plots
    plot_path = os.path.join(RESULTS_DIR, "exp6_portfolio_analysis.png")
    plot_combined_portfolio(results, plot_path)

    # Save all results
    portfolio_results = {
        "combined_profit": combined_profit,
        "combined_trades": combined_trades,
        "combined_trades_per_day": combined_trades_per_day,
        "per_instrument": {
            inst: {
                "total_profit": results[inst]["total_profit"],
                "total_trades": results[inst]["total_trades"],
                "mean_sharpe": results[inst]["mean_sharpe"],
                "mean_max_dd": results[inst]["mean_max_dd"],
            }
            for inst in instruments
        },
        "ttest_results": ttest_results,
        "bonferroni": bonf,
        "bootstrap_cis": {k: list(v) for k, v in boot_cis.items()},
        "bah_benchmarks": bah_results,
        "paper_targets": {
            "combined_profit": 340_000,
            "combined_trades": 5_937,
            "trades_per_day": 11.6,
        },
    }

    results_path = os.path.join(RESULTS_DIR, "exp6_results.json")
    with open(results_path, "w") as f:
        json.dump(portfolio_results, f, indent=2, default=str)
    print(f"  Results saved: {results_path}")

    print("\n=== Portfolio Analysis Complete ===")
    print(f"  Combined Profit: ${combined_profit:,.2f} (target: ~$340,000)")
    print(f"  Note: Results use daily data proxy; M1 data would yield different values.")

    return portfolio_results


if __name__ == "__main__":
    main()
