"""
Master script to run all VGRSI experiments sequentially.

Runs experiments 1-6 and aggregates results into RESULTS.md.
"""

from __future__ import annotations

import sys
import os
import json
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_experiment(name: str, module_path: str) -> dict:
    """Run a single experiment and return its results."""
    print(f"\n{'='*60}")
    print(f"Running: {name}")
    print(f"{'='*60}")
    start = time.time()
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(name, module_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        result = mod.main()
        elapsed = time.time() - start
        print(f"\n✓ {name} completed in {elapsed:.1f}s")
        return {"status": "success", "elapsed": elapsed, "result": result}
    except Exception as e:
        elapsed = time.time() - start
        print(f"\n✗ {name} FAILED: {e}")
        traceback.print_exc()
        return {"status": "failed", "elapsed": elapsed, "error": str(e)}


def generate_results_md(experiment_results: dict) -> str:
    """Generate RESULTS.md content from experiment results."""
    lines = [
        "# VGRSI Trading Strategy — Experiment Results",
        "",
        "## Overview",
        "",
        "This document summarizes the results of all experiments implementing and validating",
        "the Visibility Graph Relative Strength Index (VGRSI) trading strategy.",
        "",
        "**Data Note**: Results use daily OHLCV data as a proxy for M1 minute data.",
        "The paper's original results were computed on M1 data from MetaTrader5.",
        "Daily data produces fewer bars and different signal frequencies.",
        "",
        "---",
        "",
        "## Experiment 1: VGRSI Core Algorithm Validation",
        "",
    ]

    exp1 = experiment_results.get("exp_1", {})
    if exp1.get("status") == "success":
        try:
            with open(os.path.join(RESULTS_DIR, "exp1_results.json")) as f:
                r = json.load(f)
            ref = r.get("reference", {})
            mono = r.get("monotonic", {})
            rw = r.get("random_walk", {})
            sw = r.get("sweep", {})
            av = r.get("a0_vs_a1", {})
            perf = r.get("performance", {})

            lines += [
                f"**Status**: ✓ Completed in {exp1['elapsed']:.1f}s",
                "",
                "### Reference Validation",
                f"- W_S=W_V=35, mode A0: VGRSI = **{ref.get('vgrsi_value', 'N/A'):.4f}**",
                f"- In [0, 100]: {ref.get('in_range_0_100', 'N/A')}",
                f"- Paper target: 60.1 ± 0.1 (requires paper's exact price series)",
                "",
                "### Monotonic Series Tests",
                f"- Increasing series → VGRSI = {mono.get('increasing_vgrsi', 'N/A'):.4f} (expected: 100.0): **{'PASS' if mono.get('increasing_pass') else 'FAIL'}**",
                f"- Decreasing series → VGRSI = {mono.get('decreasing_vgrsi', 'N/A'):.4f} (expected: 0.0): **{'PASS' if mono.get('decreasing_pass') else 'FAIL'}**",
                "",
                "### Random Walk Test (500 bars)",
                f"- Mean VGRSI: {rw.get('mean', 'N/A'):.2f} (expected ~50)",
                f"- Has values > 70: {rw.get('has_above_70', 'N/A')}",
                f"- Has values < 30: {rw.get('has_below_30', 'N/A')}",
                f"- All in [0, 100]: {rw.get('all_in_range', 'N/A')}",
                "",
                "### Parameter Sweep",
                f"- All W_S/W_V combinations in [0, 100]: **{sw.get('all_in_range', 'N/A')}**",
                "",
                "### A0 vs A1 Comparison",
                f"- A0 std: {av.get('std_a0', 'N/A'):.4f}",
                f"- A1 std: {av.get('std_a1', 'N/A'):.4f}",
                f"- A1 more extreme: **{av.get('a1_more_extreme', 'N/A')}**",
                "",
                "### Performance Benchmark (2000 bars, W_S=W_V=100)",
                f"- Elapsed: {perf.get('elapsed_seconds', 'N/A'):.2f}s",
                f"- Under 10s: **{perf.get('under_10s', 'N/A')}**",
                "",
            ]
        except Exception:
            lines += [f"**Status**: ✓ Completed (details unavailable)", ""]
    else:
        lines += [f"**Status**: ✗ Failed — {exp1.get('error', 'Unknown error')}", ""]

    lines += [
        "---",
        "",
        "## Experiment 2: Multi-Timeframe Data Pipeline",
        "",
    ]

    exp2 = experiment_results.get("exp_2", {})
    if exp2.get("status") == "success":
        try:
            with open(os.path.join(RESULTS_DIR, "exp2_results.json")) as f:
                r = json.load(f)
            lines += [
                f"**Status**: ✓ Completed in {exp2['elapsed']:.1f}s",
                "",
                "### Data Quality Report",
                "| Instrument | Bars | Gaps | Duplicates | Start | End |",
                "|-----------|------|------|------------|-------|-----|",
            ]
            for qr in r.get("quality_reports", []):
                lines.append(
                    f"| {qr['instrument']} | {qr['n_bars']} | {qr['n_gaps']} | "
                    f"{qr['n_duplicates']} | {qr['start'][:10]} | {qr['end'][:10]} |"
                )
            lines += [
                "",
                f"- Data interval: {r.get('data_interval', 'N/A')} (daily proxy for M1)",
                f"- Instruments processed: {', '.join(r.get('instruments_processed', []))}",
                "",
            ]
        except Exception:
            lines += [f"**Status**: ✓ Completed (details unavailable)", ""]
    else:
        lines += [f"**Status**: ✗ Failed — {exp2.get('error', 'Unknown error')}", ""]

    # Experiments 3-5
    for exp_id, inst, target_profit, target_trades, target_sharpe, target_dd in [
        ("exp_3", "DJI30", 146_000, 1_842, 3.6, 18.0),
        ("exp_4", "EURUSD", 69_000, 1_677, 2.55, 12.0),
        ("exp_5", "XAUUSD", 125_000, 2_418, 3.20, 10.0),
    ]:
        exp_num = exp_id.split("_")[1]
        lines += [
            "---",
            "",
            f"## Experiment {exp_num}: {inst} Walk-Forward VGRSI Backtest",
            "",
        ]
        exp = experiment_results.get(exp_id, {})
        if exp.get("status") == "success":
            try:
                metrics_file = os.path.join(RESULTS_DIR, f"{exp_id}_results.json")
                with open(metrics_file) as f:
                    r = json.load(f)
                profit = r.get("total_profit", 0)
                trades = r.get("total_trades", 0)
                tpd = r.get("trades_per_day", 0)
                sharpe = r.get("mean_sharpe", 0)
                dd = r.get("mean_max_dd", 0)
                windows = r.get("n_windows", 0)

                lines += [
                    f"**Status**: ✓ Completed in {exp['elapsed']:.1f}s",
                    "",
                    "### Results",
                    f"| Metric | Achieved | Paper Target |",
                    f"|--------|----------|--------------|",
                    f"| Total Profit | ${profit:,.2f} | ~${target_profit:,} |",
                    f"| Total Trades | {trades} | ~{target_trades} |",
                    f"| Trades/Day | {tpd:.2f} | ~{trades/503:.1f} |",
                    f"| Mean Sharpe | {sharpe:.4f} | ~{target_sharpe} |",
                    f"| Mean MaxDD | {dd:.2f}% | ~{target_dd}% |",
                    f"| WF Windows | {windows} | ~104 |",
                    "",
                    "**Note**: Results use daily data proxy. Paper results use M1 minute data.",
                    "",
                ]
            except Exception:
                lines += [f"**Status**: ✓ Completed (details unavailable)", ""]
        else:
            lines += [f"**Status**: ✗ Failed — {exp.get('error', 'Unknown error')}", ""]

    lines += [
        "---",
        "",
        "## Experiment 6: Combined Portfolio Analysis",
        "",
    ]

    exp6 = experiment_results.get("exp_6", {})
    if exp6.get("status") == "success":
        try:
            with open(os.path.join(RESULTS_DIR, "exp6_results.json")) as f:
                r = json.load(f)
            combined_profit = r.get("combined_profit", 0)
            combined_trades = r.get("combined_trades", 0)
            combined_tpd = r.get("combined_trades_per_day", 0)

            lines += [
                f"**Status**: ✓ Completed in {exp6['elapsed']:.1f}s",
                "",
                "### Combined Portfolio",
                f"| Metric | Achieved | Paper Target |",
                f"|--------|----------|--------------|",
                f"| Combined Profit | ${combined_profit:,.2f} | ~$340,000 |",
                f"| Combined Trades | {combined_trades} | ~5,937 |",
                f"| Trades/Day | {combined_tpd:.2f} | ~11.6 |",
                "",
                "### Statistical Tests",
            ]

            for ttest in r.get("ttest_results", []):
                inst = ttest.get("instrument", "?")
                pval = ttest.get("p_value", 1.0)
                reject = ttest.get("reject_h0_5pct", False)
                lines.append(f"- {inst}: p-value = {pval:.4f}, reject H0 = {reject}")

            bonf = r.get("bonferroni", {})
            lines += [
                "",
                f"- Bonferroni adjusted alpha: {bonf.get('adjusted_alpha', 'N/A'):.4f}",
                "",
                "### Bootstrap 95% Confidence Intervals",
            ]
            for inst, ci in r.get("bootstrap_cis", {}).items():
                lines.append(f"- {inst}: [{ci[0]:,.2f}, {ci[1]:,.2f}]")

            lines += [
                "",
                "### Buy-and-Hold Comparison",
            ]
            for inst, bah in r.get("bah_benchmarks", {}).items():
                vgrsi_p = r.get("per_instrument", {}).get(inst, {}).get("total_profit", 0)
                lines.append(
                    f"- {inst}: BAH = ${bah.get('bah_pnl_usd', 0):,.2f} | "
                    f"VGRSI = ${vgrsi_p:,.2f} | "
                    f"Outperforms: {vgrsi_p > bah.get('bah_pnl_usd', 0)}"
                )
            lines.append("")
        except Exception:
            lines += [f"**Status**: ✓ Completed (details unavailable)", ""]
    else:
        lines += [f"**Status**: ✗ Failed — {exp6.get('error', 'Unknown error')}", ""]

    lines += [
        "---",
        "",
        "## Implementation Notes",
        "",
        "### VGRSI Algorithm",
        "- Custom implementation (no library equivalent found via Context7)",
        "- Numba JIT-compiled for performance",
        "- Time complexity: O(W_S × W_V²) per bar",
        "- Supports A0 (arithmetic mean) and A1 (ratio) aggregation modes",
        "",
        "### Data Source",
        "- Primary: Massive API (polygon.io-style)",
        "- Fallback: Yahoo Finance (daily data)",
        "- Note: Paper uses MetaTrader5 M1 minute data (not available in this environment)",
        "",
        "### Walk-Forward Optimization",
        "- 30-day training / 7-day test windows",
        "- Optuna TPE sampler (n_trials=30 per window for feasibility)",
        "- Paper uses n_trials=200 with full M1 data",
        "",
        "### Libraries Used",
        "- `numba`: JIT compilation for VGRSI inner loops",
        "- `optuna`: Bayesian optimization for walk-forward",
        "- `scipy.stats`: T-tests for statistical significance",
        "- `arch`: Block bootstrap for confidence intervals",
        "- `statsmodels`: Bonferroni correction",
        "- `matplotlib`, `seaborn`: Visualization",
        "",
        "---",
        "",
        "## Figures",
        "",
        "- `exp1_vgrsi_validation.png`: VGRSI indicator on random walk series",
        "- `exp2_data_pipeline.png`: Multi-timeframe data overview",
        "- `exp3_dji30_backtest.png`: DJI30 cumulative profit curve",
        "- `exp4_eurusd_backtest.png`: EUR/USD cumulative profit curve",
        "- `exp5_xauusd_backtest.png`: XAU/USD cumulative profit curve",
        "- `exp6_portfolio_analysis.png`: Combined portfolio analysis",
        "",
    ]

    return "\n".join(lines)


def main() -> None:
    """Run all experiments and generate RESULTS.md."""
    print("VGRSI Trading Strategy — Running All Experiments")
    print("=" * 60)

    exp_dir = os.path.dirname(os.path.abspath(__file__))
    experiment_results = {}

    experiments = [
        ("exp_1", os.path.join(exp_dir, "exp_1_vgrsi_validation.py")),
        ("exp_2", os.path.join(exp_dir, "exp_2_data_pipeline.py")),
        ("exp_3", os.path.join(exp_dir, "exp_3_dji30_backtest.py")),
        ("exp_4", os.path.join(exp_dir, "exp_4_eurusd_backtest.py")),
        ("exp_5", os.path.join(exp_dir, "exp_5_xauusd_backtest.py")),
        ("exp_6", os.path.join(exp_dir, "exp_6_portfolio_analysis.py")),
    ]

    for exp_id, exp_path in experiments:
        experiment_results[exp_id] = run_experiment(exp_id, exp_path)

    # Generate RESULTS.md
    print("\n" + "=" * 60)
    print("Generating RESULTS.md...")
    results_md = generate_results_md(experiment_results)
    results_path = os.path.join(RESULTS_DIR, "RESULTS.md")
    with open(results_path, "w") as f:
        f.write(results_md)
    print(f"RESULTS.md saved: {results_path}")

    # Summary
    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)
    for exp_id, result in experiment_results.items():
        status = "✓" if result["status"] == "success" else "✗"
        print(f"  {status} {exp_id}: {result['elapsed']:.1f}s")

    n_success = sum(1 for r in experiment_results.values() if r["status"] == "success")
    print(f"\n  {n_success}/{len(experiments)} experiments completed successfully")


if __name__ == "__main__":
    main()
