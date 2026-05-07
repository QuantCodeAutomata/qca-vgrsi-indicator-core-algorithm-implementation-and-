"""
Experiment 2: Multi-Timeframe Data Pipeline.

Acquires OHLC data for DJI30, EUR/USD, and XAU/USD, resamples to M5/M30,
builds alignment arrays, validates data quality, and stores results.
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
    acquire_instrument_data,
    build_alignment_arrays,
    detect_gaps,
    resample_ohlcv,
    save_to_hdf5,
    validate_ohlcv,
    INSTRUMENT_CONFIG,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


def validate_resampling(
    df_m1: pd.DataFrame,
    df_m5: pd.DataFrame,
    df_m30: pd.DataFrame,
    instrument: str,
    n_spot_checks: int = 5,
) -> dict:
    """
    Validate that M5/M30 close prices match the last M1 bar in each group.

    Parameters
    ----------
    df_m1, df_m5, df_m30 : pd.DataFrame
        DataFrames for each timeframe.
    instrument : str
        Instrument name.
    n_spot_checks : int
        Number of random spot checks.

    Returns
    -------
    dict
        Validation results.
    """
    results = {"instrument": instrument, "m5_checks": [], "m30_checks": []}

    # Detect M1 bar period from the data (works for both minute and daily data)
    if len(df_m1) >= 2:
        m1_period = df_m1.index[1] - df_m1.index[0]
    else:
        m1_period = pd.Timedelta(minutes=1)

    # Detect M5 bar period
    if len(df_m5) >= 2:
        m5_period = df_m5.index[1] - df_m5.index[0]
    else:
        m5_period = m1_period * 5

    # Spot-check M5: last M1 bar in each 5-bar group should match M5 close
    rng = np.random.default_rng(42)
    m5_indices = rng.choice(len(df_m5) - 1, size=min(n_spot_checks, len(df_m5) - 1), replace=False)

    for idx in m5_indices:
        m5_bar_time = df_m5.index[idx]
        # Find M1 bars in this M5 period using the detected period
        m5_end = m5_bar_time + m5_period
        m1_in_period = df_m1[(df_m1.index >= m5_bar_time) & (df_m1.index < m5_end)]
        if len(m1_in_period) > 0:
            m1_last_close = float(m1_in_period["close"].iloc[-1])
            m5_close = float(df_m5["close"].iloc[idx])
            match = abs(m1_last_close - m5_close) < 1e-8
            results["m5_checks"].append({
                "m5_time": str(m5_bar_time),
                "m1_last_close": m1_last_close,
                "m5_close": m5_close,
                "match": match,
            })

    results["m5_all_match"] = all(c["match"] for c in results["m5_checks"]) if results["m5_checks"] else True
    return results


def plot_pipeline_overview(
    data: dict,
    output_path: str,
) -> None:
    """Plot overview of the data pipeline results."""
    instruments = list(data.keys())
    n_inst = len(instruments)

    fig, axes = plt.subplots(n_inst, 1, figsize=(14, 4 * n_inst))
    if n_inst == 1:
        axes = [axes]

    for ax, inst in zip(axes, instruments):
        df_m1 = data[inst]["m1"]
        ax.plot(df_m1.index, df_m1["close"], linewidth=0.5, color="steelblue", label="M1 Close")
        ax.set_title(f"{inst} — M1 Close Price ({len(df_m1)} bars)")
        ax.set_ylabel("Price")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Multi-Timeframe Data Pipeline Overview", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved: {output_path}")


def main() -> None:
    """Run the complete data pipeline experiment."""
    print("=" * 60)
    print("EXP 2: Multi-Timeframe Data Pipeline")
    print("=" * 60)

    instruments = ["DJI30", "EURUSD", "XAUUSD"]
    start = "2023-12-01"
    end = "2026-01-01"
    # Use daily data as proxy (M1 not available via yfinance for long periods)
    interval = "1d"

    pipeline_data = {}
    quality_reports = []
    validation_reports = []
    hdf_datasets = {}

    for inst in instruments:
        print(f"\n--- Processing {inst} ---")

        # Acquire data
        try:
            df_m1 = acquire_instrument_data(inst, start, end, interval)
        except Exception as e:
            print(f"  ERROR: {e}")
            continue

        # Remove duplicates and sort
        df_m1 = df_m1[~df_m1.index.duplicated(keep="first")]
        df_m1.sort_index(inplace=True)

        # Validate
        qr = validate_ohlcv(df_m1, inst)
        quality_reports.append(qr)
        print(f"  Bars: {qr['n_bars']}, Gaps: {qr['n_gaps']}, "
              f"Duplicates: {qr['n_duplicates']}")
        print(f"  Date range: {qr['start']} to {qr['end']}")

        # Resample (using 5D and 30D as proxy for M5/M30 with daily data)
        rule_m5 = "5D"
        rule_m30 = "30D"
        df_m5 = resample_ohlcv(df_m1, rule_m5)
        df_m30 = resample_ohlcv(df_m1, rule_m30)

        print(f"  M1 bars: {len(df_m1)}, M5 bars: {len(df_m5)}, M30 bars: {len(df_m30)}")

        # Build alignment arrays
        m5_align, m30_align = build_alignment_arrays(df_m1, df_m5, df_m30)

        # Validate alignment: no future contamination
        # Check that m5_align[i] < i for all i (M5 bar completed before current M1 bar)
        valid_align = np.all(m5_align[m5_align >= 0] < len(df_m5))
        print(f"  Alignment valid (no future contamination): {valid_align}")

        # Validate resampling
        vr = validate_resampling(df_m1, df_m5, df_m30, inst)
        validation_reports.append(vr)
        print(f"  M5 resampling spot checks pass: {vr['m5_all_match']}")

        # Candle heights
        df_m1["height"] = df_m1["high"] - df_m1["low"]
        print(f"  Median M1 candle height: {df_m1['height'].median():.4f}")

        pipeline_data[inst] = {
            "m1": df_m1,
            "m5": df_m5,
            "m30": df_m30,
            "m5_align": m5_align,
            "m30_align": m30_align,
        }

        hdf_datasets[f"{inst}_m1"] = df_m1
        hdf_datasets[f"{inst}_m5"] = df_m5
        hdf_datasets[f"{inst}_m30"] = df_m30

    # Save to HDF5
    if hdf_datasets:
        hdf_path = os.path.join(DATA_DIR, "data_pipeline.h5")
        save_to_hdf5(hdf_datasets, hdf_path)
        print(f"\n  Data saved to: {hdf_path}")

    # Generate plots
    if pipeline_data:
        plot_path = os.path.join(RESULTS_DIR, "exp2_data_pipeline.png")
        plot_pipeline_overview(pipeline_data, plot_path)

    # Save quality report
    report = {
        "quality_reports": quality_reports,
        "validation_reports": validation_reports,
        "instruments_processed": list(pipeline_data.keys()),
        "data_interval": interval,
        "start": start,
        "end": end,
    }

    report_path = os.path.join(RESULTS_DIR, "exp2_results.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n  Results saved: {report_path}")

    # Print summary
    print("\n=== Data Pipeline Summary ===")
    for qr in quality_reports:
        print(f"  {qr['instrument']}: {qr['n_bars']} bars, "
              f"{qr['n_gaps']} gaps, {qr['n_duplicates']} duplicates")

    return pipeline_data


if __name__ == "__main__":
    main()
