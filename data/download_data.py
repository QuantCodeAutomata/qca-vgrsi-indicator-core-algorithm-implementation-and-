"""
Data Download Script.

Downloads OHLCV data for DJI30, EUR/USD, and XAU/USD using the Massive API
(primary) or yfinance (fallback) and saves to the data directory.
"""

from __future__ import annotations

import os
import sys
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_pipeline import build_pipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

DATA_DIR = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    """Download and save all instrument data."""
    print("Downloading data for DJI30, EURUSD, XAUUSD...")
    print("Primary source: Massive API | Fallback: yfinance (daily data)")

    pipeline_data = build_pipeline(
        instruments=["DJI30", "EURUSD", "XAUUSD"],
        start="2023-12-01",
        end="2026-01-01",
        interval="1d",
        output_path=os.path.join(DATA_DIR, "data_pipeline.h5"),
    )

    print("\nDownload complete. Summary:")
    for inst, data in pipeline_data.items():
        df = data["m1"]
        print(f"  {inst}: {len(df)} bars, {df.index[0].date()} to {df.index[-1].date()}")


if __name__ == "__main__":
    main()
