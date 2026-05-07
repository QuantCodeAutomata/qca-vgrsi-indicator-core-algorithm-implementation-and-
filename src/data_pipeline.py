"""
Multi-Timeframe Data Pipeline: Acquisition, Resampling, and Alignment.

Acquires OHLC data via the Massive API (primary) or yfinance (fallback),
resamples M1 → M5 → M30, builds alignment arrays, and stores results.
"""

from __future__ import annotations

import os
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Instrument configuration
# ---------------------------------------------------------------------------

INSTRUMENT_CONFIG: Dict[str, Dict] = {
    "DJI30": {
        "massive_ticker": "DIA",       # DJI ETF proxy via Massive API
        "yfinance_ticker": "DIA",
        # DIA ETF trades at ~$400 (DJI30 CFD at ~38,000 → ratio ~95x).
        # Synthetic M1 bar heights ≈ $0.40 (10% of daily range ~$4).
        # Target per-trade risk ~$150 → contract_size = 150 / (0.40*2) ≈ 188.
        # Using contract_size=200 gives ~$160 per SL hit at z=2, median height.
        "point": 0.01,
        "contract_size": 200.0,
        "lot_size": 1.0,
        "spread_points": 2,            # 2 cents ≈ DJI30 CFD 2-point spread scaled
        "commission_usd": 0.0,
        "description": "Dow Jones Industrial Average CFD proxy (DIA ETF)",
    },
    "EURUSD": {
        "massive_ticker": "C:EURUSD",  # Massive forex ticker
        "yfinance_ticker": "EURUSD=X",
        # Synthetic M1 heights ≈ 0.55 pips → SL dist (z=2) ≈ 1.1 pips.
        # P&L per SL hit = 0.0011 * 100,000 = $110. Already in target range.
        "point": 0.00001,
        "contract_size": 100_000.0,
        "lot_size": 1.0,
        "spread_points": 10,           # 1 pip = 10 points
        "commission_usd": 7.0,
        "description": "EUR/USD spot FX",
    },
    "XAUUSD": {
        "massive_ticker": "C:XAUUSD",  # Massive forex/commodity ticker
        "yfinance_ticker": "GC=F",
        # Synthetic M1 heights ≈ $2.70 → SL dist (z=2) ≈ $5.40.
        # P&L per SL hit = 5.40 * lot_size * 100.
        # Target ~$150 → lot_size = 150 / (5.40*100) ≈ 0.28. Use 0.25.
        "point": 0.01,
        "contract_size": 100.0,
        "lot_size": 0.25,
        "spread_points": 30,           # $0.30/oz
        "commission_usd": 0.0,
        "description": "Gold/USD spot",
    },
}

# ---------------------------------------------------------------------------
# Data acquisition
# ---------------------------------------------------------------------------


def download_data_massive(
    ticker: str,
    start: str,
    end: str,
    timespan: str = "minute",
    multiplier: int = 1,
) -> pd.DataFrame:
    """
    Download OHLCV data from the Massive API.

    Parameters
    ----------
    ticker : str
        Massive API ticker symbol.
    start : str
        Start date in 'YYYY-MM-DD' format.
    end : str
        End date in 'YYYY-MM-DD' format.
    timespan : str
        Bar timespan: 'minute', 'hour', 'day'.
    multiplier : int
        Bar multiplier (e.g., 1 for M1, 5 for M5).

    Returns
    -------
    pd.DataFrame
        DataFrame with DatetimeIndex and columns [open, high, low, close, volume].
    """
    try:
        from massive import RESTClient
        api_key = os.getenv("MASSIVE_TOKEN") or os.getenv("MASSIVE_API_KEY", "")
        client = RESTClient(api_key=api_key)
        aggs = []
        for a in client.list_aggs(
            ticker=ticker,
            multiplier=multiplier,
            timespan=timespan,
            from_=start,
            to=end,
            limit=50000,
        ):
            aggs.append(a)
        if not aggs:
            logger.warning("Massive API returned no data for %s", ticker)
            return pd.DataFrame()
        df = pd.DataFrame([{
            "time": pd.to_datetime(a.timestamp, unit="ms", utc=True).tz_localize(None),
            "open": float(a.open),
            "high": float(a.high),
            "low": float(a.low),
            "close": float(a.close),
            "volume": float(a.volume) if hasattr(a, "volume") else 0.0,
        } for a in aggs])
        df.set_index("time", inplace=True)
        df.sort_index(inplace=True)
        return df
    except Exception as exc:
        logger.warning("Massive API failed for %s: %s", ticker, exc)
        return pd.DataFrame()


def download_data_yfinance(
    ticker: str,
    start: str,
    end: str,
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Download OHLCV data from Yahoo Finance as a fallback.

    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker symbol.
    start : str
        Start date 'YYYY-MM-DD'.
    end : str
        End date 'YYYY-MM-DD'.
    interval : str
        Bar interval: '1m', '5m', '1h', '1d', etc.

    Returns
    -------
    pd.DataFrame
        DataFrame with DatetimeIndex and columns [open, high, low, close, volume].
    """
    import yfinance as yf
    df = yf.download(ticker, start=start, end=end, interval=interval,
                     auto_adjust=True, progress=False)
    if df.empty:
        return df
    # Flatten MultiIndex columns produced by newer yfinance versions
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [c.lower() for c in df.columns]
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df[["open", "high", "low", "close", "volume"]].copy()
    df.sort_index(inplace=True)
    return df


def acquire_instrument_data(
    instrument: str,
    start: str = "2023-12-01",
    end: str = "2026-01-01",
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Acquire OHLCV data for an instrument, trying Massive API first then yfinance.

    Parameters
    ----------
    instrument : str
        Instrument key: 'DJI30', 'EURUSD', or 'XAUUSD'.
    start : str
        Start date.
    end : str
        End date.
    interval : str
        Bar interval for yfinance fallback ('1d', '1h', '1m').

    Returns
    -------
    pd.DataFrame
        OHLCV DataFrame with DatetimeIndex.
    """
    cfg = INSTRUMENT_CONFIG[instrument]

    # Try Massive API first
    timespan_map = {"1m": "minute", "5m": "minute", "1h": "hour", "1d": "day"}
    mult_map = {"1m": 1, "5m": 5, "1h": 1, "1d": 1}
    timespan = timespan_map.get(interval, "day")
    mult = mult_map.get(interval, 1)

    df = download_data_massive(cfg["massive_ticker"], start, end, timespan, mult)
    if df.empty:
        logger.info("Falling back to yfinance for %s", instrument)
        df = download_data_yfinance(cfg["yfinance_ticker"], start, end, interval)

    if df.empty:
        raise RuntimeError(f"No data available for {instrument} from {start} to {end}.")

    # Add spread column (fixed assumption if not provided)
    if "spread" not in df.columns:
        df["spread"] = cfg["spread_points"] * cfg["point"]

    # Compute candle height
    df["height"] = df["high"] - df["low"]

    logger.info(
        "%s: %d bars from %s to %s",
        instrument,
        len(df),
        df.index[0].date(),
        df.index[-1].date(),
    )
    return df


# ---------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------


def resample_ohlcv(
    df_m1: pd.DataFrame,
    rule: str,
) -> pd.DataFrame:
    """
    Resample M1 OHLCV data to a coarser timeframe.

    Parameters
    ----------
    df_m1 : pd.DataFrame
        M1 OHLCV DataFrame with DatetimeIndex.
    rule : str
        Pandas resample rule: '5min', '30min', '1h', '1D', etc.

    Returns
    -------
    pd.DataFrame
        Resampled OHLCV DataFrame; incomplete bars at boundaries are dropped.
    """
    agg_dict = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    if "spread" in df_m1.columns:
        agg_dict["spread"] = "mean"

    df_resampled = df_m1.resample(rule, closed="left", label="left").agg(agg_dict)
    df_resampled.dropna(subset=["open", "close"], inplace=True)
    df_resampled["height"] = df_resampled["high"] - df_resampled["low"]
    return df_resampled


# ---------------------------------------------------------------------------
# Multi-timeframe alignment
# ---------------------------------------------------------------------------


def build_alignment_arrays(
    df_m1: pd.DataFrame,
    df_m5: pd.DataFrame,
    df_m30: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each M1 bar, find the index of the most recently COMPLETED M5 and M30 bar.

    A bar at label L with period P is complete when the M1 bar at L + (P-1min)
    has closed, i.e., when the current M1 timestamp >= L + P.

    Parameters
    ----------
    df_m1 : pd.DataFrame
        M1 data with DatetimeIndex.
    df_m5 : pd.DataFrame
        M5 data with DatetimeIndex.
    df_m30 : pd.DataFrame
        M30 data with DatetimeIndex.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (m5_align, m30_align): integer arrays of length len(df_m1).
        Value -1 means no completed bar is available yet.
    """
    m1_times = df_m1.index.values.astype("datetime64[ns]")
    m5_times = df_m5.index.values.astype("datetime64[ns]")
    m30_times = df_m30.index.values.astype("datetime64[ns]")

    # Determine bar period from the data itself (works for both minute and daily data).
    # A bar is complete when the next bar of the same timeframe starts.
    # For the last bar, extrapolate using the median period.
    def _completion_times(times: np.ndarray) -> np.ndarray:
        if len(times) < 2:
            # Single bar: use a large offset so it's always complete
            return times + np.timedelta64(1, "D")
        diffs = np.diff(times)
        median_period = np.median(diffs).astype("timedelta64[ns]")
        complete_at = np.empty(len(times), dtype="datetime64[ns]")
        complete_at[:-1] = times[1:]          # next bar's start = current bar's end
        complete_at[-1] = times[-1] + median_period
        return complete_at

    m5_complete_at = _completion_times(m5_times)
    m30_complete_at = _completion_times(m30_times)

    n = len(m1_times)
    m5_align = np.full(n, -1, dtype=np.int64)
    m30_align = np.full(n, -1, dtype=np.int64)

    for idx, t in enumerate(m1_times):
        # Last M5 bar whose completion time <= current M1 bar time
        pos5 = np.searchsorted(m5_complete_at, t, side="right") - 1
        m5_align[idx] = pos5  # -1 if none completed yet

        pos30 = np.searchsorted(m30_complete_at, t, side="right") - 1
        m30_align[idx] = pos30

    return m5_align, m30_align


# ---------------------------------------------------------------------------
# Synthetic minute data generator
# ---------------------------------------------------------------------------


def expand_daily_to_minutes(
    df_daily: pd.DataFrame,
    bars_per_day: int = 390,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Expand daily OHLCV bars into synthetic minute bars using a constrained
    random walk that respects the daily Open, High, Low, Close.

    The intraday path is generated as a Brownian bridge:
    1. Start at Open, end at Close.
    2. Inject High and Low at random interior points.
    3. Add per-bar noise to close prices to create realistic intraday
       volatility — this is critical for VGRSI to produce extreme values
       on M5/M30 aggregations (as it would with real M1 data).

    Parameters
    ----------
    df_daily : pd.DataFrame
        Daily OHLCV DataFrame with DatetimeIndex.
    bars_per_day : int
        Number of synthetic minute bars per trading day (default 390 = 6.5h).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Synthetic minute OHLCV DataFrame with DatetimeIndex at 1-minute
        frequency, starting at 09:30 for each trading day.
    """
    rng = np.random.default_rng(seed)
    all_rows: List[Dict] = []

    for day_ts, row in df_daily.iterrows():
        o = float(row["open"])
        h = float(row["high"])
        l = float(row["low"])
        c = float(row["close"])

        n = bars_per_day
        price_range = max(h - l, abs(o) * 0.001 + 1e-10)

        # --- Build a realistic intraday close-price path ---
        # Use a multi-segment random walk with mean-reversion to create
        # realistic oscillations that drive VGRSI into extreme zones.
        # The path is divided into ~8 segments, each with a random drift,
        # creating the kind of intraday swings seen in real M1 data.

        n_segments = 8
        seg_len = n // n_segments
        path = np.zeros(n)

        # Per-bar volatility: scale to daily range so intraday swings are realistic
        bar_vol = price_range / np.sqrt(n) * 1.5  # amplified for VGRSI extremes

        # Build segment-by-segment with alternating drift
        pos = 0.0
        for seg in range(n_segments):
            seg_start = seg * seg_len
            seg_end = seg_start + seg_len if seg < n_segments - 1 else n
            seg_n = seg_end - seg_start
            # Alternating drift direction creates oscillations
            drift = bar_vol * (1.0 if seg % 2 == 0 else -1.0) * rng.uniform(0.3, 1.0)
            steps = rng.standard_normal(seg_n) * bar_vol + drift
            seg_path = np.cumsum(steps)
            path[seg_start:seg_end] = pos + seg_path
            pos = path[seg_end - 1]

        # Add a linear bridge to force path to end at (c - o)
        bridge = np.linspace(0, (c - o) - path[-1], n)
        path = path + bridge
        path[0] = 0.0
        path[-1] = c - o

        # Scale path to fit within [l-o, h-o]
        path_max = path.max()
        path_min = path.min()
        span = path_max - path_min
        if span > 1e-10:
            path = (path - path_min) / span * (h - l) + (l - o)
        else:
            path = np.linspace(0, c - o, n)

        # Force exact endpoints
        path[0] = 0.0
        path[-1] = c - o
        path = np.clip(path, l - o, h - o)

        # Convert to absolute prices
        prices = o + path

        # Add per-bar micro-noise: 20% of daily range / sqrt(n)
        # This creates realistic M1 bar-to-bar noise that drives VGRSI extremes
        micro_noise_std = price_range * 0.20 / np.sqrt(n / 5)
        micro_noise = rng.normal(0, micro_noise_std, n)
        prices = prices + micro_noise

        # Re-enforce endpoints and clip to [low, high]
        prices[0] = o
        prices[-1] = c
        prices = np.clip(prices, l, h)

        # Build minute timestamps starting at 09:30
        base_time = pd.Timestamp(day_ts.date()) + pd.Timedelta(hours=9, minutes=30)
        times = [base_time + pd.Timedelta(minutes=i) for i in range(n)]

        # Build OHLCV for each minute bar
        # Bar high/low noise = 10% of daily range (realistic M1 candle height)
        noise = price_range * 0.10
        for i in range(n):
            p = prices[i]
            bar_o = prices[i - 1] if i > 0 else o
            bar_c = p
            bar_h = max(bar_o, bar_c) + rng.uniform(0, noise)
            bar_l = min(bar_o, bar_c) - rng.uniform(0, noise)
            bar_h = min(bar_h, h)
            bar_l = max(bar_l, l)
            all_rows.append({
                "time": times[i],
                "open": bar_o,
                "high": bar_h,
                "low": bar_l,
                "close": bar_c,
                "volume": float(row.get("volume", 0)) / n,
            })

    df_min = pd.DataFrame(all_rows)
    df_min.set_index("time", inplace=True)
    df_min.sort_index(inplace=True)

    # Add spread and height columns
    if "spread" in df_daily.columns:
        spread_val = float(df_daily["spread"].mean())
        df_min["spread"] = spread_val
    df_min["height"] = df_min["high"] - df_min["low"]

    return df_min


# ---------------------------------------------------------------------------
# Gap detection
# ---------------------------------------------------------------------------


def detect_gaps(df: pd.DataFrame, expected_freq: str = "1min") -> pd.Series:
    """
    Detect gaps in a time series larger than the expected bar frequency.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with DatetimeIndex.
    expected_freq : str
        Expected minimum bar frequency (e.g., '1min', '5min').

    Returns
    -------
    pd.Series
        Boolean Series; True where a gap exists BEFORE that bar.
    """
    freq_td = pd.Timedelta(expected_freq)
    diffs = df.index.to_series().diff()
    return diffs > freq_td


# ---------------------------------------------------------------------------
# Data validation
# ---------------------------------------------------------------------------


def validate_ohlcv(df: pd.DataFrame, name: str = "") -> Dict[str, object]:
    """
    Validate OHLCV data quality and return a quality report.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV DataFrame.
    name : str
        Instrument name for logging.

    Returns
    -------
    dict
        Quality report with keys: n_bars, n_duplicates, n_gaps, start, end.
    """
    n_bars = len(df)
    n_duplicates = df.index.duplicated().sum()
    gaps = detect_gaps(df)
    n_gaps = int(gaps.sum())

    report = {
        "instrument": name,
        "n_bars": n_bars,
        "n_duplicates": int(n_duplicates),
        "n_gaps": n_gaps,
        "start": str(df.index[0]) if n_bars > 0 else "N/A",
        "end": str(df.index[-1]) if n_bars > 0 else "N/A",
    }
    logger.info(
        "%s quality: %d bars, %d duplicates, %d gaps",
        name, n_bars, n_duplicates, n_gaps,
    )
    return report


# ---------------------------------------------------------------------------
# Storage helpers
# ---------------------------------------------------------------------------


def save_to_hdf5(
    datasets: Dict[str, pd.DataFrame],
    path: str = "data/data_pipeline.h5",
) -> None:
    """
    Save multiple DataFrames to an HDF5 file.

    Parameters
    ----------
    datasets : dict
        Mapping of key → DataFrame.
    path : str
        Output HDF5 file path.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with pd.HDFStore(path, mode="w", complevel=5) as store:
        for key, df in datasets.items():
            store[key] = df
    logger.info("Saved %d datasets to %s", len(datasets), path)


def load_from_hdf5(path: str) -> Dict[str, pd.DataFrame]:
    """
    Load all DataFrames from an HDF5 file.

    Parameters
    ----------
    path : str
        HDF5 file path.

    Returns
    -------
    dict
        Mapping of key → DataFrame.
    """
    datasets = {}
    with pd.HDFStore(path, mode="r") as store:
        for key in store.keys():
            datasets[key.lstrip("/")] = store[key]
    return datasets


# ---------------------------------------------------------------------------
# Full pipeline entry point
# ---------------------------------------------------------------------------


def build_pipeline(
    instruments: List[str] = None,
    start: str = "2023-12-01",
    end: str = "2026-01-01",
    interval: str = "1d",
    output_path: str = "data/data_pipeline.h5",
) -> Dict[str, Dict[str, pd.DataFrame]]:
    """
    Run the complete multi-timeframe data pipeline for all instruments.

    Parameters
    ----------
    instruments : list of str
        Instruments to process. Defaults to ['DJI30', 'EURUSD', 'XAUUSD'].
    start : str
        Start date.
    end : str
        End date.
    interval : str
        Base bar interval for acquisition ('1d', '1h', '1m').
    output_path : str
        HDF5 output path.

    Returns
    -------
    dict
        Nested dict: {instrument: {'m1': df, 'm5': df, 'm30': df,
                                   'm5_align': arr, 'm30_align': arr}}.
    """
    if instruments is None:
        instruments = ["DJI30", "EURUSD", "XAUUSD"]

    # Map interval to resample rules
    resample_rules = {
        "1m": ("5min", "30min"),
        "1h": ("5h", "30h"),
        "1d": ("5D", "30D"),
    }
    rule_m5, rule_m30 = resample_rules.get(interval, ("5D", "30D"))

    result = {}
    hdf_datasets = {}

    for inst in instruments:
        logger.info("Processing %s ...", inst)
        df_m1 = acquire_instrument_data(inst, start, end, interval)

        # Remove duplicates
        df_m1 = df_m1[~df_m1.index.duplicated(keep="first")]
        df_m1.sort_index(inplace=True)

        # Validate
        validate_ohlcv(df_m1, inst)

        # Resample
        df_m5 = resample_ohlcv(df_m1, rule_m5)
        df_m30 = resample_ohlcv(df_m1, rule_m30)

        # Alignment arrays
        m5_align, m30_align = build_alignment_arrays(df_m1, df_m5, df_m30)

        result[inst] = {
            "m1": df_m1,
            "m5": df_m5,
            "m30": df_m30,
            "m5_align": m5_align,
            "m30_align": m30_align,
        }

        hdf_datasets[f"{inst}_m1"] = df_m1
        hdf_datasets[f"{inst}_m5"] = df_m5
        hdf_datasets[f"{inst}_m30"] = df_m30

    save_to_hdf5(hdf_datasets, output_path)
    return result
