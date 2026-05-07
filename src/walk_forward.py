"""
Walk-Forward Optimization Engine for VGRSI Strategy.

Implements the 30-day train / 7-day test walk-forward loop with
Optuna-based Bayesian optimization for parameter search.

Custom — Context7 found no library equivalent for this specific WFO structure.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import optuna

from src.backtest import (
    SimulationParams,
    Trade,
    compute_window_metrics,
    simulate,
    trades_to_dataframe,
)
from src.data_pipeline import INSTRUMENT_CONFIG

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Parameter bounds
# ---------------------------------------------------------------------------

WS_WV_CHOICES = [5] + list(range(10, 55, 5))   # [5,10,15,...,50] — include 5 for M1/M5
WS_WV_M30_CHOICES = [5] + list(range(10, 55, 5))  # include 5 for M30 (needed for volatility)
MODE_CHOICES = ["A0", "A1"]
# Threshold ranges: paper specifies [20,35] / [70,95] for real M1 data.
# With synthetic daily-expanded data the VGRSI distribution is wider, so we
# extend the search space to [20,50] / [50,95] to ensure the optimizer can
# find parameter sets that generate a sufficient number of trades.
THETA_BUY_CHOICES = list(range(20, 51, 1))   # 20–50 (extended for synthetic data)
THETA_SELL_CHOICES = list(range(50, 96, 1))  # 50–95 (extended for synthetic data)
N_CHOICES = [5, 10, 15, 20, 30, 50]
Z_CHOICES = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]

# Minimum trades per training window — prevents the optimizer from selecting
# zero-trade parameter sets (which trivially score $0 profit).
MIN_TRADES_PER_WINDOW = 5
ZERO_TRADE_PENALTY = -5_000.0   # applied per missing trade below MIN_TRADES


# ---------------------------------------------------------------------------
# Objective function factory
# ---------------------------------------------------------------------------


def make_objective(
    prices_m1: np.ndarray,
    prices_m5: np.ndarray,
    prices_m30: np.ndarray,
    highs_m1: np.ndarray,
    lows_m1: np.ndarray,
    m5_align: np.ndarray,
    m30_align: np.ndarray,
    train_start: int,
    train_end: int,
    instrument_cfg: Dict[str, Any],
):
    """
    Create an Optuna objective function for a given training window.

    Parameters
    ----------
    prices_m1, prices_m5, prices_m30 : np.ndarray
        Full price arrays for all three timeframes.
    highs_m1, lows_m1 : np.ndarray
        M1 high/low arrays.
    m5_align, m30_align : np.ndarray
        Alignment index arrays.
    train_start, train_end : int
        Bar indices for the training window [train_start, train_end).
    instrument_cfg : dict
        Instrument configuration from INSTRUMENT_CONFIG.

    Returns
    -------
    callable
        Optuna objective function.
    """
    def objective(trial: optuna.Trial) -> float:
        ws_m1 = trial.suggest_categorical("ws_m1", WS_WV_CHOICES)
        wv_m1 = trial.suggest_categorical("wv_m1", WS_WV_CHOICES)
        ws_m5 = trial.suggest_categorical("ws_m5", WS_WV_CHOICES)
        wv_m5 = trial.suggest_categorical("wv_m5", WS_WV_CHOICES)
        # M30 uses smaller parameter range (fewer bars available with daily proxy data)
        ws_m30 = trial.suggest_categorical("ws_m30", WS_WV_M30_CHOICES)
        wv_m30 = trial.suggest_categorical("wv_m30", WS_WV_M30_CHOICES)
        mode = trial.suggest_categorical("mode", MODE_CHOICES)
        theta_buy = trial.suggest_categorical("theta_buy", THETA_BUY_CHOICES)
        theta_sell = trial.suggest_categorical("theta_sell", THETA_SELL_CHOICES)
        n_bars = trial.suggest_categorical("n_bars", N_CHOICES)
        z_mult = trial.suggest_categorical("z_mult", Z_CHOICES)

        params = SimulationParams(
            ws_m1=ws_m1, wv_m1=wv_m1,
            ws_m5=ws_m5, wv_m5=wv_m5,
            ws_m30=ws_m30, wv_m30=wv_m30,
            mode=mode,
            theta_buy=float(theta_buy),
            theta_sell=float(theta_sell),
            n_bars=n_bars,
            z_mult=z_mult,
            lot_size=instrument_cfg["lot_size"],
            # point_value: dollar P&L per 1 price-unit move per 1 lot
            # = contract_size (units per lot) × 1 USD per unit
            point_value=instrument_cfg["contract_size"],
            spread_price=instrument_cfg["spread_points"] * instrument_cfg["point"] / 2.0,
            commission_usd=instrument_cfg["commission_usd"],
            min_interval_bars=30,  # 30 M1 bars = 30 minutes (paper spec)
        )

        try:
            trades, _, _ = simulate(
                params, prices_m1, prices_m5, prices_m30,
                highs_m1, lows_m1, m5_align, m30_align,
                start_idx=train_start, end_idx=train_end,
            )
            n_trades = len(trades)
            total_profit = sum(t.net_pnl_usd for t in trades)
        except Exception:
            return -1e9

        # Penalise parameter sets that generate too few trades.
        # This prevents the optimizer from converging on zero-trade solutions
        # (which trivially score $0 and beat any losing strategy).
        if n_trades < MIN_TRADES_PER_WINDOW:
            shortage = MIN_TRADES_PER_WINDOW - n_trades
            total_profit += ZERO_TRADE_PENALTY * shortage

        return total_profit  # maximize

    return objective


# ---------------------------------------------------------------------------
# Walk-forward loop
# ---------------------------------------------------------------------------


def run_walk_forward(
    instrument: str,
    df_m1: pd.DataFrame,
    df_m5: pd.DataFrame,
    df_m30: pd.DataFrame,
    m5_align: np.ndarray,
    m30_align: np.ndarray,
    analysis_start: str = "2024-01-01",
    analysis_end: str = "2026-01-01",
    train_days: int = 30,
    test_days: int = 7,
    n_trials: int = 50,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Run the complete walk-forward optimization for one instrument.

    Parameters
    ----------
    instrument : str
        Instrument key ('DJI30', 'EURUSD', 'XAUUSD').
    df_m1, df_m5, df_m30 : pd.DataFrame
        OHLCV DataFrames for each timeframe.
    m5_align, m30_align : np.ndarray
        Alignment arrays from build_alignment_arrays().
    analysis_start : str
        Start of the out-of-sample analysis period.
    analysis_end : str
        End of the analysis period.
    train_days : int
        Training window length in calendar days.
    test_days : int
        Test window length in calendar days.
    n_trials : int
        Number of Optuna trials per training window.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        Keys: all_trades (DataFrame), window_metrics (list of dicts),
              equity_curve (np.ndarray), total_profit, total_trades,
              mean_sharpe, mean_max_dd.
    """
    np.random.seed(seed)
    cfg = INSTRUMENT_CONFIG[instrument]

    prices_m1 = df_m1["close"].values.astype(np.float64)
    prices_m5 = df_m5["close"].values.astype(np.float64)
    prices_m30 = df_m30["close"].values.astype(np.float64)
    highs_m1 = df_m1["high"].values.astype(np.float64)
    lows_m1 = df_m1["low"].values.astype(np.float64)
    timestamps_m1 = df_m1.index.values  # numpy datetime64 array

    m1_index = df_m1.index

    # Convert analysis dates to bar indices
    analysis_start_ts = pd.Timestamp(analysis_start)
    analysis_end_ts = pd.Timestamp(analysis_end)

    # Find first bar >= analysis_start
    analysis_bar_start = int(np.searchsorted(m1_index, analysis_start_ts))
    analysis_bar_end = int(np.searchsorted(m1_index, analysis_end_ts))
    analysis_bar_end = min(analysis_bar_end, len(prices_m1))

    logger.info(
        "%s: analysis bars %d to %d (%d bars)",
        instrument, analysis_bar_start, analysis_bar_end,
        analysis_bar_end - analysis_bar_start,
    )

    all_trades: List[Trade] = []
    window_metrics: List[Dict] = []
    equity_segments: List[np.ndarray] = []

    # Walk-forward loop
    test_start_ts = analysis_start_ts
    window_idx = 0

    while test_start_ts < analysis_end_ts:
        train_start_ts = test_start_ts - pd.Timedelta(days=train_days)
        train_end_ts = test_start_ts
        test_end_ts = test_start_ts + pd.Timedelta(days=test_days)
        test_end_ts = min(test_end_ts, analysis_end_ts)

        # Convert to bar indices
        train_start_bar = max(0, int(np.searchsorted(m1_index, train_start_ts)))
        train_end_bar = int(np.searchsorted(m1_index, train_end_ts))
        test_start_bar = train_end_bar
        test_end_bar = int(np.searchsorted(m1_index, test_end_ts))
        test_end_bar = min(test_end_bar, len(prices_m1))

        if train_end_bar <= train_start_bar or test_end_bar <= test_start_bar:
            test_start_ts += pd.Timedelta(days=test_days)
            continue

        logger.info(
            "Window %d: train [%s, %s) test [%s, %s)",
            window_idx,
            train_start_ts.date(), train_end_ts.date(),
            test_start_ts.date(), test_end_ts.date(),
        )

        # ---- Optimize on training window ----
        obj_fn = make_objective(
            prices_m1, prices_m5, prices_m30,
            highs_m1, lows_m1, m5_align, m30_align,
            train_start_bar, train_end_bar, cfg,
        )

        sampler = optuna.samplers.TPESampler(seed=seed + window_idx)
        study = optuna.create_study(
            direction="maximize",
            sampler=sampler,
            study_name=f"{instrument}_w{window_idx}",
        )
        study.optimize(obj_fn, n_trials=n_trials, show_progress_bar=False)

        best_params = study.best_params

        # ---- Test on out-of-sample window ----
        test_params = SimulationParams(
            ws_m1=best_params["ws_m1"],
            wv_m1=best_params["wv_m1"],
            ws_m5=best_params["ws_m5"],
            wv_m5=best_params["wv_m5"],
            ws_m30=best_params["ws_m30"],
            wv_m30=best_params["wv_m30"],
            mode=best_params["mode"],
            theta_buy=float(best_params["theta_buy"]),
            theta_sell=float(best_params["theta_sell"]),
            n_bars=best_params["n_bars"],
            z_mult=best_params["z_mult"],
            lot_size=cfg["lot_size"],
            point_value=cfg["contract_size"],
            spread_price=cfg["spread_points"] * cfg["point"] / 2.0,
            commission_usd=cfg["commission_usd"],
            min_interval_bars=30,  # 30 M1 bars = 30 minutes (paper spec)
        )

        test_trades, eq_curve, max_dd = simulate(
            test_params, prices_m1, prices_m5, prices_m30,
            highs_m1, lows_m1, m5_align, m30_align,
            start_idx=test_start_bar, end_idx=test_end_bar,
            timestamps=timestamps_m1,
        )

        metrics = compute_window_metrics(test_trades, eq_curve)
        metrics["window"] = window_idx
        metrics["test_start"] = str(test_start_ts.date())
        metrics["test_end"] = str(test_end_ts.date())
        metrics["best_params"] = best_params
        window_metrics.append(metrics)

        all_trades.extend(test_trades)
        equity_segments.append(eq_curve)

        logger.info(
            "  Window %d: profit=%.2f, trades=%d, sharpe=%.2f, maxDD=%.1f%%",
            window_idx, metrics["total_profit"], metrics["n_trades"],
            metrics["sharpe"], metrics["max_dd_pct"],
        )

        test_start_ts += pd.Timedelta(days=test_days)
        window_idx += 1

    # Aggregate results
    full_equity = np.concatenate(equity_segments) if equity_segments else np.array([])
    total_profit = sum(t.net_pnl_usd for t in all_trades)
    total_trades = len(all_trades)
    mean_sharpe = float(np.mean([m["sharpe"] for m in window_metrics])) if window_metrics else 0.0
    mean_max_dd = float(np.mean([m["max_dd_pct"] for m in window_metrics])) if window_metrics else 0.0

    # Compute trading days
    n_trading_days = max(1, (analysis_end_ts - analysis_start_ts).days * 5 // 7)
    trades_per_day = total_trades / n_trading_days

    logger.info(
        "%s FINAL: profit=%.2f, trades=%d (%.1f/day), sharpe=%.2f, maxDD=%.1f%%",
        instrument, total_profit, total_trades, trades_per_day, mean_sharpe, mean_max_dd,
    )

    return {
        "instrument": instrument,
        "all_trades": trades_to_dataframe(all_trades),
        "window_metrics": window_metrics,
        "equity_curve": full_equity,
        "total_profit": total_profit,
        "total_trades": total_trades,
        "trades_per_day": trades_per_day,
        "mean_sharpe": mean_sharpe,
        "mean_max_dd": mean_max_dd,
        "n_windows": window_idx,
    }
