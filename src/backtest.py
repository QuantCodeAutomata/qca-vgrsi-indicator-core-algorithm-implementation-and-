"""
VGRSI Trading Strategy Simulation Engine.

Implements the complete position management, signal detection, SL/TP logic,
and P&L tracking for the multi-timeframe VGRSI strategy.

Custom — Context7 found no library equivalent for this specific VGRSI strategy.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.vgrsi import vgrsi_at, _parse_mode

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class Trade:
    """Record of a single completed trade."""
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    direction: str          # 'long' or 'short'
    entry_price: float
    exit_price: float
    lot_size: float
    gross_pnl_usd: float
    spread_cost_usd: float
    commission_usd: float
    net_pnl_usd: float
    trade_duration_minutes: float
    exit_reason: str        # 'sl', 'tp', 'eod'


@dataclass
class OpenPosition:
    """An open (not yet closed) position."""
    entry_time: pd.Timestamp
    direction: str
    entry_price: float
    sl_price: float
    tp_price: float
    lot_size: float
    spread_cost_usd: float
    commission_usd: float


@dataclass
class SimulationParams:
    """All parameters for a single simulation run."""
    ws_m1: int = 35
    wv_m1: int = 35
    ws_m5: int = 35
    wv_m5: int = 35
    ws_m30: int = 35
    wv_m30: int = 35
    mode: str = "A0"
    theta_buy: float = 30.0
    theta_sell: float = 70.0
    n_bars: int = 10        # N: number of bars for median candle height
    z_mult: float = 2.0     # Z: SL/TP multiplier
    lot_size: float = 1.0
    point_value: float = 1.0   # USD per point per lot
    spread_price: float = 0.0  # half-spread in price units
    commission_usd: float = 0.0
    max_positions: int = 2
    min_interval_bars: int = 30  # minimum bars between entries (≈30 min for M1)
    initial_equity: float = 10_000.0


# ---------------------------------------------------------------------------
# Core simulation
# ---------------------------------------------------------------------------


def simulate(
    params: SimulationParams,
    prices_m1: np.ndarray,
    prices_m5: np.ndarray,
    prices_m30: np.ndarray,
    highs_m1: np.ndarray,
    lows_m1: np.ndarray,
    m5_align: np.ndarray,
    m30_align: np.ndarray,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
    timestamps: Optional[np.ndarray] = None,
) -> Tuple[List[Trade], np.ndarray, float]:
    """
    Run the VGRSI strategy simulation over a bar range.

    Parameters
    ----------
    params : SimulationParams
        Strategy parameters.
    prices_m1 : np.ndarray
        M1 close prices (full array).
    prices_m5 : np.ndarray
        M5 close prices (full array).
    prices_m30 : np.ndarray
        M30 close prices (full array).
    highs_m1 : np.ndarray
        M1 high prices.
    lows_m1 : np.ndarray
        M1 low prices.
    m5_align : np.ndarray
        For each M1 bar, index of last completed M5 bar (-1 if none).
    m30_align : np.ndarray
        For each M1 bar, index of last completed M30 bar (-1 if none).
    start_idx : int
        First M1 bar index to simulate (inclusive).
    end_idx : int, optional
        Last M1 bar index to simulate (exclusive). Defaults to len(prices_m1).
    timestamps : np.ndarray of pd.Timestamp, optional
        Bar timestamps aligned with prices_m1. Used for trade records.

    Returns
    -------
    Tuple[List[Trade], np.ndarray, float]
        (trades, equity_curve, max_drawdown_pct)
        equity_curve has length (end_idx - start_idx).
    """
    if end_idx is None:
        end_idx = len(prices_m1)

    # Build a timestamp lookup: use provided timestamps or synthetic integer-based ones
    _epoch = pd.Timestamp("2000-01-01")
    def _ts(bar_idx: int) -> pd.Timestamp:
        if timestamps is not None and bar_idx < len(timestamps):
            return pd.Timestamp(timestamps[bar_idx])
        return _epoch + pd.Timedelta(days=bar_idx)

    mode_int = _parse_mode(params.mode)
    min_history_m1 = params.ws_m1 + params.wv_m1 + 2
    min_history_m5 = params.ws_m5 + params.wv_m5 + 2
    min_history_m30 = params.ws_m30 + params.wv_m30 + 2

    trades: List[Trade] = []
    open_positions: List[OpenPosition] = []
    equity = params.initial_equity
    peak_equity = equity
    max_dd_pct = 0.0

    n_sim = end_idx - start_idx
    equity_curve = np.full(n_sim, np.nan)

    last_entry_bar = -params.min_interval_bars - 1  # allow entry from start

    # Cache previous VGRSI values for crossover detection
    vgrsi_m1_prev = np.nan
    vgrsi_m5_prev = np.nan
    vgrsi_m30_prev = np.nan

    # Cache M5/M30 VGRSI to avoid recomputing when the same bar is referenced
    _cached_m5_idx: int = -1
    _cached_m5_val: float = np.nan
    _cached_m30_idx: int = -1
    _cached_m30_val: float = np.nan

    for bar_offset in range(n_sim):
        t = start_idx + bar_offset
        price = prices_m1[t]
        bid = price - params.spread_price
        ask = price + params.spread_price

        # ---- Close open positions at SL/TP ----
        still_open: List[OpenPosition] = []
        for pos in open_positions:
            closed = False
            if pos.direction == "long":
                if bid <= pos.sl_price:
                    exit_p = pos.sl_price
                    reason = "sl"
                    closed = True
                elif ask >= pos.tp_price:
                    exit_p = pos.tp_price
                    reason = "tp"
                    closed = True
            else:  # short
                if ask >= pos.sl_price:
                    exit_p = pos.sl_price
                    reason = "sl"
                    closed = True
                elif bid <= pos.tp_price:
                    exit_p = pos.tp_price
                    reason = "tp"
                    closed = True

            if closed:
                if pos.direction == "long":
                    gross = (exit_p - pos.entry_price) * params.lot_size * params.point_value
                else:
                    gross = (pos.entry_price - exit_p) * params.lot_size * params.point_value
                net = gross - pos.spread_cost_usd - pos.commission_usd
                equity += net
                exit_ts = _ts(t)
                duration = (exit_ts - pos.entry_time).total_seconds() / 60.0
                trades.append(Trade(
                    entry_time=pos.entry_time,
                    exit_time=exit_ts,
                    direction=pos.direction,
                    entry_price=pos.entry_price,
                    exit_price=exit_p,
                    lot_size=params.lot_size,
                    gross_pnl_usd=gross,
                    spread_cost_usd=pos.spread_cost_usd,
                    commission_usd=pos.commission_usd,
                    net_pnl_usd=net,
                    trade_duration_minutes=duration,
                    exit_reason=reason,
                ))
            else:
                still_open.append(pos)
        open_positions = still_open

        # ---- Compute VGRSI on all three timeframes ----
        vgrsi_m1_curr = np.nan
        vgrsi_m5_curr = np.nan
        vgrsi_m30_curr = np.nan

        if t >= min_history_m1:
            vgrsi_m1_curr = _compute_vgrsi_cached(
                prices_m1, t, params.ws_m1, params.wv_m1, mode_int
            )

        idx_m5 = m5_align[t]
        if idx_m5 >= min_history_m5:
            # Use cached value if the M5 bar hasn't changed
            if idx_m5 == _cached_m5_idx:
                vgrsi_m5_curr = _cached_m5_val
            else:
                vgrsi_m5_curr = _compute_vgrsi_cached(
                    prices_m5, idx_m5, params.ws_m5, params.wv_m5, mode_int
                )
                _cached_m5_idx = idx_m5
                _cached_m5_val = vgrsi_m5_curr

        idx_m30 = m30_align[t]
        if idx_m30 >= min_history_m30:
            # Use cached value if the M30 bar hasn't changed
            if idx_m30 == _cached_m30_idx:
                vgrsi_m30_curr = _cached_m30_val
            else:
                vgrsi_m30_curr = _compute_vgrsi_cached(
                    prices_m30, idx_m30, params.ws_m30, params.wv_m30, mode_int
                )
                _cached_m30_idx = idx_m30
                _cached_m30_val = vgrsi_m30_curr

        # ---- Signal detection ----
        # Paper methodology (exp_3 Step 3):
        #   BUY:  M1 VGRSI crosses DOWN through theta_buy (oversold entry)
        #         AND M5 VGRSI is in the oversold zone (< theta_buy)
        #         AND M30 VGRSI is in the oversold zone (< theta_buy)
        #   SELL: M1 VGRSI crosses DOWN through theta_sell (overbought exit)
        #         AND M5 VGRSI is in the overbought zone (> theta_sell)
        #         AND M30 VGRSI is in the overbought zone (> theta_sell)
        #
        # When a coarser TF has insufficient history (NaN), it is treated as
        # "in zone" (confirmation passes) so that M1 signals can still fire.
        m1_valid = (not np.isnan(vgrsi_m1_prev) and not np.isnan(vgrsi_m1_curr))

        # M5 zone check: True if in zone OR not yet available
        m5_buy_ok = np.isnan(vgrsi_m5_curr) or (vgrsi_m5_curr < params.theta_buy)
        m5_sell_ok = np.isnan(vgrsi_m5_curr) or (vgrsi_m5_curr > params.theta_sell)

        # M30 zone check: True if in zone OR not yet available
        m30_buy_ok = np.isnan(vgrsi_m30_curr) or (vgrsi_m30_curr < params.theta_buy)
        m30_sell_ok = np.isnan(vgrsi_m30_curr) or (vgrsi_m30_curr > params.theta_sell)

        buy_signal = (
            m1_valid
            and vgrsi_m1_prev > params.theta_buy and vgrsi_m1_curr < params.theta_buy
            and m5_buy_ok
            and m30_buy_ok
        )
        sell_signal = (
            m1_valid
            and vgrsi_m1_prev > params.theta_sell and vgrsi_m1_curr < params.theta_sell
            and m5_sell_ok
            and m30_sell_ok
        )

        # ---- Entry constraints ----
        can_enter = (
            len(open_positions) < params.max_positions
            and (bar_offset - last_entry_bar) >= params.min_interval_bars
        )

        if can_enter and (buy_signal or sell_signal):
            direction = "long" if buy_signal else "short"
            entry_price = ask if direction == "long" else bid

            # SL/TP from median candle height
            n_start = max(0, t - params.n_bars)
            heights = highs_m1[n_start:t] - lows_m1[n_start:t]
            if len(heights) == 0:
                heights = np.array([price * 0.001])
            median_h = float(np.median(heights))
            sl_dist = median_h * params.z_mult

            if direction == "long":
                sl_price = entry_price - sl_dist
                tp_price = entry_price + sl_dist
            else:
                sl_price = entry_price + sl_dist
                tp_price = entry_price - sl_dist

            spread_cost = params.spread_price * 2.0 * params.lot_size * params.point_value
            open_positions.append(OpenPosition(
                entry_time=_ts(t),
                direction=direction,
                entry_price=entry_price,
                sl_price=sl_price,
                tp_price=tp_price,
                lot_size=params.lot_size,
                spread_cost_usd=spread_cost,
                commission_usd=params.commission_usd,
            ))
            last_entry_bar = bar_offset

        # ---- Update VGRSI history ----
        vgrsi_m1_prev = vgrsi_m1_curr
        vgrsi_m5_prev = vgrsi_m5_curr
        vgrsi_m30_prev = vgrsi_m30_curr

        # ---- Equity tracking ----
        unrealized = 0.0
        for pos in open_positions:
            if pos.direction == "long":
                unrealized += (bid - pos.entry_price) * params.lot_size * params.point_value
            else:
                unrealized += (pos.entry_price - ask) * params.lot_size * params.point_value
        total_equity = equity + unrealized
        equity_curve[bar_offset] = total_equity
        if total_equity > peak_equity:
            peak_equity = total_equity
        dd = (peak_equity - total_equity) / params.initial_equity * 100.0
        if dd > max_dd_pct:
            max_dd_pct = dd

    # Force-close remaining positions at last price
    eod_ts = _ts(end_idx - 1)
    for pos in open_positions:
        if pos.direction == "long":
            gross = (bid - pos.entry_price) * params.lot_size * params.point_value
        else:
            gross = (pos.entry_price - ask) * params.lot_size * params.point_value
        net = gross - pos.spread_cost_usd - pos.commission_usd
        duration = (eod_ts - pos.entry_time).total_seconds() / 60.0
        trades.append(Trade(
            entry_time=pos.entry_time,
            exit_time=eod_ts,
            direction=pos.direction,
            entry_price=pos.entry_price,
            exit_price=bid if pos.direction == "long" else ask,
            lot_size=params.lot_size,
            gross_pnl_usd=gross,
            spread_cost_usd=pos.spread_cost_usd,
            commission_usd=pos.commission_usd,
            net_pnl_usd=net,
            trade_duration_minutes=duration,
            exit_reason="eod",
        ))

    return trades, equity_curve, max_dd_pct


def _compute_vgrsi_cached(
    prices: np.ndarray,
    t: int,
    ws: int,
    wv: int,
    mode_int: int,
) -> float:
    """Compute VGRSI at bar t using a slice of the price array."""
    from src.vgrsi import _compute_vgrsi_at_t
    return float(_compute_vgrsi_at_t(prices, t, ws, wv, mode_int))


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------


def compute_window_metrics(
    trades: List[Trade],
    equity_curve: np.ndarray,
    initial_equity: float = 10_000.0,
) -> Dict[str, float]:
    """
    Compute per-window performance metrics.

    Parameters
    ----------
    trades : list of Trade
        Completed trades in the window.
    equity_curve : np.ndarray
        Bar-by-bar equity values.
    initial_equity : float
        Starting equity for drawdown calculation.

    Returns
    -------
    dict
        Keys: total_profit, n_trades, n_long, n_short, long_profit,
              short_profit, sharpe, max_dd_pct.
    """
    # Compute equity-based metrics regardless of trade count
    valid_eq = equity_curve[~np.isnan(equity_curve)]
    if len(valid_eq) > 1:
        daily_pnl = np.diff(valid_eq)
        sharpe = float(np.mean(daily_pnl) / np.std(daily_pnl)) if np.std(daily_pnl) > 0 else 0.0
    else:
        sharpe = 0.0

    if len(valid_eq) > 0:
        running_max = np.maximum.accumulate(valid_eq)
        dd = (running_max - valid_eq) / initial_equity * 100.0
        max_dd = float(np.max(dd))
    else:
        max_dd = 0.0

    if not trades:
        return {
            "total_profit": 0.0, "n_trades": 0, "n_long": 0, "n_short": 0,
            "long_profit": 0.0, "short_profit": 0.0, "sharpe": sharpe, "max_dd_pct": max_dd,
        }

    pnls = np.array([t.net_pnl_usd for t in trades])
    long_pnls = np.array([t.net_pnl_usd for t in trades if t.direction == "long"])
    short_pnls = np.array([t.net_pnl_usd for t in trades if t.direction == "short"])

    return {
        "total_profit": float(np.sum(pnls)),
        "n_trades": len(trades),
        "n_long": len(long_pnls),
        "n_short": len(short_pnls),
        "long_profit": float(np.sum(long_pnls)) if len(long_pnls) > 0 else 0.0,
        "short_profit": float(np.sum(short_pnls)) if len(short_pnls) > 0 else 0.0,
        "sharpe": sharpe,
        "max_dd_pct": max_dd,
    }


def trades_to_dataframe(trades: List[Trade]) -> pd.DataFrame:
    """Convert a list of Trade objects to a pandas DataFrame."""
    if not trades:
        return pd.DataFrame(columns=[
            "entry_time", "exit_time", "direction", "entry_price", "exit_price",
            "lot_size", "gross_pnl_usd", "spread_cost_usd", "commission_usd",
            "net_pnl_usd", "trade_duration_minutes", "exit_reason",
        ])
    return pd.DataFrame([
        {
            "entry_time": t.entry_time,
            "exit_time": t.exit_time,
            "direction": t.direction,
            "entry_price": t.entry_price,
            "exit_price": t.exit_price,
            "lot_size": t.lot_size,
            "gross_pnl_usd": t.gross_pnl_usd,
            "spread_cost_usd": t.spread_cost_usd,
            "commission_usd": t.commission_usd,
            "net_pnl_usd": t.net_pnl_usd,
            "trade_duration_minutes": t.trade_duration_minutes,
            "exit_reason": t.exit_reason,
        }
        for t in trades
    ])
