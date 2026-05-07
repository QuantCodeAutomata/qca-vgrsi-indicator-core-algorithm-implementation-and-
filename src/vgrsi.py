"""
Visibility Graph Relative Strength Index (VGRSI) — Core Algorithm Implementation.

Paper methodology: Custom — Context7 found no library equivalent.
Implements the VGRSI indicator as described in the paper, using the natural
visibility graph to filter price increments before RSI-style normalization.
"""

from __future__ import annotations

import numpy as np
from numba import njit


# ---------------------------------------------------------------------------
# Low-level numba-accelerated kernels
# ---------------------------------------------------------------------------

@njit(cache=True)
def _is_visible(prices: np.ndarray, i: int, j: int) -> bool:
    """
    Determine whether index i is visible from index j in the natural visibility graph.

    A point i is visible from j if no intermediate bar k in (i+1, ..., j-1)
    has a price >= the linear interpolation between (i, p[i]) and (j, p[j]).
    Strict inequality: p[k] < line_k is required for transparency.

    Parameters
    ----------
    prices : np.ndarray
        1-D float64 price array.
    i : int
        Left index (i < j).
    j : int
        Right index.

    Returns
    -------
    bool
        True if i is visible from j, False otherwise.
    """
    if j - i <= 1:
        # Adjacent bars are always mutually visible
        return True
    pi = prices[i]
    pj = prices[j]
    span = float(j - i)
    for k in range(i + 1, j):
        # Linear interpolation: line_k = p[i] + (p[j]-p[i])/(j-i) * (k-i)
        line_k = pi + (pj - pi) / span * float(k - i)
        if prices[k] >= line_k:
            return False
    return True


@njit(cache=True)
def _compute_vgrsi_at_t(
    prices: np.ndarray,
    t: int,
    ws: int,
    wv: int,
    mode: int,
) -> float:
    """
    Compute VGRSI at a single time index t.

    Parameters
    ----------
    prices : np.ndarray
        Full price array (float64).
    t : int
        Current bar index (0-based). Must satisfy t >= ws + 1.
    ws : int
        Summation window W_S: number of bars in the outer aggregation loop.
    wv : int
        Visibility window W_V: maximum look-back for visibility check.
    mode : int
        0 = A0 (arithmetic mean of r_S and r_N),
        1 = A1 (ratio r_S / r_N).

    Returns
    -------
    float
        VGRSI value in [0, 100], or np.nan if insufficient history.
    """
    # Minimum required history: ws bars for summation + 1 for delta_p at i=1
    if t < ws + 1:
        return np.nan

    s_plus = 0.0
    s_minus = 0.0
    n_plus = 0
    n_minus = 0

    # Outer loop: j iterates over the W_S most recent bars ending at t
    j_start = t - ws + 1
    for j in range(j_start, t + 1):
        # Build V_j: iterate i from j-1 downward, up to W_V bars back
        i_min = max(0, j - wv)
        count = 0  # cardinality counter for W_S constraint
        for i in range(j - 1, i_min - 1, -1):
            if i < 1:
                # Need p[i-1] for delta_p; skip i=0
                continue
            if _is_visible(prices, i, j):
                # Cardinality constraint: keep only W_S most recent visible points
                if count >= ws:
                    break
                count += 1
                delta_p = prices[i] - prices[i - 1]
                if delta_p > 0.0:
                    s_plus += delta_p
                    n_plus += 1
                elif delta_p < 0.0:
                    s_minus += -delta_p  # store as positive magnitude
                    n_minus += 1
                # delta_p == 0: skip

    # Edge cases
    if s_minus == 0.0 and s_plus == 0.0:
        return 50.0
    if s_minus == 0.0:
        return 100.0
    if n_minus == 0 and n_plus == 0:
        return 50.0
    if n_minus == 0:
        return 100.0

    r_s = s_plus / s_minus
    r_n = float(n_plus) / float(n_minus)

    if mode == 0:
        # A0: arithmetic mean
        r_a = (r_s + r_n) / 2.0
    else:
        # A1: ratio
        if r_n == 0.0:
            return 100.0
        r_a = r_s / r_n

    return 100.0 - 100.0 / (1.0 + r_a)


@njit(cache=True)
def _compute_vgrsi_series(
    prices: np.ndarray,
    ws: int,
    wv: int,
    mode: int,
) -> np.ndarray:
    """
    Compute VGRSI for every bar in the price series.

    Parameters
    ----------
    prices : np.ndarray
        1-D float64 price array of length N.
    ws : int
        Summation window W_S.
    wv : int
        Visibility window W_V.
    mode : int
        0 = A0, 1 = A1.

    Returns
    -------
    np.ndarray
        Float64 array of length N; NaN for bars with insufficient history.
    """
    n = len(prices)
    result = np.full(n, np.nan)
    for t in range(n):
        result[t] = _compute_vgrsi_at_t(prices, t, ws, wv, mode)
    return result


# ---------------------------------------------------------------------------
# Public Python API
# ---------------------------------------------------------------------------

def vgrsi(
    prices: np.ndarray,
    ws: int = 35,
    wv: int = 35,
    mode: str = "A0",
) -> np.ndarray:
    """
    Compute the Visibility Graph RSI (VGRSI) for a price series.

    Custom — Context7 found no library equivalent (paper Eq. VGRSI).

    Parameters
    ----------
    prices : array-like
        1-D sequence of closing prices (float64).
    ws : int
        Summation window W_S (default 35).
    wv : int
        Visibility window W_V (default 35).
    mode : str
        Aggregation mode: "A0" (arithmetic mean) or "A1" (ratio).

    Returns
    -------
    np.ndarray
        VGRSI values in [0, 100]; NaN for bars with insufficient history.

    Raises
    ------
    ValueError
        If mode is not "A0" or "A1", or if ws/wv are non-positive.
    """
    prices_arr = np.asarray(prices, dtype=np.float64)
    if prices_arr.ndim != 1:
        raise ValueError("prices must be a 1-D array.")
    if ws <= 0 or wv <= 0:
        raise ValueError("ws and wv must be positive integers.")
    mode_int = _parse_mode(mode)
    return _compute_vgrsi_series(prices_arr, int(ws), int(wv), mode_int)


def vgrsi_at(
    prices: np.ndarray,
    t: int,
    ws: int = 35,
    wv: int = 35,
    mode: str = "A0",
) -> float:
    """
    Compute VGRSI at a single bar index t.

    Parameters
    ----------
    prices : array-like
        Full price array.
    t : int
        Target bar index.
    ws : int
        Summation window W_S.
    wv : int
        Visibility window W_V.
    mode : str
        "A0" or "A1".

    Returns
    -------
    float
        VGRSI value at bar t.
    """
    prices_arr = np.asarray(prices, dtype=np.float64)
    mode_int = _parse_mode(mode)
    return float(_compute_vgrsi_at_t(prices_arr, int(t), int(ws), int(wv), mode_int))


def _parse_mode(mode: str) -> int:
    """Convert mode string to integer code."""
    if mode.upper() == "A0":
        return 0
    elif mode.upper() == "A1":
        return 1
    else:
        raise ValueError(f"mode must be 'A0' or 'A1', got '{mode}'.")


def warmup_jit(prices: np.ndarray | None = None) -> None:
    """
    Trigger Numba JIT compilation with a small dummy call.

    Call this once before the main computation loop to avoid
    first-call latency during time-sensitive simulations.

    Parameters
    ----------
    prices : np.ndarray, optional
        Small price array for warm-up. If None, a synthetic array is used.
    """
    if prices is None:
        prices = np.cumsum(np.random.randn(80)) + 100.0
    prices = np.asarray(prices, dtype=np.float64)
    _compute_vgrsi_series(prices, 10, 10, 0)
    _compute_vgrsi_series(prices, 10, 10, 1)
