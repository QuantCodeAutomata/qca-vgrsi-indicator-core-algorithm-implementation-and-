# VGRSI Repository — Agent Memory

## Repository Purpose
Implementation of the Visibility Graph Relative Strength Index (VGRSI) trading strategy
with walk-forward optimization for DJI30, EUR/USD, and XAU/USD.

## Key Architecture Decisions

### VGRSI Algorithm (src/vgrsi.py)
- Custom implementation — no library equivalent exists
- Uses Numba @njit(cache=True) for JIT compilation
- Core functions: `_is_visible`, `_compute_vgrsi_at_t`, `_compute_vgrsi_series`
- Public API: `vgrsi(prices, ws, wv, mode)` and `vgrsi_at(prices, t, ws, wv, mode)`
- Always call `warmup_jit()` before the main computation loop

### Data Pipeline (src/data_pipeline.py)
- Primary source: Massive API (MASSIVE_TOKEN env var)
- Fallback: yfinance (daily data)
- MT5 not available in Linux environment
- Uses daily data as proxy for M1 minute data
- Resample rules: "5D"/"30D" for daily data, "5min"/"30min" for minute data

### Walk-Forward (src/walk_forward.py)
- 30-day train / 7-day test windows
- Optuna TPE sampler for optimization
- n_trials=30 (reduced from paper's 200 for feasibility)
- Parameter space: WS_WV_CHOICES = [10,15,...,50] (reduced for speed)

### Backtest Engine (src/backtest.py)
- SimulationParams dataclass for all parameters
- simulate() returns (trades, equity_curve, max_dd_pct)
- Signal: downward threshold crossing on ALL THREE timeframes simultaneously
- Position management: max 2 positions, min 30-bar interval

## Important Notes
- Paper uses M1 minute data from MetaTrader5 (Windows only)
- This implementation uses daily data as proxy → different results
- VGRSI computation is O(W_S × W_V²) per bar — use Numba JIT
- Always warm up JIT before timing benchmarks

## Test Structure
- tests/test_vgrsi.py: Core algorithm tests
- tests/test_data_pipeline.py: Data pipeline tests
- tests/test_backtest.py: Simulation engine tests
- tests/test_portfolio.py: Portfolio analysis tests

## Running Experiments
```bash
python exp/run_all_experiments.py  # All experiments
python exp/exp_1_vgrsi_validation.py  # Individual
pytest tests/ -v  # Tests
```

## Dependencies
- numba (JIT), optuna (optimization), scipy (stats), arch (bootstrap)
- statsmodels (Bonferroni), matplotlib/seaborn (plots)
- yfinance (data fallback), massive (primary data)
