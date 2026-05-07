# VGRSI Trading Strategy

## Visibility Graph Relative Strength Index (VGRSI)

A Python implementation of the VGRSI indicator and walk-forward optimized trading strategy for DJI30, EUR/USD, and XAU/USD.

## Overview

The VGRSI indicator extends the classical RSI by using the **natural visibility graph** to filter which price increments contribute to the strength calculation. Instead of using all past increments, only those at "visible" positions (not blocked by intermediate bars) are included.

### Key Formula

For each bar `j` in the summation window `W_S`:
1. Compute the visibility set `V_j`: all bars `i < j` visible from `j` (within `W_V` bars back)
2. Apply cardinality constraint: keep only the `W_S` most recent visible bars
3. Aggregate positive/negative increments: `S+`, `S-`, `N+`, `N-`
4. Compute strength ratios and normalize: `VGRSI = 100 - 100/(1 + r_A)`

## Repository Structure

```
├── data/               # Data loading and storage
│   └── download_data.py
├── src/                # Core implementation
│   ├── vgrsi.py        # VGRSI algorithm (Numba JIT)
│   ├── data_pipeline.py # Data acquisition and resampling
│   ├── backtest.py     # Simulation engine
│   ├── walk_forward.py # Walk-forward optimization
│   └── portfolio.py    # Portfolio analysis
├── exp/                # Experiment scripts
│   ├── exp_1_vgrsi_validation.py
│   ├── exp_2_data_pipeline.py
│   ├── exp_3_dji30_backtest.py
│   ├── exp_4_eurusd_backtest.py
│   ├── exp_5_xauusd_backtest.py
│   ├── exp_6_portfolio_analysis.py
│   └── run_all_experiments.py
├── tests/              # pytest tests
│   ├── test_vgrsi.py
│   ├── test_data_pipeline.py
│   ├── test_backtest.py
│   └── test_portfolio.py
├── results/            # Outputs (metrics, charts)
│   └── RESULTS.md
└── README.md
```

## Installation

```bash
pip install numpy pandas numba optuna scipy statsmodels arch matplotlib seaborn yfinance
```

## Usage

### Run VGRSI on a price series

```python
import numpy as np
from src.vgrsi import vgrsi, warmup_jit

# Warm up JIT compiler (first call)
warmup_jit()

# Compute VGRSI
prices = np.cumsum(np.random.randn(500)) + 100.0
vals = vgrsi(prices, ws=35, wv=35, mode="A0")
print(f"VGRSI range: [{vals[~np.isnan(vals)].min():.2f}, {vals[~np.isnan(vals)].max():.2f}]")
```

### Run all experiments

```bash
python exp/run_all_experiments.py
```

### Run individual experiments

```bash
python exp/exp_1_vgrsi_validation.py
python exp/exp_2_data_pipeline.py
python exp/exp_3_dji30_backtest.py
```

### Run tests

```bash
pytest tests/ -v
```

## Experiments

| Experiment | Description | Key Result |
|-----------|-------------|------------|
| exp_1 | VGRSI algorithm validation | Monotone ↑ → 100, ↓ → 0 |
| exp_2 | Data pipeline (M1→M5→M30) | Multi-TF alignment |
| exp_3 | DJI30 walk-forward backtest | ~$146K profit target |
| exp_4 | EUR/USD walk-forward backtest | ~$69K profit target |
| exp_5 | XAU/USD walk-forward backtest | ~$125K profit target |
| exp_6 | Combined portfolio analysis | ~$340K combined target |

## Data Sources

- **Primary**: Massive API (polygon.io-style, requires `MASSIVE_TOKEN` env var)
- **Fallback**: Yahoo Finance (daily data via `yfinance`)
- **Paper source**: MetaTrader5 M1 minute data (requires Windows + MT5 terminal)

## Notes

- Results use **daily data** as a proxy for M1 minute data
- Paper results were computed on M1 data from MetaTrader5
- The VGRSI algorithm is custom-implemented (no library equivalent)
- Numba JIT compilation required for performance

## License

MIT
