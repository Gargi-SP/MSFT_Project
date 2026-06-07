# MSFT Fundamental Trading Strategy

A quantitative trading strategy for Microsoft (MSFT) stock using S&P 500 and MSFT fundamental indicators — EPS, P/E ratios, and momentum — optimized via walk-forward backtesting.

---

## Overview

This project implements and evaluates a long/short equity strategy for MSFT based on three fundamental signals:

- **SP500 EPS vs. Rolling Max/Min** — measures whether broader market earnings are at a cyclical high or low
- **Relative P/E Ratio** — compares MSFT's valuation to the S&P 500 and its own moving average
- **EPS Momentum** — tracks the direction of MSFT's 20-day earnings change

Parameters (rolling window `w`, holding period `h`, MA window `n`) are optimized using parallel grid search on training data, then re-optimized annually using walk-forward validation on test data.

---

## Project Structure

```
├── full_data.csv          # Complete dataset
├── train_data.csv         # Training period data
├── test_data.csv          # Out-of-sample test data
├── 1Y_Treasury.csv        # Risk-free rate (1-Year Treasury)
└── strategy.ipynb         # Main notebook (sections 6–10)
```

---

## Strategy Logic

### Entry Conditions

| Direction | Condition |
|-----------|-----------|
| **Long**  | SP500 EPS ≥ Rolling Max EPS (w-period) AND Relative P/E < MA (n-period) AND EPS Momentum = +1 |
| **Short** | SP500 EPS ≤ Rolling Min EPS (w-period) AND Relative P/E > MA (n-period) AND EPS Momentum = −1 |

### Exit
Positions are held for exactly `h` trading days, then closed.

### Parameters
| Parameter | Description | Search Range |
|-----------|-------------|--------------|
| `w` | Rolling window for EPS max/min | 5 to 500, step 15 |
| `h` | Holding period (days) | 5 to 500, step 10 |
| `n` | Relative P/E moving average multiplier (× 21 days) | 1, 2, 3 |

---

## Notebook Sections

| Section | Description |
|---------|-------------|
| **6** | Parameter grid search using parallelized backtesting on training data; selects optimal `(w, h, n)` |
| **7** | Visualization of strategy signals, entries/exits, and position states over a selected training period |
| **8** | Walk-forward optimization — re-optimizes parameters annually as the test period expands; tracks hyperparameter evolution |
| **9** | Forecast signal analysis on test data — plots fundamental indicators, signals, and actual trades |
| **10** | Full performance evaluation vs. MSFT Buy & Hold and S&P 500 benchmark |

---

## Performance Metrics

The following metrics are computed for the strategy, MSFT buy-and-hold, and S&P 500:

- Annualized Return, CCROR (Compound Cumulative Rate of Return)
- Max Drawdown, Annualized Standard Deviation
- Sharpe Ratio, Sortino Ratio
- Alpha, Beta (overall, up-market, down-market)
- Skewness, Gini Coefficient
- Highest/Lowest Monthly Return

**Statistical Tests (strategy only):**
- Weighted Directional Test (WDT)
- Binomial Forecast Accuracy (BFA)

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scipy
statsmodels
joblib
```

Install with:

```bash
pip install pandas numpy matplotlib seaborn scipy statsmodels joblib
```

---

## Usage

1. Place the four CSV data files in your working directory and update the file paths at the top of each notebook section.
2. Run sections 6–10 in order — each section depends on outputs from the previous one.
3. Section 8 (walk-forward optimization) is computationally intensive; runtime scales with the number of parameter combinations and test years.

---

## Data Requirements

Each CSV should contain the following columns (or a subset):

| Column | Description |
|--------|-------------|
| `Date` | Trading date |
| `MSFT_price` | MSFT daily closing price |
| `MSFT_PE` | MSFT trailing P/E ratio |
| `MSFT_EPS_calculated` | MSFT calculated EPS |
| `SP500_price` | S&P 500 index level |
| `SP500_PE` | S&P 500 P/E ratio |
| `SP500_EPS` | S&P 500 reported EPS |
| `SP500_EPS_calculated` | S&P 500 calculated EPS |

`1Y_Treasury.csv` should have columns `observation_date` and the rate value (as a percentage).

---

## Notes

- The strategy uses `joblib.Parallel` for grid search — by default it uses all available CPU cores (`n_jobs=-1`).
- Walk-forward optimization re-trains annually, appending each test year to the training set before optimizing the next year's parameters.
- All returns are computed on daily price changes; annual metrics use log-return aggregation.
