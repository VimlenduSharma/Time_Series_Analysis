# Time_Series_Analysis

This repository contains various works, ML & AI models that work in the flow of Time Series Data where we have a stream of data available to predict the future values. It can be helpful in Weather Forecasting, Stock Market Analysis and much more. Challenges of Forecasting are:- Nonlinearities, Long term dependencies, and stochastic behaviours.

## Notebooks in this repo

- **`Time_Series_Analysis_with_TKAN_and_LSTM.ipynb`** — Original baseline run kept as-is for reference (S&P 500, 22 trading days).
- **`Time_Series_Analysis_with_TKAN_and_LSTM_v2_baseline.ipynb`** — Updated evaluation run with training-only scaling, separate per-horizon metrics, a carry-forward baseline, and comparison plots.
- **`Datos históricos del S&P 500.csv`** — Dataset included in the repo root so the notebook can be rerun directly.

## What changed (Original vs. Updated)

| Area | Original notebook | Updated notebook (`v2_baseline`) | Why it matters |
| --- | --- | --- | --- |
| Scaler fitting | `MinMaxScaler` fit on all 22 rows before splitting | Fit strictly on the training split (`Oct 7–29, 2024`, 17 rows), then applied to test | Removes data leakage from unseen test prices |
| Forecast horizons | Loop over `[1, 2, 3, 5]` overwrote `X` and `y`, so only `h = 5` ran | Trains and evaluates `h = 1, 2, 3, 5` separately (plus step-by-step `t+1 ... t+h` errors) | Shows how error actually changes across horizons |
| Benchmark | None (only raw R²: `-37.76` TKAN, `-25.96` LSTM) | Carry-forward baseline that repeats the last observed close | Tells us whether neural models actually beat a zero-training rule |
| Price parsing | `replace(',', '') * 1000` (assumes 4-digit prices) | `replace('.', '').replace(',', '.')` | Parses Spanish-formatted prices accurately at any scale |
| Metrics & plots | Only R² printed; `matplotlib` imported but unused | RMSE, MAE, MAPE, R², `RMSE_vs_Naive_%`, and 3 comparison charts | Makes errors readable in index points instead of one unstable score |

## Results on S&P 500 (`Oct 7 – Nov 5, 2024`, 22 trading days)

| Horizon (`h`) | Test windows | Model | RMSE (pts) | MAE (pts) | MAPE (%) | R² | RMSE vs. Naive |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | Naive (Last Price) | 59.66 | 47.40 | 0.826% | -0.990 | — |
| 1 | 5 | LSTM | 75.85 | 60.24 | 1.054% | -2.216 | -27.1% |
| 1 | 5 | TKAN | 91.48 | 82.72 | 1.444% | -3.678 | -53.3% |
| 2 | 4 | Naive (Last Price) | 70.09 | 55.06 | 0.962% | -2.486 | — |
| 2 | 4 | LSTM | 97.15 | 88.66 | 1.550% | -5.696 | -38.6% |
| 2 | 4 | TKAN | 108.24 | 101.84 | 1.780% | -7.312 | -54.4% |
| 3 | 3 | Naive (Last Price) | 83.76 | 72.53 | 1.267% | -4.576 | — |
| 3 | 3 | LSTM | 101.35 | 94.20 | 1.647% | -7.162 | -21.0% |
| 3 | 3 | TKAN | 108.28 | 103.05 | 1.800% | -8.318 | -29.3% |
| 5 | 1 | Naive (Last Price) | 94.27 | 84.25 | 1.471% | -3.967 | — |
| 5 | 1 | LSTM | 83.40 | 72.17 | 1.261% | -2.889 | +11.5% |
| 5 | 1 | TKAN | 90.39 | 80.63 | 1.408% | -3.567 | +4.1% |

## What this comparison taught us

- **Where the models fail:** On short horizons (`h = 1, 2, 3`), the simple carry-forward baseline beat both models cleanly. LSTM trailed Naive by `21%–39%` on RMSE, and TKAN trailed by `29%–54%`. All five test closes (`5705.45–5813.67`) sat inside the training min–max range (`5695.94–5864.67`), so this wasn't an out-of-range scaling issue—it's overfitting from training 200-unit networks on `8–12` windows where daily moves behave close to a random walk.
- **Where they start to help (and why to stay cautious):** LSTM edged past the baseline on the furthest step of `h = 3` (`t+3`: `89.13` vs. `94.89` RMSE), and both models beat Naive at `h = 5` (LSTM `+11.5%`, TKAN `+4.1%`). Because the test split only holds 5 unseen trading days, `h = 5` covers **just 1 test window** (`Oct 30 – Nov 5, 2024`, which saw a `-108.22` pt drop on Oct 31)—so that hint needs a larger dataset and walk-forward validation before drawing strong conclusions.
- **Why keeping both notebooks matters:** Leaving the original notebook untouched makes the evaluation fixes easy to audit. The updated run replaces a single leaked R² score with a fair, repeatable benchmark we can keep reusing on longer series.

## Running the updated notebook

If you run `Time_Series_Analysis_with_TKAN_and_LSTM_v2_baseline.ipynb` in Google Colab (Python 3.13+), install `tkan` with:

```python
!pip install -q --no-deps --ignore-requires-python tkan==0.4.3 keras-efficient-kan
