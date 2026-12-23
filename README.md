# entsoe-price-forecast

Forecasting Czech day-ahead electricity prices from ENTSO-E data, comparing statistical, gradient-boosting and neural models.

> **Status:** 🚧 Work in progress. The project is being built in phases.

---

## Overview

Every day at 12:00 CET, the European Single Day-Ahead Coupling (SDAC) auction sets electricity prices for each delivery period of the following day. This project:

- **fetches** historical market and system data from the [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/), plus weather forecasts and calendar data;
- **builds** a time-aligned feature table that uses only information available _before_ the auction closes (no look-ahead leakage);
- **compares** forecasting models in a walk-forward backtest, from simple naive baselines to LEAR, LightGBM and neural networks;
- **measures** how much each external data source (calendar, fuel prices, weather) actually improves accuracy.

**Target zone:** Czech Republic (CZ)
**Neighbour zones used as inputs:** DE-LU, AT, PL, SK

## Key design decisions

- **No look-ahead leakage.** Every feature for delivery day D must have been published before the D-1 gate closure. Inputs for day D are _forecasts_ (load, wind, solar, weather), never actual values, and a unit test enforces this.
- **Archived weather forecasts, not reanalysis.** Historical weather features come from Open-Meteo's archive of real past forecast runs, so backtest accuracy reflects what could have been achieved in practice.
- **Hourly headline results.** The DA market moved to 15-minute products in October 2025. The main benchmark uses hourly resolution; native 15-minute results are a secondary experiment.
- **Rigorous evaluation.** Daily walk-forward recalibration, errors relative to a naive benchmark (rMAE), and Diebold–Mariano significance tests.

## Data sources

| Source                                           | Data                                                                                                              | Access                      |
| ------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------- | --------------------------- |
| ENTSO-E Transparency Platform                    | DA prices, load and wind/solar forecasts, actual generation, cross-border capacity and exchanges, planned outages | Free, needs an API token    |
| [Open-Meteo](https://open-meteo.com/)            | Archived and live weather forecasts (temperature, wind, irradiance)                                               | Free, no key                |
| [`holidays`](https://pypi.org/project/holidays/) | Public holidays for CZ, DE, AT, PL, SK                                                                            | Python package              |
| Fuel and carbon prices (TTF gas, EU ETS)         | Daily settlement prices                                                                                           | Optional, user-supplied CSV |

## Models

| Model                               | Description                                              | Status    |
| ----------------------------------- | -------------------------------------------------------- | --------- |
| `naive_d1`, `naive_d7`, `naive_mix` | Same period yesterday / last week / standard weekly mix  | available |
| `lear`                              | LASSO-estimated autoregressive model (Lago et al., 2021) | available |
| `lgbm_global`, `lgbm_per_period`    | LightGBM, one global model or one per delivery period    | available |
| `lgbm_quantile`                     | Probabilistic forecasts (5–95% quantiles)                | available |
| `nhits`, `dnn`                      | Neural models (optional extra)                           | _planned_ |
| `ensemble_mean`                     | Average of selected models                               | _planned_ |

## Getting started

### Prerequisites

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- On macOS, the OpenMP runtime for LightGBM: `brew install libomp`
- An ENTSO-E API token:
  1. Register at [transparency.entsoe.eu](https://transparency.entsoe.eu/).
  2. Email `transparency@entsoe.eu` with the subject **"Restful API access"** and your registered email address.
  3. Once access is approved, generate a token under _My Account Settings → Web API Security Token_.

### Installation

```bash
git clone https://github.com/<your-username>/entsoe-price-forecast.git
cd entsoe-price-forecast
uv sync                 # core dependencies
uv sync --extra nn      # optional: neural models
cp .env.example .env    # then add your ENTSOE_API_KEY
```

### Usage _(planned)_

```bash
uv run damf fetch --source all --start 2019-01-01 --end today
uv run damf build --zone CZ --resolution 60min
uv run damf backtest --models naive_mix,lear,lgbm_global --period test_a
uv run damf ablation --model lgbm_global --period test_a
uv run damf report --run-id <id>
uv run damf forecast --date tomorrow
```

### Fetching data

`damf fetch` downloads ENTSO-E data into `data/raw/entsoe/<series>/<zone or border>/<YYYY-MM>.parquet`, one file per calendar month (Europe/Prague), stored in UTC at native resolution.

```bash
uv run damf fetch --source entsoe                                # everything in config, 2019 → today
uv run damf fetch --series da_prices --zones CZ --start 2024-01-01
uv run damf fetch --report                                       # fetch, then print a data-quality summary
uv run damf fetch --report-only                                  # summary only (also saved to data/reports/)
```

- **Incremental:** a month counts as final once it was fetched at least 7 days after it ended. Re-runs fetch only missing or non-final months, so recent data (which ENTSO-E revises) is always refreshed. `--force` refetches everything.
- **No data:** months where ENTSO-E has nothing (or doesn't offer the series for that zone or border, e.g. NTC on flow-based borders) are cached as empty or unavailable and listed in the report, not treated as errors.
- **Errors:** rate limits (HTTP 429), server errors and timeouts are retried with exponential backoff. Other failures are logged, the run continues, and the command exits with code 1; re-running retries only the failed months. A missing or rejected token stops the run immediately.

### Building features

`damf build` turns the raw cache into one row per delivery period of each day (23, 24 or 25 rows per day at hourly resolution; 92, 96 or 100 at 15 minutes), saved to `data/features/<zone>_<resolution>.parquet`.

```bash
uv run damf build --resolution 60min     # headline table, 2019 → tomorrow
uv run damf build --resolution 15min     # starts at the 15-minute go-live (2025-10-01)
```

- **Group A (ENTSO-E):** price lags (D-1 and D-7 same period, D-1 daily mean/min/max, neighbour D-1 prices), load/wind/solar forecasts for all zones, residual load for CZ and DE_LU, planned outages by fuel.
- **Group B (calendar):** hour, weekday, day of year (raw and sin/cos), holidays per zone, CZ bridge days, Christmas period, DST days, `is_15min_market`.
- **Leakage guard:** every feature is computed only from data published before the issue time (D-1 11:00 Europe/Prague). Each cell's latest input publication time is stored in `*_provenance.parquet`, and the build fails if any cell is later than its issue time. Publication rules per series are in [`features/availability.py`](src/damf/features/availability.py); wind/solar forecasts are assumed public by D-1 10:00, although their legal deadline is 18:00 D-1.
- **Outages:** ENTSO-E only returns the latest revision of each outage notice. The default table uses a notice only if that revision was published before issue time, which drops most planned outages from the history. `damf build --lenient-outages` writes a separate oracle table (`*_lenient_outages.parquet`) that uses every non-cancelled planned notice; its outage columns are flagged as leaky in the file metadata and it's only for the ablation experiment.
- **Same period on an earlier day** means the same local wall-clock time. The repeated October hour is averaged; a lag pointing at the skipped March hour takes the previous period.

### Backtesting

```bash
uv run damf tune --model lgbm_global          # optuna on the 2023 validation year
uv run damf tune --model lgbm_per_period
uv run damf backtest --period test_a          # naive, LEAR and the three LightGBM models
uv run damf backtest --models lear,lgbm_global --period stress_2022
```

- **Walk-forward:** for each day D in the period, a model is refitted on rows with `delivery_date < D` (LEAR daily, LightGBM every 7 days on a schedule anchored to the period start) and predicts D's rows with their actual price hidden.
- **LEAR** is reimplemented with scikit-learn's `LassoLarsIC` (epftoolbox isn't on PyPI, needs TensorFlow and is AGPL). `lear` averages the 56, 84, 364 and 728-day windows; each window is also stored as `lear_<W>`.
- **LightGBM** uses every feature plus the wall-clock period of the day. The target is the asinh-transformed price minus the transformed D-1 daily mean, so the trees model the price relative to yesterday's level and don't have to extrapolate when the level moves. `lgbm_global` is one model, `lgbm_per_period` one model per period, and `lgbm_quantile` fits the global model for the 5/25/50/75/95% quantiles (point forecast = median).
- **Tuning:** `damf tune` runs an optuna study on the validation period (it refuses periods that reach a test period), with monthly refits and median pruning, and saves the best parameters to `config/tuned/<model>_<resolution>.json`. Models pick them up from there; `models.gbm.params` in the config overrides them. The quantile model reuses the global model's parameters.
- **Output:** `data/forecasts/<run_id>/` holds one parquet per model (run id, config hash, git commit and table variant in its metadata), `metrics.csv` (MAE, RMSE, sMAPE, rMAE vs `naive_mix`, negative-price precision/recall, MAE on the top 5% of prices, and for quantile models the mean pinball loss and the coverage of the 5–95% interval), the model settings in `manifest.json`, and `dm_pvalues.csv` (multivariate Diebold–Mariano tests; cell *(A, B)* is the p-value for "B is more accurate than A").

## Project structure

```
├── config/            # zones, EIC codes, weather points, experiment settings
├── src/damf/
│   ├── fetchers/      # ENTSO-E, Open-Meteo, fuels, calendar
│   ├── features/      # availability rules, feature builder, transforms
│   ├── models/        # baselines, LEAR, LightGBM, neural, ensemble
│   ├── backtest/      # walk-forward engine, metrics, DM test
│   └── report/
├── reports/           # results notebook / Quarto report
├── tests/
└── data/              # local cache (gitignored)
```

## Evaluation setup

| Period     | Range             | Purpose                                   |
| ---------- | ----------------- | ----------------------------------------- |
| Training   | 2019-01 onwards   | Model fitting (expanding/rolling windows) |
| Validation | 2023              | Hyperparameter tuning                     |
| Test A     | 2024-01 → 2025-09 | Main benchmark (hourly market)            |
| Test B     | 2025-10 → latest  | 15-minute market                          |
| Stress     | 2022              | Energy crisis, reported separately        |

Metrics: MAE, RMSE, sMAPE, rMAE, pinball loss, negative-price precision/recall, and Diebold–Mariano tests.

## Results

_Results will be published here once the backtests are complete._

## References

- Lago, J., Marcjasz, G., De Schutter, B., Weron, R. (2021). _Forecasting day-ahead electricity prices: A review of state-of-the-art algorithms, best practices and an open-access benchmark._ Applied Energy, 293.
- Weron, R. (2014). _Electricity price forecasting: A review of the state-of-the-art with a look into the future._ International Journal of Forecasting, 30(4).
- [entsoe-py](https://github.com/EnergieID/entsoe-py)
- [epftoolbox](https://github.com/jeslago/epftoolbox)

## Data attribution

Market and system data © ENTSO-E, obtained from the ENTSO-E Transparency Platform and used under its terms and conditions. Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0).

## License

Code is released under the [MIT License](LICENSE). The license covers the code only, not the ENTSO-E or Open-Meteo data, which stay under their own terms.
