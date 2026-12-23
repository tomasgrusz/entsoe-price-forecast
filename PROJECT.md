# Project: Day-Ahead Electricity Price Forecasting (CZ + neighbours)

This file is the brief for a coding agent. Read all of it before writing code. Work phase by phase (see **Phases**). Don't start a phase until the previous phase's acceptance criteria pass.

---

## 1. Goal

Build a reproducible Python project that:

1. **Fetches** historical and recent data from the ENTSO-E Transparency Platform API and from selected third-party sources (weather forecasts, calendar, fuel/carbon prices).
2. **Builds** a clean, time-aligned feature table that contains no look-ahead leakage.
3. **Trains and compares** several day-ahead (DA) price forecasting models in a walk-forward backtest.
4. **Reports** the results: accuracy tables, statistical significance tests, an ablation study of which data sources help, and plots.
5. Optionally **runs daily**: fetches the latest data, forecasts tomorrow's prices and stores the forecast for later comparison against actuals.

The primary target zone is the **Czech Republic (CZ)**. The code must be zone-agnostic: the target zone and neighbour zones are set in config.

---

## 2. The most important rule: no look-ahead

The Single Day-Ahead Coupling (SDAC) auction closes at **12:00 CET/CEST on D-1** and sets prices for every delivery period of day D.

Every feature used to forecast day D **must have been available before 12:00 on D-1**.

- For day D, use **forecasts** (load forecast, wind/solar forecast, weather forecast), never actual values.
- Lagged **actual** values are allowed only if they were published before gate closure:
  - DA prices for D-1 and earlier are known (published around 13:00 on D-2), so they're OK.
  - Actual load and generation for D-1 are only partly known at 12:00 on D-1. Use D-2 and earlier, or only the hours before roughly 10:00 on D-1. When unsure, use D-2.
- Historical weather inputs must come from **archived forecasts** (forecast runs issued before gate closure), **never reanalysis** (ERA5) or observations, except as an explicitly labelled "oracle" experiment.
- Fuel/carbon prices: use the **settlement price of D-2 or earlier** (D-1 settlement comes after gate closure).

Implement this in `features/availability.py`: each raw series is tagged with a `publication_lag` / `available_at` rule, and the feature builder must filter by `available_at <= issue_time`, where `issue_time = D-1 11:00 Europe/Prague` (one hour of safety margin).

Write a unit test that fails if any feature row for day D uses data with `available_at > issue_time`.

---

## 3. Tech stack

- **Python 3.12**, managed with `uv` (`pyproject.toml`, lockfile committed).
- Data: `pandas` (or `polars` where faster), `pyarrow`, `duckdb`.
- ENTSO-E: `entsoe-py` (`EntsoePandasClient`). Wrap it; don't call it from all over the code.
- HTTP for other sources: `httpx` with retries (`tenacity`).
- Models: `scikit-learn`, `lightgbm`, `epftoolbox` (LEAR + DNN benchmarks; check that it installs on 3.12, and if not, reimplement LEAR with `sklearn.linear_model.LassoLarsIC`), `statsforecast` (baselines), `neuralforecast` (NHITS, TFT). Neural models are optional extras: `uv sync --extra nn`.
- Evaluation: implement the Diebold–Mariano test yourself or use `epftoolbox.evaluation`.
- Calendar: `holidays`.
- Config: `pydantic-settings` + a YAML file.
- CLI: `typer`.
- Plots and reports: `matplotlib` / `plotly`, plus a Jupyter or Quarto report in `reports/`.
- Quality: `ruff`, `mypy` (lenient), `pytest`. Add pre-commit hooks.
- Optional: a `Dockerfile` and `docker-compose.yml` for the daily job.

---

## 4. Repository layout

The project lives directly in the repository root (`entsoe-price-forecast/`).

```
./
├── pyproject.toml
├── README.md
├── config/
│   ├── default.yaml          # zones, date ranges, model params
│   └── zones.yaml            # EIC codes, timezones, weather points per zone
├── .env.example              # ENTSOE_API_KEY=...
├── src/damf/
│   ├── cli.py                # typer entrypoint: fetch / build / train / backtest / forecast / report
│   ├── config.py
│   ├── fetchers/
│   │   ├── base.py           # caching, retries, chunking, parquet writing
│   │   ├── entsoe.py
│   │   ├── weather.py        # Open-Meteo historical-forecast + forecast APIs
│   │   ├── fuels.py          # TTF gas, EUA carbon (pluggable, CSV fallback)
│   │   └── calendar.py
│   ├── storage.py            # parquet layout + duckdb views
│   ├── features/
│   │   ├── availability.py   # publication-time rules (see §2)
│   │   ├── build.py          # aligned feature table per (issue_date, delivery_period)
│   │   └── transforms.py     # lags, rolling stats, price transforms (asinh), calendar encodings
│   ├── models/
│   │   ├── base.py           # common interface: fit(X, y), predict(X) -> DataFrame; quantile support
│   │   ├── naive.py
│   │   ├── lear.py
│   │   ├── gbm.py
│   │   ├── nn.py
│   │   └── ensemble.py
│   ├── backtest/
│   │   ├── walk_forward.py
│   │   └── metrics.py
│   └── report/
│       └── plots.py
├── data/                     # gitignored
│   ├── raw/<source>/<series>/<zone>/<YYYY-MM>.parquet
│   ├── features/
│   ├── forecasts/            # backtest + live forecasts
│   └── cache/
├── reports/
│   └── results.qmd (or .ipynb)
└── tests/
```

---

## 5. Data sources

### 5.1 ENTSO-E Transparency Platform

- Authentication: a free security token, read from the env var `ENTSOE_API_KEY`. Never hard-code or log it.
- Endpoint: `https://web-api.tp.entsoe.eu/api` (use it through `entsoe-py`).
- Limits: the API rejects requests that are too large or too frequent. Chunk requests by **month** (by year at most), sleep or back off on HTTP 429, and retry on 5xx and timeouts. Treat "No matching data found" as empty, not as an error.
- Cache every response to `data/raw/...` as parquet. A re-run only fetches missing or recent months (incremental updates). Always re-fetch the last 7 days, because ENTSO-E revises data.

**Zones** (EIC codes; check them against `entsoe-py`'s `Area` enum):

| Zone  | EIC                | Role                           |
| ----- | ------------------ | ------------------------------ |
| CZ    | `10YCZ-CEPS-----N` | target                         |
| DE_LU | `10Y1001A1001A82H` | neighbour                      |
| AT    | `10YAT-APG------L` | neighbour                      |
| PL    | `10YPL-AREA-----S` | neighbour                      |
| SK    | `10YSK-SEPS-----K` | neighbour                      |
| HU    | `10YHU-MAVIR----U` | neighbour (2nd ring, optional) |

**Series to fetch** (`entsoe-py` method → ENTSO-E document type):

| Series                                               | Method                                                              | Notes                                                                                                                                       |
| ---------------------------------------------------- | ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| DA prices                                            | `query_day_ahead_prices`                                            | target and features; all zones                                                                                                              |
| Load forecast, day-ahead                             | `query_load_forecast`                                               | all zones                                                                                                                                   |
| Actual load                                          | `query_load`                                                        | for lags and diagnostics                                                                                                                    |
| Wind/solar forecast, DA                              | `query_wind_and_solar_forecast`                                     | all zones; DE_LU is the most important                                                                                                      |
| Generation forecast (total)                          | `query_generation_forecast`                                         |                                                                                                                                             |
| Actual generation per type                           | `query_generation`                                                  | for diagnostics and lags                                                                                                                    |
| Installed capacity per type                          | `query_installed_generation_capacity`                               | yearly; for normalisation                                                                                                                   |
| Forecasted transfer capacity / net transfer capacity | `query_net_transfer_capacity_dayahead` or the flow-based equivalent | CORE uses flow-based market coupling, so NTC may be missing for some borders. Handle missing data gracefully and document what's available. |
| Scheduled commercial exchanges                       | `query_scheduled_exchanges`                                         | D-1 and earlier only                                                                                                                        |
| Unavailability of generation units                   | `query_unavailability_of_generation_units`                          | aggregate to "GW unavailable by fuel type", known at issue time (planned outages only for day D)                                            |

**Resolution and the 15-minute market change.** SDAC switched to **15-minute** DA products on **1 October 2025** (verify the exact date from the data). Before that, prices are hourly.

- Store native resolution in raw data.
- The feature table supports both `resolution: 60min` and `resolution: 15min` (config).
- Default experiment: everything resampled to hourly (mean). A second experiment: native 15-minute data from the go-live date onward.
- Add a binary regime feature `is_15min_market`.

### 5.2 Weather: Open-Meteo (free, no key)

- Historical **forecasts**: Open-Meteo Historical Forecast API (`https://historical-forecast-api.open-meteo.com/v1/forecast`). It archives past model runs. Check how far back coverage goes (roughly 2021–2022 onwards depending on the model) and record the start date in the README. Before that date, weather features are NaN. The models must handle that, or the weather ablation runs only on the covered period.
- Live: the standard forecast API (`https://api.open-meteo.com/v1/forecast`).
- Variables: `temperature_2m`, `wind_speed_100m`, `shortwave_radiation` (or `global_tilted_irradiance`), `cloud_cover`, `precipitation`.
- Points: define 3–6 points per zone in `zones.yaml`, with weights:
  - Temperature: population-weighted cities (CZ: Prague, Brno, Ostrava, Plzeň; DE: Berlin, Hamburg, Munich, Cologne, Frankfurt).
  - Wind: points in northern Germany and offshore (North Sea, Baltic).
  - Solar: points in southern Germany and CZ.
- Use the forecast run issued before the issue time (e.g. the 00 UTC run of D-1). Document exactly how Open-Meteo's historical forecast data maps to issue times. If it doesn't allow choosing a run, use its stitched "previous day" forecast and write down the limitation.
- Derived features: heating degree hours and cooling degree hours from weighted temperature.

### 5.3 Fuel and carbon prices

- These sources are less reliable for free, so make them **pluggable**:
  - `fuels.py` defines a `FuelSource` interface with a `CsvFuelSource` (the user drops `data/manual/ttf.csv` and `eua.csv` with `date,price` columns) and, optionally, a scraper implementation if a stable free source is found. Don't build scrapers that break site terms of service. Ask the user if unsure.
  - Use the D-2 settlement price (see §2), forward-filled over weekends and holidays.
- If no fuel data is present, the pipeline still runs and the fuel ablation is skipped with a warning.

### 5.4 Calendar

- Public holidays for CZ, DE, AT, PL and SK (`holidays` package), bridge days, the Christmas–New Year period, a DST transition flag, day of week, hour or quarter-hour, and month. Use cyclical encodings for linear and neural models.

---

## 6. Time handling (common bug source)

- Store **everything in UTC** internally (`datetime64[ns, UTC]`).
- Convert to `Europe/Prague` only to define days, the issue time and calendar features.
- A delivery day has 23, 24 or 25 hours (or 92, 96 or 100 quarter-hours). Models that output a fixed 24-length vector must handle DST days explicitly: pad and drop, or index by local hour with a documented rule. Add tests for the last Sunday of March and of October.
- Never use `tz_localize` on data that's already tz-aware. Write a helper and test it.

---

## 7. Feature table

One row per `(delivery_day D, delivery_period p)` with the target `price[D, p]`. Features (each one flag-controlled in config so ablations can switch groups on and off):

- **Group A, ENTSO-E core:** target-zone and neighbour load forecasts, wind and solar forecasts for D, residual load forecast (= load − wind − solar), the same for DE_LU, price lags (D-1 same period, D-7 same period, D-1 daily mean, min and max), neighbour-zone price lags, planned unavailability by fuel type, transfer capacity forecasts where available.
- **Group B, calendar.**
- **Group C, fuels:** TTF, EUA, and the implied gas-plant generation cost (e.g. `TTF/0.5 + 0.37*EUA` €/MWh; document the assumptions).
- **Group D, weather:** weighted temperature, heating and cooling degree hours, plus wind and solar weather features for DE and CZ.

Price transform: train on `asinh`-transformed or median/MAD-normalised prices (a standard method for handling spikes and negative prices), with an option to switch it off. Apply the inverse transform before scoring.

---

## 8. Models

All models implement a common interface (`models/base.py`) and are registered by name so the backtest can run any list from config.

1. `naive_d1`: price[D-1, p]
2. `naive_d7`: price[D-7, p]
3. `naive_mix`: D-7 for Monday, Saturday and Sunday, otherwise D-1 (the standard EPF naive benchmark)
4. `lear`: LASSO-estimated autoregressive model, one model per delivery period, calibration windows of 56, 84, 364 and 728 days plus their average (as in Lago et al. 2021)
5. `lgbm_global`: one LightGBM model with period-of-day as a feature
6. `lgbm_per_period`: one LightGBM model per period (24, or 96 for 15-minute data)
7. `lgbm_quantile`: quantiles 0.05, 0.25, 0.5, 0.75, 0.95
8. `dnn_epftoolbox` (optional extra)
9. `nhits`, `tft` via `neuralforecast` (optional extra)
10. `ensemble_mean`: average of selected models

Hyperparameter tuning: `optuna` on a **validation period that comes before** the test period. Never tune on the test period.

---

## 9. Backtest and evaluation

- **Walk-forward:** for each day D in the test period: build features as of the issue time, train or recalibrate the model (LEAR daily; GBM weekly by default, configurable), predict D, store the forecast. Training data must end before D.
- **Periods** (configurable defaults):
  - Train start: 2019-01-01
  - Validation: 2023-01-01 → 2023-12-31
  - Test A (post-crisis): 2024-01-01 → 2025-09-30 (hourly market)
  - Test B (15-minute market): 2025-10-01 → latest available
  - Report the 2022 crisis separately as a stress period. Don't let it dominate the averages.
- **Metrics:** MAE, RMSE, sMAPE, **rMAE** (relative to `naive_mix`), pinball loss and the empirical coverage of the 90% interval for quantile models.
- **Event metrics:** precision and recall for negative-price periods (predicted < 0 vs actual < 0), and MAE on the top 5% highest-price periods.
- **Significance:** the multivariate Diebold–Mariano test between every pair of models, shown as a p-value heatmap.
- **Ablation:** with the best model family, run groups A → A+B → A+B+C → A+B+C+D (and A+B+D without fuels) and show the change in MAE and rMAE. This is the main result the project needs to deliver.
- Save all forecasts as parquet (`forecasts/<run_id>/<model>.parquet`) with `run_id`, config hash and git commit, so results can be reproduced.

---

## 10. CLI

```
damf fetch    --source entsoe|weather|fuels|all --start 2019-01-01 --end today
damf build    --zone CZ --resolution 60min
damf backtest --models naive_mix,lear,lgbm_global --period test_a
damf ablation --model lgbm_global --period test_a
damf report   --run-id <id>
damf forecast --date tomorrow          # live: fetch latest, predict, store
```

---

## 11. Phases and acceptance criteria

**Phase 0: Scaffold**

- Repo layout, `uv` project, ruff, pytest, config loading, `.env.example`, README stub.
- ✅ `uv run pytest` passes; `damf --help` works.

**Phase 1: ENTSO-E fetchers**

- All §5.1 series for all configured zones, with caching, chunking, retries and incremental updates.
- ✅ Fetches 2019 → today for CZ prices without errors; a re-run finishes in seconds (cache hits); gaps are reported in a data-quality summary (`damf fetch --report`).

**Phase 2: Time handling and the feature table (groups A + B)**

- Availability rules, the feature builder, DST handling.
- ✅ The leakage test passes; DST tests pass; the feature table for CZ has the expected row count per day (23/24/25).

**Phase 3: Baselines + walk-forward framework**

- Naive models, LEAR, metrics, DM test, forecast storage.
- ✅ LEAR beats `naive_mix` on Test A (rMAE < 1). If it doesn't, investigate before moving on, because it usually means a bug.

**Phase 4: LightGBM**

- Global and per-period models, optuna tuning on the validation period, quantile variant.
- ✅ Results table for all models on Test A and Test B.

**Phase 5: Third-party data**

- Weather (Open-Meteo), fuels (CSV source), feature groups C and D.
- ✅ Ablation table produced. A weather group that doesn't help is a valid result: report it honestly.

**Phase 6: Neural models + ensemble** (optional)

- ✅ They're included in the results table and the DM heatmap.

**Phase 7: Report**

- `reports/results.qmd`: data overview, method, results tables, DM heatmap, ablation, example days (normal day, negative-price Sunday, a spike), error by hour of day and by month.
- ✅ Renders end-to-end from cached data with one command.

**Phase 8: Daily live forecast** (optional)

- `damf forecast` plus a Docker image and a cron or systemd timer example. It runs at ~10:30 Europe/Prague, stores the forecast, and the next day joins actuals and adds to a running error log.
- ✅ Running it twice in a row is idempotent.

---

## 12. Coding conventions

- Type hints everywhere; docstrings on public functions.
- No notebooks in `src/`. Notebooks only in `reports/`, and they import from `damf`.
- Pure functions for feature transforms; I/O only in fetchers and storage.
- Log with `logging` (structured, one logger per module). No `print`.
- Tests: use small fixture parquet files in `tests/fixtures/`. Tests must **not** call live APIs. Mark live-API tests with `@pytest.mark.live`, skipped by default.
- Commit after each phase, with a clear message.
- Never commit `data/`, `.env` or API tokens.

---

## 13. Decisions (answered by the user)

- **HU / second-ring zones:** not for now. HU stays in `zones.yaml` with `enabled: false`, so it can be turned on later without code changes.
- **Fuel prices:** no automated source. Only `CsvFuelSource` (`data/manual/ttf.csv`, `data/manual/eua.csv`); the pipeline must run cleanly when the files are missing. The user supplies the CSVs before Phase 5. No scrapers.
- **Headline result:** hourly. All data is resampled to 60 min and Test A (2024-01 → 2025-09) is the main benchmark. Native 15-min results on Test B are a secondary experiment.
- **Compute:** CPU only. Neural models stay in the optional `nn` extra; prefer NHITS over TFT; cap epochs and training windows so a full backtest finishes in reasonable time on a laptop. Skip TFT if too slow and say so.
- **Layout:** build in the repository root (`src/damf/` at top level).
- **Git:** initial commit = PROJECT.md + `.gitignore` + Phase 0 scaffold; then one commit per phase.
- **Outage features (decided in Phase 2):** ENTSO-E returns only the latest revision of each outage notice. The headline table uses the **strict** rule (notice used only if its latest revision was published before issue time; leak-free, but drops ~76–80% of planned-outage MW). A **lenient** variant (`damf build --lenient-outages`, table `<zone>_<res>_lenient_outages`) uses every non-cancelled planned notice regardless of revision time. It is an explicitly labelled oracle experiment, run separately in the ablation, never in headline results.
- **API key:** the user creates `.env` with `ENTSOE_API_KEY`. The key is read only from the environment and never printed or logged. Tests use fixtures until the key works.

---

## 14. References

- Lago, J., Marcjasz, G., De Schutter, B., Weron, R. (2021). _Forecasting day-ahead electricity prices: A review of state-of-the-art algorithms, best practices and an open-access benchmark._ Applied Energy. The source of LEAR, the DNN benchmark and evaluation practice; `epftoolbox` implements it.
- Weron, R. (2014). _Electricity price forecasting: A review of the state-of-the-art with a look into the future._ International Journal of Forecasting.
- ENTSO-E Transparency Platform API documentation (knowledge base on transparency.entsoe.eu).
- `entsoe-py`: https://github.com/EnergieID/entsoe-py
- Open-Meteo docs: https://open-meteo.com/en/docs
