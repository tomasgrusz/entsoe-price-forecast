# damf: day-ahead electricity price forecasting (CZ + neighbours)

Forecasts day-ahead (SDAC) prices for the Czech bidding zone using ENTSO-E Transparency
Platform data, weather forecasts, calendar and fuel/carbon prices, and evaluates models in a
leakage-free walk-forward backtest. See [PROJECT.md](PROJECT.md) for the full brief.

**Status:** Phase 0 (scaffold).

## Setup

```bash
uv sync                    # core + dev tools
uv sync --extra nn         # optional neural models (CPU)
cp .env.example .env       # then add your ENTSOE_API_KEY
uv run pre-commit install
```

The ENTSO-E key is read only from the environment / `.env` and is never logged.

## Usage

```bash
uv run damf --help
uv run damf show-config
uv run pytest              # live-API tests are skipped; run them with: uv run pytest -m live
```

## Configuration

- `config/default.yaml`: periods, resolution, feature groups, models.
- `config/zones.yaml`: zones, EIC codes, weather points. HU is defined but `enabled: false`.

Headline experiment: hourly resolution, Test A (2024-01 → 2025-09). Native 15-minute results
on Test B are secondary.

## Fuel prices

No automated source. Put `data/manual/ttf.csv` and `data/manual/eua.csv` (columns
`date,price`) in place before Phase 5; without them, the fuel feature group is skipped with a
warning.
