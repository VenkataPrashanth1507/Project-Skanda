# Private Upstox execution

## Data rights and handling

Upstox's API Usage Policy permits an individual account holder to fetch and retain market data for their own private analysis, backtesting, ML research and paper trading. It does not permit showing Upstox market data to other users or redistributing it. See the [official policy](https://upstox.com/developer/api-documentation/api-usage-policy/).

The historical collector must therefore run only on a machine controlled by the account holder. The GitHub Actions workflow is restricted to a self-hosted runner labelled `skanda-private`; it runs on a weekday schedule and manual dispatch, but both require the self-hosted runner labelled `skanda-private`; no GitHub-hosted runner executes market-data collection. Raw candles, corporate-action payloads and model reports must not be committed or uploaded as public artifacts. Partial provider failures are recorded, affected securities are excluded, and the historical-universe training gate remains closed.

## Research configuration

- Prediction window: rolling two calendar years.
- Feature warm-up: 120 calendar days before the prediction window.
- Universe: historical AMFI Small/Mid classifications joined by ISIN.
- Source: Upstox Historical Candle V3 and Company Fundamentals Corporate Actions.
- Target: signal at session t, enter at t+1 open, exit at t+5 close.
- Walk-forward embargo: five sessions.
- Mode: private research and paper trading only.

## Corporate-action controls

Upstox's current Corporate Actions API reference does not specify a historical start date. The model records that scope as unconfirmed and does not release expected returns or calibrated probabilities until the evidence gate passes.

Upstox support has stated that daily historical candles are split-adjusted, but the V3 candle reference does not explicitly document this. The panel therefore does not apply a second split factor. It checks ex-date price continuity and excludes unresolved securities. Bonus and rights events remain excluded until their provider adjustment basis is documented; no manual share-event factors are applied.

## Forecast release

A research-only walk-forward fit is not a production forecast. Release remains blocked until historical corporate-action scope, locked holdout performance, calibration and execution-cost validation pass.

## Output and dashboard

The workflow uses `actions/checkout` with cleanup disabled on the self-hosted runner so ignored local data and outputs survive between runs. The pipeline writes `build/skanda/price_panel.parquet` and `build/skanda/model_training_report.json` on that runner. This repository currently contains the research pipeline, not a dashboard frontend or a persistent private output store. Do not upload these files to public GitHub artifacts. A visible dashboard must read them from a private, account-holder-controlled location.
