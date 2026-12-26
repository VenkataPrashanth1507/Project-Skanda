# Project-Skanda

Private, local-first NSE small- and mid-cap equity research engine.

Skanda reconstructs the historical AMFI Small/Mid universe, collects two years of Upstox daily candles and corporate actions, builds a point-in-time research panel, and evaluates five-session executable-return rankings with chronological validation.

## Current architecture

- **Tablet research desk:** responsive installable browser app with candidate radar, OHLC chart, collection progress, data-health panel and validation audit.
- **Private collection:** read-only Upstox Analytics Token is entered at runtime and held in page memory. Raw candles and corporate-action responses stay in the browser's IndexedDB; they are not committed to Git or uploaded as workflow artifacts.
- **Historical window:** two calendar years, plus 120 calendar days of feature warm-up. Candle requests are sequential and separated by at least 1.05 seconds.
- **On-device model:** the existing Python panel builder and model challenger run in the browser through Pyodide. The browser build sets the existing tree estimators to one worker because process pools are not available in WebAssembly; estimator types and hyperparameters are unchanged.
- **Public reference data:** GitHub Actions may publish AMFI point-in-time snapshots and the NSE instrument-key reference list. They do not collect Upstox candles or publish corporate actions, panels, predictions or model reports.
- **Research only:** no broker orders, live execution, or automated trading.

## Important status distinction

The repository contains the software and safeguards, not the user's private two-year Upstox corpus. The historical corpus and trained report are created only after the user runs the collector with their own Analytics Token in their browser.

A successful research fit produces a **rank-only** output. It does not by itself authorize expected-return forecasts or calibrated probabilities. The model release gate remains closed until point-in-time universe coverage, corporate-action coverage and historical scope, locked holdout, calibration, and execution-cost checks pass.

Upstox's corporate-actions documentation does not specify a historical start date. Successful API requests are not treated as proof of full two-year corporate-action history. The model must keep this gate closed unless independent evidence establishes that scope.

## Tablet app

The dashboard is built from `dashboard/`. `scripts/build_dashboard.sh` assembles the public static package for hosting. The output includes only dashboard code, the public instrument reference data, AMFI snapshots, and the existing Python engine modules.

The browser app stores the user's data locally:
- IndexedDB: candle history, corporate-action responses, queue status, imported files and model report.
- Session memory only: Upstox Analytics Token.
- Export: private JSON backup and flat OHLCV CSV.

The app uses a pinned Pyodide release to run the current Python panel builder and challenger on-device. Initial package download is large. The collector needs the browser to remain open and the device to stay awake during bulk retrieval.

Direct browser calls to Upstox depend on the provider's CORS response for the hosting origin. If the browser blocks the request, the app reports the failure and stores no false success. Do not add a public proxy or place the token in repository files, URLs, CI logs or static hosting configuration.

## Private Python workflow

The separate `.github/workflows/upstox-history.yml` workflow is restricted to a self-hosted runner labelled `skanda-private`. It must never be changed to a GitHub-hosted runner for private market-data collection.

## Local Python CLI

For a trusted private machine with the corpus already collected:

```bash
python -m pip install -r requirements.txt
python scripts/build_skanda_panel.py
python scripts/run_indian_model_challenger.py \
  --panel build/skanda/price_panel.parquet \
  --output build/skanda/model_training_report.json
```

The outputs stay in the local workspace. Do not commit or publicly upload them.

## Validation

```bash
node --check dashboard/app.js
node --check dashboard/sw.js
node tests/validate_dashboard.js
python -m unittest discover -s tests -v
```

## Data-use boundary

Upstox's published API Usage Policy allows private individual research, local storage, backtesting, ML research and paper trading. It prohibits redistributing raw market data or showing it to other users. Skanda therefore publishes only public reference data and static code; all Upstox market data and model outputs remain private to the account owner.
