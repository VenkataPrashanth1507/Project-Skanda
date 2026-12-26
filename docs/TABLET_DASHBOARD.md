# Skanda tablet research desk

## Local-first data boundary

The static website contains only application source, the public AMFI point-in-time snapshots, a public NSE small/mid-cap instrument-key reference list, and the existing Python engine modules.

The browser stores these privately in IndexedDB:
- Upstox daily OHLCV candles
- Corporate-action API responses
- Per-instrument collection state and failures
- Imported/exported research files
- Local model training report

The Analytics Token stays in the password field and JavaScript memory only. It is cleared on page hide. It is not stored in localStorage, sessionStorage, IndexedDB, a URL, or the public repository.

The site does not send private market data to Render, GitHub Actions or any application server. Do not put private payloads in issue comments, Actions artifacts, static files or logs.

## Collector behavior

The collector imports the published `data/instruments.csv` universe automatically, and also supports CSV import. It fetches two years of daily Historical Candle V3 data plus a 120-calendar-day warm-up window, then fetches the official corporate-actions endpoint for each ISIN.

Requests are serialized with a 1.05-second minimum interval. Rate limits are enforced globally in the page session. Each result is written to IndexedDB before the next instrument. Collection can resume after a reload: completed candle and corporate-action responses remain marked complete, while failed or partial requests are retried. Pause stops the queue after the current request finishes.

Export `skanda-private-dataset.json` for a full local backup. Export `skanda-private-upstox-daily.csv` for the daily OHLCV panel.

The API is called directly from the browser. That requires Upstox to allow the dashboard origin through CORS, including the Authorization request header. GitHub CI runs an advisory OPTIONS preflight check; the actual Safari request remains the definitive test. If CORS is blocked, browser collection cannot work from that origin. The app does not bypass this with a public proxy.

## On-device Python engine

The app loads the pinned Pyodide runtime and Pyodide builds of NumPy, pandas, scikit-learn, PyArrow and requests. It copies the same repository Python modules into an in-memory filesystem, writes the user's IndexedDB data into that filesystem, runs:
1. `build_skanda_panel.py`
2. `run_indian_model_challenger.py`

The in-browser copy sets the two tree estimators to `n_jobs=1` to avoid unsupported process-pool execution in WebAssembly. Estimator classes and hyperparameters are unchanged. The Python filesystem is temporary; IndexedDB is the durable local store. The panel and model report can be recreated from the saved raw inputs.

The initial WebAssembly runtime and scientific packages are a large download. Safari may suspend long-running tabs or reclaim memory. Keep the app in the foreground during collection/training and export a backup afterward. If Safari kills the tab, restart the app; completed collector records are retained in IndexedDB.

## Model governance

The five-session target represents signal at session t close, entry at t+1 open and exit at t+5 close. The pipeline uses point-in-time AMFI Small/Mid membership, provider provenance, corporate-action exclusions, chronological walk-forward validation and a five-session embargo.

A research rank is not a return forecast. The UI only shows **RELEASE READY** when the model report explicitly allows expected returns and calibrated probabilities in addition to the release-gate checks. Otherwise it labels the output **RANK ONLY** or **BLOCKED**.

Upstox documents the corporate-actions endpoint but not its historical starting date. This uncertainty is maintained as a hard forecast-release blocker. Locked holdout, calibration and execution-cost validation are also independent blockers. Do not disable or bypass them.

## Hosting

Render static hosting serves the code and public reference data only. It does not run the Python model or receive private market data. Render's Hobby workspace provides a free static site with a monthly allowance for bandwidth and build pipeline minutes; traffic or build use beyond the included allowance may pause service or create usage charges depending on account billing settings. No paid compute service is used for this dashboard.

## No trading

Skanda has no order-placement, modification or cancellation code in this dashboard. Use it for private research and paper trading only.
