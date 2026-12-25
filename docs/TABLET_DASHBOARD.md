# Tablet dashboard and private-data workflow

## What is deployed

Only the static files under `dashboard/` are published. The dashboard source is public; private Upstox credentials, candles, reports, and model artifacts are not included in the Pages artifact.

## Open on a tablet

After the GitHub Pages deployment succeeds, open:

`https://venkataprasanth1507.github.io/Project-Skanda/`

In Safari, use Share → Add to Home Screen. The shell is cached for offline opening. Browser storage uses IndexedDB on that device.

## Local privacy model

- The Analytics Token is entered at runtime and held in page memory only. It is not written to localStorage, IndexedDB, a URL, or the repository.
- Collected candles and imported research files are stored in this browser's IndexedDB.
- Exported candle JSON is private; do not upload it to the public repository.
- Clearing site data or deleting the app's website data removes the local browser copy.
- GitHub Pages serves the dashboard code only. It does not receive market-data payloads from the browser's direct Upstox requests.

## Data collection

The first tablet collector supports a two-year daily-candle request for one instrument key at a time. It stores returned candles locally and can export/re-import the private JSON. This is a connectivity and local-storage path, not yet the full-universe historical pipeline or a replacement for the Python model trainer.

The browser must be allowed to call Upstox from the Pages origin. If Upstox does not permit the browser origin through CORS, the app reports the failure and saves nothing. Do not work around that by putting the token in a public server, GitHub Actions log, repository secret exposed to client code, or a third-party proxy.

## Research gate

A populated dashboard is not proof of a trained model. Import the private model report and rankings only after the Python pipeline has run on a trusted private machine. Keep model release blocked until the existing corporate-action, point-in-time universe, locked holdout, calibration, and execution-cost gates pass.

## API constraints

Use only the read-only Analytics Token and stay within Upstox rate limits. This application has no order placement, modification, or cancellation code.
