# Project-Skanda

Independent NSE small/mid-cap swing research engine.

Project-Skanda discovers early movers, breakouts and momentum-continuation setups and ranks eligible stocks using separate machine-learning models for **5, 10 and 20 trading-session** forward returns.

## Status

- Initial implementation committed.
- Research-only: no broker orders or live execution.
- Predictions have **not** been trained or validated on your private Upstox dataset yet.
- Direction scores are uncalibrated model scores, not probabilities.
- The model refuses to run if chronological validation requirements are not met.

## Install and run

```bash
python -m pip install -r requirements.txt
python skanda_engine.py --data data/nse_ohlcv.csv --top 5
```

## Required CSV schema

| Column | Required | Meaning |
|---|---:|---|
| date | yes | Exchange trading date |
| ticker | yes | NSE trading symbol |
| open, high, low, close | yes | Daily OHLC prices |
| volume | yes | Daily traded quantity |
| cap_category | yes | Point-in-time `SMALL` or `MID` label |

Optional: `adj_factor`, `is_nse`, `market_cap`, `avg_turnover`.

If `adj_factor` is provided, it is applied consistently to all OHLC values. Prefer a properly adjusted, point-in-time history. Never copy today's market-cap bucket backward across historical dates. Include delisted stocks and historical universe membership where possible to reduce survivorship bias.

Minimum history is 250 observations per ticker; 500 is preferred. At least 180 usable market dates and 1,000 training observations are required for each horizon.

## Output

The run writes `project_skanda_output/` containing:

- `latest_rankings.csv`: ranked latest-date candidates
- `all_predictions.csv`: all eligible stock predictions
- `validation_report.json`: chronological holdout metrics
- `run_manifest.json`: input hash, date coverage and run metadata
- `models/`: trained return and direction models for each horizon

## Method

1. Validate and filter the input to point-in-time NSE SMALL/MID universe rows.
2. Build momentum, volatility, trend, volume, price-structure and cross-sectional relative-strength features using past/current data only.
3. Create adjusted close-to-close forward-return labels for 5, 10 and 20 sessions.
4. Validate chronologically with a purge gap equal to the forecast horizon.
5. Fit gradient-boosted regression and classification models separately for each horizon.
6. Blend horizon estimates and rank candidates. Setup tags are diagnostics, not independent predictions.

## Before paper trading

This first version is a baseline, not a production-certified strategy. Add multi-fold walk-forward testing, a locked untouched holdout, realistic brokerage/tax/impact/slippage assumptions, corporate-action reconciliation, point-in-time universe audits, calibration checks and drawdown/portfolio constraints. Compare model returns with simple benchmarks. Do not interpret backtest rankings as guaranteed future performance.
