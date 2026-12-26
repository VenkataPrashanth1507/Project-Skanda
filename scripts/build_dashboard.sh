#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$ROOT/site}"
cd "$ROOT"

test -s dashboard/index.html
test -s dashboard/app.js
test -s dashboard/styles.css
test -s data/instruments.csv
test -s data/instrument_master_manifest.json
test -s data/amfi_history/manifest.json

rm -rf "$DEST"
mkdir -p "$DEST/data" "$DEST/engine/data/amfi_history" "$DEST/engine/scripts"
cp -R dashboard/. "$DEST/"
cp data/instruments.csv data/instrument_master_manifest.json "$DEST/data/"
cp data/amfi_history/*.json "$DEST/engine/data/amfi_history/"
cp scripts/build_skanda_panel.py scripts/point_in_time_universe.py scripts/corporate_action_engine.py scripts/collect_upstox_corporate_actions.py scripts/indian_prediction_model.py scripts/run_indian_model_challenger.py "$DEST/engine/scripts/"

test -s "$DEST/index.html"
test -s "$DEST/app.js"
test -s "$DEST/data/instruments.csv"
test -s "$DEST/engine/data/amfi_history/manifest.json"
if grep -R -E 'UPSTOX_ACCESS_TOKEN=|gh[pousr]_[A-Za-z0-9_]{20,}' "$DEST"; then
  echo "Refusing to publish content containing a credential-shaped string." >&2
  exit 1
fi
printf 'Static Skanda package ready: %s\n' "$DEST"
