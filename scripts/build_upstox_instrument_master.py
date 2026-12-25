#!/usr/bin/env python3
"""Build Upstox's current EQ instrument-key list for the historical PIT universe.

The collection list is the union of AMFI Small/Mid ISINs observed in the
requested history window, intersected with currently addressable Upstox EQ
instrument keys. It is not a survivorship-free historical security master.
"""
from __future__ import annotations

import csv
import gzip
import json
from datetime import date, timedelta
from calendar import monthrange
from pathlib import Path

import requests
from point_in_time_universe import load_amfi_snapshots

ROOT = Path(__file__).resolve().parents[1]
BOD_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
OUT = ROOT / "data" / "instruments.csv"
HISTORY_YEARS = int(__import__("os").environ.get("HISTORY_YEARS", "2"))
WARMUP_DAYS = 120


def main():
    snapshots = load_amfi_snapshots(ROOT)
    today = date.today()
    start_year = today.year - HISTORY_YEARS
    anniversary = date(start_year, today.month, min(today.day, monthrange(start_year, today.month)[1]))
    history_start = anniversary - timedelta(days=WARMUP_DAYS)
    history_end = today

    # Preserve every ISIN that was classified Small/Mid at any point in the
    # model window. This avoids using only today's cap bucket retrospectively.
    history_by_isin = {}
    for snap in snapshots:
        valid_from = date.fromisoformat(str(snap["valid_from_conservative"]))
        valid_to = date.fromisoformat(str(snap["valid_to"]))
        if valid_to < history_start or valid_from > history_end:
            continue
        for item in snap.get("rows", []):
            isin = str(item.get("isin") or "").strip().upper()
            category = str(item.get("category") or "").strip()
            symbol = str(item.get("nse_symbol") or "").strip().upper()
            if not (len(isin) == 12 and isin.startswith("INE")):
                continue
            if category not in {"Small Cap", "Mid Cap"}:
                continue
            history_by_isin.setdefault(isin, []).append({
                "category": category,
                "symbol": symbol,
                "snapshot_id": snap["snapshot_id"],
                "valid_from": snap["valid_from_conservative"],
                "valid_to": snap["valid_to"],
            })

    response = requests.get(
        BOD_URL, headers={"User-Agent": "Project-Skanda private research"}, timeout=90
    )
    response.raise_for_status()
    payload = json.loads(gzip.decompress(response.content))
    current_by_isin = {}
    for item in payload:
        if item.get("segment") != "NSE_EQ" or item.get("instrument_type") != "EQ":
            continue
        isin = str(item.get("isin") or "").strip().upper()
        key = str(item.get("instrument_key") or "").strip()
        ticker = str(item.get("trading_symbol") or "").strip().upper()
        if isin and key and ticker:
            current_by_isin[isin] = {"instrument_key": key, "ticker": ticker}

    rows = []
    derived_keys = 0
    for isin, history in sorted(history_by_isin.items()):
        history.sort(key=lambda x: x["valid_from"])
        latest = history[-1]
        current = current_by_isin.get(isin)
        # Upstox's documented NSE_EQ|ISIN instrument-key format is also tried
        # for historically classified securities absent from today's BOD file.
        # The candle API response decides whether that historical key is valid.
        if current:
            instrument_key = current["instrument_key"]
            ticker = current["ticker"]
            key_source = "current_upstox_bod"
        else:
            instrument_key = f"NSE_EQ|{isin}"
            ticker = latest["symbol"] or isin
            key_source = "historical_isin_key_fallback"
            derived_keys += 1
        rows.append({
            "ticker": ticker,
            "instrument_key": instrument_key,
            "isin": isin,
            "cap_category": latest["category"].replace(" Cap", "").upper(),
            "amfi_symbol": latest["symbol"],
            "cap_source": "AMFI_HISTORICAL_UNION",
            "cap_snapshot_id": latest["snapshot_id"],
            "cap_valid_from": latest["valid_from"],
            "cap_valid_to": latest["valid_to"],
            "history_cap_classes": ";".join(sorted({x["category"] for x in history})),
            "history_snapshot_ids": ";".join(x["snapshot_id"] for x in history),
            "instrument_key_source": key_source,
        })

    rows.sort(key=lambda x: x["ticker"])
    if not rows:
        raise RuntimeError("No current Upstox NSE EQ instruments intersect the AMFI historical Small/Mid union.")
    if len({r["isin"] for r in rows}) != len(rows):
        raise RuntimeError("Duplicate ISINs in current Upstox NSE EQ instrument master.")
    if len({r["instrument_key"] for r in rows}) != len(rows):
        raise RuntimeError("Duplicate instrument keys in historical Upstox instrument master.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    instrument_manifest = {
        "history_start": history_start.isoformat(),
        "history_end": history_end.isoformat(),
        "amfi_historical_small_mid_isins": len(history_by_isin),
        "instrument_keys_built": len(rows),
        "current_bod_matches": len(rows) - derived_keys,
        "historical_isin_key_fallbacks": derived_keys,
        "all_amfi_historical_isins_included": len(rows) == len(history_by_isin),
        "snapshots_used": sorted({x for r in rows for x in r["history_snapshot_ids"].split(";")}),
        "limitation": "Derived NSE_EQ|ISIN keys for delisted securities are accepted only if Upstox Historical Candle V3 returns data; any invalid/empty response blocks complete-universe status.",
    }
    (ROOT / "data" / "instrument_master_manifest.json").write_text(
        json.dumps(instrument_manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "rows": len(rows),
        "small_latest_amfi_class": sum(r["cap_category"] == "SMALL" for r in rows),
        "mid_latest_amfi_class": sum(r["cap_category"] == "MID" for r in rows),
        "history_start": history_start.isoformat(),
        "history_end": history_end.isoformat(),
        "current_bod_matches": len(rows) - derived_keys,
        "historical_isin_key_fallbacks": derived_keys,
        "all_amfi_historical_isins_included": len(rows) == len(history_by_isin),
        "snapshots_used": instrument_manifest["snapshots_used"],
        "warning": "Derived historical instrument keys must return valid Upstox candles before historical universe coverage can pass.",
    }, indent=2))


if __name__ == "__main__":
    main()
