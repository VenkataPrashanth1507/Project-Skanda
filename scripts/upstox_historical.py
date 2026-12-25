#!/usr/bin/env python3
"""Collect daily NSE OHLCV history from Upstox Historical Candle V3.

Input instrument master CSV columns:
ticker,instrument_key,cap_category
Only SMALL and MID cap_category rows are collected.

Environment:
UPSTOX_ACCESS_TOKEN (read-only Analytics Token or authorized access token)

Output:
data/raw/upstox_daily.csv and data/raw/collection_manifest.json
"""
import csv, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from datetime import date, timedelta
from calendar import monthrange
from pathlib import Path

import requests

API = "https://api.upstox.com/v3/historical-candle"
TOKEN = os.environ.get("UPSTOX_ACCESS_TOKEN")
MASTER = Path(os.environ.get("INSTRUMENTS_FILE", "data/instruments.csv"))
OUT = Path(os.environ.get("OUTPUT_FILE", "data/raw/upstox_daily.csv"))
MANIFEST = OUT.with_name("collection_manifest.json")
REQUEST_PAUSE = max(1.05, float(os.environ.get("UPSTOX_REQUEST_PAUSE", "1.05")))
MAX_WORKERS = max(1, min(10, int(os.environ.get("UPSTOX_MAX_WORKERS", "8"))))
_request_lock = Lock()
_last_request = 0.0
YEARS_BACK = int(os.environ.get("HISTORY_YEARS", "2"))
WARMUP_DAYS = int(os.environ.get("HISTORY_WARMUP_DAYS", "120"))
MAX_RETRIES = 5


def fail(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(1)


def get_instruments():
    if not MASTER.exists():
        fail(f"Missing {MASTER}. Add ticker,instrument_key,cap_category rows.")
    rows=[]
    with MASTER.open(newline="",encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            ticker=(r.get("ticker") or "").strip().upper()
            key=(r.get("instrument_key") or "").strip()
            cap=(r.get("cap_category") or "").strip().upper()
            if ticker and key and cap in {"SMALL","MID"}:
                rows.append({"ticker":ticker,"instrument_key":key,"cap_category":cap,"isin":(r.get("isin") or "").strip().upper()})
    if not rows: fail("Instrument master has no valid SMALL/MID rows.")
    if len({r["isin"] for r in rows}) != len(rows):
        fail("Duplicate ISIN rows in instrument master.")
    if len({r["instrument_key"] for r in rows}) != len(rows):
        fail("Duplicate instrument keys in instrument master.")
    return rows


def fetch_one(session, instrument, start, end):
    url=f"{API}/{requests.utils.quote(instrument['instrument_key'],safe='')}/days/1/{end.isoformat()}/{start.isoformat()}"
    global _last_request
    for attempt in range(MAX_RETRIES):
        with _request_lock:
            wait = REQUEST_PAUSE - (time.monotonic() - _last_request)
            if wait > 0:
                time.sleep(wait)
            _last_request = time.monotonic()
        response=session.get(url,timeout=45)
        if response.status_code == 429:
            delay=min(60, 5*(2**attempt))
            print(f"Rate limited; waiting {delay}s")
            time.sleep(delay)
            continue
        if response.status_code >= 500:
            time.sleep(min(30,2**attempt))
            continue
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
        payload=response.json()
        if payload.get("status") != "success":
            raise RuntimeError(f"Unexpected API response: {str(payload)[:500]}")
        return payload.get("data",{}).get("candles",[])
    raise RuntimeError("Retry limit exceeded")


def main():
    if not TOKEN: fail("UPSTOX_ACCESS_TOKEN secret is not configured.")
    instruments=get_instruments()
    end=date.today()
    start_year=end.year-YEARS_BACK
    start_anniversary=date(start_year,end.month,min(end.day,monthrange(start_year,end.month)[1]))
    start=start_anniversary-timedelta(days=WARMUP_DAYS)
    session=requests.Session()
    session.headers.update({"Authorization":f"Bearer {TOKEN}","Accept":"application/json"})
    OUT.parent.mkdir(parents=True,exist_ok=True)

    # Resume safely by preserving existing rows and fetching all requested instruments.
    existing={}
    allowed_isins={inst["isin"] for inst in instruments}
    if OUT.exists():
        with OUT.open(newline="",encoding="utf-8") as f:
            for r in csv.DictReader(f):
                isin=str(r.get("isin") or "").strip().upper()
                day=r.get("date") or ""
                if isin in allowed_isins and start.isoformat() <= day <= end.isoformat():
                    existing[(isin,day)]=r

    successes, failures = [], []
    def collect_one(inst):
        try:
            candles=fetch_one(session,inst,start,end)
            if not candles:
                return inst, [], "empty_candle_response"
            rows=[]
            for candle in candles:
                if len(candle)<6: continue
                ts,o,h,l,cl,vol=candle[:6]
                day=str(ts)[:10]
                rows.append({
                    "date":day,"ticker":inst["ticker"],"cap_category":inst["cap_category"],
                    "instrument_key":inst["instrument_key"],"isin":inst["isin"],
                    "open":o,"high":h,"low":l,"close":cl,"volume":vol
                })
            return inst, rows, None
        except Exception as exc:
            return inst, [], str(exc)[:500]

    # Bounded concurrency plus a shared request-start throttle. A 1.05s minimum
    # spacing stays below the published 2,000 requests / 30-minute standard API
    # window, as well as the per-minute and per-second limits.
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(collect_one,inst):inst for inst in instruments}
        for i, future in enumerate(as_completed(futures),1):
            inst, rows, error=future.result()
            if error:
                failures.append({"ticker":inst["ticker"],"reason":error})
            else:
                for row in rows:
                    existing[(row["isin"],row["date"])]=row
                successes.append({"ticker":inst["ticker"],"candles":len(rows)})
            if i % 100 == 0 or i == len(instruments):
                print(f"Historical candles {i}/{len(instruments)} | success={len(successes)} failed={len(failures)}")

    fields=["date","ticker","isin","cap_category","instrument_key","open","high","low","close","volume"]
    ordered=sorted(existing.values(),key=lambda r:(r.get("isin") or r["ticker"],r["date"]))
    with OUT.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(ordered)

    instrument_manifest_path=Path("data/instrument_master_manifest.json")
    instrument_manifest=json.loads(instrument_manifest_path.read_text(encoding="utf-8")) if instrument_manifest_path.exists() else {}
    complete=len(failures)==0 and len(successes)==len(instruments)
    universe_coverage_verified=bool(
        complete and instrument_manifest.get("all_amfi_historical_isins_included")
        and instrument_manifest.get("instrument_keys_built")==len(instruments)
    )
    manifest={
      "provider":"UPSTOX_HISTORICAL_CANDLE_V3","unit":"days","interval":1,
      "data_rights_evidence":"https://upstox.com/developer/api-documentation/api-usage-policy/",
      "data_rights_scope":"Private individual research only; includes analysis, backtesting and ML research; no public display, redistribution, or serving data to third parties.",
      "from_date":start.isoformat(),"to_date":end.isoformat(),
      "prediction_window_years":YEARS_BACK,"feature_warmup_days":WARMUP_DAYS,
      "instruments_requested":len(instruments),"instruments_succeeded":len(successes),
      "instruments_failed":len(failures),"rows_written":len(ordered),
      "request_workers":MAX_WORKERS,"minimum_request_spacing_seconds":REQUEST_PAUSE,
      "successes":successes,"failures":failures,
      "complete":complete,
      "instrument_master":instrument_manifest,
      "universe_coverage_verified":universe_coverage_verified,
      "universe_coverage_note":"Coverage is marked complete only when every ISIN in the AMFI historical Small/Mid union is represented and Upstox returns non-empty candles for every current or derived historical NSE_EQ|ISIN key. This remains limited to the AMFI snapshots available in the requested window."
    }
    MANIFEST.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in manifest.items() if k not in ("successes","failures")},indent=2))
    if failures:
        print(json.dumps({
            "status":"partial_collection",
            "failed_instruments":len(failures),
            "model_training_allowed":False,
        },indent=2))


if __name__=="__main__": main()
