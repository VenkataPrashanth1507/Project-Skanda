#!/usr/bin/env python3
"""Archive official AMFI half-year market-cap classifications for point-in-time research."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import date, timedelta
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "amfi_market_cap"
OUT_DIR = ROOT / "data" / "amfi_history"
MANIFEST_PATH = OUT_DIR / "manifest.json"

# Official Excel links exposed by AMFI's Categorisation of Stocks page.
# data_as_of is the six-month measurement-window end, not the publication date.
SNAPSHOTS = [
    {"id":"2024H1","data_as_of":"2024-06-30","data_window":"Jan-Jun 2024","url":"https://www.amfiindia.com/uploads/Average_Market_Capitalization_30_Jun2024_2a1ab4c1d8.xlsx","filename":"Average_Market_Capitalization_30_Jun_2024.xlsx"},
    {"id":"2024H2","data_as_of":"2024-12-31","data_window":"Jul-Dec 2024","url":"https://www.amfiindia.com/Themes/Theme1/downloads/AverageMarketCapitalizationoflistedcompaniesduringthesixmonthsended31Dec2024.xlsx","filename":"AverageMarketCapitalization31Dec2024.xlsx"},
    {"id":"2025H1","data_as_of":"2025-06-30","data_window":"Jan-Jun 2025","url":"https://www.amfiindia.com/Themes/Theme1/downloads/AverageMarketCapitalization30Jun2025.xlsx","filename":"AverageMarketCapitalization30Jun2025.xlsx"},
    {"id":"2025H2","data_as_of":"2025-12-31","data_window":"Jul-Dec 2025","url":"https://www.amfiindia.com/Themes/Theme1/downloads/AverageMarketCapitalization31Dec2025.xlsx","filename":"AverageMarketCapitalization31Dec2025.xlsx"},
    {"id":"2026H1","data_as_of":"2026-06-30","data_window":"Jan-Jun 2026","url":"https://portal.amfiindia.com/spages/AverageMarketCapitalization30Jun2026.xlsx","filename":"AverageMarketCapitalization30Jun2026.xlsx"},
]

def _norm(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return re.sub(r"[^A-Z0-9]+", "", str(value).upper())

def normalize_workbook(raw: pd.DataFrame, snapshot: dict) -> list[dict]:
    """Normalize an AMFI workbook while preserving its printed ISIN/category mapping."""
    header_idx = next(
        (idx for idx, row in raw.iterrows()
         if any("NSE" in _norm(v) and "SYMBOL" in _norm(v) for v in row.values)
         and any("ISIN" in _norm(v) for v in row.values)
         and any("CATEGOR" in _norm(v) for v in row.values)),
        None,
    )
    if header_idx is None:
        raise ValueError("AMFI header with NSE Symbol, ISIN and category was not found")
    data = raw.iloc[header_idx + 1:].copy()
    data.columns = [str(v).strip() for v in raw.iloc[header_idx].values]
    columns = {_norm(c): c for c in data.columns}
    isin_col = next((c for k,c in columns.items() if k in {"ISIN","ISINNUMBER"}), None)
    symbol_col = next((c for k,c in columns.items() if "NSE" in k and "SYMBOL" in k), None)
    category_col = next((c for k,c in columns.items() if "CATEGOR" in k or "CLASSIFICATION" in k), None)
    rank_col = next((c for k,c in columns.items() if k in {"SRNO","SERIALNO","RANK","AMFIRANK"}), None)
    if not all((isin_col, symbol_col, category_col)):
        raise ValueError("Required AMFI columns are missing")
    rows = []
    seen = {}
    for _, row in data.iterrows():
        isin = str(row.get(isin_col, "")).strip().upper()
        symbol = str(row.get(symbol_col, "")).strip().upper()
        category = str(row.get(category_col, "")).strip().title()
        if not re.fullmatch(r"INE[A-Z0-9]{9}", isin):
            continue
        if category not in {"Large Cap", "Mid Cap", "Small Cap"}:
            continue
        try:
            rank = int(float(row.get(rank_col))) if rank_col and pd.notna(row.get(rank_col)) else None
        except (TypeError, ValueError):
            rank = None
        entry = {"isin":isin,"nse_symbol":symbol if symbol not in {"", "-", "NAN", "NONE"} else None,
                 "category":category,"amfi_printed_rank":rank}
        previous = seen.get(isin)
        if previous and previous != entry:
            raise ValueError("Conflicting duplicate ISIN in AMFI workbook: " + isin)
        seen[isin] = entry
    rows = list(seen.values())
    if len(rows) < 1000:
        raise ValueError("AMFI workbook has fewer than 1,000 valid ISIN/category rows")
    return rows

def collect() -> dict:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({
        "User-Agent":"Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36",
        "Accept":"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet,application/octet-stream,*/*",
        "Referer":"https://www.amfiindia.com/otherdata/categorisation-of-stocks",
    })
    records = []
    for snapshot in SNAPSHOTS:
        raw_path = RAW_DIR / snapshot["filename"]
        if raw_path.exists():
            content = raw_path.read_bytes()
        else:
            response = session.get(snapshot["url"], timeout=60)
            response.raise_for_status()
            content = response.content
            if len(content) < 10000 or content[:2] != b"PK":
                raise ValueError("AMFI workbook download failed validation: " + snapshot["id"])
            raw_path.write_bytes(content)
        if len(content) < 10000 or content[:2] != b"PK":
            raise ValueError("Stored AMFI workbook is not a valid XLSX: " + snapshot["id"])
        raw = pd.read_excel(BytesIO(content), engine="openpyxl", header=None)
        rows = normalize_workbook(raw, snapshot)
        as_of = date.fromisoformat(snapshot["data_as_of"])
        valid_from = as_of + timedelta(days=6)  # conservative: SEBI says publish within five calendar days
        valid_to = date(valid_from.year, 6 if valid_from.month == 1 else 12, 30 if valid_from.month == 1 else 31)
        # First five calendar days after each half-year boundary are deliberately unclassified.
        categories = {name:sum(1 for item in rows if item["category"] == name)
                      for name in ("Large Cap","Mid Cap","Small Cap")}
        payload = {
            "snapshot_id":snapshot["id"],"data_as_of":snapshot["data_as_of"],
            "data_window":snapshot["data_window"],"valid_from_conservative":valid_from.isoformat(),
            "valid_to":valid_to.isoformat(),"transition_days_excluded":5,
            "source_url":snapshot["url"],"sha256":hashlib.sha256(content).hexdigest(),
            "raw_bytes":len(content),"row_count":len(rows),"category_counts":categories,
            "classification_basis":"Official AMFI category column keyed by ISIN; NSE symbol retained for historical matching.",
            "rows":rows,
        }
        out_path = OUT_DIR / (snapshot["id"] + ".json")
        out_path.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        records.append({k:payload[k] for k in (
            "snapshot_id","data_as_of","data_window","valid_from_conservative","valid_to",
            "transition_days_excluded","source_url","sha256","raw_bytes","row_count","category_counts"
        )})
    manifest = {
        "source":"Association of Mutual Funds in India — Categorisation of Stocks",
        "source_page":"https://www.amfiindia.com/otherdata/categorisation-of-stocks",
        "policy":"Conservative point-in-time assignment begins six calendar days after each half-year measurement date; first five transition days are excluded because AMFI publication may occur any time within that five-day window.",
        "snapshots":records,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return manifest

if __name__ == "__main__":
    result = collect()
    print(json.dumps({"snapshots":len(result["snapshots"]),"rows":sum(x["row_count"] for x in result["snapshots"]),"manifest":str(MANIFEST_PATH)},indent=2))
