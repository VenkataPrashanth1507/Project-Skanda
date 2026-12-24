#!/usr/bin/env python3
"""Build the current NSE EQ Upstox instrument list using ISIN-matched AMFI labels.

Historical model membership is reconstructed separately from every AMFI snapshot
by scripts/point_in_time_universe.py. This current file is only for API collection.
"""
import csv, gzip, json
from pathlib import Path
import requests

BOD_URL="https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
AMFI_DIR=Path("data/amfi_history")
OUT=Path("data/instruments.csv")

def main():
    manifest=json.loads((AMFI_DIR/"manifest.json").read_text(encoding="utf-8"))
    snapshots=manifest.get("snapshots") or []
    if not snapshots: raise RuntimeError("AMFI history manifest has no verified snapshots.")
    latest=max(snapshots,key=lambda x:x["valid_from_conservative"])
    snap=json.loads((AMFI_DIR/(latest["snapshot_id"]+".json")).read_text(encoding="utf-8"))
    if snap.get("sha256")!=latest.get("sha256"): raise RuntimeError("AMFI snapshot digest mismatch.")
    cap_by_isin={}
    for row in snap.get("rows",[]):
        isin=str(row.get("isin") or "").strip().upper()
        category=str(row.get("category") or "").strip()
        symbol=str(row.get("nse_symbol") or "").strip().upper()
        if isin.startswith("INE") and category in {"Small Cap","Mid Cap"}:
            if isin in cap_by_isin and cap_by_isin[isin]!=(category,symbol):
                raise RuntimeError("Conflicting AMFI ISIN mapping: "+isin)
            cap_by_isin[isin]=(category,symbol)
    response=requests.get(BOD_URL,headers={"User-Agent":"Project-Skanda research"},timeout=90)
    response.raise_for_status()
    payload=json.loads(gzip.decompress(response.content))
    rows=[]
    for item in payload:
        if item.get("segment")!="NSE_EQ" or item.get("instrument_type")!="EQ": continue
        isin=str(item.get("isin") or "").strip().upper()
        match=cap_by_isin.get(isin)
        if not match: continue
        category,amfi_symbol=match
        ticker=str(item.get("trading_symbol") or "").strip().upper()
        if not ticker or not item.get("instrument_key"): continue
        rows.append({
          "ticker":ticker,"instrument_key":item["instrument_key"],"isin":isin,
          "cap_category":category.replace(" Cap","").upper(),
          "amfi_symbol":amfi_symbol,"cap_source":"AMFI",
          "cap_snapshot_id":latest["snapshot_id"],
          "cap_valid_from":latest["valid_from_conservative"],
          "cap_valid_to":latest["valid_to"]
        })
    rows.sort(key=lambda x:x["ticker"])
    if not rows: raise RuntimeError("No Upstox NSE EQ instruments matched the latest AMFI Small/Mid universe by ISIN.")
    if len({r["isin"] for r in rows})!=len(rows): raise RuntimeError("Duplicate ISINs in current NSE instrument master.")
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with OUT.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps({"rows":len(rows),"small":sum(r["cap_category"]=="SMALL" for r in rows),
      "mid":sum(r["cap_category"]=="MID" for r in rows),"snapshot":latest["snapshot_id"],
      "valid_from":latest["valid_from_conservative"],"valid_to":latest["valid_to"],
      "warning":"Current active Upstox instrument master is a collection list, not a survivorship-free historical universe."},indent=2))

if __name__=="__main__":main()
