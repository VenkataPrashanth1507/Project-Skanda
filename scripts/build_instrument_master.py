#!/usr/bin/env python3
"""Build a current NSE EQ instrument map from Upstox BOD JSON and AMFI cap labels.

AMFI classifications are the SEBI/AMFI standard for large/mid/small caps.
The AMFI workbook must be supplied as data/amfi_current.xlsx (downloaded from
AMFI's Categorisation of Stocks page). We deliberately do not guess cap buckets.
"""
import csv, gzip, io, json, re, sys
from pathlib import Path
import requests
from bs4 import BeautifulSoup
from openpyxl import load_workbook

BOD_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
AMFI_PAGE = "https://www.amfiindia.com/otherdata/categorisation-of-stocks"
AMFI_FILE = Path("data/amfi_current.xlsx")
OUT = Path("data/instruments.csv")
TIMEOUT = 90

def norm(v):
    return re.sub(r"[^a-z0-9]+", "_", str(v or "").strip().lower()).strip("_")

def read_amfi(path):
    wb=load_workbook(path, read_only=True, data_only=True)
    found={}
    for ws in wb.worksheets:
        rows=ws.iter_rows(values_only=True)
        header=None
        for row in rows:
            vals=[str(v or "").strip() for v in row]
            joined=" ".join(vals).lower()
            if header is None:
                if any("isin" in norm(v) for v in vals):
                    header=[norm(v) for v in vals]
                continue
            if not any(re.fullmatch(r"IN[A-Z0-9]{10}", str(v or "").strip().upper()) for v in row):
                continue
            rec={header[i]: row[i] for i in range(min(len(header),len(row)))}
            isin=next(str(v).strip().upper() for v in row if re.fullmatch(r"IN[A-Z0-9]{10}",str(v or "").strip().upper()))
            # Accept explicit AMFI cap/category column, or a category label on the row.
            category=""
            for k,v in rec.items():
                s=str(v or "").strip().upper()
                if s in {"MID","MID CAP","MIDCAP"}: category="MID"
                elif s in {"SMALL","SMALL CAP","SMALLCAP"}: category="SMALL"
                elif s in {"LARGE","LARGE CAP","LARGECAP"}: category="LARGE"
                if "category" in k or "class" in k or "cap" in k:
                    if s in {"MID","MID CAP","MIDCAP"}: category="MID"
                    elif s in {"SMALL","SMALL CAP","SMALLCAP"}: category="SMALL"
                    elif s in {"LARGE","LARGE CAP","LARGECAP"}: category="LARGE"
            if category: found[isin]=category
    if not found:
        raise RuntimeError("Could not identify ISIN and explicit AMFI cap category columns in workbook. No inferred labels were created.")
    return found

def download_latest_amfi():
    page=requests.get(AMFI_PAGE,headers={"User-Agent":"Mozilla/5.0 Project-Skanda research"},timeout=TIMEOUT)
    page.raise_for_status()
    soup=BeautifulSoup(page.text,"html.parser")
    candidates=[]
    for a in soup.find_all("a",href=True):
        label=" ".join(a.get_text(" ",strip=True).split()).lower()
        if "excel" not in label and not a["href"].lower().endswith((".xlsx",".xls")): continue
        node=a
        context=""
        for _ in range(6):
            if node is None: break
            context += " " + node.get_text(" ",strip=True)
            node=node.parent
        m=re.search(r"(20\d{2})",context)
        if not m: continue
        year=int(m.group(1))
        half=1 if re.search(r"jan\s*[-–to]+\s*june",context,re.I) else 2 if re.search(r"jul\s*[-–to]+\s*dec",context,re.I) else 0
        if half: candidates.append((year,half,a["href"]))
    if not candidates: raise RuntimeError("Could not locate a dated Excel link on AMFI categorisation page.")
    year,half,href=max(candidates)
    url=requests.compat.urljoin(AMFI_PAGE,href)
    resp=requests.get(url,headers={"User-Agent":"Mozilla/5.0 Project-Skanda research"},timeout=TIMEOUT)
    resp.raise_for_status()
    AMFI_FILE.parent.mkdir(parents=True,exist_ok=True)
    AMFI_FILE.write_bytes(resp.content)
    print(f"Downloaded AMFI classification: {year} {'Jan-Jun' if half==1 else 'Jul-Dec'} | {url}")
    return year,half,url

def main():
    period=download_latest_amfi()
    caps=read_amfi(AMFI_FILE)
    r=requests.get(BOD_URL,timeout=TIMEOUT); r.raise_for_status()
    payload=json.loads(gzip.decompress(r.content))
    period_label=str(period[0])+("-H1" if period[1]==1 else "-H2")
    rows=[]
    for x in payload:
        if x.get("segment")!="NSE_EQ" or x.get("instrument_type")!="EQ": continue
        isin=str(x.get("isin") or "").strip().upper()
        cat=caps.get(isin)
        if cat not in {"SMALL","MID"}: continue
        rows.append({"ticker":str(x.get("trading_symbol") or "").strip().upper(),
          "instrument_key":x.get("instrument_key",""),"isin":isin,"cap_category":cat,
          "cap_source":"AMFI","cap_effective_period":period_label})
    rows=[x for x in rows if x["ticker"] and x["instrument_key"] and x["isin"]]
    rows.sort(key=lambda x:x["ticker"])
    if not rows: raise SystemExit("No NSE small/mid-cap instruments matched by ISIN. Check AMFI workbook and Upstox BOD file.")
    if len({x["ticker"] for x in rows})!=len(rows): raise SystemExit("Duplicate NSE ticker found; refusing ambiguous master.")
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with OUT.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps({"nse_small_mid_instruments":len(rows),"small":sum(x["cap_category"]=="SMALL" for x in rows),
      "mid":sum(x["cap_category"]=="MID" for x in rows),"amfi_isins":len(caps),
      "output":str(OUT),"classification":"latest AMFI half-year snapshot; do not backfill this label into earlier years"},indent=2))

if __name__=="__main__": main()
