#!/usr/bin/env python3
"""Build a conservative, audited five-session research panel from Upstox OHLCV.

This builder uses Upstox historical candles and exact ISIN-based AMFI
point-in-time classification. Private-use data rights are explicitly permitted
by Upstox's current API Usage Policy. Corporate-action and historical-universe
coverage remain separate evidence gates; neither is self-certified.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/upstox_daily.csv"
AMFI = ROOT / "data/amfi_history"
OUT = ROOT / "build/skanda/price_panel.parquet"
MANIFEST = ROOT / "data/raw/collection_manifest.json"
CA_RAW = ROOT / "data/raw/upstox_corporate_actions.json"
CA_MANIFEST = ROOT / "data/raw/corporate_actions_manifest.json"

FEATURES = [
    "RET1","RET3","RET5","RET10","RET20","RET60","REL_VOL20",
    "REL_TURN20","BREAK20","CLOSE_LOCATION","RSI14","MACD_HIST",
    "ATR_PCT","BB_ZSCORE","STOCH_K","OBV_TREND20",
    "BROAD_MARKET_RET5","CAP_BUCKET_RET5","MARKET_VOL20"
]

def rsi(close, n=14):
    delta=close.diff()
    up=delta.clip(lower=0).rolling(n).mean()
    down=(-delta.clip(upper=0)).rolling(n).mean()
    rs=up/down.replace(0,np.nan)
    return (100-100/(1+rs)).mask(down.eq(0)&up.gt(0),100).mask(down.eq(0)&up.eq(0),50)

def main():
    parser = argparse.ArgumentParser(description="Build the two-year audited Skanda research panel.")
    parser.add_argument("--start-date", default=None, help="Inclusive prediction-window start (YYYY-MM-DD).")
    parser.add_argument("--end-date", default=None, help="Inclusive prediction-window end (YYYY-MM-DD).")
    args = parser.parse_args()
    window_end = pd.Timestamp(args.end_date).normalize() if args.end_date else pd.Timestamp.today().normalize()
    window_start = (
        pd.Timestamp(args.start_date).normalize()
        if args.start_date else window_end - pd.DateOffset(years=2)
    )
    if window_end < window_start:
        raise SystemExit("BLOCKED: end date precedes start date.")
    # Keep a 120-calendar-day feature warm-up before the requested two-year output window.
    history_start = window_start - pd.Timedelta(days=120)
    if not RAW.exists():
        raise SystemExit("BLOCKED: Upstox OHLCV corpus is missing.")
    manifest=json.loads(MANIFEST.read_text(encoding="utf-8"))
    # A partial provider response still produces an auditable diagnostic panel.
    # The downstream universe-coverage gate remains closed unless every
    # historical AMFI Small/Mid ISIN returned non-empty candles.
    d=pd.read_csv(RAW)
    d.columns=d.columns.str.strip().str.lower()
    required={"date","ticker","isin","cap_category","open","high","low","close","volume"}
    if not required.issubset(d.columns):
        raise SystemExit("BLOCKED: raw candle schema incomplete.")
    d["DATE"]=pd.to_datetime(d.date,errors="coerce").dt.normalize()
    d=d[(d["DATE"] >= history_start) & (d["DATE"] <= window_end)].copy()
    d["SYMBOL"]=d.ticker.astype("string").str.strip().str.upper()
    d["SERIES"]="EQ"
    d["UPSTOX_ISIN"]=d["isin"].astype("string").str.strip().str.upper()
    d=d.drop(columns=["isin"])
    for c in ["open","high","low","close","volume"]:
        d[c]=pd.to_numeric(d[c],errors="coerce")
    d=d.dropna(subset=["DATE","SYMBOL","UPSTOX_ISIN","open","high","low","close","volume"])
    d=d[d["UPSTOX_ISIN"].str.fullmatch(r"INE[A-Z0-9]{9}",na=False)]
    d=d[(d.close>0)&(d.open>0)&(d.high>=d[["open","close","low"]].max(axis=1))&
        (d.low<=d[["open","close","high"]].min(axis=1))&(d.volume>=0)]
    d=d.sort_values(["UPSTOX_ISIN","DATE"]).drop_duplicates(["UPSTOX_ISIN","DATE"],keep="last")

    from point_in_time_universe import load_amfi_snapshots, reconstruct_point_in_time_universe
    snapshots=load_amfi_snapshots(ROOT)
    pit, pit_meta=reconstruct_point_in_time_universe(d[["DATE","SYMBOL","SERIES","UPSTOX_ISIN"]].copy(),snapshots)
    d=d.reset_index(drop=True)
    pit=pit.reset_index(drop=True)
    # The PIT reconstruction owns the canonical ISIN. Keep the Upstox instrument ISIN
    # only as an audit field; never concatenate two columns both named ISIN.
    d=pd.concat([d,pit.drop(columns=["DATE","SYMBOL","SERIES","UPSTOX_ISIN"])],axis=1)
    identity_panel=d.copy()
    d=d[d["PIT_ELIGIBLE"].fillna(False).astype(bool)].copy()
    if d.empty:
        raise SystemExit("BLOCKED: no point-in-time eligible NSE Small/Mid rows are available.")
    d["ASSET_CLASS"]="Equity"
    d["MARKET_CAP_CLASS"]=d["MARKET_CAP_CLASS"].astype("string")
    if not CA_RAW.is_file() or not CA_MANIFEST.is_file():
        raise SystemExit("BLOCKED: Upstox corporate-action collection is missing.")
    ca_payload=json.loads(CA_RAW.read_text(encoding="utf-8"))
    ca_manifest=json.loads(CA_MANIFEST.read_text(encoding="utf-8"))
    all_ca_events=ca_payload.get("normalized_events", [])
    undated_action_isins={
        str(event.get("isin") or "").upper()
        for event in all_ca_events
        if event.get("event_type") != "dividend" and not event.get("ex_date")
    }
    failed_ca_isins={
        str(item.get("isin") or "").strip().upper()
        for item in ca_manifest.get("failures", [])
        if item.get("isin")
    }
    # Events before the feature warm-up are already reflected in every input
    # candle; events after the prediction window cannot affect these labels.
    ca_events=[
        event for event in all_ca_events
        if event.get("ex_date")
        and history_start < pd.Timestamp(event["ex_date"]).normalize() <= window_end
    ]
    from corporate_action_engine import (
        build_adjustment_decisions, apply_adjustments, split_price_continuity_ok
    )
    # Upstox support has stated that daily historical candles are split-adjusted.
    # Do not apply a second split factor. Check ex-date continuity and exclude
    # any security whose returned series still has a split-sized discontinuity.
    split_check_fail_isins=set()
    split_checks_passed=0
    split_checks_failed=0
    bonus_event_isins={
        str(event.get("isin") or "").strip().upper()
        for event in ca_events if event.get("event_type") == "bonus"
    }
    unsupported_event_isins={
        str(event.get("isin") or "").strip().upper()
        for event in ca_events if event.get("event_type") == "unsupported"
    }
    for event in ca_events:
        if event.get("event_type") != "split":
            continue
        isin=str(event.get("isin") or "").strip().upper()
        ex_date=pd.Timestamp(event["ex_date"]).normalize()
        before=identity_panel[(identity_panel["ISIN"] == isin) & (identity_panel["DATE"] < ex_date)]
        after=identity_panel[
            (identity_panel["ISIN"] == isin)
            & (identity_panel["DATE"] >= ex_date)
            & (identity_panel["DATE"] <= ex_date + pd.Timedelta(days=7))
        ].sort_values("DATE")
        if before.empty or after.empty or not split_price_continuity_ok(
            float(before.sort_values("DATE").iloc[-1]["close"]),
            float(after.iloc[0]["open"]),
        ):
            split_check_fail_isins.add(isin)
            split_checks_failed += 1
        else:
            split_checks_passed += 1

    # Rights issues need a TERP adjustment when explicit issue terms are present.
    # Dividends are left as price-only returns; bonuses remain excluded because
    # the provider's bonus-adjustment basis is not documented.
    rights_events=[event for event in ca_events if event.get("event_type") == "rights"]
    previous_closes={}
    for event in rights_events:
        if event.get("normalization_status") != "verified" or not event.get("ex_date"):
            continue
        isin=str(event.get("isin") or "").strip().upper()
        before=identity_panel[(identity_panel["ISIN"] == isin) & (identity_panel["DATE"] < pd.Timestamp(event["ex_date"]))]
        if not before.empty:
            previous_closes[(isin, pd.Timestamp(event["ex_date"]).date().isoformat())]=float(
                before.sort_values("DATE").iloc[-1]["close"]
            )
    ca_decisions=build_adjustment_decisions(rights_events, previous_closes)
    adjust_input=d[["ISIN","DATE","open","high","low","close","volume"]].rename(columns={
        "ISIN":"ISIN","DATE":"DATE","open":"OPEN","high":"HIGH","low":"LOW",
        "close":"CLOSE","volume":"VOLUME"
    })
    adjusted=apply_adjustments(adjust_input, ca_decisions)
    d[["open","high","low","close","volume"]]=adjusted[["OPEN","HIGH","LOW","CLOSE","VOLUME"]].to_numpy()
    unresolved_event_isins=(
        undated_action_isins | failed_ca_isins | bonus_event_isins
        | unsupported_event_isins | split_check_fail_isins
        | {
            str(item.isin).upper() for item in ca_decisions
            if item.status != "verified"
        }
    )
    d=d[~d["ISIN"].isin(unresolved_event_isins)].copy()
    if d.empty:
        raise SystemExit("BLOCKED: no securities remain after unresolved corporate-action and provider-response exclusions.")
    admitted_isins=set(d["ISIN"].astype("string").str.upper())
    unresolved_admitted=[
        item for item in ca_decisions
        if item.event_type != "dividend" and item.status != "verified"
        and str(item.isin).upper() in admitted_isins
    ]
    # Every admitted security has a successful provider response and no
    # unresolved price-discontinuity event. Securities with unresolved actions
    # are excluded, not silently trained on unadjusted prices.
    successful_ca_isins=set(ca_payload.get("raw_events", {}).keys())
    ca_provider_coverage_complete=bool(
        admitted_isins.issubset(successful_ca_isins) and not unresolved_admitted
    )
    ca_historical_scope_confirmed=bool(ca_manifest.get("historical_coverage_attested_by_docs"))
    d["CORPORATE_ACTION_ADJUSTED"]=True
    d["CORPORATE_ACTION_COVERAGE_VERIFIED"]=ca_provider_coverage_complete
    d["CORPORATE_ACTION_HISTORICAL_SCOPE_CONFIRMED"]=ca_historical_scope_confirmed
    d["UNIVERSE_COVERAGE_VERIFIED"]=bool(manifest.get("universe_coverage_verified", False))
    d["DATA_PROVIDER"]="UPSTOX_HISTORICAL_CANDLE_V3"
    # Upstox's published API Usage Policy explicitly allows private storage,
    # backtesting, ML research and paper trading without a separate exchange licence.
    # The workflow must keep all market data and outputs private.
    d["DATA_RIGHTS_VERIFIED"]=True
    d["DATA_RIGHTS_EVIDENCE"]="https://upstox.com/developer/api-documentation/api-usage-policy/"
    d["DATA_RIGHTS_SCOPE"]="private individual research only"

    groups=[]
    for isin,g in d.groupby("ISIN",sort=False):
        g=g.sort_values("DATE").copy()
        close=g.close
        volume=g.volume
        for n in [1,3,5,10,20,60]:
            g[f"RET{n}"]=close.pct_change(n,fill_method=None)
        avg_vol=volume.rolling(20).mean()
        turnover=close*volume
        avg_turn=turnover.rolling(20).mean()
        g["REL_VOL20"]=volume/avg_vol.replace(0,np.nan)
        g["REL_TURN20"]=turnover/avg_turn.replace(0,np.nan)
        prior_high=g.high.shift(1).rolling(20).max()
        g["BREAK20"]=close/prior_high-1
        g["CLOSE_LOCATION"]=(close-g.low)/(g.high-g.low).replace(0,np.nan)
        g["RSI14"]=rsi(close)
        ema12=close.ewm(span=12,adjust=False).mean()
        ema26=close.ewm(span=26,adjust=False).mean()
        macd=ema12-ema26
        g["MACD_HIST"]=macd-macd.ewm(span=9,adjust=False).mean()
        prev=close.shift(1)
        tr=pd.concat([g.high-g.low,(g.high-prev).abs(),(g.low-prev).abs()],axis=1).max(axis=1)
        g["ATR_PCT"]=tr.rolling(14).mean()/close
        mid=close.rolling(20).mean()
        sd=close.rolling(20).std()
        g["BB_ZSCORE"]=(close-mid)/sd.replace(0,np.nan)
        low14=g.low.rolling(14).min()
        high14=g.high.rolling(14).max()
        g["STOCH_K"]=100*(close-low14)/(high14-low14).replace(0,np.nan)
        direction=np.sign(close.diff()).fillna(0)
        obv=(direction*volume).cumsum()
        g["OBV_TREND20"]=obv-obv.shift(20)
        # NSE broad / cap-bucket proxy is unavailable in the raw security feed.
        # Keep explicit missing values, so the feature gate cannot invent them.
        g["BROAD_MARKET_RET5"]=np.nan
        g["CAP_BUCKET_RET5"]=np.nan
        g["MARKET_VOL20"]=np.nan
        for h in (1,5,10,20):
            future=close.shift(-h)
            g[f"FWD{h}_CLOSE_TO_CLOSE"]=future/close-1
        # Signal at session t, enter at t+1 open, exit at t+5 close.
        g["FWD5_OPEN_TO_CLOSE"]=g.close.shift(-5)/g.open.shift(-1)-1
        groups.append(g)
    panel=pd.concat(groups,ignore_index=True)

    # Build strictly point-in-time cross-sectional proxies from the eligible
    # small/mid-cap panel. These use only same-day and prior observations.
    broad_daily=panel.groupby("DATE")["RET1"].mean().sort_index()
    broad_ret5=(1+broad_daily).rolling(5,min_periods=5).apply(np.prod,raw=True)-1
    market_vol20=broad_daily.rolling(20,min_periods=20).std()
    panel["BROAD_MARKET_RET5"]=panel["DATE"].map(broad_ret5)
    panel["MARKET_VOL20"]=panel["DATE"].map(market_vol20)

    cap_daily=panel.groupby(["DATE","MARKET_CAP_CLASS"])["RET1"].mean().unstack().sort_index()
    cap_ret5=cap_daily.apply(
        lambda series:(1+series).rolling(5,min_periods=5).apply(np.prod,raw=True)-1
    )
    cap_ret5_long=cap_ret5.stack().rename("CAP_BUCKET_RET5").reset_index()
    panel=panel.drop(columns=["CAP_BUCKET_RET5"]).merge(
        cap_ret5_long,on=["DATE","MARKET_CAP_CLASS"],how="left",validate="many_to_one"
    )

    panel=panel[(panel["DATE"] >= window_start) & (panel["DATE"] <= window_end)].copy()
    if panel.empty:
        raise SystemExit("BLOCKED: no PIT-eligible rows exist in the requested two-year window.")
    OUT.parent.mkdir(parents=True,exist_ok=True)
    panel.to_parquet(OUT,index=False)
    meta={
        "rows":int(len(panel)),"securities":int(panel.ISIN.nunique()),
        "prediction_horizon_sessions":5,
        "entry_convention":"next_session_open_to_fifth_session_close",
        "requested_window_start":window_start.date().isoformat(),"requested_window_end":window_end.date().isoformat(),
        "feature_warmup_start":history_start.date().isoformat(),
        "date_min":str(panel.DATE.min().date()),"date_max":str(panel.DATE.max().date()),
        "pit":pit_meta,"corporate_action_adjusted_rows":int(d["CORPORATE_ACTION_ADJUSTED"].sum()),
        "corporate_action_decisions_verified":sum(1 for item in ca_decisions if item.status == "verified"),
        "corporate_action_decisions_unverified":sum(1 for item in ca_decisions if item.status != "verified"),
        "provider_split_continuity_checks_passed":split_checks_passed,
        "provider_split_continuity_checks_failed":split_checks_failed,
        "provider_split_adjustment_basis":"Upstox support has stated daily historical candles are split-adjusted; V3 API docs do not explicitly specify this, so ex-date continuity is checked and forecast release remains blocked.",
        "corporate_action_failed_response_security_count":len(failed_ca_isins),
        "corporate_action_unresolved_security_count":len(unresolved_event_isins),
        "corporate_action_provider_requests_complete":bool(ca_manifest.get("complete_requests")),
        "corporate_action_event_normalization_complete":bool(ca_manifest.get("event_normalization_complete")),
        "corporate_action_historical_coverage_attested":ca_historical_scope_confirmed,
        "corporate_action_coverage_verified_for_admitted_securities":ca_provider_coverage_complete,
        "universe_coverage_verified":bool(manifest.get("universe_coverage_verified", False)),
        "corporate_action_coverage_verified":ca_provider_coverage_complete,
        "research_training_candidate":bool(
            ca_provider_coverage_complete and manifest.get("universe_coverage_verified", False)
        ),
        "forecast_release_ready":False,
        "data_rights_verified_for_private_research":True,
        "data_rights_policy":"https://upstox.com/developer/api-documentation/api-usage-policy/",
        "market_data_visibility":"private_only",
        "blocking_reasons":[
            "Upstox's corporate-action API documentation does not specify a historical start date, so complete two-year event scope is not independently attested.",
            "Historical universe coverage remains bounded by the AMFI snapshots available for the window; derived NSE_EQ|ISIN keys must return candles for every historical ISIN."
        ],
        "policy_constraints":[
            "Market data and model outputs are for the user's private research only.",
            "Do not publicly display or redistribute Upstox market data or serve it to third parties."
        ]
    }
    (OUT.parent/"panel_manifest.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    public_status = {
        "status": "panel_built",
        "requested_window_start": meta["requested_window_start"],
        "prediction_horizon_sessions": meta["prediction_horizon_sessions"],
        "requested_window_end": meta["requested_window_end"],
        "rows": meta["rows"],
        "securities": meta["securities"],
        "corporate_action_provider_requests_complete": meta["corporate_action_provider_requests_complete"],
        "corporate_action_event_normalization_complete": meta["corporate_action_event_normalization_complete"],
        "corporate_action_historical_coverage_attested": meta["corporate_action_historical_coverage_attested"],
        "corporate_action_coverage_verified": meta["corporate_action_coverage_verified"],
        "corporate_action_unresolved_security_count": meta["corporate_action_unresolved_security_count"],
        "universe_coverage_verified": meta["universe_coverage_verified"],
        "research_training_candidate": meta["research_training_candidate"],
        "forecast_release_ready": meta["forecast_release_ready"],
    }
    (ROOT / "data/raw/collection_status_public.json").write_text(
        json.dumps(public_status, indent=2), encoding="utf-8"
    )
    print(json.dumps(public_status, indent=2))

if __name__=="__main__":
    main()
