#!/usr/bin/env python3
"""PROJECT-SKANDA: point-in-time NSE small/mid-cap swing research engine.

CSV contract:
date,ticker,open,high,low,close,volume,cap_category
Optional: adj_factor, is_nse, market_cap, avg_turnover
cap_category must be a point-in-time label: SMALL or MID. Rows without it
are excluded. OHLC must be consistently adjusted; adj_factor, if supplied,
is applied to all four OHLC fields.

Install: pip install -r requirements.txt
Run: python oracle.py --data data/nse_ohlcv.csv --top 5

Forecast horizons: 5, 10 and 20 trading sessions. Outputs are research
rankings, not calibrated probabilities, guarantees, or trading instructions.
No brokerage orders are sent.
"""
from __future__ import annotations
import argparse, hashlib, json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_absolute_error, mean_squared_error, roc_auc_score

HORIZONS = (5, 10, 20)
FEATURES = ["r1","r3","r5","r10","r20","r60","vol5","vol20","atr14_pct","rsi14",
 "vol_ratio20","vol_change5","turnover_log","range_pct","close_location","gap_pct",
 "sma5_20","sma20_50","breakout20","high60_distance","drawdown20","rs20","rs60"]
OUT = Path("project_skanda_output")
MODELS = OUT / "models"
MIN_HISTORY, MIN_TRAIN_ROWS = 250, 1000


def write_json(path, obj):
    def cv(x):
        if isinstance(x, (np.integer,)): return int(x)
        if isinstance(x, (np.floating,)): return None if not np.isfinite(x) else float(x)
        if isinstance(x, (pd.Timestamp, datetime)): return x.isoformat()
        if isinstance(x, Path): return str(x)
        if isinstance(x, dict): return {str(k): cv(v) for k,v in x.items()}
        if isinstance(x, (list, tuple)): return [cv(v) for v in x]
        return x
    path.write_text(json.dumps(cv(obj), indent=2), encoding="utf-8")


def load_data(file):
    d = pd.read_csv(file)
    d.columns = d.columns.str.strip().str.lower().str.replace(" ","_")
    d = d.rename(columns={"symbol":"ticker","tradingsymbol":"ticker","datetime":"date","timestamp":"date"})
    req = ["date","ticker","open","high","low","close","volume","cap_category"]
    missing = [c for c in req if c not in d.columns]
    if missing: raise ValueError(f"Required columns missing: {missing}")
    d["date"] = pd.to_datetime(d.date, errors="coerce").dt.tz_localize(None)
    d["ticker"] = d.ticker.astype(str).str.upper().str.strip()
    d["cap_category"] = d.cap_category.astype(str).str.upper().str.strip()
    for c in ["open","high","low","close","volume","adj_factor","market_cap","avg_turnover"]:
        if c in d: d[c] = pd.to_numeric(d[c], errors="coerce")
    if "is_nse" in d:
        d = d[d.is_nse.astype(str).str.lower().isin(["true","1","yes","y"])]
    d = d[d.cap_category.isin(["SMALL","MID"])].copy()
    if "adj_factor" not in d: d["adj_factor"] = 1.0
    d["adj_factor"] = d.adj_factor.fillna(1.0)
    for c in ["open","high","low","close"]: d["a_"+c] = d[c] * d.adj_factor
    d = d.dropna(subset=["date","ticker","a_open","a_high","a_low","a_close","volume"])
    d = d[(d.volume >= 0) & (d[["a_open","a_high","a_low","a_close"]] > 0).all(axis=1)]
    d = d[(d.a_high >= d[["a_open","a_close","a_low"]].max(axis=1)) &
          (d.a_low <= d[["a_open","a_close","a_high"]].min(axis=1))]
    d = d.sort_values(["ticker","date"]).drop_duplicates(["ticker","date"],keep="last")
    if d.empty: raise ValueError("No valid NSE SMALL/MID rows.")
    return d.reset_index(drop=True)


def rsi(c, n=14):
    delta=c.diff(); up=delta.clip(lower=0).rolling(n).mean(); dn=(-delta.clip(upper=0)).rolling(n).mean()
    rs=up/dn.replace(0,np.nan); z=100-100/(1+rs)
    z=z.mask((dn==0)&(up>0),100)
    return z.mask((dn==0)&(up==0),50)


def make_features(d):
    chunks=[]
    for ticker,g in d.groupby("ticker",sort=False):
        g=g.sort_values("date").copy()
        if len(g)<MIN_HISTORY: continue
        o,h,l,c,v=g.a_open,g.a_high,g.a_low,g.a_close,g.volume
        for n in [1,3,5,10,20,60]: g[f"r{n}"]=c.pct_change(n,fill_method=None)
        dr=c.pct_change(fill_method=None)
        g["vol5"]=dr.rolling(5).std()*np.sqrt(5); g["vol20"]=dr.rolling(20).std()*np.sqrt(20)
        pc=c.shift(); tr=pd.concat([h-l,(h-pc).abs(),(l-pc).abs()],axis=1).max(axis=1)
        g["atr14_pct"]=tr.rolling(14).mean()/c; g["rsi14"]=rsi(c)
        av=v.rolling(20).mean(); g["vol_ratio20"]=v/av.replace(0,np.nan)
        g["vol_change5"]=v/v.shift(5).replace(0,np.nan)-1
        g["turnover_log"]=np.log1p((c*v).clip(lower=0))
        g["range_pct"]=(h-l)/c; g["close_location"]=(c-l)/(h-l).replace(0,np.nan)
        g["gap_pct"]=o/pc-1
        s5,s20,s50=c.rolling(5).mean(),c.rolling(20).mean(),c.rolling(50).mean()
        g["sma5_20"]=s5/s20-1; g["sma20_50"]=s20/s50-1
        ph20,ph60=h.shift().rolling(20).max(),h.shift().rolling(60).max()
        g["breakout20"]=c/ph20-1; g["high60_distance"]=c/ph60-1
        g["drawdown20"]=c/c.rolling(20).max()-1
        chunks.append(g)
    if not chunks: raise ValueError("No stock has 250+ observations.")
    x=pd.concat(chunks,ignore_index=True)
    x["rs20"]=x.groupby("date").r20.rank(pct=True)
    x["rs60"]=x.groupby("date").r60.rank(pct=True)
    x[FEATURES]=x[FEATURES].replace([np.inf,-np.inf],np.nan)
    return x


def make_targets(x):
    parts=[]
    for _,g in x.groupby("ticker",sort=False):
        g=g.sort_values("date").copy()
        for h in HORIZONS:
            f=g.a_close.shift(-h)
            g[f"yret{h}"]=f/g.a_close-1
            g[f"yup{h}"]=np.where(f.notna(),(g[f"yret{h}"]>0).astype(int),np.nan)
        parts.append(g)
    return pd.concat(parts,ignore_index=True)


def models():
    common=dict(max_iter=250,learning_rate=.04,max_leaf_nodes=15,min_samples_leaf=35,l2_regularization=2,random_state=41)
    return HistGradientBoostingRegressor(**common),HistGradientBoostingClassifier(**common)


def validate(d,h):
    dates=np.array(sorted(d.date.unique()))
    if len(dates)<180: raise ValueError(f"H{h}: need at least 180 usable dates.")
    split=int(.8*len(dates)); val_start=pd.Timestamp(dates[split]); train_end=pd.Timestamp(dates[max(0,split-h)])
    cols=FEATURES+[f"yret{h}",f"yup{h}"]
    tr=d[d.date<train_end].dropna(subset=cols); va=d[d.date>=val_start].dropna(subset=cols)
    if len(tr)<MIN_TRAIN_ROWS: raise ValueError(f"H{h}: only {len(tr)} train rows; need {MIN_TRAIN_ROWS}.")
    if len(va)<100: raise ValueError(f"H{h}: fewer than 100 validation rows.")
    if tr[f"yup{h}"].nunique()<2: raise ValueError(f"H{h}: training has one direction class.")
    reg,clf=models(); reg.fit(tr[FEATURES],tr[f"yret{h}"]); clf.fit(tr[FEATURES],tr[f"yup{h}"].astype(int))
    pr=reg.predict(va[FEATURES]); ps=clf.predict_proba(va[FEATURES])[:,1]; actual=va[f"yup{h}"].astype(int).to_numpy()
    ranked=va[["ticker",f"yret{h}"]].copy(); ranked["pred"]=pr
    top=ranked.nlargest(max(1,int(.1*len(ranked))),"pred")
    return {"horizon_sessions":h,"train_end_exclusive":train_end,"validation_start":val_start,
      "train_rows":len(tr),"validation_rows":len(va),"return_mae":mean_absolute_error(va[f"yret{h}"],pr),
      "return_rmse":float(np.sqrt(mean_squared_error(va[f"yret{h}"],pr))),
      "direction_accuracy":accuracy_score(actual,ps>=.5),
      "direction_balanced_accuracy":balanced_accuracy_score(actual,ps>=.5),
      "direction_auc":roc_auc_score(actual,ps) if len(np.unique(actual))==2 else None,
      "top_decile_realized_return":float(top[f"yret{h}"].mean()),
      "validation_mean_return":float(va[f"yret{h}"].mean()),
      "warning":"Single chronological holdout only; multi-fold walk-forward and locked holdout are still required."}


def train(d,h):
    z=d.dropna(subset=FEATURES+[f"yret{h}",f"yup{h}"])
    if len(z)<MIN_TRAIN_ROWS or z[f"yup{h}"].nunique()<2: raise ValueError(f"H{h}: insufficient training data.")
    reg,clf=models(); reg.fit(z[FEATURES],z[f"yret{h}"]); clf.fit(z[FEATURES],z[f"yup{h}"].astype(int))
    joblib.dump(reg,MODELS/f"return_{h}.joblib"); joblib.dump(clf,MODELS/f"direction_{h}.joblib")


def setup(r):
    tags=[]
    if r.r5>0 and r.r20<.08 and r.vol_ratio20>=1.3 and r.sma5_20>-.01: tags.append("EARLY_MOVER")
    if r.breakout20>=0 and r.vol_ratio20>=1.2 and r.close_location>=.65: tags.append("BREAKOUT")
    if r.r20>0 and r.sma5_20>0 and r.sma20_50>0 and r.rs20>=.70: tags.append("MOMENTUM")
    return "+".join(tags) if tags else "NO_CLEAR_SETUP"


def predict(x):
    z=x.sort_values(["ticker","date"]).groupby("ticker",as_index=False).tail(1).dropna(subset=FEATURES).copy()
    if z.empty: raise ValueError("No latest rows with complete features.")
    z["setup"]=z.apply(setup,axis=1)
    for h in HORIZONS:
        reg=joblib.load(MODELS/f"return_{h}.joblib"); clf=joblib.load(MODELS/f"direction_{h}.joblib")
        z[f"pred_return_{h}_pct"]=reg.predict(z[FEATURES])*100
        z[f"direction_score_{h}"]=clf.predict_proba(z[FEATURES])[:,1]
    z["expected_return_blend_pct"]=.2*z.pred_return_5_pct+.35*z.pred_return_10_pct+.45*z.pred_return_20_pct
    z["direction_score_blend"]=.2*z.direction_score_5+.35*z.direction_score_10+.45*z.direction_score_20
    z["rank_score"]=100*(.75*z.expected_return_blend_pct.rank(pct=True)+.25*z.direction_score_blend.rank(pct=True))
    z["liquidity_gate"]=(z.vol_ratio20>0)&(z.turnover_log>0)&(z.atr14_pct<.15)
    z=z.sort_values(["liquidity_gate","expected_return_blend_pct","rank_score"],ascending=[False,False,False]).reset_index(drop=True)
    z.insert(0,"rank",np.arange(1,len(z)+1))
    return z[["rank","ticker","cap_category","date","a_close","setup","pred_return_5_pct","pred_return_10_pct","pred_return_20_pct","expected_return_blend_pct","direction_score_blend","rank_score","rsi14","vol_ratio20","atr14_pct","breakout20","rs20","liquidity_gate"]]


def main():
    p=argparse.ArgumentParser(description="PROJECT-SKANDA NSE small/mid-cap swing research model")
    p.add_argument("--data",required=True); p.add_argument("--top",type=int,default=5)
    a=p.parse_args(); OUT.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
    raw=load_data(a.data)
    print(f"Valid bars: {len(raw):,}; stocks: {raw.ticker.nunique()}; range: {raw.date.min().date()} to {raw.date.max().date()}")
    x=make_features(raw); d=make_targets(x); report={}
    for h in HORIZONS:
        print(f"Chronological validation: {h} sessions")
        report[f"horizon_{h}"]=validate(d,h); m=report[f"horizon_{h}"]
        print(f"MAE={m['return_mae']:.5f}; direction accuracy={m['direction_accuracy']:.3f}; top-decile return={m['top_decile_realized_return']:.4f}")
    print("Training final models...")
    for h in HORIZONS: train(d,h)
    joblib.dump(FEATURES,MODELS/"feature_schema.joblib")
    ranked=predict(x); ranked.to_csv(OUT/"all_predictions.csv",index=False); ranked.head(a.top).to_csv(OUT/"latest_rankings.csv",index=False)
    write_json(OUT/"validation_report.json",report)
    manifest={"system":"PROJECT-SKANDA","version":"1.0.0","run_time_utc":datetime.now(timezone.utc).isoformat(),
      "input":str(Path(a.data).resolve()),"sha256":hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),
      "bars":len(raw),"stocks":raw.ticker.nunique(),"first_date":raw.date.min(),"last_date":raw.date.max(),
      "horizons":HORIZONS,"features":FEATURES,"scores_are_calibrated_probabilities":False,"orders_enabled":False}
    write_json(OUT/"run_manifest.json",manifest)
    print("\nTOP RESEARCH CANDIDATES"); print(ranked.head(a.top).to_string(index=False))
    print(f"\nOutputs: {OUT.resolve()} | no orders placed")


if __name__=="__main__": main()
