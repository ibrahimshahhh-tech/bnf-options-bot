#!/usr/bin/env python3
import os,pickle,logging
from datetime import datetime,timedelta
from pathlib import Path
import numpy as np,pandas as pd

logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(message)s")
log=logging.getLogger("TRAIN")
Path("data").mkdir(exist_ok=True)

def main():
    # ── FEATURE MISMATCH WARNING ─────────────────────────────────────────────
    # This script trains on 1-MINUTE candle data (data/bnf_1min_candles.parquet).
    # The live bot (core_engine._build_ml_features) approximates these features
    # from TICK-level data: same column names, same directionality, but different
    # time windows (5 ticks ≠ 5 minutes) and CVD computed tick-by-tick vs
    # candle open/close.
    #
    # Preferred alternative: retrain on tick-aggregated 1-min snapshots from
    # data/banknifty_training_data.parquet (written by ml_logger).  That dataset
    # uses tick-level OBI/CVD that matches inference exactly.
    # ────────────────────────────────────────────────────────────────────────
    import config_hft
    from kiteconnect import KiteConnect
    kite=KiteConnect(api_key=os.environ["KITE_API_KEY"])
    kite.set_access_token(Path("access_token.txt").read_text().strip())
    log.info(f"User: {kite.profile()['user_name']}")

    df=pd.read_parquet("data/bnf_1min_candles.parquet")
    # Strip timezone completely
    df.index=df.index.tz_convert("UTC").tz_localize(None)
    df=df.between_time("09:15","15:30")
    log.info(f"Candles: {len(df)}")

    c,h,l,o,v=df.close,df.high,df.low,df.open,df.volume
    log.info(f"Volume zeros: {(v==0).sum()}, sample: {v.iloc[:3].values}")

    f=pd.DataFrame(index=df.index)
    for n in [1,3,5,10,20]:
        f[f"ret_{n}"]=c.pct_change(n)
    cvd=np.sign(c-o)*v.clip(lower=1)
    f["cvd_5"]=cvd.rolling(5).sum()
    f["cvd_20"]=cvd.rolling(20).sum()
    f["cvd_sl"]=f["cvd_5"].diff(3)
    br=(h-l).replace(0,np.nan)
    obi=((c-l)-(h-c))/br
    f["obi_5"]=obi.rolling(5).mean()
    f["obi_20"]=obi.rolling(20).mean()
    lr=np.log(c/c.shift(1))
    f["vol_10"]=lr.rolling(10).std()
    f["vol_30"]=lr.rolling(30).std()
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    f["atr_14"]=tr.rolling(14).mean()
    std5=c.rolling(5).std().replace(0,np.nan)
    std20=c.rolling(20).std().replace(0,np.nan)
    f["tr5"]=(c-c.rolling(5).mean())/std5
    f["tr20"]=(c-c.rolling(20).mean())/std20
    f["hour"]=df.index.hour
    f["minute"]=df.index.minute
    f["dow"]=df.index.dayofweek
    f["vol_r"]=v.clip(lower=1)/v.clip(lower=1).rolling(20).mean()

    log.info(f"NaN counts:\n{f.isna().sum()}")
    f=f.dropna()
    log.info(f"Features: {f.shape[1]} cols, {len(f)} rows")

    if len(f)==0:
        log.error("Still 0 rows - check NaN counts above")
        return

    # Labels
    fwd=c.reindex(f.index).shift(-5)/c.reindex(f.index)-1
    y=fwd.map(lambda r:1 if r>0.0015 else(-1 if r<-0.0015 else 0)).dropna()
    idx=f.index.intersection(y.index)
    X,y=f.loc[idx],y.loc[idx]
    log.info(f"Label dist: {y.value_counts().to_dict()}")

    try: import xgboost as xgb
    except: log.error("pip3 install xgboost"); return
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import classification_report
    from sklearn.preprocessing import LabelEncoder

    le=LabelEncoder()
    ye=le.fit_transform(y)
    ns=max(2,min(5,len(X)//500))
    tscv=TimeSeriesSplit(n_splits=ns)
    ap,at=[],[]
    log.info(f"Training on {len(X)} samples, {ns} folds...")
    for i,(tr,te) in enumerate(tscv.split(X)):
        m=xgb.XGBClassifier(n_estimators=200,max_depth=4,learning_rate=0.05,
            subsample=0.8,colsample_bytree=0.8,eval_metric="mlogloss",
            random_state=42,n_jobs=-1)
        m.fit(X.iloc[tr],ye[tr],eval_set=[(X.iloc[te],ye[te])],verbose=False)
        ap.extend(m.predict(X.iloc[te]));at.extend(ye[te])
        log.info(f"  Fold {i+1}/{ns} done")
    print(classification_report(at,ap,target_names=["SHORT","CHOP","LONG"]))
    final=xgb.XGBClassifier(n_estimators=200,max_depth=4,learning_rate=0.05,
        subsample=0.8,colsample_bytree=0.8,eval_metric="mlogloss",
        random_state=42,n_jobs=-1)
    final.fit(X,ye,verbose=False)
    imp=pd.Series(final.feature_importances_,index=X.columns)
    log.info(f"Top features:\n{imp.nlargest(8).to_string()}")
    pickle.dump({"model":final,"label_encoder":le,"feature_cols":list(X.columns)},
                open("data/regime_model.pkl","wb"))
    log.info("✅ Model saved → data/regime_model.pkl")
    open("regime_model_predictor.py","w").write('''import pickle,numpy as np
from pathlib import Path
_P=None
def _l():
 global _P
 if _P is None and Path("data/regime_model.pkl").exists():
  _P=pickle.load(open("data/regime_model.pkl","rb"))
 return _P
def predict(f):
 p=_l()
 if p is None:return "CHOP"
 r=p["model"].predict([[f.get(c,0.)for c in p["feature_cols"]]])[0]
 return {1:"LONG",-1:"SHORT",0:"CHOP"}.get(p["label_encoder"].inverse_transform([r])[0],"CHOP")
''')
    log.info("✅ Wrote regime_model_predictor.py — restart bot to activate XGBoost")

if __name__=="__main__":
    main()
