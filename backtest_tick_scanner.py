#!/usr/bin/env python3
"""
backtest_tick_scanner.py  —  Full 12-indicator tick-scanner backtest.
Data: 248 trading days of BNF 1-min futures (Mar 2025 – Mar 2026), 92 684 bars.

TRADE SIMULATION MODEL
  The live bot trades ATM options (-2% SL / +3% TP on option premium).
  We have no options price data — futures-only.
  Delta model: option_price ≈ entry_option + (futures - entry_futures) × DELTA

  With OPTION_PREMIUM_PCT=0.005 (0.5%, ≈ ₹275 ATM near-expiry) and DELTA=0.5:
    SL_pts = option_entry × SL_PCT / DELTA  =  entry × 0.005 × 0.02 / 0.5  ≈ 11 pts
    TP_pts = option_entry × TP_PCT / DELTA  =  entry × 0.005 × 0.03 / 0.5  ≈ 16.5 pts

  Intra-bar priority (no tick data): if bar range > SL+TP, bar direction decides
  which level was hit first (bullish bar → TP first for LONG, SL first for SHORT).

P&L is recorded as option % (what the bot actually sees):
  TP  →  +3% on option
  SL  →  -2% on option
  Trail or EOD  →  (futures_exit - entry) × DELTA / option_entry
"""

import sys, os, math
sys.path.insert(0, os.path.dirname(__file__))

from collections import deque
from datetime import time as dtime
from typing import Optional

import numpy as np
import pandas as pd

from signal_filters import (
    spread_filter, premium_filter, regime_agreement_filter,
    vwap_filter, consecutive_loss_filter, technical_score_filter,
    volatility_gate, obi_quality_filter, spike_filter, cvd_confirmation_filter,
    FilterState,
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
SL_PCT           = 0.02
TP_PCT           = 0.03
TRAIL_ACTIVATE   = 0.03
TRAIL_LOCK       = 0.01

# Option model:  entry_option = entry_futures × OPTION_PREMIUM_PCT
# Futures SL/TP: SL_pts = entry_option × SL_PCT / OPTION_DELTA
OPTION_PREMIUM_PCT = 0.005   # ≈ 0.5% of spot → ₹275 ATM near-expiry
OPTION_DELTA       = 0.50

OBI_THRESH         = 0.08
OBI_ACCEL_WINDOW   = 3
OBI_EMA_ALPHA      = 0.30
CVD_SLOPE_WIN      = 20
WARMUP_BARS        = 100

OPTION_SPREAD_PTS  = 5.0
OPTION_MIN_PREM    = 5.0
OPTION_MAX_PREM    = 2000.0

LIQUID_WINDOWS = [
    (dtime(9, 30),  dtime(11, 59, 59)),
    (dtime(12, 0),  dtime(14, 40)),
]


def futures_sl_tp_pts(entry_price: float, direction: str):
    """Return (sl_price, tp_price, trail_activate_pts, trail_lock_pts) in futures terms."""
    opt   = entry_price * OPTION_PREMIUM_PCT
    sl_p  = opt * SL_PCT     / OPTION_DELTA
    tp_p  = opt * TP_PCT     / OPTION_DELTA
    tra_p = opt * TRAIL_ACTIVATE / OPTION_DELTA
    trl_p = opt * TRAIL_LOCK / OPTION_DELTA
    if direction == "LONG":
        return entry_price - sl_p, entry_price + tp_p, tra_p, trl_p
    else:
        return entry_price + sl_p, entry_price - tp_p, tra_p, trl_p


def option_pnl_pct(entry_price: float, exit_price: float, direction: str) -> float:
    opt_entry = entry_price * OPTION_PREMIUM_PCT
    if direction == "LONG":
        return (exit_price - entry_price) * OPTION_DELTA / opt_entry
    else:
        return (entry_price - exit_price) * OPTION_DELTA / opt_entry


# ─────────────────────────────────────────────────────────────────────────────
# INDICATOR HELPERS
# ─────────────────────────────────────────────────────────────────────────────

class EMA:
    def __init__(self, n):
        self._n=n; self._a=2./(n+1); self._v=None; self._buf=[]
    def update(self, x):
        if self._v is None:
            self._buf.append(x)
            if len(self._buf)>=self._n: self._v=sum(self._buf)/self._n; self._buf=[]
        else: self._v=x*self._a+self._v*(1-self._a)
        return self._v
    @property
    def value(self): return self._v
    @property
    def ready(self): return self._v is not None


class WilderRSI:
    def __init__(self, n=14):
        self._n=n; self._ag=self._al=None; self._prev=None
        self._cnt=0; self._ig=[]; self._il=[]; self._rsi=50.
    def update(self, p):
        if self._prev is None: self._prev=p; return 50.
        d=p-self._prev; self._prev=p; g=max(d,0.); l=max(-d,0.); self._cnt+=1
        if self._cnt<=self._n:
            self._ig.append(g); self._il.append(l)
            if self._cnt==self._n:
                self._ag=sum(self._ig)/self._n; self._al=sum(self._il)/self._n
                self._rsi=self._calc()
        else:
            self._ag=(self._ag*(self._n-1)+g)/self._n
            self._al=(self._al*(self._n-1)+l)/self._n
            self._rsi=self._calc()
        return self._rsi
    def _calc(self): return 100. if self._al==0 else 100.-100./(1.+self._ag/self._al)
    @property
    def value(self): return self._rsi
    @property
    def ready(self): return self._cnt>=self._n


class MACDind:
    def __init__(self):
        self._f=EMA(12); self._s=EMA(26); self._sig=EMA(9); self._h=0.; self._ph=0.
    def update(self, p):
        f=self._f.update(p); s=self._s.update(p)
        if f is None or s is None: return
        ml=f-s; sl=self._sig.update(ml)
        if sl is None: return
        self._ph=self._h; self._h=ml-sl
    @property
    def histogram(self): return self._h
    @property
    def prev_histogram(self): return self._ph
    @property
    def ready(self): return self._s.ready and self._sig.ready


class BB:
    def __init__(self, n=20):
        self._n=n; self._buf=deque(maxlen=n); self._pct=0.5
    def update(self, p):
        self._buf.append(p)
        if len(self._buf)<self._n: return 0.5
        arr=np.array(self._buf); mid=arr.mean(); std=arr.std(ddof=0)
        rng=(mid+2*std)-(mid-2*std)+1e-9
        self._pct=(p-(mid-2*std))/rng; return self._pct
    @property
    def ready(self): return len(self._buf)>=self._n
    @property
    def pct(self): return self._pct


class OBISmooth:
    def __init__(self, a=OBI_EMA_ALPHA):
        self._a=a; self._v=None
    def update(self, x):
        self._v=x if self._v is None else self._a*x+(1-self._a)*self._v
        return self._v or 0.
    @property
    def value(self): return self._v or 0.


class VWAP:
    def __init__(self): self._pv=0.; self._v=0.
    def reset(self): self._pv=0.; self._v=0.
    def update(self, p, v):
        if p>0 and v>0: self._pv+=p*v; self._v+=v
    @property
    def value(self): return self._pv/self._v if self._v>0 else 0.


class FifteenMinRegime:
    BAR_MIN=15
    def __init__(self): self._bars=[]; self._cur=None; self._bs=None; self._regime="CHOP"
    def update(self, p, mday):
        if self._cur is None: self._cur={"o":p,"h":p,"l":p,"c":p}; self._bs=mday; return self._regime
        if mday-self._bs>=self.BAR_MIN:
            self._cur["c"]=p; self._bars.append(self._cur)
            if len(self._bars)>10: self._bars.pop(0)
            self._cur={"o":p,"h":p,"l":p,"c":p}; self._bs=mday; self._regime=self._classify()
        else:
            self._cur["h"]=max(self._cur["h"],p); self._cur["l"]=min(self._cur["l"],p); self._cur["c"]=p
        return self._regime
    def _classify(self):
        if len(self._bars)<3: return "CHOP"
        b=self._bars[-3:]
        if b[1]["h"]>b[0]["h"] and b[2]["h"]>b[1]["h"] and b[1]["l"]>b[0]["l"] and b[2]["l"]>b[1]["l"]: return "LONG"
        if b[1]["h"]<b[0]["h"] and b[2]["h"]<b[1]["h"] and b[1]["l"]<b[0]["l"] and b[2]["l"]<b[1]["l"]: return "SHORT"
        return "CHOP"


# ─────────────────────────────────────────────────────────────────────────────
# PIVOT LOADER
# ─────────────────────────────────────────────────────────────────────────────

def load_daily_pivots(df: pd.DataFrame) -> dict:
    daily = df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"}).dropna()
    pivots = {}
    dates  = [d.date() for d in daily.index]
    for i in range(len(daily)-1):
        H=daily.iloc[i]["high"]; L=daily.iloc[i]["low"]; C=daily.iloc[i]["close"]
        P=(H+L+C)/3.
        pivots[dates[i+1]]={"P":P,"R1":2*P-L,"R2":P+(H-L),"S1":2*P-H,"S2":P-(H-L)}
    return pivots


def pivot_score(price, piv):
    if piv is None: return 0
    if price>piv["P"]+15: return 1
    if price<piv["P"]-15: return -1
    return 0


# ─────────────────────────────────────────────────────────────────────────────
# CANDLESTICK
# ─────────────────────────────────────────────────────────────────────────────

def candle_score(bars):
    if len(bars)<2: return 0,0
    p,c=bars[-2],bars[-1]
    pO,pH,pL,pC=p["o"],p["h"],p["l"],p["c"]
    cO,cH,cL,cC=c["o"],c["h"],c["l"],c["c"]
    pB=abs(pC-pO); cB=abs(cC-cO); cR=cH-cL
    eng=0
    if cR>0.5 and pB>0:
        if pC<pO and cC>cO and cO<=pC and cC>=pO and cB>=pB*0.9: eng=1
        elif pC>pO and cC<cO and cO>=pC and cC<=pO and cB>=pB*0.9: eng=-1
    hm=0
    if cR>0.5 and cB>0:
        lo=min(cO,cC)-cL; up=cH-max(cO,cC)
        if   lo>=2.*cB and up<=0.3*cB:  hm=1
        elif up>=2.*cB and lo<=0.3*cB:  hm=-1
        elif (cR-cB)/cR<0.05:            hm=1 if cC>cO else -1
    return eng,hm


# ─────────────────────────────────────────────────────────────────────────────
# CVD SLOPE
# ─────────────────────────────────────────────────────────────────────────────

def cvd_slope(cvd_series, w=CVD_SLOPE_WIN):
    if len(cvd_series)<w: return 0.
    y=list(cvd_series)[-w:]; n=w
    sx=n*(n-1)/2; sx2=n*(n-1)*(2*n-1)/6
    sy=sum(y); sxy=sum(i*v for i,v in enumerate(y))
    d=n*sx2-sx*sx
    return (n*sxy-sx*sy)/d if d else 0.


# ─────────────────────────────────────────────────────────────────────────────
# TECH SCORE (12 indicators → call_score / put_score 0–100)
# ─────────────────────────────────────────────────────────────────────────────

def compute_tech(price, e9, e21, e50,
                 rsi_v, rsi_rdy, macd_h, macd_rdy, bb_pct, bb_rdy,
                 vwap_v, vol_ma, bar_vol, bar_bull, bars,
                 orb_h, orb_l, orb_formed, piv, obi_s, ema15_v):
    t=0

    # 1. EMA stack
    if e9 and e21 and e50:
        if e9>e21>e50: t+=1
        elif e9<e21<e50: t-=1
        elif e9>e21 and price>e50: t+=1
        elif e9<e21 and price<e50: t-=1

    # 2. RSI
    if rsi_rdy:
        if rsi_v>55: t+=1
        elif rsi_v<45: t-=1

    # 3. MACD
    if macd_rdy:
        if macd_h>0: t+=1
        elif macd_h<0: t-=1

    # 4. BB %B
    if bb_rdy:
        if bb_pct>0.55: t+=1
        elif bb_pct<0.45: t-=1

    # 5. VWAP
    if vwap_v>0:
        vd=(price-vwap_v)/vwap_v*100.
        if vd>0.10: t+=1
        elif vd<-0.10: t-=1

    # 6. Volume ratio
    if len(vol_ma)>=5:
        avg=float(np.mean(list(vol_ma)[:-1])) if len(vol_ma)>1 else 1.
        if avg>0:
            r=bar_vol/avg
            if r>1.4: t+=(1 if bar_bull else -1)

    # 7 & 8. Candlestick
    eng,hm=candle_score(bars)
    t+=eng+hm

    # 9. ORB
    if orb_formed and orb_h and orb_l:
        if price>orb_h: t+=1
        elif price<orb_l: t-=1

    # 10. Pivot
    t+=pivot_score(price, piv)

    # 11. OBI
    if abs(obi_s)>0.05: t+=(1 if obi_s>0 else -1)

    # 12. 15-min MTF
    if ema15_v and price>0:
        gp=(price-ema15_v)/ema15_v*100.
        if gp>0.05: t+=1
        elif gp<-0.05: t-=1

    cs=round((t+12)/24*100)
    return cs, 100-cs


# ─────────────────────────────────────────────────────────────────────────────
# FILTER CHAIN (no cooldown — OBI-reset handles re-entry guard)
# ─────────────────────────────────────────────────────────────────────────────

def run_filters(direction, regime,
                obi_raw, obi_s, obi_series, ltq_series, price_series,
                cvd_slp, spread, premium, vwap_val, call_sc, put_sc,
                fstate, bar_time):
    if not any(s<=bar_time<=e for s,e in LIQUID_WINDOWS):
        return False, "outside_liquid_window"
    for chk in [
        spread_filter(spread, premium),
        premium_filter(premium),
        regime_agreement_filter(direction, regime),
        vwap_filter(premium, vwap_val, direction),
        # consecutive_loss_filter omitted — it's an operator-reset safety switch,
        # not a signal quality gate; permanently blocks after 5 losses with no human reset
        technical_score_filter(call_sc, put_sc, direction),
        volatility_gate(price_series),
        obi_quality_filter(obi_raw, obi_s, obi_series, direction),
        spike_filter(obi_series, ltq_series, direction),
        cvd_confirmation_filter(cvd_slp, direction),
    ]:
        if not chk: return False, chk.reason
    return True, "all_filters_passed"


# ─────────────────────────────────────────────────────────────────────────────
# BACKTEST
# ─────────────────────────────────────────────────────────────────────────────

def run_backtest(df: pd.DataFrame):
    trades = []; reject_counts = {}; current_day = None

    # Indicators (persist across days)
    ema9=EMA(9); ema21=EMA(21); ema50=EMA(50)
    rsi=WilderRSI(14); macd=MACDind(); bb_ind=BB(20)
    ema15=EMA(21)   # 15-min MTF
    obi_sm=OBISmooth()
    regime_ch=FifteenMinRegime()
    vwap_fut=VWAP(); opt_vwap=VWAP()
    fstate=FilterState()

    # Rolling deques
    obi_series=deque(maxlen=1000); ltq_series=deque(maxlen=1000)
    price_series=deque(maxlen=1000); cvd_series=deque(maxlen=1000)
    vol_ma=deque(maxlen=20); bars_hist=deque(maxlen=3)
    obi_hist=deque(maxlen=OBI_ACCEL_WINDOW+1)

    # 15-min bar builder
    b15_start=None; b15_h=b15_l=b15_c=None; b15_v=0

    # ORB
    orb_h=orb_l=None; orb_formed=False

    # CVD / pivots
    cvd_running=0.; daily_pivots=load_daily_pivots(df)

    # OBI rearm
    obi_reset_long=True; obi_reset_short=True

    # Position
    in_trade=False; entry_price=sl_price=tp_price=high_water=0.
    trail_active=False; trail_activate_pts=trail_lock_pts=0.
    entry_idx=0; entry_dir=""; bar_count=0

    rows=list(df.itertuples())

    for idx, row in enumerate(rows):
        bar_ts=row.Index; o,h,l,c=float(row.open),float(row.high),float(row.low),float(row.close)
        bar_time=bar_ts.time(); bar_date=bar_ts.date()
        mday=bar_ts.hour*60+bar_ts.minute

        # ── Day reset ──────────────────────────────────────────────────────
        if bar_date != current_day:
            current_day=bar_date
            vwap_fut.reset(); opt_vwap.reset()
            cvd_running=0.; orb_h=orb_l=None; orb_formed=False
            b15_start=None; b15_h=b15_l=b15_c=None; b15_v=0
            if in_trade:
                pnl=option_pnl_pct(entry_price, o, entry_dir)
                trades.append(dict(entry=entry_price,exit=o,pnl_pct=pnl,won=pnl>0,
                    exit_type="eod",direction=entry_dir,entry_bar=entry_idx,exit_bar=idx,
                    hold_bars=idx-entry_idx,date=str(bar_date)))
                fstate.on_trade_closed(pnl>0)
                if entry_dir=="LONG": obi_reset_long=False
                else: obi_reset_short=False
                in_trade=False

        # ── Synthetic volume ───────────────────────────────────────────────
        sv=max(int((h-l)/c*1e7),1); bar_bull=(c>=o)

        # ── Indicators ────────────────────────────────────────────────────
        vwap_fut.update(c,sv)
        e9v=ema9.update(c); e21v=ema21.update(c); e50v=ema50.update(c)
        rsi_v=rsi.update(c); macd.update(c)
        bb_pct=bb_ind.update(c)
        vol_ma.append(sv)
        bars_hist.append({"o":o,"h":h,"l":l,"c":c,"v":sv})

        # ORB
        if dtime(9,15)<=bar_time<=dtime(9,45):
            orb_h=max(orb_h,h) if orb_h else h; orb_l=min(orb_l,l) if orb_l else l
        elif bar_time>dtime(9,45) and not orb_formed and orb_h is not None:
            orb_formed=True

        # 15-min bar
        if b15_start is None:
            b15_start=mday; b15_h=h; b15_l=l; b15_c=c; b15_v=sv
        elif mday-b15_start>=15:
            ema15.update(b15_c)
            b15_start=mday; b15_h=h; b15_l=l; b15_c=c; b15_v=sv
        else:
            b15_h=max(b15_h,h); b15_l=min(b15_l,l); b15_c=c; b15_v+=sv

        regime=regime_ch.update(c,mday)

        # OBI proxy
        br=h-l; obi_raw=((c-l)/br*2-1) if br>0 else 0.
        obi_s=obi_sm.update(obi_raw)
        obi_series.append(obi_raw)

        # CVD
        cvd_running+=sv*(1 if c>=o else -1)
        cvd_series.append(cvd_running)
        ltq_series.append(sv//10 or 1)

        # Option premium + VWAP
        premium=max(OPTION_MIN_PREM,min(OPTION_MAX_PREM,round(c*OPTION_PREMIUM_PCT,1)))
        price_series.append(premium)
        opt_vwap.update(premium,sv)

        piv=daily_pivots.get(bar_date)

        # ── Monitor open position ──────────────────────────────────────────
        if in_trade:
            if entry_dir=="LONG":
                # Update trailing high-water
                if h>high_water: high_water=h
                if trail_active and high_water>entry_price+trail_activate_pts:
                    new_sl=high_water-trail_lock_pts
                    if new_sl>sl_price: sl_price=new_sl
                # Activate trail once price reaches TP level
                if h>=entry_price+trail_activate_pts: trail_active=True

                # SL / TP check (intra-bar priority using bar direction)
                sl_hit = l<=sl_price
                tp_hit = h>=tp_price and not trail_active
                if sl_hit and tp_hit:
                    # Both within bar range — bar direction determines which hit first
                    if bar_bull: tp_hit=True; sl_hit=False   # up move first → TP
                    else:        sl_hit=True; tp_hit=False
                if sl_hit:
                    exit_p=sl_price
                    pnl=option_pnl_pct(entry_price,exit_p,entry_dir)
                    won=pnl>0  # trail SL can be profitable; plain SL is always -SL_PCT
                    trades.append(dict(entry=entry_price,exit=exit_p,pnl_pct=pnl,won=won,
                        exit_type="trail_sl" if trail_active else "sl",direction=entry_dir,
                        entry_bar=entry_idx,exit_bar=idx,hold_bars=idx-entry_idx,date=str(bar_date)))
                    fstate.on_trade_closed(won)
                    if entry_dir=="LONG": obi_reset_long=False
                    else: obi_reset_short=False
                    in_trade=False
                elif tp_hit:
                    trades.append(dict(entry=entry_price,exit=tp_price,pnl_pct=TP_PCT,won=True,
                        exit_type="tp",direction=entry_dir,entry_bar=entry_idx,exit_bar=idx,
                        hold_bars=idx-entry_idx,date=str(bar_date)))
                    fstate.on_trade_closed(True)
                    if entry_dir=="LONG": obi_reset_long=False
                    else: obi_reset_short=False
                    in_trade=False

            else:  # SHORT
                if l<high_water: high_water=l
                if trail_active and high_water<entry_price-trail_activate_pts:
                    new_sl=high_water+trail_lock_pts
                    if new_sl<sl_price: sl_price=new_sl
                if l<=entry_price-trail_activate_pts: trail_active=True

                sl_hit=h>=sl_price
                tp_hit=l<=tp_price and not trail_active
                if sl_hit and tp_hit:
                    if bar_bull: sl_hit=True; tp_hit=False
                    else:        tp_hit=True; sl_hit=False
                if sl_hit:
                    exit_p=sl_price
                    pnl=option_pnl_pct(entry_price,exit_p,entry_dir)
                    won=pnl>0
                    trades.append(dict(entry=entry_price,exit=exit_p,pnl_pct=pnl,won=won,
                        exit_type="trail_sl" if trail_active else "sl",direction=entry_dir,
                        entry_bar=entry_idx,exit_bar=idx,hold_bars=idx-entry_idx,date=str(bar_date)))
                    fstate.on_trade_closed(won)
                    if entry_dir=="LONG": obi_reset_long=False
                    else: obi_reset_short=False
                    in_trade=False
                elif tp_hit:
                    trades.append(dict(entry=entry_price,exit=tp_price,pnl_pct=TP_PCT,won=True,
                        exit_type="tp",direction=entry_dir,entry_bar=entry_idx,exit_bar=idx,
                        hold_bars=idx-entry_idx,date=str(bar_date)))
                    fstate.on_trade_closed(True)
                    if entry_dir=="LONG": obi_reset_long=False
                    else: obi_reset_short=False
                    in_trade=False

            bar_count+=1; continue

        # ── OBI rearm tracking ─────────────────────────────────────────────
        # Rearm: unconditional zero-crossing, independent of which direction was last traded
        if not obi_reset_long  and obi_s<=0: obi_reset_long=True
        if not obi_reset_short and obi_s>=0: obi_reset_short=True

        # ── OBI acceleration ───────────────────────────────────────────────
        obi_hist.append(obi_s)
        bar_count+=1
        if bar_count<WARMUP_BARS or len(obi_hist)<OBI_ACCEL_WINDOW: continue

        vals=list(obi_hist)[-OBI_ACCEL_WINDOW:]
        direction=None
        if all(vals[k]>vals[k-1] for k in range(1,OBI_ACCEL_WINDOW)):
            if vals[-1]>OBI_THRESH: direction="LONG"
        elif all(vals[k]<vals[k-1] for k in range(1,OBI_ACCEL_WINDOW)):
            if vals[-1]<-OBI_THRESH: direction="SHORT"
        if direction is None: continue

        if direction=="LONG"  and not obi_reset_long:  continue
        if direction=="SHORT" and not obi_reset_short: continue

        # ── Tech score ─────────────────────────────────────────────────────
        call_sc,put_sc=compute_tech(
            c,e9v,e21v,e50v,rsi_v,rsi.ready,
            macd.histogram,macd.ready,bb_pct,bb_ind.ready,
            vwap_fut.value,vol_ma,sv,bar_bull,list(bars_hist),
            orb_h,orb_l,orb_formed,piv,obi_s,ema15.value)

        cvd_slp=cvd_slope(cvd_series)

        # ── Filter chain ───────────────────────────────────────────────────
        passed,reason=run_filters(
            direction,regime,obi_raw,obi_s,obi_series,ltq_series,price_series,
            cvd_slp,OPTION_SPREAD_PTS,premium,opt_vwap.value,
            call_sc,put_sc,fstate,bar_time)

        if not passed:
            reject_counts[reason]=reject_counts.get(reason,0)+1; continue

        # ── Enter ──────────────────────────────────────────────────────────
        entry_price=c
        sl_price,tp_price,trail_activate_pts,trail_lock_pts=futures_sl_tp_pts(c,direction)
        high_water=c; trail_active=False
        entry_idx=idx; entry_dir=direction; in_trade=True
        last_dir=direction
        if direction=="LONG": obi_reset_long=False
        else:                 obi_reset_short=False

    return pd.DataFrame(trades),reject_counts


# ─────────────────────────────────────────────────────────────────────────────
# STATS
# ─────────────────────────────────────────────────────────────────────────────

def print_stats(df: pd.DataFrame, reject_counts: dict, trading_days=248):
    total_sigs=sum(reject_counts.values())+(len(df) if not df.empty else 0)
    print(f"\nTotal signals evaluated: {total_sigs:,}  (option SL≈{OPTION_PREMIUM_PCT*SL_PCT/OPTION_DELTA*100:.3f}% futures, TP≈{OPTION_PREMIUM_PCT*TP_PCT/OPTION_DELTA*100:.3f}%)")
    if df.empty:
        print("⚠️  NO TRADES GENERATED")
        print(f"\nTop rejections:")
        for r,n in sorted(reject_counts.items(),key=lambda x:-x[1])[:15]:
            print(f"  {n:>8,}  {r}")
        return

    n=len(df); wins=df[df.won]["pnl_pct"]; losses=df[~df.won]["pnl_pct"]
    wr=df.won.mean()*100; avg_w=wins.mean()*100 if len(wins) else 0
    avg_l=losses.mean()*100 if len(losses) else 0
    tot=df.pnl_pct.sum()*100
    pf=abs(wins.sum()/losses.sum()) if losses.sum()!=0 else float("inf")
    std=df.pnl_pct.std()
    sharpe=df.pnl_pct.mean()/std*math.sqrt(252) if std>0 else 0
    cum=(1+df.pnl_pct).cumprod()
    mdd=((cum-cum.cummax())/cum.cummax()).min()*100
    kelly=wr/100-(1-wr/100)/(avg_w/abs(avg_l)) if avg_l!=0 else 0

    print(f"""
╔══════════════════════════════════════════════════════════╗
║  TICK-SCANNER BACKTEST  |  Mar 2025 – Mar 2026           ║
║  {trading_days} trading days  |  92,684 bars                      ║
╠══════════════════════════════════════════════════════════╣
║  Total trades       : {n:>6}  ({n/trading_days:.1f}/day)                 ║
║  Win rate           : {wr:>6.1f}%                            ║
║  Avg win (option %) : {avg_w:>+6.2f}%                            ║
║  Avg loss (option %): {avg_l:>+6.2f}%                            ║
║  Total return       : {tot:>+7.2f}%  (option-level)            ║
║  Profit factor      : {pf:>6.2f}                             ║
║  Sharpe (ann)       : {sharpe:>6.2f}                             ║
║  Max drawdown       : {mdd:>+6.2f}%                            ║
║  Kelly fraction     : {kelly:>+6.2f}                             ║
╚══════════════════════════════════════════════════════════╝""")

    print("\nExit type breakdown:")
    print(df.exit_type.value_counts().to_string())

    print("\nDirection:")
    for d,g in df.groupby("direction"):
        print(f"  {d}: {len(g)} trades | WR {g.won.mean()*100:.1f}% | Total {g.pnl_pct.sum()*100:+.2f}%")

    print("\nMonthly (trades | WR | return):")
    df["month"]=pd.to_datetime(df["date"]).dt.to_period("M")
    for m,g in df.groupby("month"):
        print(f"  {m}: {len(g):3d} trades | {g.won.mean()*100:5.1f}% WR | {g.pnl_pct.sum()*100:+6.2f}%")

    print(f"\nFilter rejections (of {sum(reject_counts.values()):,} filtered):")
    for r,cnt in sorted(reject_counts.items(),key=lambda x:-x[1])[:12]:
        print(f"  {cnt:>8,}  {r}")

    print(f"\nHold (bars): avg={df.hold_bars.mean():.1f}  med={df.hold_bars.median():.0f}  max={df.hold_bars.max()}")
    pcts=[1,10,25,50,75,90,99]
    q=np.percentile(df.pnl_pct*100,pcts)
    print("\nP&L percentiles (option %):")
    for p,v in zip(pcts,q): print(f"  P{p:>2}: {v:+.3f}%")


# ─────────────────────────────────────────────────────────────────────────────
if __name__=="__main__":
    import time as _t
    print("Loading BNF 1-min data (248 days: Mar 2025 – Mar 2026)…")
    df=pd.read_parquet("data/bnf_1min_candles.parquet")
    print(f"  {len(df):,} bars  |  {df.index.min()} → {df.index.max()}")
    print(f"  Option model: premium = {OPTION_PREMIUM_PCT*100:.1f}% of futures  |  delta = {OPTION_DELTA}")
    print(f"  SL ≈ {55000*OPTION_PREMIUM_PCT*SL_PCT/OPTION_DELTA:.0f} pts  |  TP ≈ {55000*OPTION_PREMIUM_PCT*TP_PCT/OPTION_DELTA:.0f} pts  (at BNF 55000)")
    t0=_t.perf_counter()
    trades_df,reject_counts=run_backtest(df)
    print(f"  Done in {_t.perf_counter()-t0:.1f}s\n")
    print_stats(trades_df,reject_counts)
    if not trades_df.empty:
        trades_df.to_parquet("data/backtest_tick_scanner.parquet",index=False)
        print("\nSaved → data/backtest_tick_scanner.parquet")
