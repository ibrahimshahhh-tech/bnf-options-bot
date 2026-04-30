#!/usr/bin/env python3
"""Full live simulation — every system active, 5 trading days."""
import numpy as np, pandas as pd, time, sys, json
from collections import deque, defaultdict
from datetime import timezone, timedelta
from brain import get_brain
from self_learner import get_learner
from rl_learner import get_rl_learner
from market_awareness import GreeksEstimator, CorrelationTracker, SessionPatterns, AdaptiveFilters

brain=get_brain(); learner=get_learner(); rl=get_rl_learner()
greeks=GreeksEstimator(); corr=CorrelationTracker(); adaptive=AdaptiveFilters()

df=pd.read_parquet('data/bnf_1min_candles.parquet')
if isinstance(df.index,pd.DatetimeIndex): df=df.reset_index().rename(columns={'index':'date'})
sim=df.tail(1900).reset_index(drop=True)
sim['nifty']=sim['close']/2.25+np.random.normal(0,5,len(sim))

prices=deque(maxlen=1000); obi_s=deque(maxlen=1000); cvd_s=deque(maxlen=1000); ltq_s=deque(maxlen=1000)
cvd_r=0.0; pp=0.0; pos=None; trades=[]; dp=0.0; dt_=0; cday=None
blk={'brain':0,'learner':0,'rl':0,'session':0,'filter':0,'total':0}
ltb=-999; LOT=30; BROK=40

print(f'LIVE SIM: {len(sim)} bars | All systems active')
print('='*70); sys.stdout.flush()

for i in range(100,len(sim)-1):
    r=sim.iloc[i]; p=float(r['close']); o=float(r['open']); h=float(r['high']); l=float(r['low'])
    ts=pd.Timestamp(r['date']); day=ts.date(); hr=ts.hour; mn=ts.minute; mod=hr*60+mn
    if day!=cday:
        if cday and dt_>0:
            w=sum(1 for t in trades[-dt_:] if t['won'])
            print(f'  📅 {cday}: {dt_} trades | WR={w/dt_*100:.0f}% | ₹{dp:+,.0f}')
            sys.stdout.flush()
        cday=day; dp=0; dt_=0
    if mod<556 or mod>880: continue
    prices.append(p); ltq_s.append(max(1,int(abs(p-pp)*100+np.random.randint(50,300))))
    cd=1 if p>o else -1; br=abs(p-o)/max(h-l,0.01)
    obi=cd*br*0.3+np.random.normal(0,0.05); obi=np.clip(obi,-1,1); obi_s.append(obi)
    if pp>0:
        if p>pp: cvd_r+=ltq_s[-1]
        else: cvd_r-=ltq_s[-1]
    cvd_s.append(cvd_r); pp=p
    op=max(50,400-abs(p-round(p/100)*100)*0.5+np.random.normal(0,3))
    greeks.update(op,p); corr.update(p,float(r['nifty']))

    if pos:
        pos['bars']+=1
        if p>pos['hw']: pos['hw']=p
        g=p-pos['e']; gp=g/pos['e']; hwg=pos['hw']-pos['e']
        adj=learner.get_exit_adjustments()
        stp=adj.get('scalp_tp_pct',0.015); ta=adj.get('trail_activate_pct',0.01)
        tl=adj.get('trail_lock_pct',0.007); dm=adj.get('dead_trade_min',5)
        if greeks.theta_per_min<-0.5: dm=min(dm,3)
        ex=None
        if p<=pos['sl']: ex='SL'
        elif gp>=stp: ex='SCALP_TP'
        elif hwg>=pos['e']*ta:
            tr=pos['hw']-pos['e']*tl
            if tr>pos['sl']: pos['sl']=tr
            if p<=tr: ex='TRAIL_SL'
        elif g>0 and len(obi_s)>=10:
            om=float(np.mean(list(obi_s)[-5:])); cs=0
            if len(cvd_s)>=10: y=list(cvd_s)[-10:]; cs=(y[-1]-y[0])/10
            il=pos['d']=='LONG'
            fa=(il and om<-0.08 and cs<-1.5)or(not il and om>0.08 and cs>1.5)
            if fa: pos['fw']=pos.get('fw',0)+1
            if pos.get('fw',0)>=adj.get('flow_warn_threshold',3): ex='FLOW_EXIT'
        if not ex and pos['bars']>=dm and g<=0: ex='DEAD_TRADE'
        if not ex and pos['bars']>=15: ex='MAX_HOLD'
        if not ex and mod>=910: ex='EOD'
        if ex:
            pnl=g*LOT-BROK; won=pnl>0
            tr_={'direction':pos['d'],'pnl':round(pnl,1),'won':won,'exit_reason':ex,
                'hold_bars':pos['bars'],'regime':pos['r'],'brain_confidence':pos['bc'],
                'entry_time':f'{hr}:{mn:02d}','vix':20,'hour':hr}
            trades.append(tr_); dp+=pnl; dt_+=1; ltb=i
            learner.on_trade_closed(tr_); rl.record_trade(tr_)
            adaptive.record_entry(obi=float(np.mean(list(obi_s)[-10:])),cvd=float(cvd_r),tech_score=50,momentum=0,won=won,pnl=pnl)
            ic='✅' if won else '❌'
            if len(trades)<=15 or len(trades)%20==0:
                ph=SessionPatterns.get_session_phase(hr,mn)
                print(f'  {ic} #{len(trades):>3} {pos["d"]:5s} ₹{pnl:+7,.0f} {ex:10s} {pos["bars"]}b δ={greeks.delta:.2f} {ph}')
                sys.stdout.flush()
            pos=None

    if not pos and i-ltb>=3 and dt_<50 and mod<880 and len(prices)>=30:
        om=float(np.mean(list(obi_s)[-20:])) if len(obi_s)>=20 else 0
        cs=0
        if len(cvd_s)>=20: y=list(cvd_s)[-20:]; cs=(y[-1]-y[0])/20
        d=None
        if om>0.06 and cs>0.3: d='LONG'
        elif om<-0.06 and cs<-0.3: d='SHORT'
        if not d: continue
        blk['total']+=1
        if len(prices)>=60:
            p60=list(prices)[-60:]; ch=[p60[j:j+15] for j in range(0,60,15)]
            hi=[max(c) for c in ch]; lo=[min(c) for c in ch]
            hh=all(hi[j]>hi[j-1] for j in range(1,len(hi))); ll=all(lo[j]<lo[j-1] for j in range(1,len(lo)))
            reg='LONG' if hh else ('SHORT' if ll else 'CHOP')
        else: reg='CHOP'
        sq=SessionPatterns.get_session_quality(hr)
        if sq<0.35: blk['session']+=1; continue
        if d=='SHORT' and reg=='CHOP': blk['filter']+=1; continue
        f={ff:0.0 for ff in brain._features}
        pl=list(prices)
        if len(pl)>=2: f['ret_1']=(pl[-1]-pl[-2])/pl[-2]
        if len(pl)>=6: f['ret_5']=(pl[-1]-pl[-6])/pl[-6]
        f['atr_pct']=(max(pl[-14:])-min(pl[-14:]))/p if len(pl)>=14 else 0.01
        f['vol_20']=float(np.std(np.diff(pl[-20:])/np.array(pl[-20:])[:-1])) if len(pl)>=20 else 0.01
        f['body_ratio']=br; f['candle_score']=1 if d=='LONG' else -1; f['day_of_week']=ts.dayofweek
        bd,bc=brain.score(f)
        ba=(bd==1 and d=='LONG')or(bd==-1 and d=='SHORT')
        if not ba and bc>0.55: blk['brain']+=1; continue
        so,sr=learner.should_trade(d,reg,20.0,hr,bc)
        if not so: blk['learner']+=1; continue
        if rl.is_loaded():
            ro,rc=rl.should_trade({'brain_confidence':bc,'direction':d,'regime':reg,'vix':20,'hour':hr,
                'tech_score':50,'obi':om,'cvd_slope':cs,'atr_pct':f.get('atr_pct',0.01),
                'vol_20':f.get('vol_20',0.01),'recent_wr':0.5,'recent_pnl':dp,'streak':learner._state['streak']['current']})
            if not ro: blk['rl']+=1; continue
        pos={'e':p,'d':d,'sl':p*(1-0.04),'hw':p,'bars':0,'bc':bc,'r':reg,'fw':0}

if pos:
    pnl=(float(sim.iloc[-1]['close'])-pos['e'])*LOT-BROK
    trades.append({'direction':pos['d'],'pnl':round(pnl,1),'won':pnl>0,'exit_reason':'FORCE','hold_bars':pos['bars'],'regime':pos['r'],'brain_confidence':pos['bc'],'entry_time':'15:00','vix':20,'hour':15})
if dt_>0:
    w=sum(1 for t in trades[-dt_:] if t['won'])
    print(f'  📅 {cday}: {dt_} trades | WR={w/dt_*100:.0f}% | ₹{dp:+,.0f}')

n=len(trades); w=sum(1 for t in trades if t['won']); tp=sum(t['pnl'] for t in trades)
aw=np.mean([t['pnl'] for t in trades if t['won']]) if w else 0
al=np.mean([t['pnl'] for t in trades if not t['won']]) if n-w>0 else 0
ex=defaultdict(lambda:{'n':0,'w':0,'p':0})
for t in trades: r=t['exit_reason']; ex[r]['n']+=1; ex[r]['w']+=int(t['won']); ex[r]['p']+=t['pnl']

print(); print('='*70)
print('FULL SIMULATION — ALL SYSTEMS')
print('='*70)
print(f'  ₹25,000 → ₹{25000+tp:,.0f} ({tp:+,.0f} | {tp/250:.1f}%)')
print(f'  {n} trades | WR={w/n*100:.1f}%' if n else '  0 trades')
if n>0:
    print(f'  Avg win=₹{aw:+,.0f} | Avg loss=₹{al:+,.0f}')
    if n-w>0 and al!=0: print(f'  Profit Factor: {abs(aw*w)/abs(al*(n-w)):.2f}')
print(f'\n  GATES: {blk["total"]} signals → Brain:{blk["brain"]} Learner:{blk["learner"]} RL:{blk["rl"]} Session:{blk["session"]} Filter:{blk["filter"]} → {n} traded')
print(f'\n  EXITS:')
for r,s in sorted(ex.items(),key=lambda x:-x[1]['n']):
    wr=s['w']/s['n']*100 if s['n']>0 else 0
    print(f'    {r:12s} {s["n"]:>3}t WR={wr:.0f}% ₹{s["p"]:+,.0f}')
print(f'\n  SELF-LEARNED: thresh={learner._state["dynamic_conf_threshold"]} streak={learner._state["streak"]["current"]}')
adj=learner.get_exit_adjustments()
if adj: print(f'  EXIT ADAPTATIONS: {adj}')
print(f'  GREEKS: δ={greeks.delta:.3f} θ/min=₹{greeks.theta_per_min:.3f}')
print(f'  CORR: BNF-Nifty={corr.correlation:.3f}')
print('='*70)
