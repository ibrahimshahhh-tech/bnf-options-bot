#!/usr/bin/env python3
"""
backtest_reverted.py — Test the REVERTED bot (Day 1 baseline + DEAD_TRADE removed)
on today's actual tick data. Uses the same model + same exit logic as the live bot.

Day 1 baseline:
  - SL = 2% of option premium (NOT ATR adaptive)
  - SCALP_TP = 3% of option premium
  - Trail activate = +3% gain, lock = 2% below high water
  - FLOW_EXIT = 6 momentum warnings (no min gain)
  - DEAD_TRADE = REMOVED (only fix kept from patches)
  - MAX_HOLD = 10 minutes (safety net)
  - Brain conf threshold: 0.40
  - 7-model ensemble brain
"""
import pickle
import logging
from pathlib import Path
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger("BACKTEST")

FUT_TOKEN = 17072130
LOT_SIZE = 30
SL_PCT = 0.02      # Day 1
SCALP_TP_PCT = 0.03  # Day 1
TRAIL_ACTIVATE_PCT = 0.03  # Day 1
TRAIL_LOCK_PCT = 0.02  # Day 1
FLOW_WARN_THRESHOLD = 6  # Day 1
MAX_HOLD_MIN = 10
BRAIN_BLOCK_CONF_CHOP = 0.65
ENTRY_SLIPPAGE_PTS = 5
EXIT_SLIPPAGE_PTS = 5

def load_data(date_str):
    """Load fut + 2 most-traded options."""
    candles_path = Path(f"data/candles/candles_1m_{date_str}.parquet")
    candles = pd.read_parquet(candles_path)
    candles["date"] = pd.to_datetime(candles["date"])
    candles = candles.sort_values("date").reset_index(drop=True)

    fut = candles[candles["token"] == FUT_TOKEN].reset_index(drop=True)
    opts = candles[candles["token"] != FUT_TOKEN].groupby("token")["volume"].sum().sort_values(ascending=False)
    opt1_token, opt2_token = opts.index[0], opts.index[1]
    opt1 = candles[candles["token"] == opt1_token].sort_values("date").reset_index(drop=True)
    opt2 = candles[candles["token"] == opt2_token].sort_values("date").reset_index(drop=True)

    # Determine CE vs PE by correlation with futures
    merged = pd.merge_asof(opt1[["date","close"]], fut[["date","close"]], on="date", suffixes=("_opt","_fut"))
    corr = merged["close_opt"].diff().corr(merged["close_fut"].diff())
    if corr > 0:
        ce, pe = opt1, opt2
    else:
        ce, pe = opt2, opt1
    return fut, ce, pe

def compute_features(fut):
    df = fut.copy()
    px = df["close"]
    for n in [1, 5, 15, 30]:
        df[f"ret_{n}"] = px.pct_change(n)
    tr = pd.concat([df["high"]-df["low"], (df["high"]-px.shift(1)).abs(), (df["low"]-px.shift(1)).abs()], axis=1).max(axis=1)
    df["atr_14"] = tr.rolling(14).mean()
    df["atr_pct"] = df["atr_14"] / px
    delta = px.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + gain/(loss+1e-9)))
    ema9 = px.ewm(span=9, adjust=False).mean()
    ema21 = px.ewm(span=21, adjust=False).mean()
    df["ema_cross"] = (ema9 - ema21) / px
    bb_m = px.rolling(20).mean()
    bb_s = px.rolling(20).std()
    df["bb_pct"] = (px - (bb_m - 2*bb_s)) / (4*bb_s + 1e-9)
    df["bb_width"] = (4*bb_s) / (bb_m + 1e-9)
    ema12 = px.ewm(span=12, adjust=False).mean()
    ema26 = px.ewm(span=26, adjust=False).mean()
    df["macd_hist"] = (ema12-ema26 - (ema12-ema26).ewm(span=9,adjust=False).mean()) / px
    df["vol_ratio"] = df["volume"] / (df["volume"].rolling(20).mean() + 1)
    df["vol_20"] = px.pct_change().rolling(20).std()
    df["obi"] = df["obi_mean"]
    df["cvd"] = df["cvd_delta"]
    df["spread"] = df["spread_mean"]
    return df.fillna(0)

def predict(brain, features):
    feats = brain.get("features", [])
    inv = brain.get("inv_label_map", {0:-1, 1:0, 2:1})
    x = np.array([[features.get(f, 0.0) for f in feats]])
    probas = {}
    for name, key in [("XGBoost","xgb_model"), ("LightGBM","lgb_model"),
                      ("CatBoost","catboost_model"), ("RandomForest","rf_model"),
                      ("ExtraTrees","et_model")]:
        m = brain.get(key)
        if m is not None:
            try: probas[name] = m.predict_proba(x)[0]
            except: pass
    if not probas:
        return 0, 0.5
    weights = brain.get("ensemble_weights", {})
    if not weights: weights = {k: 1.0/len(probas) for k in probas}
    avg = np.zeros(3); tw = 0
    for n, p in probas.items():
        w = weights.get(n, 0.1)
        avg += np.array(p) * w; tw += w
    if tw > 0: avg /= tw
    pred = int(avg.argmax())
    return inv.get(pred, 0), float(avg.max())

def simulate_trade(entry_idx, direction, ce, pe):
    """Day 1 baseline exit logic."""
    opt = ce if direction == 1 else pe
    if entry_idx >= len(opt): return None

    fill_raw = float(opt.iloc[entry_idx]["close"])
    fill = fill_raw + ENTRY_SLIPPAGE_PTS  # we paid slippage on entry
    sl_pts = fill * SL_PCT
    sl_price = fill - sl_pts
    scalp_tp_pts = fill * SCALP_TP_PCT
    trail_activate_pts = fill * TRAIL_ACTIVATE_PCT
    trail_lock_pts = fill * TRAIL_LOCK_PCT

    trail_sl = sl_price
    trail_active = False
    high_water = fill
    momentum_warn = 0

    for j in range(entry_idx + 1, min(entry_idx + 11, len(opt))):
        bar = opt.iloc[j]
        price = float(bar["close"])
        elapsed_min = j - entry_idx
        if price > high_water: high_water = price
        gain_from_fill = price - fill
        gain_from_high = high_water - fill

        # SCALP_TP
        if gain_from_fill >= scalp_tp_pts:
            net = gain_from_fill - EXIT_SLIPPAGE_PTS
            return ("SCALP_TP", net * LOT_SIZE, elapsed_min)

        # Trail update
        if gain_from_high >= trail_activate_pts:
            trail_active = True
            new_trail = high_water - trail_lock_pts
            if new_trail > trail_sl:
                trail_sl = new_trail

        # SL
        if price <= trail_sl:
            tag = "TRAIL_SL" if trail_active else "SL"
            net = (trail_sl - fill) - EXIT_SLIPPAGE_PTS
            return (tag, net * LOT_SIZE, elapsed_min)

        # Flow exit (Day 1: no min gain)
        obi = bar.get("obi_mean", 0)
        is_long = direction == 1
        flow_against = (
            (is_long and obi < -0.08) or
            (not is_long and obi > 0.08)
        )
        if flow_against:
            momentum_warn += 1
            if momentum_warn >= FLOW_WARN_THRESHOLD and gain_from_fill > 0:
                net = gain_from_fill - EXIT_SLIPPAGE_PTS
                return ("FLOW_EXIT", net * LOT_SIZE, elapsed_min)
        else:
            momentum_warn = max(0, momentum_warn - 1)

        # Max hold
        if elapsed_min >= MAX_HOLD_MIN:
            net = gain_from_fill - EXIT_SLIPPAGE_PTS
            return ("MAX_HOLD", net * LOT_SIZE, elapsed_min)

    final_price = float(opt.iloc[min(entry_idx + 10, len(opt)-1)]["close"])
    net = (final_price - fill) - EXIT_SLIPPAGE_PTS
    return ("MAX_HOLD", net * LOT_SIZE, 10)

def backtest(date_str):
    fut, ce, pe = load_data(date_str)
    fut = compute_features(fut)

    with open("data/signal_model.pkl", "rb") as f:
        brain = pickle.load(f)

    print(f"Model: {brain.get('model_type')}, features: {len(brain.get('features', []))}")
    print(f"Loaded {len(fut)} fut bars | CE={len(ce)} | PE={len(pe)}")

    trades = []
    cooldown_until = -1

    for i in range(60, len(fut)):
        if i < cooldown_until: continue
        row = fut.iloc[i]
        features = row.to_dict()

        # Brain signal
        direction, conf = predict(brain, features)
        if direction == 0: continue
        # Day 1: conf threshold 0.40
        if conf < 0.40: continue

        # OBI/CVD direction filter (matches live signal generation)
        obi = features.get("obi_mean", 0)
        cvd = features.get("cvd_delta", 0)
        if direction == 1 and (obi <= 0 or cvd <= 0): continue
        if direction == -1 and (obi >= 0 or cvd >= 0): continue

        # Match futures bar to option bar by timestamp
        fut_time = row["date"]
        opt_df = ce if direction == 1 else pe
        opt_match = opt_df[opt_df["date"] == fut_time].index
        if len(opt_match) == 0: continue
        opt_entry_idx = opt_match[0]

        result = simulate_trade(opt_entry_idx, direction, ce, pe)
        if result is None: continue
        exit_reason, pnl, hold = result
        trades.append({
            "time": str(fut_time)[11:16],
            "dir": "LONG" if direction == 1 else "SHORT",
            "conf": round(conf, 2),
            "exit": exit_reason, "pnl": round(pnl, 2), "hold_min": hold,
        })
        cooldown_until = i + 2

    if not trades:
        print("No trades generated.")
        return

    df = pd.DataFrame(trades)
    wins = df[df["pnl"] > 0]
    losses = df[df["pnl"] <= 0]
    print(f"\n{'='*65}")
    print(f"  REVERTED BOT BACKTEST — {date_str}")
    print(f"  (Day 1 baseline + DEAD_TRADE removed + 7-model ensemble)")
    print(f"{'='*65}")
    print(f"  Trades:    {len(df)}")
    print(f"  Wins:      {len(wins)} ({len(wins)/len(df)*100:.0f}%)")
    print(f"  Losses:    {len(losses)} ({len(losses)/len(df)*100:.0f}%)")
    print(f"  P&L:       ₹{df['pnl'].sum():+,.0f}")
    print(f"  Avg win:   ₹{wins['pnl'].mean() if len(wins) else 0:+,.0f}")
    print(f"  Avg loss:  ₹{losses['pnl'].mean() if len(losses) else 0:+,.0f}")
    print(f"  Best:      ₹{df['pnl'].max():+,.0f}")
    print(f"  Worst:     ₹{df['pnl'].min():+,.0f}")
    print(f"\n  Exit breakdown:")
    for reason, group in df.groupby("exit"):
        wr = (group["pnl"] > 0).mean() * 100
        print(f"    {reason:12s} {len(group):>3d}t  WR={wr:.0f}%  ₹{group['pnl'].sum():+,.0f}")
    print(f"\n  Direction breakdown:")
    for d, group in df.groupby("dir"):
        wr = (group["pnl"] > 0).mean() * 100
        print(f"    {d:6s} {len(group):>3d}t  WR={wr:.0f}%  ₹{group['pnl'].sum():+,.0f}")
    print(f"{'='*65}\n")

if __name__ == "__main__":
    import sys
    date = sys.argv[1] if len(sys.argv) > 1 else "20260410"
    backtest(date)
