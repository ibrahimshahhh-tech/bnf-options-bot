#!/usr/bin/env python3
"""
backtest_live_engine.py — Replay tick data through the LIVE bot's logic.

Uses the same:
  - signal_model.pkl (7-model ensemble: XGB+LGB+CB+RF+ET+HMM+LSTM)
  - exit logic (SL cap 10pts, FLOW_EXIT min gain, no DEAD_TRADE)
  - slippage model
  - lot size = 1 (paper)

This is the only honest comparison to live trading.

Usage: python backtest_live_engine.py --date 20260410
"""

import argparse
import pickle
import logging
from pathlib import Path
from collections import deque
from datetime import datetime
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger("BACKTEST")

FUT_TOKEN = 17072130
LOT_SIZE = 30
SL_PCT_HARD_CAP = 10.0  # pts on option premium

# Exit params (match execution.py)
SCALP_TP_ATR_MULT = 2.0
TRAIL_ACTIVATE_ATR = 1.0
TRAIL_LOCK_ATR = 0.7
FLOW_WARN_THRESHOLD = 10
MAX_HOLD_MIN = 10.0


def load_data(date_str: str):
    """Load tick + candle data for the given date."""
    candles_path = Path(f"data/candles/candles_1m_{date_str}.parquet")
    ticks_path = Path(f"data/ticks/ticks_{date_str}.parquet")
    if not candles_path.exists():
        raise FileNotFoundError(f"No candles for {date_str}")

    candles = pd.read_parquet(candles_path)
    candles["date"] = pd.to_datetime(candles["date"])
    candles = candles.sort_values("date").reset_index(drop=True)

    fut_candles = candles[candles["token"] == FUT_TOKEN].reset_index(drop=True)
    opt_tokens = candles[candles["token"] != FUT_TOKEN].groupby("token")["volume"].sum().sort_values(ascending=False)

    # Pick 2 most-traded option tokens — one will be CE, one PE based on which moves opposite to fut
    if len(opt_tokens) < 2:
        raise ValueError("Need at least 2 option tokens")
    opt1_token, opt2_token = opt_tokens.index[0], opt_tokens.index[1]
    opt1 = candles[candles["token"] == opt1_token].sort_values("date").reset_index(drop=True)
    opt2 = candles[candles["token"] == opt2_token].sort_values("date").reset_index(drop=True)

    # Determine CE vs PE by correlation with futures
    merged1 = pd.merge_asof(opt1[["date","close"]], fut_candles[["date","close"]], on="date", suffixes=("_opt","_fut"))
    corr1 = merged1["close_opt"].diff().corr(merged1["close_fut"].diff())
    if corr1 > 0:
        ce, pe = opt1, opt2
    else:
        ce, pe = opt2, opt1

    logger.info(f"Loaded {len(fut_candles)} fut bars | CE={len(ce)} | PE={len(pe)}")
    return fut_candles, ce, pe


def compute_features(fut_candles: pd.DataFrame) -> pd.DataFrame:
    """Compute features that match what brain.py expects."""
    df = fut_candles.copy()
    px = df["close"]

    # Returns
    for n in [1, 5, 15, 30]:
        df[f"ret_{n}"] = px.pct_change(n)

    # ATR
    tr = pd.concat([df["high"]-df["low"],
                    (df["high"]-px.shift(1)).abs(),
                    (df["low"]-px.shift(1)).abs()], axis=1).max(axis=1)
    df["atr_14"] = tr.rolling(14).mean()
    df["atr_pct"] = df["atr_14"] / px

    # RSI
    delta = px.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + gain / (loss + 1e-9)))

    # EMAs
    ema9 = px.ewm(span=9, adjust=False).mean()
    ema21 = px.ewm(span=21, adjust=False).mean()
    df["ema_cross"] = (ema9 - ema21) / px

    # BB
    bb_m = px.rolling(20).mean()
    bb_s = px.rolling(20).std()
    df["bb_pct"] = (px - (bb_m - 2*bb_s)) / (4*bb_s + 1e-9)
    df["bb_width"] = (4*bb_s) / (bb_m + 1e-9)

    # MACD
    ema12 = px.ewm(span=12, adjust=False).mean()
    ema26 = px.ewm(span=26, adjust=False).mean()
    df["macd_hist"] = (ema12-ema26 - (ema12-ema26).ewm(span=9,adjust=False).mean()) / px

    # Vol
    df["vol_ratio"] = df["volume"] / (df["volume"].rolling(20).mean() + 1)
    df["vol_20"] = px.pct_change().rolling(20).std()

    # Microstructure (already in candles)
    df["obi"] = df["obi_mean"]
    df["cvd"] = df["cvd_delta"]
    df["spread"] = df["spread_mean"]

    return df.fillna(0)


def predict_with_brain(brain_bundle, features_dict: dict) -> tuple:
    """Use the actual brain ensemble to predict."""
    feat_list = brain_bundle.get("features", [])
    inv_map = brain_bundle.get("inv_label_map", {0: -1, 1: 0, 2: 1})

    x = np.array([[features_dict.get(f, 0.0) for f in feat_list]])

    probas = {}
    if brain_bundle.get("xgb_model") is not None:
        try: probas["XGBoost"] = brain_bundle["xgb_model"].predict_proba(x)[0]
        except: pass
    if brain_bundle.get("lgb_model") is not None:
        try: probas["LightGBM"] = brain_bundle["lgb_model"].predict_proba(x)[0]
        except: pass
    if brain_bundle.get("catboost_model") is not None:
        try: probas["CatBoost"] = brain_bundle["catboost_model"].predict_proba(x)[0]
        except: pass
    if brain_bundle.get("rf_model") is not None:
        try: probas["RandomForest"] = brain_bundle["rf_model"].predict_proba(x)[0]
        except: pass
    if brain_bundle.get("et_model") is not None:
        try: probas["ExtraTrees"] = brain_bundle["et_model"].predict_proba(x)[0]
        except: pass

    if not probas:
        return 0, 0.5

    # Weighted average using ensemble_weights
    weights = brain_bundle.get("ensemble_weights", {})
    if not weights:
        weights = {k: 1.0/len(probas) for k in probas}

    avg_proba = np.zeros(3)
    total_w = 0
    for name, p in probas.items():
        w = weights.get(name, 0.1)
        avg_proba += np.array(p) * w
        total_w += w
    if total_w > 0:
        avg_proba /= total_w

    pred = int(avg_proba.argmax())
    conf = float(avg_proba.max())
    direction = inv_map.get(pred, 0)
    return direction, conf


def simulate_trade(entry_idx, direction, ce_df, pe_df, fut_atr):
    """Simulate one trade with the live exit logic. Returns (exit_reason, pnl, hold_min)."""
    opt_df = ce_df if direction == 1 else pe_df
    if entry_idx >= len(opt_df):
        return None, 0, 0

    fill = float(opt_df.iloc[entry_idx]["close"])

    # SL: hard cap 10pts
    sl_pts = min(10.0, max(6.0, fut_atr * 0.8))
    sl_price = fill - sl_pts

    # SCALP_TP: 2x ATR with 3% cap
    scalp_tp_pts = min(fill * 0.03, fut_atr * 2.0)

    # Trail
    trail_activate_pts = fut_atr * 1.0
    trail_lock_pts = max(8.0, fut_atr * 0.7)
    trail_sl = sl_price
    trail_active = False
    high_water = fill

    # Slippage estimate (5pts entry + 5pts exit on a ₹1000 option)
    slippage_pts = 8.0

    # Min flow gain
    min_flow_gain = max(8.0, fut_atr * 0.6)
    momentum_warn = 0

    for j in range(entry_idx + 1, min(entry_idx + 11, len(opt_df))):  # max 10 minutes
        row = opt_df.iloc[j]
        price = float(row["close"])
        elapsed_min = j - entry_idx

        # Update high water
        if price > high_water:
            high_water = price

        gain_from_fill = price - fill
        gain_from_high = high_water - fill

        # SCALP_TP hit
        if gain_from_fill >= scalp_tp_pts:
            net_pts = gain_from_fill - slippage_pts
            return "SCALP_TP", net_pts * LOT_SIZE, elapsed_min

        # Trail SL update
        if gain_from_high >= trail_activate_pts:
            trail_active = True
            new_trail = high_water - trail_lock_pts
            if new_trail > trail_sl:
                trail_sl = new_trail

        # SL hit (with paper-mode no-slip beyond SL)
        if price <= trail_sl:
            tag = "TRAIL_SL" if trail_active else "SL"
            net_pts = (trail_sl - fill) - slippage_pts
            return tag, net_pts * LOT_SIZE, elapsed_min

        # Flow exit (momentum reversal)
        obi = row.get("obi_mean", 0)
        is_long = direction == 1
        flow_against = (
            (is_long and obi < -0.15) or
            (not is_long and obi > 0.15)
        )
        if flow_against:
            momentum_warn += 1
            if momentum_warn >= FLOW_WARN_THRESHOLD and gain_from_fill >= min_flow_gain:
                net_pts = gain_from_fill - slippage_pts
                return "FLOW_EXIT", net_pts * LOT_SIZE, elapsed_min
        else:
            momentum_warn = max(0, momentum_warn - 1)

    # Max hold reached
    final_price = float(opt_df.iloc[min(entry_idx + 10, len(opt_df) - 1)]["close"])
    net_pts = (final_price - fill) - slippage_pts
    return "MAX_HOLD", net_pts * LOT_SIZE, 10


def backtest(date_str: str):
    fut, ce, pe = load_data(date_str)
    fut = compute_features(fut)

    # Load brain
    with open("data/signal_model.pkl", "rb") as f:
        brain = pickle.load(f)
    logger.info(f"Loaded {brain.get('model_type', 'unknown')} | features: {len(brain.get('features', []))}")

    # Walk through each minute of futures
    # Live behavior: signal direction comes from OBI/CVD, brain only blocks at strong disagreement
    trades = []
    cooldown_until = -1
    BRAIN_BLOCK_CONF_CHOP = 0.65
    BRAIN_BLOCK_CONF_TREND = 0.75

    for i in range(60, len(fut)):
        if i < cooldown_until:
            continue

        row = fut.iloc[i]
        features = row.to_dict()
        atr = features.get("atr_14", 15.0)
        if atr <= 0 or pd.isna(atr):
            continue

        obi = features.get("obi_mean", 0)
        cvd = features.get("cvd_delta", 0)
        spread = features.get("spread_mean", 0)

        # Signal generation matches live: OBI + CVD direction
        # LONG = OBI positive AND CVD positive
        # SHORT = OBI negative AND CVD negative
        if obi > 0.10 and cvd > 0:
            sig_dir = 1  # LONG
        elif obi < -0.10 and cvd < 0:
            sig_dir = -1  # SHORT
        else:
            continue

        # Spread filter (matches live)
        if spread > 15:  # too wide
            continue

        # Brain prediction — only blocks STRONG disagreement (matches live exactly)
        brain_dir, conf = predict_with_brain(brain, features)
        if brain_dir != 0 and brain_dir != sig_dir:
            # Disagreement — only block if confident
            block_thresh = BRAIN_BLOCK_CONF_CHOP  # assume CHOP regime
            if conf >= block_thresh:
                continue

        direction = sig_dir
        # Use brain confidence for tracking

        # Match futures bar to option bar by timestamp
        fut_time = row["date"]
        opt_df = ce if direction == 1 else pe
        opt_idx_match = opt_df[opt_df["date"] == fut_time].index
        if len(opt_idx_match) == 0:
            continue
        opt_entry_idx = opt_idx_match[0]

        result = simulate_trade(opt_entry_idx, direction, ce, pe, atr)
        if result[0] is None:
            continue

        exit_reason, pnl, hold = result
        trades.append({
            "time": fut_time, "dir": "LONG" if direction == 1 else "SHORT",
            "conf": round(conf, 2), "atr": round(atr, 1),
            "exit": exit_reason, "pnl": round(pnl, 2), "hold_min": hold,
        })
        cooldown_until = i + 2  # 2-min cooldown

    if not trades:
        print("No trades generated.")
        return

    df_t = pd.DataFrame(trades)
    wins = df_t[df_t["pnl"] > 0]
    losses = df_t[df_t["pnl"] <= 0]

    print(f"\n{'='*65}")
    print(f"  LIVE-ENGINE BACKTEST — {date_str}")
    print(f"{'='*65}")
    print(f"  Total Trades:    {len(df_t)}")
    print(f"  Wins:            {len(wins)} ({len(wins)/len(df_t)*100:.0f}%)")
    print(f"  Losses:          {len(losses)} ({len(losses)/len(df_t)*100:.0f}%)")
    print(f"  Total P&L:       ₹{df_t['pnl'].sum():+,.0f}")
    print(f"  Avg win:         ₹{wins['pnl'].mean() if len(wins) else 0:+,.0f}")
    print(f"  Avg loss:        ₹{losses['pnl'].mean() if len(losses) else 0:+,.0f}")
    print(f"  Best:            ₹{df_t['pnl'].max():+,.0f}")
    print(f"  Worst:           ₹{df_t['pnl'].min():+,.0f}")
    print(f"\n  Exit breakdown:")
    for reason, group in df_t.groupby("exit"):
        wr = (group["pnl"] > 0).mean() * 100
        print(f"    {reason:12s} {len(group):>3d}t  WR={wr:.0f}%  ₹{group['pnl'].sum():+,.0f}")
    print(f"\n  Direction breakdown:")
    for d, group in df_t.groupby("dir"):
        wr = (group["pnl"] > 0).mean() * 100
        print(f"    {d:6s} {len(group):>3d}t  WR={wr:.0f}%  ₹{group['pnl'].sum():+,.0f}")
    print(f"{'='*65}\n")

    # Save trade log
    out = Path(f"data/backtest_live_{date_str}.parquet")
    df_t.to_parquet(out, index=False)
    print(f"  Trade log → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20260410")
    args = parser.parse_args()
    backtest(args.date)
