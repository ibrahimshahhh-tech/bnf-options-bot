#!/usr/bin/env python3
"""
edge_finder_v2.py — Test multiple strategies, multiple timeframes, multiple targets.
On all real BNF tick data we have. Find what actually wins.
No assumptions. Just measure.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

FUT_TOKEN = 17072130

def load_all_ticks():
    dfs = []
    for f in sorted(Path("data/ticks").glob("ticks_*.parquet")):
        df = pd.read_parquet(f)
        df = df[df["token"] == FUT_TOKEN].copy()
        if len(df) < 1000:
            continue
        df["ts"] = pd.to_datetime(df["timestamp_ns"], unit="ns", utc=True).dt.tz_convert("Asia/Kolkata")
        df = df.sort_values("ts").reset_index(drop=True)
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

def resample(tick_df, freq):
    tick_df = tick_df.set_index("ts")
    ohlc = tick_df["price"].resample(freq).ohlc().dropna()
    ohlc["volume"] = tick_df["volume"].resample(freq).count()  # tick count proxy
    ohlc["obi"] = tick_df["obi"].resample(freq).mean()
    ohlc["cvd_delta"] = tick_df["cvd"].resample(freq).last() - tick_df["cvd"].resample(freq).first()
    ohlc["cvd_delta"] = ohlc["cvd_delta"].fillna(0)
    ohlc["spread"] = tick_df["spread"].resample(freq).mean()
    return ohlc.reset_index().dropna(subset=["close"])

def add_indicators(df):
    df = df.copy()
    px = df["close"]
    # ATR
    tr = pd.concat([df["high"]-df["low"], (df["high"]-px.shift(1)).abs(), (df["low"]-px.shift(1)).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    # RSI
    delta = px.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"] = 100 - 100/(1 + gain/(loss+1e-9))
    # EMAs
    df["ema9"] = px.ewm(span=9, adjust=False).mean()
    df["ema21"] = px.ewm(span=21, adjust=False).mean()
    df["ema50"] = px.ewm(span=50, adjust=False).mean()
    # BB
    bb_m = px.rolling(20).mean()
    bb_s = px.rolling(20).std()
    df["bb_upper"] = bb_m + 2*bb_s
    df["bb_lower"] = bb_m - 2*bb_s
    df["bb_mid"] = bb_m
    df["bb_width"] = (4*bb_s) / (bb_m + 1e-9)
    # VWAP (session reset daily)
    df["session_date"] = pd.to_datetime(df["ts"]).dt.date
    df["pv"] = px * df["volume"]
    df["vwap"] = df.groupby("session_date")["pv"].cumsum() / df.groupby("session_date")["volume"].cumsum().clip(lower=1)
    # Returns
    for n in [1, 3, 5]:
        df[f"ret_{n}"] = px.pct_change(n) * 10000
    # ORB (first 3 bars of session)
    df["minute"] = pd.to_datetime(df["ts"]).dt.minute
    df["hour"] = pd.to_datetime(df["ts"]).dt.hour
    return df.dropna(subset=["atr", "rsi", "ema21", "bb_upper"])

def label(bars, target_pts, sl_pts, lookforward):
    """Label each bar: 1 if hit +target before -sl in next N bars."""
    bars = bars.copy()
    n = len(bars)
    long_w = []
    short_w = []
    for i in range(n):
        entry = bars["close"].iloc[i]
        future = bars.iloc[i+1:i+1+lookforward]
        if len(future) < 1:
            long_w.append(np.nan); short_w.append(np.nan); continue
        # LONG
        long_tp = (future["high"] >= entry + target_pts).any()
        long_sl = (future["low"] <= entry - sl_pts).any()
        if long_tp and not long_sl: long_w.append(1)
        elif long_tp and long_sl:
            tp_first = (future["high"] >= entry + target_pts).idxmax() < (future["low"] <= entry - sl_pts).idxmax()
            long_w.append(1 if tp_first else 0)
        elif long_tp: long_w.append(1)
        else: long_w.append(0)
        # SHORT
        short_tp = (future["low"] <= entry - target_pts).any()
        short_sl = (future["high"] >= entry + sl_pts).any()
        if short_tp and not short_sl: short_w.append(1)
        elif short_tp and short_sl:
            tp_first = (future["low"] <= entry - target_pts).idxmax() < (future["high"] >= entry + sl_pts).idxmax()
            short_w.append(1 if tp_first else 0)
        elif short_tp: short_w.append(1)
        else: short_w.append(0)
    bars["long_w"] = long_w
    bars["short_w"] = short_w
    return bars.dropna(subset=["long_w"])

def report_strategy(name, signals, bars, direction):
    """signals = boolean series, direction = 'long' or 'short'"""
    if signals.sum() < 10:
        return None
    win_col = f"{direction}_w"
    triggered = bars[signals]
    n = len(triggered)
    wins = int(triggered[win_col].sum())
    wr = wins / n * 100
    # Expectancy: each WIN = +target, each LOSS = -sl
    # We'll use 15 / 10 ratio, edge = wr*15 - (100-wr)*10
    # Just show WR + count
    return (name, direction, n, wins, round(wr, 1))

def test_timeframe(tick_df, freq, target, sl, lookforward):
    print(f"\n{'='*78}")
    print(f"  TIMEFRAME: {freq}  |  TARGET: +{target}pts  |  SL: -{sl}pts  |  LOOKFORWARD: {lookforward} bars")
    print(f"{'='*78}")

    bars = resample(tick_df, freq)
    bars = add_indicators(bars)
    bars = label(bars, target, sl, lookforward)
    if len(bars) < 100:
        print("  Not enough data")
        return

    print(f"  Total bars: {len(bars):,}")
    base_l = bars["long_w"].mean() * 100
    base_s = bars["short_w"].mean() * 100
    print(f"  Baseline: LONG={base_l:.1f}%  SHORT={base_s:.1f}%")
    print()

    results = []

    # ── STRATEGY 1: EMA cross (9>21>50 = LONG, 9<21<50 = SHORT) ──
    ema_long = (bars["ema9"] > bars["ema21"]) & (bars["ema21"] > bars["ema50"])
    ema_short = (bars["ema9"] < bars["ema21"]) & (bars["ema21"] < bars["ema50"])
    results.append(report_strategy("EMA stack", ema_long, bars, "long"))
    results.append(report_strategy("EMA stack", ema_short, bars, "short"))

    # ── STRATEGY 2: BB squeeze breakout ──
    squeeze = bars["bb_width"] < bars["bb_width"].rolling(50).quantile(0.2)
    bb_break_up = squeeze.shift(1).fillna(False) & (bars["close"] > bars["bb_upper"])
    bb_break_dn = squeeze.shift(1).fillna(False) & (bars["close"] < bars["bb_lower"])
    results.append(report_strategy("BB squeeze break", bb_break_up, bars, "long"))
    results.append(report_strategy("BB squeeze break", bb_break_dn, bars, "short"))

    # ── STRATEGY 3: VWAP reclaim/reject ──
    vwap_reclaim = (bars["close"] > bars["vwap"]) & (bars["close"].shift(1) <= bars["vwap"].shift(1))
    vwap_reject = (bars["close"] < bars["vwap"]) & (bars["close"].shift(1) >= bars["vwap"].shift(1))
    results.append(report_strategy("VWAP reclaim", vwap_reclaim, bars, "long"))
    results.append(report_strategy("VWAP reject", vwap_reject, bars, "short"))

    # ── STRATEGY 4: RSI extreme + reversal ──
    rsi_oversold = (bars["rsi"] < 30) & (bars["rsi"].shift(1) >= 30)
    rsi_overbought = (bars["rsi"] > 70) & (bars["rsi"].shift(1) <= 70)
    results.append(report_strategy("RSI oversold", rsi_oversold, bars, "long"))
    results.append(report_strategy("RSI overbought", rsi_overbought, bars, "short"))

    # ── STRATEGY 5: ORB break (first 3 bars high/low broken) ──
    bars_per_session = bars.groupby("session_date").cumcount()
    bars["bar_in_session"] = bars_per_session
    orb_high = bars.groupby("session_date")["high"].transform(lambda x: x.iloc[:3].max())
    orb_low = bars.groupby("session_date")["low"].transform(lambda x: x.iloc[:3].min())
    orb_break_up = (bars["bar_in_session"] >= 3) & (bars["close"] > orb_high) & (bars["close"].shift(1) <= orb_high.shift(1))
    orb_break_dn = (bars["bar_in_session"] >= 3) & (bars["close"] < orb_low) & (bars["close"].shift(1) >= orb_low.shift(1))
    results.append(report_strategy("ORB break", orb_break_up, bars, "long"))
    results.append(report_strategy("ORB break", orb_break_dn, bars, "short"))

    # ── STRATEGY 6: OBI extreme + price confirm ──
    obi_strong_pos = (bars["obi"] > 0.3) & (bars["close"] > bars["ema9"])
    obi_strong_neg = (bars["obi"] < -0.3) & (bars["close"] < bars["ema9"])
    results.append(report_strategy("OBI+price LONG", obi_strong_pos, bars, "long"))
    results.append(report_strategy("OBI+price SHORT", obi_strong_neg, bars, "short"))

    # ── STRATEGY 7: CVD divergence (price down, CVD up = squeeze coming) ──
    cvd_div_long = (bars["ret_3"] < -10) & (bars["cvd_delta"] > 50)
    cvd_div_short = (bars["ret_3"] > 10) & (bars["cvd_delta"] < -50)
    results.append(report_strategy("CVD div LONG", cvd_div_long, bars, "long"))
    results.append(report_strategy("CVD div SHORT", cvd_div_short, bars, "short"))

    # ── STRATEGY 8: Pullback to EMA21 in trend ──
    in_uptrend = (bars["ema21"] > bars["ema50"])
    pb_long = in_uptrend & (bars["low"] <= bars["ema21"]) & (bars["close"] > bars["ema21"])
    in_downtrend = (bars["ema21"] < bars["ema50"])
    pb_short = in_downtrend & (bars["high"] >= bars["ema21"]) & (bars["close"] < bars["ema21"])
    results.append(report_strategy("EMA21 pullback", pb_long, bars, "long"))
    results.append(report_strategy("EMA21 pullback", pb_short, bars, "short"))

    # ── STRATEGY 9: Inside bar break ──
    inside = (bars["high"] < bars["high"].shift(1)) & (bars["low"] > bars["low"].shift(1))
    inside_up = inside.shift(1).fillna(False) & (bars["close"] > bars["high"].shift(1))
    inside_dn = inside.shift(1).fillna(False) & (bars["close"] < bars["low"].shift(1))
    results.append(report_strategy("Inside bar break", inside_up, bars, "long"))
    results.append(report_strategy("Inside bar break", inside_dn, bars, "short"))

    # ── STRATEGY 10: Marubozu (big body) continuation ──
    body = (bars["close"] - bars["open"]).abs()
    rng = (bars["high"] - bars["low"]).clip(lower=0.1)
    maru = body / rng > 0.8
    maru_bull = maru & (bars["close"] > bars["open"])
    maru_bear = maru & (bars["close"] < bars["open"])
    results.append(report_strategy("Marubozu cont", maru_bull, bars, "long"))
    results.append(report_strategy("Marubozu cont", maru_bear, bars, "short"))

    # Sort by WR descending, only those with n >= 30
    results = [r for r in results if r is not None and r[2] >= 30]
    results.sort(key=lambda x: -x[4])

    print(f"  {'STRATEGY':<22}{'DIR':<7}{'N':>6}  {'WINS':>6}  {'WR%':>7}")
    print(f"  {'-'*22}{'-'*7}{'-'*6}  {'-'*6}  {'-'*7}")
    for r in results:
        name, d, n, w, wr = r
        marker = " ⭐" if wr >= 55 else ""
        print(f"  {name:<22}{d:<7}{n:>6}  {w:>6}  {wr:>6.1f}%{marker}")


if __name__ == "__main__":
    print("Loading all tick data...")
    ticks = load_all_ticks()
    print(f"Loaded {len(ticks):,} futures ticks across {ticks['ts'].dt.date.nunique()} days")

    # Test each timeframe x target combo
    configs = [
        ("1min",  15, 10, 5),    # current bot setup
        ("3min",  20, 12, 5),
        ("5min",  30, 15, 6),
        ("5min",  20, 10, 4),
        ("15min", 50, 25, 4),
        ("15min", 30, 15, 4),
        ("30min", 80, 40, 3),
    ]
    for freq, tp, sl, lf in configs:
        test_timeframe(ticks, freq, tp, sl, lf)
