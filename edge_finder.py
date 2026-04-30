#!/usr/bin/env python3
"""
edge_finder.py — Brutally honest pattern discovery on real tick data.

For every minute in every day of recorded ticks, ask:
  "If I had entered LONG/SHORT here, would I have made 15+pts in the next 5min
   BEFORE hitting a 10pt SL?"

Then group by features (OBI, CVD, spread, hour, ATR regime, etc.) and find
which feature COMBINATIONS actually had >55% WR with positive expectancy.

No assumptions. No model. Just label every potential entry, see what worked.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

FUT_TOKEN = 17072130

def load_all_ticks():
    """Load and combine all tick days for the futures token only."""
    dfs = []
    for f in sorted(Path("data/ticks").glob("ticks_*.parquet")):
        df = pd.read_parquet(f)
        df = df[df["token"] == FUT_TOKEN].copy()
        if len(df) < 1000:
            continue
        df["ts"] = pd.to_datetime(df["timestamp_ns"], unit="ns", utc=True).dt.tz_convert("Asia/Kolkata")
        df = df.sort_values("ts").reset_index(drop=True)
        df["date"] = f.stem.replace("ticks_", "")
        dfs.append(df)
    return dfs

def resample_to_minute(tick_df):
    """Convert tick data to 1-minute bars with microstructure aggregates."""
    tick_df = tick_df.set_index("ts")
    ohlc = tick_df["price"].resample("1min").ohlc().dropna()
    ohlc["volume"] = tick_df["volume"].resample("1min").last() - tick_df["volume"].resample("1min").first()
    ohlc["volume"] = ohlc["volume"].fillna(0).clip(lower=0)
    ohlc["obi_mean"] = tick_df["obi"].resample("1min").mean()
    ohlc["obi_std"] = tick_df["obi"].resample("1min").std().fillna(0)
    ohlc["cvd_delta"] = tick_df["cvd"].resample("1min").last() - tick_df["cvd"].resample("1min").first()
    ohlc["cvd_delta"] = ohlc["cvd_delta"].fillna(0)
    ohlc["spread_mean"] = tick_df["spread"].resample("1min").mean()
    ohlc["tick_count"] = tick_df["price"].resample("1min").count()
    ohlc = ohlc.dropna(subset=["close"])
    return ohlc.reset_index()

def label_entries(bars, lookforward_min=5, target_pts=15, sl_pts=10):
    """For each bar, label what would happen IF we entered LONG and SHORT.
    Outcome: 'WIN' if hit target_pts before -sl_pts, 'LOSS' otherwise."""
    bars = bars.copy()
    n = len(bars)

    long_outcome = []
    short_outcome = []

    for i in range(n):
        entry = bars["close"].iloc[i]
        # Look at next 5 minutes
        future_window = bars.iloc[i+1:i+1+lookforward_min]
        if len(future_window) < lookforward_min:
            long_outcome.append(np.nan)
            short_outcome.append(np.nan)
            continue

        # LONG: did high reach +15 before low reached -10?
        long_hits_tp = (future_window["high"] >= entry + target_pts).any()
        long_hits_sl = (future_window["low"] <= entry - sl_pts).any()
        if long_hits_tp and not long_hits_sl:
            long_outcome.append(1)
        elif long_hits_tp and long_hits_sl:
            # Check which came first
            tp_idx = (future_window["high"] >= entry + target_pts).idxmax() if long_hits_tp else 999
            sl_idx = (future_window["low"] <= entry - sl_pts).idxmax() if long_hits_sl else 999
            long_outcome.append(1 if tp_idx < sl_idx else 0)
        elif long_hits_tp:
            long_outcome.append(1)
        else:
            long_outcome.append(0)

        # SHORT: did low reach -15 before high reached +10?
        short_hits_tp = (future_window["low"] <= entry - target_pts).any()
        short_hits_sl = (future_window["high"] >= entry + sl_pts).any()
        if short_hits_tp and not short_hits_sl:
            short_outcome.append(1)
        elif short_hits_tp and short_hits_sl:
            tp_idx = (future_window["low"] <= entry - target_pts).idxmax() if short_hits_tp else 999
            sl_idx = (future_window["high"] >= entry + sl_pts).idxmax() if short_hits_sl else 999
            short_outcome.append(1 if tp_idx < sl_idx else 0)
        elif short_hits_tp:
            short_outcome.append(1)
        else:
            short_outcome.append(0)

    bars["long_win"] = long_outcome
    bars["short_win"] = short_outcome
    return bars.dropna(subset=["long_win"])

def add_features(bars):
    """Compute the features we'll group by."""
    bars = bars.copy()
    px = bars["close"]

    # Returns / momentum
    bars["ret_1m"] = px.pct_change(1) * 10000  # bps
    bars["ret_5m"] = px.pct_change(5) * 10000
    bars["ret_15m"] = px.pct_change(15) * 10000

    # ATR
    tr = pd.concat([
        bars["high"] - bars["low"],
        (bars["high"] - px.shift(1)).abs(),
        (bars["low"] - px.shift(1)).abs()
    ], axis=1).max(axis=1)
    bars["atr"] = tr.rolling(14).mean()

    # Hour
    bars["hour"] = pd.to_datetime(bars["ts"]).dt.hour

    # OBI buckets
    bars["obi_bucket"] = pd.cut(bars["obi_mean"],
        bins=[-2, -0.5, -0.2, -0.05, 0.05, 0.2, 0.5, 2],
        labels=["very_neg", "neg", "slight_neg", "flat", "slight_pos", "pos", "very_pos"])

    # CVD direction
    bars["cvd_bucket"] = pd.cut(bars["cvd_delta"],
        bins=[-1e9, -100, -20, 20, 100, 1e9],
        labels=["heavy_sell", "sell", "flat", "buy", "heavy_buy"])

    # Spread bucket
    bars["spread_bucket"] = pd.cut(bars["spread_mean"],
        bins=[0, 5, 15, 30, 100, 1e6],
        labels=["tight", "normal", "wide", "very_wide", "extreme"])

    # ATR regime
    bars["atr_bucket"] = pd.cut(bars["atr"],
        bins=[0, 8, 15, 25, 1000],
        labels=["dead", "low", "med", "high"])

    return bars.dropna(subset=["atr", "obi_bucket"])

def find_edges(bars):
    """Find feature combinations with statistically significant edge."""
    print(f"\n{'='*70}")
    print(f"  EDGE FINDER — {len(bars):,} minute bars across {bars['date'].nunique()} days")
    print(f"  Question: which setups had >55% WR for 15pt target / 10pt SL?")
    print(f"{'='*70}\n")

    print("BASELINE (all bars):")
    long_wr = bars["long_win"].mean() * 100
    short_wr = bars["short_win"].mean() * 100
    print(f"  LONG  any time: {long_wr:.1f}% WR ({len(bars):,} samples)")
    print(f"  SHORT any time: {short_wr:.1f}% WR ({len(bars):,} samples)")

    # Single-feature scans
    for feature in ["obi_bucket", "cvd_bucket", "spread_bucket", "atr_bucket", "hour"]:
        print(f"\n--- {feature} ---")
        for val, group in bars.groupby(feature):
            n = len(group)
            if n < 50: continue
            l_wr = group["long_win"].mean() * 100
            s_wr = group["short_win"].mean() * 100
            marker_l = " ⭐" if l_wr >= 55 else ""
            marker_s = " ⭐" if s_wr >= 55 else ""
            print(f"  {str(val):12s} n={n:>4d}  LONG={l_wr:.1f}%{marker_l}  SHORT={s_wr:.1f}%{marker_s}")

    # Two-feature combos: OBI x CVD
    print(f"\n--- OBI x CVD combos (LONG) ---")
    grouped = bars.groupby(["obi_bucket", "cvd_bucket"])["long_win"].agg(["mean", "count"])
    grouped = grouped[grouped["count"] >= 30].sort_values("mean", ascending=False)
    for (obi, cvd), row in grouped.head(15).iterrows():
        wr = row["mean"] * 100
        marker = " ⭐" if wr >= 55 else ""
        print(f"  obi={str(obi):12s} cvd={str(cvd):12s} n={int(row['count']):>4d}  WR={wr:.1f}%{marker}")

    print(f"\n--- OBI x CVD combos (SHORT) ---")
    grouped = bars.groupby(["obi_bucket", "cvd_bucket"])["short_win"].agg(["mean", "count"])
    grouped = grouped[grouped["count"] >= 30].sort_values("mean", ascending=False)
    for (obi, cvd), row in grouped.head(15).iterrows():
        wr = row["mean"] * 100
        marker = " ⭐" if wr >= 55 else ""
        print(f"  obi={str(obi):12s} cvd={str(cvd):12s} n={int(row['count']):>4d}  WR={wr:.1f}%{marker}")

    # Hour x direction
    print(f"\n--- Hour x Direction ---")
    for hr, group in bars.groupby("hour"):
        if len(group) < 50: continue
        l_wr = group["long_win"].mean() * 100
        s_wr = group["short_win"].mean() * 100
        marker_l = " ⭐" if l_wr >= 55 else ""
        marker_s = " ⭐" if s_wr >= 55 else ""
        print(f"  {hr:02d}:00  n={len(group):>4d}  LONG={l_wr:.1f}%{marker_l}  SHORT={s_wr:.1f}%{marker_s}")

    # Best 3-feature combo: hour + ATR + OBI
    print(f"\n--- Hour x ATR x OBI (LONG, top 10) ---")
    grouped = bars.groupby(["hour", "atr_bucket", "obi_bucket"])["long_win"].agg(["mean", "count"])
    grouped = grouped[grouped["count"] >= 20].sort_values("mean", ascending=False)
    for (h, a, o), row in grouped.head(10).iterrows():
        wr = row["mean"] * 100
        marker = " ⭐" if wr >= 60 else ""
        print(f"  {h:02d}:00 atr={str(a):6s} obi={str(o):12s} n={int(row['count']):>3d}  WR={wr:.1f}%{marker}")

    print(f"\n--- Hour x ATR x OBI (SHORT, top 10) ---")
    grouped = bars.groupby(["hour", "atr_bucket", "obi_bucket"])["short_win"].agg(["mean", "count"])
    grouped = grouped[grouped["count"] >= 20].sort_values("mean", ascending=False)
    for (h, a, o), row in grouped.head(10).iterrows():
        wr = row["mean"] * 100
        marker = " ⭐" if wr >= 60 else ""
        print(f"  {h:02d}:00 atr={str(a):6s} obi={str(o):12s} n={int(row['count']):>3d}  WR={wr:.1f}%{marker}")

if __name__ == "__main__":
    print("Loading tick data...")
    tick_dfs = load_all_ticks()
    print(f"Loaded {len(tick_dfs)} days of futures ticks")

    all_bars = []
    for tdf in tick_dfs:
        date = tdf["date"].iloc[0]
        bars = resample_to_minute(tdf)
        bars["date"] = date
        bars = label_entries(bars)
        if len(bars) > 0:
            all_bars.append(bars)
        print(f"  {date}: {len(bars)} labeled bars")

    if not all_bars:
        print("No data!")
        exit(1)

    combined = pd.concat(all_bars, ignore_index=True)
    combined = add_features(combined)
    find_edges(combined)
