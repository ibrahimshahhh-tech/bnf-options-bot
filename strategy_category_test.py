#!/usr/bin/env python3
"""
strategy_category_test.py — Test which CATEGORY of strategy works on our data.

Categories tested:
  1. Directional momentum (intraday)
  2. Mean reversion (fade extremes)
  3. Premium seller / theta (would option premium decay if held all day?)
  4. Gap fill
  5. Last-hour VWAP fade
  6. Volatility expansion (pre-event)
"""
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

FUT_TOKEN = 17072130

def load():
    dfs = []
    for f in sorted(Path("data/ticks").glob("ticks_*.parquet")):
        df = pd.read_parquet(f)
        df = df[df["token"] == FUT_TOKEN].copy()
        if len(df) < 1000: continue
        df["ts"] = pd.to_datetime(df["timestamp_ns"], unit="ns", utc=True).dt.tz_convert("Asia/Kolkata")
        df = df.sort_values("ts").reset_index(drop=True)
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

def to_minutes(ticks):
    ticks = ticks.set_index("ts")
    bars = ticks["price"].resample("1min").ohlc().dropna()
    bars["volume"] = ticks["price"].resample("1min").count()
    bars["obi"] = ticks["obi"].resample("1min").mean()
    bars["cvd_d"] = ticks["cvd"].resample("1min").last() - ticks["cvd"].resample("1min").first()
    return bars.reset_index()

def to_5min(ticks):
    ticks = ticks.set_index("ts")
    bars = ticks["price"].resample("5min").ohlc().dropna()
    bars["volume"] = ticks["price"].resample("5min").count()
    return bars.reset_index()

def session_stats(bars):
    """Per-session price movement characteristics."""
    bars["date"] = pd.to_datetime(bars["ts"]).dt.date
    rows = []
    for date, day in bars.groupby("date"):
        if len(day) < 100: continue
        opn = day["open"].iloc[0]
        cls = day["close"].iloc[-1]
        hi = day["high"].max()
        lo = day["low"].min()
        rng = hi - lo
        net = cls - opn
        max_up = hi - opn
        max_dn = opn - lo
        # Time to peak/trough
        bars_to_high = day["high"].idxmax() - day.index[0]
        bars_to_low = day["low"].idxmin() - day.index[0]
        rows.append({
            "date": str(date), "open": opn, "close": cls, "high": hi, "low": lo,
            "range_pts": rng, "net_pts": net,
            "max_up": max_up, "max_dn": max_dn,
            "bars_to_high": bars_to_high, "bars_to_low": bars_to_low,
        })
    return pd.DataFrame(rows)

def test_directional(bars):
    """Does price trend or chop intraday? Measure trend strength."""
    print("\n=== TEST 1: DIRECTIONAL TREND TEST ===")
    sessions = session_stats(bars)
    print(f"  Sessions: {len(sessions)}")
    print(f"  Avg daily range: {sessions['range_pts'].mean():.0f}pts")
    print(f"  Avg |net move|:  {sessions['net_pts'].abs().mean():.0f}pts")
    trend_efficiency = sessions['net_pts'].abs().mean() / sessions['range_pts'].mean()
    print(f"  Trend efficiency: {trend_efficiency:.2f}  (1.0 = pure trend, 0.0 = pure chop)")
    if trend_efficiency > 0.5:
        print("  → TRENDING days dominate. Directional strategies VIABLE.")
    elif trend_efficiency > 0.3:
        print("  → MIXED. Some trends, some chop. Directional WEAK edge.")
    else:
        print("  → CHOPPY days dominate. Directional strategies WILL LOSE.")
    return trend_efficiency

def test_mean_reversion(bars):
    """If price moves >X bps from VWAP, does it return?"""
    print("\n=== TEST 2: MEAN REVERSION TEST ===")
    bars["date"] = pd.to_datetime(bars["ts"]).dt.date
    bars["pv"] = bars["close"] * bars["volume"]
    bars["cum_pv"] = bars.groupby("date")["pv"].cumsum()
    bars["cum_v"] = bars.groupby("date")["volume"].cumsum().clip(lower=1)
    bars["vwap"] = bars["cum_pv"] / bars["cum_v"]
    bars["dist_vwap_pct"] = (bars["close"] - bars["vwap"]) / bars["vwap"] * 10000  # bps

    extreme_above = bars[bars["dist_vwap_pct"] > 50]  # 0.5% above VWAP
    extreme_below = bars[bars["dist_vwap_pct"] < -50]  # 0.5% below VWAP

    # For each extreme, did price revert toward VWAP in next 30 minutes?
    def reversion_rate(extremes, direction):
        wins = 0; total = 0
        for idx, row in extremes.iterrows():
            future = bars.iloc[idx+1:idx+31]
            if len(future) < 10: continue
            target = row["vwap"]  # back to VWAP
            if direction == "fade_up":
                # Price was high, expect drop. Win if low touches VWAP.
                if (future["low"] <= target).any(): wins += 1
            else:
                if (future["high"] >= target).any(): wins += 1
            total += 1
        return wins, total

    wins_a, total_a = reversion_rate(extreme_above, "fade_up")
    wins_b, total_b = reversion_rate(extreme_below, "fade_dn")
    print(f"  Above VWAP +0.5% extremes: {total_a} → reverted to VWAP in 30min: {wins_a} ({wins_a/max(total_a,1)*100:.0f}%)")
    print(f"  Below VWAP -0.5% extremes: {total_b} → reverted to VWAP in 30min: {wins_b} ({wins_b/max(total_b,1)*100:.0f}%)")
    avg = (wins_a + wins_b) / max(total_a + total_b, 1) * 100
    print(f"  Mean reversion rate: {avg:.0f}%")
    if avg > 65:
        print("  → MEAN REVERSION WORKS. Fade extremes to VWAP.")
    elif avg > 55:
        print("  → MEAN REVERSION WEAK. Marginal edge.")
    else:
        print("  → MEAN REVERSION FAILS. Don't fade.")
    return avg

def test_gap_fill(bars):
    """Do morning gaps fill?"""
    print("\n=== TEST 3: GAP FILL TEST ===")
    bars["date"] = pd.to_datetime(bars["ts"]).dt.date
    sessions = bars.groupby("date").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    ).reset_index()
    sessions["prev_close"] = sessions["close"].shift(1)
    sessions["gap"] = sessions["open"] - sessions["prev_close"]
    sessions["gap_pct"] = sessions["gap"] / sessions["prev_close"] * 100
    sessions["gap_filled"] = (
        ((sessions["gap"] > 0) & (sessions["low"] <= sessions["prev_close"])) |
        ((sessions["gap"] < 0) & (sessions["high"] >= sessions["prev_close"]))
    )
    sig_gaps = sessions[sessions["gap"].abs() > 30]  # >30pt gap
    print(f"  Significant gaps (>30pts): {len(sig_gaps)}")
    if len(sig_gaps) > 0:
        fill_rate = sig_gaps["gap_filled"].mean() * 100
        print(f"  Gap fill rate: {fill_rate:.0f}%")
        for _, s in sig_gaps.iterrows():
            print(f"    {s['date']}: gap={s['gap']:+.0f}pts ({s['gap_pct']:+.2f}%) → {'FILLED' if s['gap_filled'] else 'NO FILL'}")
        if fill_rate > 70:
            print("  → GAP FILL WORKS. Fade gaps at open.")
        elif fill_rate > 55:
            print("  → GAP FILL WEAK edge.")
        else:
            print("  → GAP FILL FAILS.")
    return None

def test_premium_decay(bars):
    """If we sold ATM option at 9:30 and bought back at 14:45, would we profit from theta?
    Approximation: BNF ATM straddle decays roughly proportional to sqrt(time).
    Theta per day on a 1-week BNF ATM = ~80-100pts of premium.
    """
    print("\n=== TEST 4: THETA / PREMIUM SELLING TEST ===")
    bars["date"] = pd.to_datetime(bars["ts"]).dt.date
    sessions = session_stats(bars)
    print(f"  Sessions analyzed: {len(sessions)}")
    # If max range > 100pts in either direction, ATM straddle seller would lose
    # If range stays under 60pts, theta wins
    breached = sessions[(sessions["max_up"] > 100) | (sessions["max_dn"] > 100)]
    safe = sessions[(sessions["max_up"] <= 60) & (sessions["max_dn"] <= 60)]
    print(f"  Days range stayed <60pts (theta WINS):   {len(safe)}/{len(sessions)} ({len(safe)/max(len(sessions),1)*100:.0f}%)")
    print(f"  Days range exceeded 100pts (theta LOSES): {len(breached)}/{len(sessions)} ({len(breached)/max(len(sessions),1)*100:.0f}%)")
    win_rate = len(safe) / max(len(sessions), 1) * 100
    if win_rate > 60:
        print("  → THETA SELLING WORKS. Range-bound days dominate.")
    elif win_rate > 40:
        print("  → THETA SELLING MIXED. Some days work, some blow up.")
    else:
        print("  → THETA SELLING RISKY. Too many big-move days.")
    return win_rate

def test_last_hour_fade(bars):
    """In the last hour (14:00-15:00), if price is far from VWAP, does it return?"""
    print("\n=== TEST 5: LAST HOUR VWAP FADE TEST ===")
    bars["hour"] = pd.to_datetime(bars["ts"]).dt.hour
    bars["date"] = pd.to_datetime(bars["ts"]).dt.date
    bars["pv"] = bars["close"] * bars["volume"]
    bars["cum_pv"] = bars.groupby("date")["pv"].cumsum()
    bars["cum_v"] = bars.groupby("date")["volume"].cumsum().clip(lower=1)
    bars["vwap"] = bars["cum_pv"] / bars["cum_v"]

    # At 14:00 each day, check if dist from VWAP > 50pts
    last_hr_starts = bars[bars["hour"] == 14].groupby("date").first().reset_index()
    sessions = bars.groupby("date").last().reset_index()

    fades_won = 0; fades_total = 0
    for _, s in last_hr_starts.iterrows():
        date = s["date"]
        dist = s["close"] - s["vwap"]
        if abs(dist) < 50: continue
        # Check session close
        sess_close = sessions[sessions["date"] == date]["close"].values
        if len(sess_close) == 0: continue
        sess_close = sess_close[0]
        # If dist > 50 (above), expect close to drop toward VWAP
        if dist > 50:
            won = sess_close < s["close"]
        else:
            won = sess_close > s["close"]
        fades_total += 1
        if won: fades_won += 1
    if fades_total > 0:
        print(f"  Last-hour fades: {fades_won}/{fades_total} won ({fades_won/fades_total*100:.0f}%)")
    else:
        print(f"  No qualifying last-hour fades in data")
    return None

def main():
    print("Loading...")
    ticks = load()
    print(f"Loaded {len(ticks):,} ticks across {ticks['ts'].dt.date.nunique()} days")
    bars = to_minutes(ticks)
    print(f"Bars: {len(bars)}")

    trend_eff = test_directional(bars)
    revert = test_mean_reversion(bars)
    test_gap_fill(bars)
    theta_wr = test_premium_decay(bars)
    test_last_hour_fade(bars)

    print("\n" + "="*60)
    print("  VERDICT")
    print("="*60)
    if theta_wr > 60:
        print("  ✅ THETA / PREMIUM SELLING is your best bet")
        print("     Sell BNF ATM weekly straddles, manage risk with wings")
    elif revert > 65:
        print("  ✅ MEAN REVERSION is your best bet")
        print("     Fade extremes back to VWAP")
    elif trend_eff > 0.5:
        print("  ✅ DIRECTIONAL TRENDING is your best bet")
        print("     Buy momentum continuation, ride trends")
    else:
        print("  ❌ NONE of the basic strategies clearly work in 7 days")
        print("     You need either: more data, or a different instrument, or both")
    print()

if __name__ == "__main__":
    main()
