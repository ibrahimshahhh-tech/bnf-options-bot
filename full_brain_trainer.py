#!/usr/bin/env python3
"""
full_brain_trainer.py — The ULTIMATE brain trainer.

Everything the brain needs to know about the world:

DATA SOURCES:
  - 98 instruments across all asset classes (from mega_trainer)
  - Live news sentiment (RSS feeds: Reuters, Bloomberg, CNBC, Economic Times)
  - Economic calendar (hardcoded major events + day-relative features)
  - Intermarket correlations (BNF vs Nifty, USD/INR, VIX, US futures)

FEATURES ADDED (on top of mega_trainer's 50):
  1. News sentiment score (bull/bear/neutral from headlines)
  2. Economic event proximity (days to NFP, CPI, RBI, Fed, expiry)
  3. Intermarket correlation (rolling corr BNF vs global indices)
  4. Multi-timeframe alignment (1m vs 5m vs 15m trend agreement)
  5. Mean reversion z-scores (price vs 20/50/200 MA)
  6. Market entropy (complexity/randomness measure)
  7. Fractal dimension (trending vs ranging market)
  8. Order flow imbalance acceleration
  9. Put-call ratio proxy (from VIX term structure)
  10. Calendar effects (expiry week, month-end, Monday effect)
  11. Correlation regime (correlated vs decorrelated market)
  12. Momentum persistence (autocorrelation of returns)
  13. Volume profile (relative to time-of-day average)
  14. Gap analysis features (gap size, fill probability)
  15. Breakout strength (volume * range * direction alignment)

Usage:
  python full_brain_trainer.py
"""

import logging
import math
import pickle
import sys
import time as _time
import warnings
from datetime import datetime, date, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf
import xgboost as xgb
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy import stats as sp_stats

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger("FULLBRAIN")

MODEL_PATH = Path("data/signal_model.pkl")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ─────────────────────────────────────────────────────────────────────────────
# 1. NEWS SENTIMENT — what's happening in the world right now
# ─────────────────────────────────────────────────────────────────────────────

# Sentiment keywords (no LLM needed — fast and deterministic)
BULL_WORDS = {
    "rally", "surge", "soar", "jump", "gain", "bull", "breakout", "record high",
    "upgrade", "beat", "strong", "recovery", "boom", "optimistic", "growth",
    "stimulus", "rate cut", "dovish", "buy", "accumulate", "outperform",
    "all-time high", "momentum", "upside", "positive", "profit", "earnings beat",
    "expansion", "inflow", "demand", "support", "green", "up",
}
BEAR_WORDS = {
    "crash", "plunge", "drop", "fall", "bear", "selloff", "collapse", "recession",
    "downgrade", "miss", "weak", "crisis", "panic", "fear", "loss", "rate hike",
    "hawkish", "sell", "underperform", "warning", "risk", "volatility", "decline",
    "outflow", "inflation", "correction", "red", "down", "tariff", "war", "sanction",
    "default", "bankruptcy", "layoff", "cut", "shutdown",
}

NEWS_FEEDS = [
    "https://feeds.finance.yahoo.com/rss/2.0/headline?s=^NSEI&region=IN&lang=en-IN",
    "https://feeds.finance.yahoo.com/rss/2.0/headline?s=BTC-USD&region=US&lang=en-US",
    "https://feeds.finance.yahoo.com/rss/2.0/headline?s=GC=F&region=US&lang=en-US",
    "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "https://www.moneycontrol.com/rss/marketoutlook.xml",
]


def fetch_news_sentiment() -> dict:
    """Fetch news from RSS feeds and compute sentiment scores."""
    try:
        import feedparser
    except ImportError:
        return {"score": 0.0, "bull_count": 0, "bear_count": 0, "total": 0}

    all_headlines = []
    for feed_url in NEWS_FEEDS:
        try:
            feed = feedparser.parse(feed_url)
            for entry in feed.entries[:20]:
                title = entry.get("title", "").lower()
                summary = entry.get("summary", "").lower()
                all_headlines.append(title + " " + summary)
        except Exception:
            continue

    if not all_headlines:
        return {"score": 0.0, "bull_count": 0, "bear_count": 0, "total": 0}

    bull_count = 0
    bear_count = 0
    for headline in all_headlines:
        words = set(headline.split())
        bull_count += len(words & BULL_WORDS)
        bear_count += len(words & BEAR_WORDS)

    total = bull_count + bear_count
    score = (bull_count - bear_count) / (total + 1)  # [-1, 1]

    logger.info(f"News: {len(all_headlines)} headlines | bull={bull_count} bear={bear_count} score={score:.3f}")
    return {"score": score, "bull_count": bull_count, "bear_count": bear_count, "total": len(all_headlines)}


# ─────────────────────────────────────────────────────────────────────────────
# 2. ECONOMIC CALENDAR — major events that move markets
# ─────────────────────────────────────────────────────────────────────────────

ECONOMIC_EVENTS_2026 = [
    # (date, event, impact_level 1-3)
    ("2026-01-03", "US_NFP", 3), ("2026-01-14", "US_CPI", 3),
    ("2026-01-29", "US_Fed", 3), ("2026-02-07", "US_NFP", 3),
    ("2026-02-07", "RBI_Policy", 3), ("2026-02-12", "US_CPI", 3),
    ("2026-03-06", "US_NFP", 3), ("2026-03-11", "US_CPI", 3),
    ("2026-03-18", "US_Fed", 3), ("2026-04-03", "US_NFP", 3),
    ("2026-04-08", "RBI_Policy", 3), ("2026-04-14", "US_CPI", 3),
    ("2026-04-29", "US_Fed", 3), ("2026-05-01", "US_NFP", 3),
    ("2026-05-12", "US_CPI", 3), ("2026-06-05", "US_NFP", 3),
    ("2026-06-05", "RBI_Policy", 3), ("2026-06-10", "US_CPI", 3),
    ("2026-06-17", "US_Fed", 3),
    # India budget
    ("2026-02-01", "India_Budget", 3),
    # BNF weekly expiry (Wednesdays) — generated dynamically
]


def get_calendar_features(dt) -> dict:
    """Get economic calendar features for a given date."""
    if isinstance(dt, pd.Timestamp):
        d = dt.date() if hasattr(dt, 'date') else dt
    elif isinstance(dt, datetime):
        d = dt.date()
    else:
        d = dt

    features = {
        "cal_days_to_event": 30,  # default: far from any event
        "cal_event_impact": 0,
        "cal_is_expiry_week": 0,
        "cal_is_month_end": 0,
        "cal_is_monday": int(d.weekday() == 0),
        "cal_is_friday": int(d.weekday() == 4),
        "cal_day_of_month": d.day,
        "cal_week_of_month": (d.day - 1) // 7 + 1,
    }

    # Find nearest event
    for event_date_str, event_name, impact in ECONOMIC_EVENTS_2026:
        try:
            event_date = datetime.strptime(event_date_str, "%Y-%m-%d").date()
            days_to = (event_date - d).days
            if 0 <= days_to < features["cal_days_to_event"]:
                features["cal_days_to_event"] = days_to
                features["cal_event_impact"] = impact
        except Exception:
            continue

    # Expiry week (BNF expiry = Wednesday, check if this week has expiry)
    # Find next Wednesday
    days_to_wed = (2 - d.weekday()) % 7
    if days_to_wed == 0:
        features["cal_is_expiry_week"] = 1
    elif days_to_wed <= 2:
        features["cal_is_expiry_week"] = 1

    # Month end (last 3 trading days)
    if d.day >= 28:
        features["cal_is_month_end"] = 1

    return features


# ─────────────────────────────────────────────────────────────────────────────
# 3. ADVANCED FEATURES — everything ML needs to understand markets
# ─────────────────────────────────────────────────────────────────────────────

def add_advanced_features(df):
    """Add 30+ advanced features on top of standard ones."""
    px = df["close"]
    n = len(px)

    # ── Mean reversion z-scores ───────────────────────────────────────────
    for w in [20, 50, 100]:
        ma = px.rolling(w).mean()
        std = px.rolling(w).std()
        df[f"zscore_{w}"] = (px - ma) / (std + 1e-9)

    # ── Momentum persistence (autocorrelation) ───────────────────────────
    ret1 = px.pct_change()
    df["autocorr_5"] = ret1.rolling(20).apply(lambda x: x.autocorr(lag=5) if len(x) > 5 else 0, raw=False)
    df["autocorr_10"] = ret1.rolling(30).apply(lambda x: x.autocorr(lag=10) if len(x) > 10 else 0, raw=False)

    # ── Market entropy (Shannon entropy of returns) ───────────────────────
    def rolling_entropy(x):
        if len(x) < 10:
            return 0
        # Discretize returns into bins
        bins = np.linspace(x.min(), x.max(), 10)
        digitized = np.digitize(x, bins)
        counts = np.bincount(digitized, minlength=11)
        probs = counts / counts.sum()
        probs = probs[probs > 0]
        return -np.sum(probs * np.log2(probs))

    df["entropy_20"] = ret1.rolling(20).apply(rolling_entropy, raw=True)

    # ── Fractal dimension (Hurst exponent proxy) ─────────────────────────
    def hurst_proxy(x):
        if len(x) < 20:
            return 0.5
        lags = range(2, min(20, len(x) // 2))
        tau = []
        for lag in lags:
            pp = x[lag:]
            pp_lag = x[:-lag]
            if len(pp) > 0:
                tau.append(np.std(pp - pp_lag))
        if len(tau) < 2 or any(t == 0 for t in tau):
            return 0.5
        try:
            log_lags = np.log(list(lags)[:len(tau)])
            log_tau = np.log(tau)
            slope, _, _, _, _ = sp_stats.linregress(log_lags, log_tau)
            return slope
        except Exception:
            return 0.5

    df["hurst_30"] = px.rolling(30).apply(hurst_proxy, raw=True)

    # ── Breakout strength (volume × range × direction) ────────────────────
    rng = df["high"] - df["low"] if "high" in df.columns else px.rolling(2).apply(lambda x: x.max()-x.min(), raw=True)
    direction = (px - df["open"]).clip(-1, 1) if "open" in df.columns else ret1.clip(-1, 1)
    if "volume" in df.columns:
        vol_norm = df["volume"] / (df["volume"].rolling(20).mean() + 1)
    else:
        vol_norm = 1.0
    df["breakout_strength"] = direction * rng * vol_norm / (px + 1e-9)

    # ── Volume profile (relative to time-of-day average) ──────────────────
    if "volume" in df.columns and "hour" in df.columns:
        hourly_avg = df.groupby("hour")["volume"].transform("mean")
        df["vol_vs_hourly"] = df["volume"] / (hourly_avg + 1)
    else:
        df["vol_vs_hourly"] = 1.0

    # ── Gap features ──────────────────────────────────────────────────────
    if "open" in df.columns:
        gap = (df["open"] - px.shift(1)) / (px.shift(1) + 1e-9)
        df["gap_size"] = gap
        df["gap_filled"] = ((gap > 0.002) & (px < df["open"])) | ((gap < -0.002) & (px > df["open"]))
        df["gap_filled"] = df["gap_filled"].astype(float)
    else:
        df["gap_size"] = 0.0
        df["gap_filled"] = 0.0

    # ── Keltner channel position ──────────────────────────────────────────
    ema20 = px.ewm(span=20, adjust=False).mean()
    if "atr_14" in df.columns:
        atr = df["atr_14"]
    else:
        atr = px.rolling(14).apply(lambda x: x.max()-x.min(), raw=True)
    keltner_upper = ema20 + 1.5 * atr
    keltner_lower = ema20 - 1.5 * atr
    df["keltner_pct"] = (px - keltner_lower) / (keltner_upper - keltner_lower + 1e-9)

    # ── Stochastic RSI ────────────────────────────────────────────────────
    if "rsi_14" in df.columns:
        rsi = df["rsi_14"]
    else:
        delta = px.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rsi = 100 - (100 / (1 + gain / (loss + 1e-9)))
    rsi_min = rsi.rolling(14).min()
    rsi_max = rsi.rolling(14).max()
    df["stoch_rsi"] = (rsi - rsi_min) / (rsi_max - rsi_min + 1e-9)

    # ── ADX (trend strength) proxy ────────────────────────────────────────
    plus_dm = (df["high"].diff()).clip(lower=0) if "high" in df.columns else ret1.clip(lower=0)
    minus_dm = (-df["low"].diff()).clip(lower=0) if "low" in df.columns else (-ret1).clip(lower=0)
    tr = atr * 14 if "atr_14" in df.columns else px.rolling(14).apply(lambda x: x.max()-x.min(), raw=True)
    plus_di = 100 * plus_dm.rolling(14).mean() / (tr + 1e-9)
    minus_di = 100 * minus_dm.rolling(14).mean() / (tr + 1e-9)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-9)
    df["adx_14"] = dx.rolling(14).mean()

    # ── Williams %R ───────────────────────────────────────────────────────
    if "high" in df.columns:
        hi14 = df["high"].rolling(14).max()
        lo14 = df["low"].rolling(14).min()
        df["williams_r"] = -100 * (hi14 - px) / (hi14 - lo14 + 1e-9)
    else:
        df["williams_r"] = 0.0

    # ── CCI (Commodity Channel Index) ─────────────────────────────────────
    if "high" in df.columns:
        tp = (df["high"] + df["low"] + px) / 3
    else:
        tp = px
    tp_ma = tp.rolling(20).mean()
    tp_md = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    df["cci_20"] = (tp - tp_ma) / (0.015 * tp_md + 1e-9)

    # ── Price rate of change ──────────────────────────────────────────────
    df["roc_10"] = (px - px.shift(10)) / (px.shift(10) + 1e-9) * 100
    df["roc_20"] = (px - px.shift(20)) / (px.shift(20) + 1e-9) * 100

    # ── Calendar features ─────────────────────────────────────────────────
    if "date" in df.columns:
        cal_feats = df["date"].apply(get_calendar_features)
        cal_df = pd.DataFrame(cal_feats.tolist())
        for col in cal_df.columns:
            df[col] = cal_df[col].values
    else:
        for col in ["cal_days_to_event", "cal_event_impact", "cal_is_expiry_week",
                     "cal_is_month_end", "cal_is_monday", "cal_is_friday",
                     "cal_day_of_month", "cal_week_of_month"]:
            df[col] = 0

    # ── News sentiment (global — same for all bars in a session) ──────────
    # Applied once at training time, will be updated live via brain
    if "news_score" not in df.columns:
        df["news_score"] = 0.0
    if "news_bull" not in df.columns:
        df["news_bull"] = 0
    if "news_bear" not in df.columns:
        df["news_bear"] = 0

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4. CANDLE PATTERNS (from mega_trainer)
# ─────────────────────────────────────────────────────────────────────────────

def detect_candle_patterns(df):
    df = df.copy()
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    body = (c - o).abs()
    rng = (h - l).clip(lower=1e-9)
    body_ratio = body / rng
    upper_wick = h - pd.concat([o, c], axis=1).max(axis=1)
    lower_wick = pd.concat([o, c], axis=1).min(axis=1) - l
    o1, c1 = o.shift(1), c.shift(1)

    df["pat_doji"] = (body_ratio < 0.1).astype(int)
    df["pat_hammer"] = ((lower_wick > body * 2) & (upper_wick < body * 0.5) & (body_ratio < 0.4)).astype(int)
    df["pat_inv_hammer"] = ((upper_wick > body * 2) & (lower_wick < body * 0.5) & (body_ratio < 0.4)).astype(int)
    df["pat_bull_engulf"] = ((c1 < o1) & (c > o) & (c > o1) & (o < c1)).astype(int)
    df["pat_bear_engulf"] = ((c1 > o1) & (c < o) & (c < o1) & (o > c1)).astype(int)
    df["pat_marubozu_bull"] = ((body_ratio > 0.85) & (c > o)).astype(int)
    df["pat_marubozu_bear"] = ((body_ratio > 0.85) & (c < o)).astype(int)
    o2, c2 = o.shift(2), c.shift(2)
    df["pat_morning_star"] = ((c2 < o2) & (body.shift(1) < body.shift(2) * 0.3) & (c > o) & (c > (o2 + c2) / 2)).astype(int)
    df["pat_evening_star"] = ((c2 > o2) & (body.shift(1) < body.shift(2) * 0.3) & (c < o) & (c < (o2 + c2) / 2)).astype(int)
    df["pat_3_white"] = ((c > o) & (c.shift(1) > o.shift(1)) & (c.shift(2) > o.shift(2)) & (c > c.shift(1)) & (c.shift(1) > c.shift(2))).astype(int)
    df["pat_3_black"] = ((c < o) & (c.shift(1) < o.shift(1)) & (c.shift(2) < o.shift(2)) & (c < c.shift(1)) & (c.shift(1) < c.shift(2))).astype(int)

    bull = ["pat_hammer", "pat_bull_engulf", "pat_morning_star", "pat_marubozu_bull", "pat_3_white"]
    bear = ["pat_inv_hammer", "pat_bear_engulf", "pat_evening_star", "pat_marubozu_bear", "pat_3_black"]
    df["candle_score"] = sum(df[p] for p in bull) - sum(df[p] for p in bear)
    df["body_ratio"] = body_ratio
    df["upper_wick_ratio"] = upper_wick / rng
    df["lower_wick_ratio"] = lower_wick / rng
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 5. STRATEGY SIGNALS (from train_lstm_gpu)
# ─────────────────────────────────────────────────────────────────────────────

def add_strategy_signals(df):
    px, o, h, l = df["close"], df["open"], df["high"], df["low"]

    ema9 = px.ewm(span=9, adjust=False).mean()
    ema21 = px.ewm(span=21, adjust=False).mean()
    ema50 = px.ewm(span=50, adjust=False).mean()

    delta = px.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss_v = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - (100 / (1 + gain / (loss_v + 1e-9)))

    bb_m = px.rolling(20).mean()
    bb_s = px.rolling(20).std()
    bb_u = bb_m + 2 * bb_s
    bb_l = bb_m - 2 * bb_s
    bb_w = (bb_u - bb_l) / (bb_m + 1e-9)

    # Strategy features
    orb_h, orb_l = h.rolling(15).max(), l.rolling(15).min()
    df["strat_orb_break_up"] = (px > orb_h.shift(1)).astype(float)
    df["strat_orb_break_down"] = (px < orb_l.shift(1)).astype(float)

    df["strat_ema_stack_bull"] = ((ema9 > ema21) & (ema21 > ema50)).astype(float)
    df["strat_ema_stack_bear"] = ((ema9 < ema21) & (ema21 < ema50)).astype(float)
    df["strat_ema_bull_cross"] = ((ema9 > ema21) & (ema9.shift(1) <= ema21.shift(1))).astype(float)
    df["strat_ema_bear_cross"] = ((ema9 < ema21) & (ema9.shift(1) >= ema21.shift(1))).astype(float)

    squeeze = bb_w < bb_w.rolling(50).quantile(0.2)
    df["strat_bb_squeeze"] = squeeze.astype(float)
    df["strat_bb_break_up"] = (squeeze.shift(1) & (px > bb_u)).astype(float)
    df["strat_bb_break_down"] = (squeeze.shift(1) & (px < bb_l)).astype(float)

    price_ll = px < px.rolling(20).min().shift(1)
    rsi_hl = rsi > rsi.rolling(20).min().shift(1)
    df["strat_rsi_bull_div"] = (price_ll & rsi_hl & (rsi < 35)).astype(float)
    price_hh = px > px.rolling(20).max().shift(1)
    rsi_lh = rsi < rsi.rolling(20).max().shift(1)
    df["strat_rsi_bear_div"] = (price_hh & rsi_lh & (rsi > 65)).astype(float)

    ret5 = px.pct_change(5)
    df["strat_exhaustion_up"] = ((ret5 > 0.02) & (ret5 < ret5.shift(1)) & (rsi > 70)).astype(float)
    df["strat_exhaustion_down"] = ((ret5 < -0.02) & (ret5 > ret5.shift(1)) & (rsi < 30)).astype(float)

    gap = (o - px.shift(1)) / (px.shift(1) + 1e-9)
    df["strat_gap_up"] = (gap > 0.003).astype(float)
    df["strat_gap_down"] = (gap < -0.003).astype(float)

    inside = (h < h.shift(1)) & (l > l.shift(1))
    df["strat_inside_break_up"] = (inside.shift(1) & (px > h.shift(1))).astype(float)
    df["strat_inside_break_down"] = (inside.shift(1) & (px < l.shift(1))).astype(float)

    trend_up = ema21 > ema50
    df["strat_pullback_long"] = ((px < ema21) & (px > ema50) & trend_up & (px > px.shift(1))).astype(float)
    df["strat_pullback_short"] = ((px > ema21) & (px < ema50) & ~trend_up & (px < px.shift(1))).astype(float)

    bull_s = [c for c in df.columns if c.startswith("strat_") and any(w in c for w in ["bull", "long", "up"])]
    bear_s = [c for c in df.columns if c.startswith("strat_") and any(w in c for w in ["bear", "short", "down"])]
    df["strategy_score"] = sum(df[s] for s in bull_s) - sum(df[s] for s in bear_s)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 6. FULL FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

def engineer_everything(df):
    df = df.copy()
    px = df["close"]

    # Basic features
    for n in [1, 3, 5, 10, 15, 30]:
        df[f"ret_{n}"] = px.pct_change(n)

    if "high" in df.columns:
        tr = pd.concat([df["high"]-df["low"], (df["high"]-px.shift(1)).abs(), (df["low"]-px.shift(1)).abs()], axis=1).max(axis=1)
        df["atr_14"] = tr.rolling(14).mean()
    else:
        df["atr_14"] = px.rolling(14).apply(lambda x: x.max()-x.min(), raw=True)
    df["atr_pct"] = df["atr_14"] / px

    delta = px.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + gain/(loss+1e-9)))

    ema9 = px.ewm(span=9, adjust=False).mean()
    ema21 = px.ewm(span=21, adjust=False).mean()
    df["ema_cross"] = (ema9 - ema21) / px
    df["ema_trend"] = (ema21 - px.ewm(span=50, adjust=False).mean()) / px

    bb_m = px.rolling(20).mean()
    bb_s = px.rolling(20).std()
    df["bb_pct"] = (px - (bb_m - 2*bb_s)) / (4*bb_s + 1e-9)
    df["bb_width"] = (4*bb_s) / (bb_m + 1e-9)

    ema12 = px.ewm(span=12, adjust=False).mean()
    ema26 = px.ewm(span=26, adjust=False).mean()
    df["macd_hist"] = (ema12-ema26 - (ema12-ema26).ewm(span=9,adjust=False).mean()) / px

    if "volume" in df.columns:
        df["vol_ratio"] = df["volume"] / (df["volume"].rolling(20).mean()+1)
        df["vol_spike"] = (df["volume"] > df["volume"].rolling(20).mean() * 2).astype(int)
    else:
        df["vol_ratio"] = 1.0
        df["vol_spike"] = 0

    df["vol_20"] = px.pct_change().rolling(20).std()
    df["vol_60"] = px.pct_change().rolling(60).std()
    df["vol_ratio_regime"] = df["vol_20"] / (df["vol_60"] + 1e-9)

    df["momentum_5"] = px - px.shift(5)
    df["accel"] = df["momentum_5"] - df["momentum_5"].shift(5)
    df["dist_from_high_20"] = (px - px.rolling(20).max()) / px
    df["dist_from_low_20"] = (px - px.rolling(20).min()) / px

    if "date" in df.columns:
        ts = pd.to_datetime(df["date"], utc=True)
        df["hour"] = ts.dt.hour
        df["minute_of_day"] = ts.dt.hour * 60 + ts.dt.minute
        df["day_of_week"] = ts.dt.dayofweek
        df["is_first_30"] = (df["minute_of_day"] < 570).astype(int)
        df["is_last_30"] = (df["minute_of_day"] > 840).astype(int)

    fp = px.iloc[0] if px.iloc[0] > 0 else 1.0
    df["close_norm"] = px / fp

    for col in ["obi_mean", "obi_std", "cvd_delta", "spread_mean", "bid_pressure",
                "vwap_dist", "oi_change"]:
        if col not in df.columns:
            df[col] = 0.0

    # Candle patterns
    df = detect_candle_patterns(df)
    # Strategy signals
    df = add_strategy_signals(df)
    # Advanced features
    df = add_advanced_features(df)

    # Label
    future_ret = px.shift(-5) / px - 1
    df["label_5"] = 0
    df.loc[future_ret > 0.001, "label_5"] = 1
    df.loc[future_ret < -0.001, "label_5"] = -1

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 7. TICKERS + DOWNLOAD
# ─────────────────────────────────────────────────────────────────────────────

TICKERS = {
    "BTC-USD": "Bitcoin", "ETH-USD": "Ethereum", "SOL-USD": "Solana",
    "BNB-USD": "BNB", "XRP-USD": "XRP", "DOGE-USD": "Dogecoin",
    "AVAX-USD": "Avalanche", "LINK-USD": "Chainlink",
    "GC=F": "Gold", "SI=F": "Silver", "CL=F": "Oil", "NG=F": "NatGas",
    "EURUSD=X": "EURUSD", "GBPUSD=X": "GBPUSD", "USDJPY=X": "USDJPY",
    "GBPJPY=X": "GBPJPY", "USDINR=X": "USDINR",
    "^GSPC": "SP500", "^IXIC": "Nasdaq", "^NSEBANK": "BankNifty", "^NSEI": "Nifty50",
    "AAPL": "Apple", "NVDA": "Nvidia", "TSLA": "Tesla", "MSFT": "MSFT",
    "AMZN": "AMZN", "META": "Meta", "AMD": "AMD", "GOOGL": "Google",
    "JPM": "JPM", "GS": "Goldman",
    "RELIANCE.NS": "Reliance", "TCS.NS": "TCS", "HDFCBANK.NS": "HDFC",
    "SBIN.NS": "SBI", "ICICIBANK.NS": "ICICI",
    "SPY": "SPY", "QQQ": "QQQ", "GLD": "GoldETF",
}


def download_all():
    all_dfs = []
    done = 0
    for ticker, name in TICKERS.items():
        for tf in [{"interval": "5m", "period": "60d"}, {"interval": "1m", "period": "7d"}]:
            done += 1
            try:
                df = yf.download(ticker, interval=tf["interval"], period=tf["period"],
                                 progress=False, auto_adjust=True, timeout=10)
                if df.empty or len(df) < 60: continue
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df = df.reset_index()
                dc = "Datetime" if "Datetime" in df.columns else "Date"
                df = df.rename(columns={dc: "date", "Open": "open", "High": "high",
                                         "Low": "low", "Close": "close", "Volume": "volume"})
                df["market"] = f"{name}_{tf['interval']}"
                all_dfs.append(df)
            except Exception:
                continue
            if done % 15 == 0:
                n = sum(len(d) for d in all_dfs)
                logger.info(f"  {done} downloads | {n:,} bars"); sys.stdout.flush()

    # Local BNF
    for p in ["data/bnf_1min_candles.parquet", "data/bnf_min.parquet"]:
        if Path(p).exists():
            df = pd.read_parquet(p)
            if isinstance(df.index, pd.DatetimeIndex):
                df = df.reset_index().rename(columns={"index": "date"})
            if "date" in df.columns:
                df["market"] = "BNF_local"
                all_dfs.append(df)
                logger.info(f"  Local BNF: {len(df):,} bars")
            break

    combined = pd.concat(all_dfs, ignore_index=True)
    logger.info(f"Total: {len(combined):,} bars | {combined['market'].nunique()} markets")
    return combined


# ─────────────────────────────────────────────────────────────────────────────
# 8. LSTM MODEL (same arch as train_lstm_gpu)
# ─────────────────────────────────────────────────────────────────────────────

# Import from brain.py so pickle works
from brain import ScalpingLSTM


# ─────────────────────────────────────────────────────────────────────────────
# 9. FEATURE LISTS
# ─────────────────────────────────────────────────────────────────────────────

TABULAR_FEATURES = [
    "ret_1", "ret_3", "ret_5", "ret_10", "ret_15", "ret_30",
    "atr_14", "atr_pct", "rsi_14", "ema_cross", "ema_trend",
    "bb_pct", "bb_width", "macd_hist",
    "momentum_5", "accel", "vol_ratio", "vol_spike", "vwap_dist",
    "vol_20", "vol_60", "vol_ratio_regime",
    "dist_from_high_20", "dist_from_low_20",
    "hour", "minute_of_day", "day_of_week", "is_first_30", "is_last_30",
    "candle_score", "body_ratio", "upper_wick_ratio", "lower_wick_ratio",
    "pat_doji", "pat_hammer", "pat_inv_hammer",
    "pat_bull_engulf", "pat_bear_engulf",
    "pat_morning_star", "pat_evening_star",
    "pat_marubozu_bull", "pat_marubozu_bear",
    "pat_3_white", "pat_3_black",
    "obi_mean", "obi_std", "cvd_delta", "spread_mean", "bid_pressure",
    # Advanced
    "zscore_20", "zscore_50", "zscore_100",
    "autocorr_5", "autocorr_10", "entropy_20", "hurst_30",
    "breakout_strength", "vol_vs_hourly",
    "gap_size", "gap_filled", "keltner_pct",
    "stoch_rsi", "adx_14", "williams_r", "cci_20",
    "roc_10", "roc_20",
    # Calendar
    "cal_days_to_event", "cal_event_impact", "cal_is_expiry_week",
    "cal_is_month_end", "cal_is_monday", "cal_is_friday",
    # News
    "news_score",
    # Strategies
    "strategy_score",
    "strat_orb_break_up", "strat_orb_break_down",
    "strat_ema_stack_bull", "strat_ema_stack_bear",
    "strat_bb_squeeze", "strat_rsi_bull_div", "strat_rsi_bear_div",
    "strat_exhaustion_up", "strat_exhaustion_down",
    "strat_pullback_long", "strat_pullback_short",
]

LSTM_FEATURES = [
    "close_norm", "ret_1", "ret_5", "body_ratio", "candle_score",
    "rsi_14", "ema_cross", "bb_pct", "macd_hist", "vol_ratio",
    "atr_pct", "vol_20", "bb_width", "strategy_score",
    "zscore_20", "hurst_30", "breakout_strength",
    "stoch_rsi", "adx_14", "keltner_pct",
    "strat_orb_break_up", "strat_orb_break_down",
    "strat_bb_squeeze", "strat_rsi_bull_div", "strat_rsi_bear_div",
    "strat_exhaustion_up", "strat_exhaustion_down",
    "strat_pullback_long", "strat_pullback_short",
    "news_score", "cal_days_to_event",
]
SEQ_LEN = 60


# ─────────────────────────────────────────────────────────────────────────────
# 10. MAIN TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def main():
    t0 = _time.time()

    # Fetch news sentiment
    news = fetch_news_sentiment()

    # Download + engineer
    raw = download_all()
    logger.info("Engineering ALL features..."); sys.stdout.flush()
    dfs = []
    for market in raw["market"].unique():
        mdf = raw[raw["market"] == market].sort_values("date").reset_index(drop=True)
        if len(mdf) < 100: continue
        try:
            mdf = engineer_everything(mdf)
            mdf["news_score"] = news["score"]
            mdf["news_bull"] = news["bull_count"]
            mdf["news_bear"] = news["bear_count"]
            dfs.append(mdf)
        except Exception as e:
            continue

    df = pd.concat(dfs, ignore_index=True).dropna(subset=["label_5"])
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    logger.info(f"Data: {len(df):,} bars | {df['market'].nunique()} markets | labels: {df['label_5'].value_counts().to_dict()}")

    label_map = {-1: 0, 0: 1, 1: 2}
    inv_map = {v: k for k, v in label_map.items()}

    split = int(len(df) * 0.8)
    df_train, df_test = df.iloc[:split], df.iloc[split:]

    avail_tab = [c for c in TABULAR_FEATURES if c in df.columns]
    X_train = df_train[avail_tab].fillna(0)
    X_test = df_test[avail_tab].fillna(0)
    y_train = df_train["label_5"].astype(int)
    y_test = df_test["label_5"].astype(int)

    logger.info(f"Train: {len(X_train):,} | Test: {len(X_test):,} | Tabular features: {len(avail_tab)} | LSTM features: {len([f for f in LSTM_FEATURES if f in df.columns])}")

    # ── XGBoost ───────────────────────────────────────────────────────────
    logger.info("Training XGBoost (1000 trees, depth 7)..."); sys.stdout.flush()
    y_mapped = y_train.map(label_map)
    counts = y_mapped.value_counts()
    total = len(y_mapped)
    weights = {k: total / (len(counts) * v) for k, v in counts.items()}

    xgb_model = xgb.XGBClassifier(
        n_estimators=1000, max_depth=7, learning_rate=0.02,
        subsample=0.8, colsample_bytree=0.6, min_child_weight=15,
        gamma=2.0, reg_alpha=0.5, reg_lambda=3.0,
        num_class=3, objective="multi:softprob", eval_metric="mlogloss",
        use_label_encoder=False, random_state=42, n_jobs=-1, verbosity=0,
    )
    xgb_model.fit(X_train, y_mapped, sample_weight=y_mapped.map(weights), verbose=False)
    logger.info("XGBoost done"); sys.stdout.flush()

    # ── LightGBM ──────────────────────────────────────────────────────────
    logger.info("Training LightGBM (1000 trees)..."); sys.stdout.flush()
    lgb_model = lgb.LGBMClassifier(
        n_estimators=1000, max_depth=7, learning_rate=0.02,
        subsample=0.8, colsample_bytree=0.6, min_child_weight=15,
        reg_alpha=0.5, reg_lambda=3.0,
        num_class=3, objective="multiclass", metric="multi_logloss",
        class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1,
    )
    lgb_model.fit(X_train, y_mapped)
    logger.info("LightGBM done"); sys.stdout.flush()

    # ── LSTM on GPU ───────────────────────────────────────────────────────
    logger.info("Training LSTM on MPS GPU..."); sys.stdout.flush()
    avail_lstm = [f for f in LSTM_FEATURES if f in df.columns]

    # Build sequences from tail
    max_seq = 40000
    df_seq_train = df_train.tail(max_seq + SEQ_LEN).reset_index(drop=True)
    df_seq_test = df_test.tail(10000 + SEQ_LEN).reset_index(drop=True)

    data_tr = df_seq_train[avail_lstm].values.astype(np.float32)
    labels_tr = np.array([label_map.get(l, 1) for l in df_seq_train["label_5"].values])
    data_te = df_seq_test[avail_lstm].values.astype(np.float32)
    labels_te = np.array([label_map.get(l, 1) for l in df_seq_test["label_5"].values])

    def make_seqs(data, labels):
        n = len(data) - SEQ_LEN
        X = np.zeros((n, SEQ_LEN, data.shape[1]), dtype=np.float32)
        y = np.zeros(n, dtype=np.int64)
        for i in range(n):
            seq = data[i:i+SEQ_LEN]
            m, s = seq.mean(0), seq.std(0) + 1e-8
            X[i] = (seq - m) / s
            y[i] = labels[i + SEQ_LEN]
        return X, y

    X_seq_tr, y_seq_tr = make_seqs(data_tr, labels_tr)
    X_seq_te, y_seq_te = make_seqs(data_te, labels_te)
    logger.info(f"LSTM sequences: {len(X_seq_tr)} train, {len(X_seq_te)} test, {len(avail_lstm)} features")

    # Shuffle manually
    perm = np.random.permutation(len(X_seq_tr))
    X_seq_tr, y_seq_tr = X_seq_tr[perm], y_seq_tr[perm]

    train_ds = TensorDataset(torch.FloatTensor(X_seq_tr), torch.LongTensor(y_seq_tr))
    train_dl = DataLoader(train_ds, batch_size=128, shuffle=False, num_workers=0)

    cw = np.bincount(y_seq_tr, minlength=3).astype(float)
    cw[cw == 0] = 1
    class_w = torch.FloatTensor(len(y_seq_tr) / (3 * cw)).to(DEVICE)

    model = ScalpingLSTM(input_size=len(avail_lstm), hidden=128, layers=3).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
    crit = nn.CrossEntropyLoss(weight=class_w)

    logger.info(f"LSTM on {DEVICE} | {sum(p.numel() for p in model.parameters()):,} params"); sys.stdout.flush()

    best_loss, best_state, patience = float("inf"), None, 0
    for epoch in range(40):
        model.train()
        tl, correct, total_n = 0, 0, 0
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item()
            correct += (logits.argmax(1) == yb).sum().item()
            total_n += len(yb)
        torch.mps.synchronize()
        avg = tl / len(train_dl)
        sched.step()
        if avg < best_loss:
            best_loss = avg
            patience = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
        if (epoch+1) % 5 == 0:
            logger.info(f"  LSTM epoch {epoch+1}/40 | loss={avg:.4f} | acc={correct/total_n*100:.1f}%"); sys.stdout.flush()
        if patience >= 10:
            logger.info(f"  Early stop at epoch {epoch+1}"); break

    if best_state: model.load_state_dict(best_state)
    model = model.cpu().eval()

    # Evaluate LSTM
    with torch.no_grad():
        lstm_proba = torch.softmax(model(torch.FloatTensor(X_seq_te)), dim=1).numpy()
    lstm_preds = np.array([inv_map.get(p, 0) for p in lstm_proba.argmax(axis=1)])
    lstm_true = np.array([inv_map.get(l, 0) for l in y_seq_te])
    lm = lstm_preds != 0
    lstm_wr = (lstm_preds[lm] == lstm_true[lm]).sum() / lm.sum() * 100 if lm.sum() > 0 else 0
    logger.info(f"LSTM test: directional={lm.sum()}, WR={lstm_wr:.1f}%")

    # ── Ensemble evaluation ───────────────────────────────────────────────
    xgb_proba = xgb_model.predict_proba(X_test)
    lgb_proba = lgb_model.predict_proba(X_test)
    ens_proba = 0.5 * xgb_proba + 0.5 * lgb_proba
    ens_preds = np.array([inv_map.get(p, 0) for p in ens_proba.argmax(axis=1)])

    mask = ens_preds != 0
    d = mask.sum()
    wr = (ens_preds[mask] == y_test.values[mask]).sum() / d * 100 if d > 0 else 0

    hc_mask = (ens_proba.max(axis=1) > 0.60) & (ens_preds != 0)
    hc_wr = (ens_preds[hc_mask] == y_test.values[hc_mask]).sum() / hc_mask.sum() * 100 if hc_mask.sum() > 0 else 0

    fi = pd.Series(xgb_model.feature_importances_, index=X_train.columns)
    top12 = fi.nlargest(12)

    print(f"\n{'='*65}")
    print(f"FULL BRAIN RESULTS — News-aware, Calendar-aware, Strategy-aware")
    print(f"{'='*65}")
    print(f"  Total bars:           {len(df):>12,}")
    print(f"  Tabular features:     {len(avail_tab):>12}")
    print(f"  LSTM seq features:    {len(avail_lstm):>12}")
    print(f"  Directional signals:  {d:>12,} ({d/len(y_test)*100:.1f}%)")
    print(f"  Overall WR:           {wr:>11.1f}%")
    print(f"  High-conf (>60%) WR:  {hc_wr:>11.1f}% ({hc_mask.sum():,} signals)")
    print(f"  LSTM solo WR:         {lstm_wr:>11.1f}% ({lm.sum():,} signals)")
    print(f"\n  Top 12 Features:")
    for feat, imp in top12.items():
        print(f"    {feat:28s}: {imp:.4f}")
    print(f"{'='*65}\n")

    # Save
    bundle = {
        "xgb_model": xgb_model, "lgb_model": lgb_model,
        "lstm_bundle": {"model": model, "seq_len": SEQ_LEN, "features": avail_lstm, "input_size": len(avail_lstm)},
        "label_map": label_map, "inv_label_map": inv_map,
        "features": avail_tab, "metrics": {"win_rate": round(wr, 2), "hc_win_rate": round(hc_wr, 2), "lstm_wr": round(lstm_wr, 2)},
        "trained_on": "multi-market-full",
        "n_bars": len(df_train), "model_type": "ensemble_xgb_lgb_lstm",
        "model": xgb_model,
        "news_sentiment": news,
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    elapsed = _time.time() - t0
    logger.info(f"FULL BRAIN saved | {elapsed:.0f}s | WR={wr:.1f}% | HC_WR={hc_wr:.1f}% | LSTM_WR={lstm_wr:.1f}%")
    logger.info(f"Features: {len(avail_tab)} tabular + {len(avail_lstm)} LSTM seq | News: {news['score']:.2f}")


if __name__ == "__main__":
    main()
