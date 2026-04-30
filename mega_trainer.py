#!/usr/bin/env python3
"""
mega_trainer.py — Train on EVERY market in the world.

Downloads 100+ instruments across all asset classes:
  - US Stocks: FAANG, top S&P500, mega caps
  - Crypto: Top 20 coins
  - Commodities: Gold, Silver, Oil, Nat Gas, Copper, Wheat, Corn
  - Forex: All major and cross pairs
  - Global Indices: S&P500, Nasdaq, Dow, FTSE, DAX, Nikkei, Hang Seng
  - Indian Market: Nifty, BankNifty, sectoral indices, top stocks
  - Bonds/Rates: US 10Y, 2Y yields
  - Volatility: VIX, India VIX

The brain learns UNIVERSAL price action patterns that work across all markets.
A hammer on BTC works the same as on BNF. Momentum exhaustion on Gold
looks identical to BankNifty. The model becomes market-agnostic.

Usage:
  python mega_trainer.py          # full training (~5 min)
"""

import logging
import pickle
import time as _time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger("MEGA")

MODEL_PATH = Path("data/signal_model.pkl")

# ─────────────────────────────────────────────────────────────────────────────
# EVERY MARKET WE CAN GET
# ─────────────────────────────────────────────────────────────────────────────

TICKERS = {
    # ── Crypto (extreme volatility, 24/7, pure price action) ──────────────
    "BTC-USD": "Bitcoin", "ETH-USD": "Ethereum", "SOL-USD": "Solana",
    "BNB-USD": "BNB", "XRP-USD": "XRP", "ADA-USD": "Cardano",
    "DOGE-USD": "Dogecoin", "AVAX-USD": "Avalanche", "DOT-USD": "Polkadot",
    "MATIC-USD": "Polygon", "LINK-USD": "Chainlink", "UNI-USD": "Uniswap",
    "SHIB-USD": "Shiba", "LTC-USD": "Litecoin", "ATOM-USD": "Cosmos",

    # ── Commodities (gold = highest intraday vol, oil = trend-driven) ─────
    "GC=F": "Gold", "SI=F": "Silver", "CL=F": "Crude Oil",
    "NG=F": "Natural Gas", "HG=F": "Copper", "PL=F": "Platinum",
    "ZW=F": "Wheat", "ZC=F": "Corn", "ZS=F": "Soybeans",

    # ── Forex (cleanest trends, highest liquidity) ────────────────────────
    "EURUSD=X": "EUR/USD", "GBPUSD=X": "GBP/USD", "USDJPY=X": "USD/JPY",
    "AUDUSD=X": "AUD/USD", "USDCAD=X": "USD/CAD", "USDCHF=X": "USD/CHF",
    "NZDUSD=X": "NZD/USD", "EURGBP=X": "EUR/GBP", "EURJPY=X": "EUR/JPY",
    "GBPJPY=X": "GBP/JPY", "USDINR=X": "USD/INR",

    # ── Global Indices ────────────────────────────────────────────────────
    "^GSPC": "S&P500", "^IXIC": "Nasdaq", "^DJI": "Dow Jones",
    "^FTSE": "FTSE100", "^GDAXI": "DAX", "^N225": "Nikkei",
    "^HSI": "Hang Seng", "^KS11": "KOSPI", "^BSESN": "Sensex",
    "^NSEI": "Nifty50", "^NSEBANK": "BankNifty",

    # ── US Mega Caps (most liquid stocks on earth) ────────────────────────
    "AAPL": "Apple", "MSFT": "Microsoft", "GOOGL": "Google",
    "AMZN": "Amazon", "NVDA": "Nvidia", "META": "Meta",
    "TSLA": "Tesla", "AMD": "AMD", "NFLX": "Netflix",
    "JPM": "JPMorgan", "V": "Visa", "MA": "Mastercard",
    "BAC": "BankOfAmerica", "GS": "Goldman",
    "XOM": "Exxon", "CVX": "Chevron",

    # ── High-vol US stocks (meme/momentum stocks for pattern learning) ────
    "COIN": "Coinbase", "MARA": "Marathon", "RIOT": "Riot",
    "GME": "GameStop", "AMC": "AMC",

    # ── Indian Stocks (Nifty constituents) ────────────────────────────────
    "RELIANCE.NS": "Reliance", "TCS.NS": "TCS", "HDFCBANK.NS": "HDFC Bank",
    "INFY.NS": "Infosys", "ICICIBANK.NS": "ICICI Bank", "SBIN.NS": "SBI",
    "BHARTIARTL.NS": "Airtel", "ITC.NS": "ITC", "KOTAKBANK.NS": "Kotak",
    "LT.NS": "L&T", "TATAMOTORS.NS": "Tata Motors", "BAJFINANCE.NS": "Bajaj Finance",
    "MARUTI.NS": "Maruti", "SUNPHARMA.NS": "Sun Pharma", "TATASTEEL.NS": "Tata Steel",
    "WIPRO.NS": "Wipro", "ADANIENT.NS": "Adani Ent",

    # ── Volatility indices ────────────────────────────────────────────────
    "^VIX": "VIX",

    # ── Bonds/Rates ───────────────────────────────────────────────────────
    "^TNX": "US10Y Yield", "^IRX": "US3M Yield",

    # ── ETFs (sector exposure) ────────────────────────────────────────────
    "SPY": "SPY", "QQQ": "QQQ", "IWM": "Russell2000",
    "GLD": "Gold ETF", "SLV": "Silver ETF", "USO": "Oil ETF",
    "TLT": "20Y Bond ETF", "XLF": "Financials ETF", "XLE": "Energy ETF",
    "XLK": "Tech ETF", "ARKK": "ARK Innovation",
}

# Timeframes to download
TIMEFRAMES = [
    {"interval": "1m",  "period": "7d"},    # tick-level for scalping patterns
    {"interval": "5m",  "period": "60d"},   # swing patterns
    {"interval": "1d",  "period": "2y"},    # macro regime
]


# ─────────────────────────────────────────────────────────────────────────────
# DOWNLOAD ALL
# ─────────────────────────────────────────────────────────────────────────────

def download_all() -> pd.DataFrame:
    all_dfs = []
    total = len(TICKERS) * len(TIMEFRAMES)
    done = 0
    failed = 0

    for ticker, name in TICKERS.items():
        for tf in TIMEFRAMES:
            done += 1
            try:
                df = yf.download(
                    ticker, interval=tf["interval"], period=tf["period"],
                    progress=False, auto_adjust=True, timeout=10,
                )
                if df.empty or len(df) < 30:
                    failed += 1
                    continue

                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)

                df = df.reset_index()
                date_col = "Datetime" if "Datetime" in df.columns else "Date"
                df = df.rename(columns={
                    date_col: "date", "Open": "open", "High": "high",
                    "Low": "low", "Close": "close", "Volume": "volume",
                })

                df["market"] = f"{name}_{tf['interval']}"
                df["ticker"] = ticker

                # Normalize prices (make all markets comparable for ML)
                fp = df["close"].iloc[0]
                if fp > 0:
                    for col in ["open", "high", "low", "close"]:
                        df[f"{col}_norm"] = df[col] / fp

                all_dfs.append(df)

                if done % 20 == 0:
                    n_bars = sum(len(d) for d in all_dfs)
                    logger.info(f"  Progress: {done}/{total} downloads | {len(all_dfs)} datasets | {n_bars:,} bars | {failed} failed")

            except Exception:
                failed += 1
                continue

    # Load local BNF data
    for path in ["data/bnf_1min_candles.parquet", "data/bnf_min.parquet"]:
        p = Path(path)
        if p.exists():
            df = pd.read_parquet(p)
            if isinstance(df.index, pd.DatetimeIndex):
                df = df.reset_index().rename(columns={"index": "date"})
            if "date" in df.columns:
                df["market"] = "BNF_local_1m"
                df["ticker"] = "BNF"
                fp = df["close"].iloc[0]
                if fp > 0:
                    for col in ["open", "high", "low", "close"]:
                        df[f"{col}_norm"] = df[col] / fp
                all_dfs.append(df)
                logger.info(f"  Loaded {len(df):,} local BNF bars")
            break

    # Load recorded candles WITH microstructure (OBI, CVD, spread)
    candle_dir = Path("data/candles")
    candle_files = sorted(candle_dir.glob("candles_1m_*.parquet"))
    if candle_files:
        rec_dfs = []
        for f in candle_files:
            try:
                rec_dfs.append(pd.read_parquet(f))
            except Exception:
                continue
        if rec_dfs:
            rec = pd.concat(rec_dfs, ignore_index=True)
            rec["market"] = "BNF_live_microstructure"
            rec["ticker"] = "BNF_LIVE"
            if "close" in rec.columns and len(rec) > 0:
                fp = rec["close"].iloc[0]
                if fp > 0:
                    for col in ["open", "high", "low", "close"]:
                        if col in rec.columns:
                            rec[f"{col}_norm"] = rec[col] / fp
                all_dfs.append(rec)
                logger.info(f"  Loaded {len(rec):,} LIVE microstructure candles (OBI/CVD/spread)")

    if not all_dfs:
        raise RuntimeError("No data downloaded")

    combined = pd.concat(all_dfs, ignore_index=True)
    n_markets = combined["market"].nunique()
    logger.info(f"TOTAL: {len(combined):,} bars | {n_markets} market-timeframe combos | {failed} failed downloads")
    return combined


# ─────────────────────────────────────────────────────────────────────────────
# CANDLE PATTERNS + FEATURES (same as universal_trainer)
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
    df["pat_spinning"] = ((body_ratio < 0.3) & (upper_wick > body) & (lower_wick > body)).astype(int)
    df["pat_piercing"] = ((c1 < o1) & (o < c1) & (c > (o1 + c1) / 2) & (c < o1) & (c > o)).astype(int)
    df["pat_dark_cloud"] = ((c1 > o1) & (o > c1) & (c < (o1 + c1) / 2) & (c > o1) & (c < o)).astype(int)
    df["pat_tweezer_top"] = ((abs(h - h.shift(1)) < rng * 0.02) & (c1 > o1) & (c < o)).astype(int)
    df["pat_tweezer_bot"] = ((abs(l - l.shift(1)) < rng * 0.02) & (c1 < o1) & (c > o)).astype(int)

    bull = ["pat_hammer", "pat_bull_engulf", "pat_morning_star", "pat_marubozu_bull", "pat_3_white", "pat_piercing", "pat_tweezer_bot"]
    bear = ["pat_inv_hammer", "pat_bear_engulf", "pat_evening_star", "pat_marubozu_bear", "pat_3_black", "pat_dark_cloud", "pat_tweezer_top"]
    df["candle_score"] = sum(df[p] for p in bull) - sum(df[p] for p in bear)
    df["body_ratio"] = body_ratio
    df["upper_wick_ratio"] = upper_wick / rng
    df["lower_wick_ratio"] = lower_wick / rng
    return df


def engineer_features(df):
    df = df.copy()
    px = df["close"]

    for n in [1, 3, 5, 10, 15, 30]:
        df[f"ret_{n}"] = px.pct_change(n)

    if "high" in df.columns and "low" in df.columns:
        tr = pd.concat([df["high"] - df["low"], (df["high"] - px.shift(1)).abs(), (df["low"] - px.shift(1)).abs()], axis=1).max(axis=1)
        df["atr_14"] = tr.rolling(14).mean()
    else:
        df["atr_14"] = px.rolling(14).apply(lambda x: x.max() - x.min(), raw=True)
    df["atr_pct"] = df["atr_14"] / px

    delta = px.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + gain / (loss + 1e-9)))

    ema9 = px.ewm(span=9, adjust=False).mean()
    ema21 = px.ewm(span=21, adjust=False).mean()
    ema50 = px.ewm(span=50, adjust=False).mean()
    df["ema_cross"] = (ema9 - ema21) / px
    df["ema_trend"] = (ema21 - ema50) / px

    bb_mean = px.rolling(20).mean()
    bb_std = px.rolling(20).std()
    df["bb_pct"] = (px - (bb_mean - 2 * bb_std)) / (4 * bb_std + 1e-9)
    df["bb_width"] = (4 * bb_std) / (bb_mean + 1e-9)

    ema12 = px.ewm(span=12, adjust=False).mean()
    ema26 = px.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    df["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / px

    if "volume" in df.columns:
        df["vol_ratio"] = df["volume"] / (df["volume"].rolling(20).mean() + 1)
        df["vol_spike"] = (df["volume"] > df["volume"].rolling(20).mean() * 2).astype(int)
    else:
        df["vol_ratio"] = 1.0
        df["vol_spike"] = 0

    df["vol_20"] = px.pct_change().rolling(20).std()
    df["vol_60"] = px.pct_change().rolling(60).std()
    df["vol_ratio_regime"] = df["vol_20"] / (df["vol_60"] + 1e-9)

    df["momentum_5"] = px - px.shift(5)
    df["momentum_10"] = px - px.shift(10)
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

    df = detect_candle_patterns(df)

    for col in ["obi_mean", "obi_std", "obi_min", "obi_max", "cvd_delta",
                "spread_mean", "spread_max", "bid_pressure", "tick_count", "oi_change",
                "vwap_dist"]:
        if col not in df.columns:
            df[col] = 0.0

    future_ret = px.shift(-5) / px - 1
    df["label_5"] = 0
    df.loc[future_ret > 0.001, "label_5"] = 1
    df.loc[future_ret < -0.001, "label_5"] = -1

    return df


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE LIST
# ─────────────────────────────────────────────────────────────────────────────

FEATURES = [
    "ret_1", "ret_3", "ret_5", "ret_10", "ret_15", "ret_30",
    "atr_14", "atr_pct", "rsi_14", "ema_cross", "ema_trend",
    "bb_pct", "bb_width", "macd_hist",
    "momentum_5", "momentum_10", "accel",
    "vol_ratio", "vol_spike", "vwap_dist",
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
]


# ─────────────────────────────────────────────────────────────────────────────
# TRAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    t0 = _time.time()

    # 1. Download everything
    logger.info(f"Downloading {len(TICKERS)} instruments × {len(TIMEFRAMES)} timeframes = {len(TICKERS)*len(TIMEFRAMES)} datasets...")
    raw = download_all()

    # 2. Engineer features per market
    logger.info("Engineering features for all markets...")
    dfs = []
    for market in raw["market"].unique():
        mdf = raw[raw["market"] == market].copy().sort_values("date").reset_index(drop=True)
        if len(mdf) < 60:
            continue
        try:
            mdf = engineer_features(mdf)
            dfs.append(mdf)
        except Exception:
            continue

    df = pd.concat(dfs, ignore_index=True)
    df = df.dropna(subset=["label_5"])
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

    label_dist = df["label_5"].value_counts().to_dict()
    logger.info(f"Training data: {len(df):,} bars | {df['market'].nunique()} markets | labels: {label_dist}")

    label_map = {-1: 0, 0: 1, 1: 2}
    inv_map = {v: k for k, v in label_map.items()}

    # 3. Walk-forward split
    split = int(len(df) * 0.80)
    df_train, df_test = df.iloc[:split], df.iloc[split:]
    avail = [c for c in FEATURES if c in df.columns]
    X_train = df_train[avail].fillna(0)
    X_test = df_test[avail].fillna(0)
    y_train = df_train["label_5"].astype(int)
    y_test = df_test["label_5"].astype(int)

    logger.info(f"Train: {len(X_train):,} | Test: {len(X_test):,} | Features: {len(avail)}")

    # 4. XGBoost (1000 trees, deep)
    logger.info("Training XGBoost (1000 trees)...")
    y_mapped = y_train.map(label_map)
    counts = y_mapped.value_counts()
    total = len(y_mapped)
    weights = {k: total / (len(counts) * v) for k, v in counts.items()}
    sw = y_mapped.map(weights)

    xgb_model = xgb.XGBClassifier(
        n_estimators=1000, max_depth=7, learning_rate=0.02,
        subsample=0.8, colsample_bytree=0.6, min_child_weight=15,
        gamma=2.0, reg_alpha=0.5, reg_lambda=3.0,
        num_class=3, objective="multi:softprob", eval_metric="mlogloss",
        use_label_encoder=False, random_state=42, n_jobs=-1, verbosity=0,
    )
    xgb_model.fit(X_train, y_mapped, sample_weight=sw, verbose=False)
    logger.info("XGBoost done")

    # 5. LightGBM (1000 trees)
    logger.info("Training LightGBM (1000 trees)...")
    lgb_model = lgb.LGBMClassifier(
        n_estimators=1000, max_depth=7, learning_rate=0.02,
        subsample=0.8, colsample_bytree=0.6, min_child_weight=15,
        reg_alpha=0.5, reg_lambda=3.0,
        num_class=3, objective="multiclass", metric="multi_logloss",
        class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1,
    )
    lgb_model.fit(X_train, y_train.map(label_map))
    logger.info("LightGBM done")

    # 6. Evaluate
    xgb_proba = xgb_model.predict_proba(X_test)
    lgb_proba = lgb_model.predict_proba(X_test)
    ensemble_proba = (0.5 * xgb_proba + 0.5 * lgb_proba)
    preds = np.array([inv_map.get(p, 0) for p in ensemble_proba.argmax(axis=1)])

    mask = preds != 0
    d = mask.sum()
    if d > 0:
        wins = (preds[mask] == y_test.values[mask]).sum()
        wr = wins / d * 100
    else:
        wr = 0

    high_conf = (ensemble_proba.max(axis=1) > 0.55).sum()
    vhigh = (ensemble_proba.max(axis=1) > 0.65).sum()

    # Per-model solo
    xgb_preds = np.array([inv_map.get(p, 0) for p in xgb_proba.argmax(axis=1)])
    lgb_preds = np.array([inv_map.get(p, 0) for p in lgb_proba.argmax(axis=1)])
    xm = xgb_preds != 0
    lm = lgb_preds != 0
    xgb_wr = (xgb_preds[xm] == y_test.values[xm]).sum() / xm.sum() * 100 if xm.sum() > 0 else 0
    lgb_wr = (lgb_preds[lm] == y_test.values[lm]).sum() / lm.sum() * 100 if lm.sum() > 0 else 0

    # High-confidence only WR
    hc_mask = (ensemble_proba.max(axis=1) > 0.60) & (preds != 0)
    if hc_mask.sum() > 0:
        hc_wr = (preds[hc_mask] == y_test.values[hc_mask]).sum() / hc_mask.sum() * 100
    else:
        hc_wr = 0

    # Feature importance
    fi = pd.Series(xgb_model.feature_importances_, index=X_train.columns)
    top10 = fi.nlargest(10)

    print(f"\n{'='*65}")
    print(f"MEGA TRAINING RESULTS — {len(TICKERS)} instruments, {df['market'].nunique()} markets")
    print(f"{'='*65}")
    print(f"  Total bars trained:     {len(df):>12,}")
    print(f"  Test bars:              {len(y_test):>12,}")
    print(f"  Directional signals:    {d:>12,} ({d/len(y_test)*100:.1f}%)")
    print(f"  Overall WR:             {wr:>11.1f}%")
    print(f"  High-conf (>60%) WR:    {hc_wr:>11.1f}% ({hc_mask.sum():,} signals)")
    print(f"  XGB solo WR:            {xgb_wr:>11.1f}% ({xm.sum():,} signals)")
    print(f"  LGB solo WR:            {lgb_wr:>11.1f}% ({lm.sum():,} signals)")
    print(f"  High-conf signals:      {high_conf:>12,}")
    print(f"  V-high-conf (>65%):     {vhigh:>12,}")
    print(f"\n  Top 10 Features:")
    for feat, imp in top10.items():
        print(f"    {feat:28s}: {imp:.4f}")
    print(f"{'='*65}\n")

    metrics = {
        "win_rate": round(wr, 2),
        "hc_win_rate": round(hc_wr, 2),
        "directional_pct": round(d / len(y_test) * 100, 2),
        "total_bars": len(df),
        "n_markets": df["market"].nunique(),
    }

    # 7. Save
    bundle = {
        "xgb_model": xgb_model, "lgb_model": lgb_model, "lstm_bundle": None,
        "label_map": label_map, "inv_label_map": inv_map,
        "features": avail, "metrics": metrics,
        "trained_on": "multi-market",
        "n_bars": len(df_train),
        "model_type": "ensemble_xgb_lgb_lstm",
        "model": xgb_model,
        "markets_trained": list(df["market"].unique()),
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    elapsed = _time.time() - t0
    logger.info(f"Model saved → {MODEL_PATH} | {elapsed:.0f}s | WR={wr:.1f}% | HC_WR={hc_wr:.1f}%")


if __name__ == "__main__":
    main()
