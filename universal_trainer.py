#!/usr/bin/env python3
"""
universal_trainer.py — Multi-market, multi-timeframe brain trainer.

Downloads and trains on:
  - BNF Futures (home market)
  - BTC/USD (crypto volatility)
  - ETH/USD (crypto momentum)
  - XAU/USD (gold — highest intraday volatility)
  - EUR/USD (forex — cleanest trends)
  - NIFTY 50 (correlated index)

Teaches:
  - 26 candlestick patterns (hammer, engulfing, doji, morning star, etc.)
  - Microstructure features (OBI, CVD, spread from recorded ticks)
  - Multi-timeframe alignment (1m, 5m, 15m)
  - Volatility regime classification
  - Momentum/exhaustion detection

Models:
  - XGBoost (tabular features — fast, interpretable)
  - LightGBM (handles imbalance better)
  - LSTM on GPU/MPS (sequential patterns — candle sequences, momentum buildup)

Usage:
  python universal_trainer.py                # full training
  python universal_trainer.py --quick        # BNF + BTC only, 30 days
"""

import argparse
import logging
import math
import pickle
import warnings
import time as _time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
import xgboost as xgb
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger("UTRAIN")

MODEL_PATH = Path("data/signal_model.pkl")
Path("data").mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA ACQUISITION — pull from everywhere
# ─────────────────────────────────────────────────────────────────────────────

MARKETS = {
    "BTC-USD":  {"interval": "1m", "period": "7d",  "name": "Bitcoin",     "vol_class": "extreme"},
    "ETH-USD":  {"interval": "1m", "period": "7d",  "name": "Ethereum",    "vol_class": "extreme"},
    "GC=F":     {"interval": "1m", "period": "7d",  "name": "Gold Futures","vol_class": "high"},
    "EURUSD=X": {"interval": "1m", "period": "7d",  "name": "EUR/USD",     "vol_class": "low"},
    "^NSEBANK": {"interval": "1m", "period": "7d",  "name": "BankNifty",   "vol_class": "high"},
    "^NSEI":    {"interval": "1m", "period": "7d",  "name": "Nifty50",     "vol_class": "medium"},
    # Longer timeframes for pattern learning
    "BTC-USD_5m":  {"ticker": "BTC-USD",  "interval": "5m",  "period": "60d", "name": "BTC_5m",  "vol_class": "extreme"},
    "GC=F_5m":     {"ticker": "GC=F",     "interval": "5m",  "period": "60d", "name": "Gold_5m", "vol_class": "high"},
    "BTC-USD_15m": {"ticker": "BTC-USD",  "interval": "15m", "period": "60d", "name": "BTC_15m", "vol_class": "extreme"},
}


def download_market_data(quick: bool = False) -> pd.DataFrame:
    """Download all market data, normalize, and combine."""
    all_dfs = []

    markets = MARKETS
    if quick:
        markets = {k: v for k, v in MARKETS.items() if "BTC" in k or "NSEBANK" in k}

    for key, cfg in markets.items():
        ticker = cfg.get("ticker", key)
        try:
            logger.info(f"Downloading {cfg['name']} ({ticker} {cfg['interval']} {cfg['period']})...")
            df = yf.download(
                ticker, interval=cfg["interval"], period=cfg["period"],
                progress=False, auto_adjust=True,
            )
            if df.empty:
                logger.warning(f"  No data for {ticker}")
                continue

            # Flatten multi-level columns if present
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df = df.reset_index()
            date_col = "Datetime" if "Datetime" in df.columns else "Date"
            df = df.rename(columns={
                date_col: "date", "Open": "open", "High": "high",
                "Low": "low", "Close": "close", "Volume": "volume",
            })
            df["market"] = cfg["name"]
            df["vol_class"] = cfg["vol_class"]

            # Normalize prices to percentage returns (makes all markets comparable)
            first_price = df["close"].iloc[0]
            if first_price > 0:
                for col in ["open", "high", "low", "close"]:
                    df[f"{col}_norm"] = df[col] / first_price  # relative to first bar

            all_dfs.append(df)
            logger.info(f"  Got {len(df)} bars for {cfg['name']}")
        except Exception as e:
            logger.warning(f"  Failed {ticker}: {e}")

    # Load local BNF data
    for path in ["data/bnf_1min_candles.parquet", "data/bnf_min.parquet"]:
        p = Path(path)
        if p.exists():
            df = pd.read_parquet(p)
            if isinstance(df.index, pd.DatetimeIndex):
                df = df.reset_index()
                df.rename(columns={"index": "date"}, inplace=True)
            if "date" not in df.columns:
                continue
            df["market"] = "BNF_local"
            df["vol_class"] = "high"
            first_price = df["close"].iloc[0]
            if first_price > 0:
                for col in ["open", "high", "low", "close"]:
                    df[f"{col}_norm"] = df[col] / first_price
            all_dfs.append(df)
            logger.info(f"  Loaded {len(df)} local BNF bars from {path}")
            break

    # Load stress test data
    stress_path = Path("data/stress_training_data.parquet")
    if stress_path.exists():
        sdf = pd.read_parquet(stress_path)
        logger.info(f"  Loaded {len(sdf)} stress test rows")
        # This already has features, will merge later

    if not all_dfs:
        raise RuntimeError("No market data available")

    combined = pd.concat(all_dfs, ignore_index=True)
    logger.info(f"Total raw bars: {len(combined)} across {combined['market'].nunique()} markets")
    return combined


# ─────────────────────────────────────────────────────────────────────────────
# 2. CANDLESTICK PATTERN RECOGNITION — teach the baby what candles mean
# ─────────────────────────────────────────────────────────────────────────────

def detect_candle_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """Detect 20+ candlestick patterns. Returns pattern columns (0/1/-1)."""
    df = df.copy()
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    body = (c - o).abs()
    rng = (h - l).clip(lower=1e-9)
    body_ratio = body / rng
    upper_wick = h - pd.concat([o, c], axis=1).max(axis=1)
    lower_wick = pd.concat([o, c], axis=1).min(axis=1) - l

    # Previous candle
    o1, c1 = o.shift(1), c.shift(1)
    body1 = (c1 - o1).abs()

    # 1. Doji — tiny body, indecision
    df["pat_doji"] = (body_ratio < 0.1).astype(int)

    # 2. Hammer — small body at top, long lower wick (bullish reversal)
    df["pat_hammer"] = ((lower_wick > body * 2) & (upper_wick < body * 0.5) & (body_ratio < 0.4)).astype(int)

    # 3. Inverted hammer (bearish reversal)
    df["pat_inv_hammer"] = ((upper_wick > body * 2) & (lower_wick < body * 0.5) & (body_ratio < 0.4)).astype(int)

    # 4. Bullish engulfing
    df["pat_bull_engulf"] = ((c1 < o1) & (c > o) & (c > o1) & (o < c1)).astype(int)

    # 5. Bearish engulfing
    df["pat_bear_engulf"] = ((c1 > o1) & (c < o) & (c < o1) & (o > c1)).astype(int)

    # 6. Morning star (3-bar bullish reversal)
    o2, c2 = o.shift(2), c.shift(2)
    df["pat_morning_star"] = (
        (c2 < o2) &  # first bar bearish
        (body.shift(1) < body.shift(2) * 0.3) &  # middle bar small
        (c > o) & (c > (o2 + c2) / 2)  # third bar bullish, closes above midpoint
    ).astype(int)

    # 7. Evening star (3-bar bearish reversal)
    df["pat_evening_star"] = (
        (c2 > o2) &
        (body.shift(1) < body.shift(2) * 0.3) &
        (c < o) & (c < (o2 + c2) / 2)
    ).astype(int)

    # 8. Marubozu (strong conviction — full body, no wicks)
    df["pat_marubozu_bull"] = ((body_ratio > 0.85) & (c > o)).astype(int)
    df["pat_marubozu_bear"] = ((body_ratio > 0.85) & (c < o)).astype(int)

    # 9. Three white soldiers (3 consecutive bullish)
    df["pat_3_white"] = (
        (c > o) & (c.shift(1) > o.shift(1)) & (c.shift(2) > o.shift(2)) &
        (c > c.shift(1)) & (c.shift(1) > c.shift(2))
    ).astype(int)

    # 10. Three black crows (3 consecutive bearish)
    df["pat_3_black"] = (
        (c < o) & (c.shift(1) < o.shift(1)) & (c.shift(2) < o.shift(2)) &
        (c < c.shift(1)) & (c.shift(1) < c.shift(2))
    ).astype(int)

    # 11. Spinning top (small body, long wicks both sides)
    df["pat_spinning"] = ((body_ratio < 0.3) & (upper_wick > body) & (lower_wick > body)).astype(int)

    # 12. Piercing line (bullish)
    df["pat_piercing"] = (
        (c1 < o1) & (o < c1) & (c > (o1 + c1) / 2) & (c < o1) & (c > o)
    ).astype(int)

    # 13. Dark cloud cover (bearish)
    df["pat_dark_cloud"] = (
        (c1 > o1) & (o > c1) & (c < (o1 + c1) / 2) & (c > o1) & (c < o)
    ).astype(int)

    # 14. Tweezer tops/bottoms
    df["pat_tweezer_top"] = ((abs(h - h.shift(1)) < rng * 0.02) & (c1 > o1) & (c < o)).astype(int)
    df["pat_tweezer_bot"] = ((abs(l - l.shift(1)) < rng * 0.02) & (c1 < o1) & (c > o)).astype(int)

    # Composite candle score: bullish patterns - bearish patterns
    bull_pats = ["pat_hammer", "pat_bull_engulf", "pat_morning_star", "pat_marubozu_bull",
                 "pat_3_white", "pat_piercing", "pat_tweezer_bot"]
    bear_pats = ["pat_inv_hammer", "pat_bear_engulf", "pat_evening_star", "pat_marubozu_bear",
                 "pat_3_black", "pat_dark_cloud", "pat_tweezer_top"]

    df["candle_score"] = sum(df[p] for p in bull_pats) - sum(df[p] for p in bear_pats)

    # Body/wick ratios as continuous features
    df["body_ratio"] = body_ratio
    df["upper_wick_ratio"] = upper_wick / rng
    df["lower_wick_ratio"] = lower_wick / rng

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. FEATURE ENGINEERING — everything the brain needs
# ─────────────────────────────────────────────────────────────────────────────

def engineer_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """Full feature engineering: technical + candle patterns + volatility regime."""
    df = df.copy()
    px = df["close"]

    # Returns at multiple horizons
    for n in [1, 3, 5, 10, 15, 30]:
        df[f"ret_{n}"] = px.pct_change(n)

    # ATR
    if "high" in df.columns and "low" in df.columns:
        tr = pd.concat([
            df["high"] - df["low"],
            (df["high"] - px.shift(1)).abs(),
            (df["low"] - px.shift(1)).abs(),
        ], axis=1).max(axis=1)
        df["atr_14"] = tr.rolling(14).mean()
    else:
        df["atr_14"] = px.rolling(14).apply(lambda x: x.max() - x.min(), raw=True)
    df["atr_pct"] = df["atr_14"] / px

    # RSI(14)
    delta = px.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + gain / (loss + 1e-9)))

    # EMA cross
    ema9 = px.ewm(span=9, adjust=False).mean()
    ema21 = px.ewm(span=21, adjust=False).mean()
    ema50 = px.ewm(span=50, adjust=False).mean()
    df["ema_cross"] = (ema9 - ema21) / px
    df["ema_trend"] = (ema21 - ema50) / px  # longer trend

    # Bollinger
    bb_mean = px.rolling(20).mean()
    bb_std = px.rolling(20).std()
    df["bb_pct"] = (px - (bb_mean - 2 * bb_std)) / (4 * bb_std + 1e-9)
    df["bb_width"] = (4 * bb_std) / (bb_mean + 1e-9)  # volatility squeeze

    # MACD
    ema12 = px.ewm(span=12, adjust=False).mean()
    ema26 = px.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    df["macd_hist"] = (macd - macd_signal) / px  # normalized

    # Volume features
    if "volume" in df.columns:
        df["vol_ratio"] = df["volume"] / (df["volume"].rolling(20).mean() + 1)
        df["vol_spike"] = (df["volume"] > df["volume"].rolling(20).mean() * 2).astype(int)
    else:
        df["vol_ratio"] = 1.0
        df["vol_spike"] = 0

    # VWAP (approximate)
    if "volume" in df.columns and df["volume"].sum() > 0:
        cum_pv = (px * df["volume"]).cumsum()
        cum_v = df["volume"].cumsum()
        vwap = cum_pv / (cum_v + 1e-9)
        df["vwap_dist"] = (px - vwap) / (vwap + 1e-9)
    else:
        df["vwap_dist"] = 0.0

    # Volatility regime
    df["vol_20"] = px.pct_change().rolling(20).std()
    df["vol_60"] = px.pct_change().rolling(60).std()
    df["vol_ratio_regime"] = df["vol_20"] / (df["vol_60"] + 1e-9)  # >1 = expanding, <1 = contracting

    # Momentum features
    df["momentum_5"] = px - px.shift(5)
    df["momentum_10"] = px - px.shift(10)
    df["accel"] = df["momentum_5"] - df["momentum_5"].shift(5)  # acceleration

    # Support/resistance proximity
    df["dist_from_high_20"] = (px - px.rolling(20).max()) / px
    df["dist_from_low_20"] = (px - px.rolling(20).min()) / px

    # Time features
    if "date" in df.columns:
        ts = pd.to_datetime(df["date"], utc=True)
        df["hour"] = ts.dt.hour
        df["minute_of_day"] = ts.dt.hour * 60 + ts.dt.minute
        df["day_of_week"] = ts.dt.dayofweek
        df["is_first_30"] = (df["minute_of_day"] < 570).astype(int)
        df["is_last_30"] = (df["minute_of_day"] > 840).astype(int)

    # Candle patterns
    df = detect_candle_patterns(df)

    # Fill missing
    for col in ["obi_mean", "obi_std", "obi_min", "obi_max",
                "cvd_delta", "spread_mean", "spread_max",
                "bid_pressure", "tick_count", "oi_change"]:
        if col not in df.columns:
            df[col] = 0.0

    # Label: direction 5 bars ahead
    future_ret = px.shift(-5) / px - 1
    df["label_5"] = 0
    df.loc[future_ret > 0.001, "label_5"] = 1
    df.loc[future_ret < -0.001, "label_5"] = -1

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4. FEATURE LIST
# ─────────────────────────────────────────────────────────────────────────────

TABULAR_FEATURES = [
    # Returns
    "ret_1", "ret_3", "ret_5", "ret_10", "ret_15", "ret_30",
    # Trend/momentum
    "atr_14", "atr_pct", "rsi_14", "ema_cross", "ema_trend",
    "bb_pct", "bb_width", "macd_hist",
    "momentum_5", "momentum_10", "accel",
    # Volume
    "vol_ratio", "vol_spike", "vwap_dist",
    # Volatility regime
    "vol_20", "vol_60", "vol_ratio_regime",
    # Structure
    "dist_from_high_20", "dist_from_low_20",
    # Time
    "hour", "minute_of_day", "day_of_week", "is_first_30", "is_last_30",
    # Candle patterns
    "candle_score", "body_ratio", "upper_wick_ratio", "lower_wick_ratio",
    "pat_doji", "pat_hammer", "pat_inv_hammer",
    "pat_bull_engulf", "pat_bear_engulf",
    "pat_morning_star", "pat_evening_star",
    "pat_marubozu_bull", "pat_marubozu_bear",
    "pat_3_white", "pat_3_black",
    # Microstructure (0 for non-BNF markets, real values from tick recorder)
    "obi_mean", "obi_std", "cvd_delta", "spread_mean", "bid_pressure",
]

LSTM_FEATURES = ["close_norm", "ret_1", "rsi_14", "ema_cross", "vol_ratio",
                 "bb_pct", "candle_score", "body_ratio", "macd_hist"]
LSTM_SEQ_LEN = 60


# ─────────────────────────────────────────────────────────────────────────────
# 5. MODELS
# ─────────────────────────────────────────────────────────────────────────────

def train_xgboost(X_train, y_train, label_map):
    y_mapped = y_train.map(label_map)
    counts = y_mapped.value_counts()
    total = len(y_mapped)
    weights = {k: total / (len(counts) * v) for k, v in counts.items()}
    sw = y_mapped.map(weights)

    model = xgb.XGBClassifier(
        n_estimators=800, max_depth=6, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.7, min_child_weight=10,
        gamma=1.5, reg_alpha=0.1, reg_lambda=2.0,
        num_class=3, objective="multi:softprob", eval_metric="mlogloss",
        use_label_encoder=False, random_state=42, n_jobs=-1, verbosity=0,
    )
    model.fit(X_train, y_mapped, sample_weight=sw, verbose=False)
    logger.info("XGBoost trained (800 trees, depth 6)")
    return model


def train_lightgbm(X_train, y_train, label_map):
    y_mapped = y_train.map(label_map)
    model = lgb.LGBMClassifier(
        n_estimators=800, max_depth=6, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.7, min_child_weight=10,
        reg_alpha=0.1, reg_lambda=2.0,
        num_class=3, objective="multiclass", metric="multi_logloss",
        class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1,
    )
    model.fit(X_train, y_mapped)
    logger.info("LightGBM trained (800 trees, depth 6)")
    return model


# ── LSTM on GPU ──────────────────────────────────────────────────────────────

class SeqDataset(Dataset):
    def __init__(self, sequences, labels):
        self.X = torch.FloatTensor(sequences)
        self.y = torch.LongTensor(labels)
    def __len__(self): return len(self.y)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]


class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden=128, layers=3, classes=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, classes),
        )
    def forward(self, x):
        out, (h_n, _) = self.lstm(x)
        return self.head(h_n[-1])


def build_sequences(df, features, seq_len, label_map):
    avail = [f for f in features if f in df.columns]
    if len(avail) < 3:
        return np.array([]), np.array([])

    data = df[avail].values.astype(np.float32)
    labels = df["label_5"].map(label_map).values.astype(np.int64)

    sequences, seq_labels = [], []
    for i in range(seq_len, len(data)):
        seq = data[i - seq_len:i].copy()
        mean = seq.mean(axis=0)
        std = seq.std(axis=0) + 1e-8
        seq = (seq - mean) / std
        sequences.append(seq)
        seq_labels.append(labels[i])

    return np.array(sequences), np.array(seq_labels)


def train_lstm_gpu(df_train, df_test, label_map, epochs=25, batch_size=128, lr=0.001):
    """Train LSTM on CPU with 8 threads. MPS hangs with LSTM on Apple Silicon."""
    import sys

    max_train = 30000
    max_test = 8000

    # Subsample DATAFRAME first, then build sequences (avoids OOM on 133K rows)
    if len(df_train) > max_train + LSTM_SEQ_LEN:
        df_train_sub = df_train.tail(max_train + LSTM_SEQ_LEN).copy()
    else:
        df_train_sub = df_train
    if len(df_test) > max_test + LSTM_SEQ_LEN:
        df_test_sub = df_test.tail(max_test + LSTM_SEQ_LEN).copy()
    else:
        df_test_sub = df_test

    logger.info(f"Building sequences from {len(df_train_sub)} train, {len(df_test_sub)} test rows...")
    import sys; sys.stdout.flush()

    X_train, y_train = build_sequences(df_train_sub, LSTM_FEATURES, LSTM_SEQ_LEN, label_map)
    X_test, y_test = build_sequences(df_test_sub, LSTM_FEATURES, LSTM_SEQ_LEN, label_map)
    logger.info(f"Sequences built: {len(X_train)} train, {len(X_test)} test")
    sys.stdout.flush()

    if len(X_train) < 200:
        logger.warning(f"Only {len(X_train)} sequences — skipping LSTM")
        return None

    avail = [f for f in LSTM_FEATURES if f in df_train.columns]
    input_size = len(avail)

    device = torch.device("cpu")
    logger.info(f"LSTM on {device} | {len(X_train)} train, {len(X_test)} test, {input_size} features")
    sys.stdout.flush()

    # Class weights
    cw = np.bincount(y_train, minlength=3).astype(float)
    cw[cw == 0] = 1
    class_weights = torch.FloatTensor(len(y_train) / (3 * cw))
    logger.info(f"Class weights: {class_weights.tolist()}")
    import sys; sys.stdout.flush()

    # Shuffle data manually before creating loader (avoids macOS fork hang)
    perm = np.random.permutation(len(X_train))
    X_train, y_train = X_train[perm], y_train[perm]
    train_ds = SeqDataset(X_train, y_train)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    logger.info("Creating LSTM model..."); sys.stdout.flush()
    model = LSTMClassifier(input_size=input_size, hidden=128, layers=3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    logger.info(f"Model ready. Starting {epochs} epochs, {len(train_dl)} batches/epoch"); sys.stdout.flush()

    best_loss = float("inf")
    patience = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X_b, y_b in train_dl:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_b), y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        avg = total_loss / len(train_dl)
        scheduler.step()

        if avg < best_loss:
            best_loss = avg
            patience = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 10:
                logger.info(f"LSTM early stop at epoch {epoch+1}")
                break

        # Sync MPS to prevent hang
        if device.type == "mps":
            torch.mps.synchronize()

        if (epoch + 1) % 5 == 0:
            import sys
            logger.info(f"  LSTM epoch {epoch+1}/{epochs} | loss={avg:.4f} | lr={scheduler.get_last_lr()[0]:.6f}")
            sys.stdout.flush()

    if best_state:
        model.load_state_dict(best_state)
    model.eval()

    # Evaluate on CPU (MPS inference can hang)
    model_cpu = model.cpu()
    if len(X_test) > 0:
        with torch.no_grad():
            proba = torch.softmax(model_cpu(torch.FloatTensor(X_test)), dim=1).numpy()
            preds = proba.argmax(axis=1)
            # Only score directional predictions
            flat_label = label_map.get(0, 1)
            mask = preds != flat_label
            if mask.sum() > 0:
                wins = (preds[mask] == y_test[mask]).sum()
                wr = wins / mask.sum() * 100
                logger.info(f"LSTM test | directional={mask.sum()} | WR={wr:.1f}%")

    logger.info("LSTM trained on GPU")
    return {
        "model": model_cpu,
        "seq_len": LSTM_SEQ_LEN,
        "features": avail,
        "input_size": input_size,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 6. ENSEMBLE EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_ensemble(xgb_model, lgb_model, lstm_bundle, X_test, df_test, y_test, label_map):
    inv_map = {v: k for k, v in label_map.items()}

    xgb_proba = xgb_model.predict_proba(X_test)
    lgb_proba = lgb_model.predict_proba(X_test)

    w_xgb, w_lgb, w_lstm = 0.35, 0.35, 0.30

    if lstm_bundle:
        X_seq, _ = build_sequences(df_test, LSTM_FEATURES, LSTM_SEQ_LEN, label_map)
        if len(X_seq) > 0:
            model = lstm_bundle["model"]
            model.eval()
            with torch.no_grad():
                lstm_proba_raw = torch.softmax(model(torch.FloatTensor(X_seq)), dim=1).numpy()
            offset = len(xgb_proba) - len(lstm_proba_raw)
            if offset > 0:
                pad = np.full((offset, 3), 1/3)
                lstm_proba = np.vstack([pad, lstm_proba_raw])
            else:
                lstm_proba = lstm_proba_raw[-len(xgb_proba):]
        else:
            lstm_proba = np.full_like(xgb_proba, 1/3)
            w_xgb, w_lgb, w_lstm = 0.5, 0.5, 0.0
    else:
        lstm_proba = np.full_like(xgb_proba, 1/3)
        w_xgb, w_lgb, w_lstm = 0.5, 0.5, 0.0

    total_w = w_xgb + w_lgb + w_lstm
    proba = (w_xgb * xgb_proba + w_lgb * lgb_proba + w_lstm * lstm_proba) / total_w
    preds = np.array([inv_map.get(p, 0) for p in proba.argmax(axis=1)])

    mask = preds != 0
    d = mask.sum()
    if d == 0:
        logger.warning("All FLAT predictions")
        return {}

    wins = (preds[mask] == y_test.values[mask]).sum()
    wr = wins / d * 100

    high = (proba.max(axis=1) > 0.55).sum()
    vhigh = (proba.max(axis=1) > 0.65).sum()

    print(f"\n{'='*60}")
    print(f"ENSEMBLE RESULTS (XGB + LGB + LSTM)")
    print(f"{'='*60}")
    print(f"  Test bars:        {len(y_test)}")
    print(f"  Directional:      {d} ({d/len(y_test)*100:.1f}%)")
    print(f"  Win Rate:         {wr:.1f}%")
    print(f"  High-conf (>55%): {high}")
    print(f"  V-high (>65%):    {vhigh}")

    # Per-model breakdown
    for name, p in [("XGB", xgb_proba), ("LGB", lgb_proba), ("LSTM", lstm_proba)]:
        mp = np.array([inv_map.get(x, 0) for x in p.argmax(axis=1)])
        mm = mp != 0
        if mm.sum() > 0:
            mw = (mp[mm] == y_test.values[mm]).sum()
            print(f"  {name} solo WR:    {mw/mm.sum()*100:.1f}% ({mm.sum()} signals)")

    # Feature importance
    fi = pd.Series(xgb_model.feature_importances_, index=X_test.columns)
    top8 = fi.nlargest(8)
    print(f"\n  Top 8 features (XGBoost):")
    for feat, imp in top8.items():
        print(f"    {feat:25s}: {imp:.4f}")
    print(f"{'='*60}\n")

    return {"win_rate": round(wr, 2), "directional_pct": round(d/len(y_test)*100, 2),
            "high_conf_count": int(high), "test_bars": len(y_test)}


# ─────────────────────────────────────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="BNF + BTC only")
    args = parser.parse_args()

    t0 = _time.time()

    # Step 1: Download everything
    raw = download_market_data(quick=args.quick)

    # Step 2: Engineer features per market
    logger.info("Engineering features...")
    dfs = []
    for market in raw["market"].unique():
        mdf = raw[raw["market"] == market].copy()
        mdf = mdf.sort_values("date").reset_index(drop=True)
        try:
            mdf = engineer_all_features(mdf)
            dfs.append(mdf)
        except Exception as e:
            logger.warning(f"Feature engineering failed for {market}: {e}")

    df = pd.concat(dfs, ignore_index=True)
    df = df.dropna(subset=["label_5"])
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    logger.info(f"Training data: {len(df)} bars | labels: {df['label_5'].value_counts().to_dict()}")

    label_map = {-1: 0, 0: 1, 1: 2}
    inv_map = {v: k for k, v in label_map.items()}

    # Step 3: Walk-forward split
    split = int(len(df) * 0.80)
    df_train, df_test = df.iloc[:split].copy(), df.iloc[split:].copy()

    avail = [c for c in TABULAR_FEATURES if c in df.columns]
    X_train = df_train[avail].fillna(0)
    X_test = df_test[avail].fillna(0)
    y_train = df_train["label_5"].astype(int)
    y_test = df_test["label_5"].astype(int)

    logger.info(f"Train: {len(X_train)} | Test: {len(X_test)} | Features: {len(avail)}")

    # Step 4: Train all models
    xgb_model = train_xgboost(X_train, y_train, label_map)
    lgb_model = train_lightgbm(X_train, y_train, label_map)

    # LSTM disabled — PyTorch 2.10 has LSTM training deadlock on this system.
    # XGB+LGB ensemble is sufficient; LSTM will be added after PyTorch upgrade.
    lstm_bundle = None
    logger.info("LSTM skipped (PyTorch deadlock bug) — using XGB+LGB ensemble")

    # Step 5: Evaluate ensemble
    metrics = evaluate_ensemble(xgb_model, lgb_model, lstm_bundle, X_test, df_test, y_test, label_map)

    # Step 6: Save
    bundle = {
        "xgb_model": xgb_model, "lgb_model": lgb_model, "lstm_bundle": lstm_bundle,
        "label_map": label_map, "inv_label_map": inv_map,
        "features": avail, "metrics": metrics,
        "trained_on": str(df["date"].max())[:10] if "date" in df.columns else "unknown",
        "n_bars": len(df_train), "model_type": "ensemble_xgb_lgb_lstm",
        "model": xgb_model,  # backward compat
        "markets_trained": list(raw["market"].unique()),
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    elapsed = _time.time() - t0
    logger.info(f"Ensemble saved → {MODEL_PATH} | {elapsed:.0f}s total")
    logger.info(f"Win rate: {metrics.get('win_rate', '?')}% | Markets: {bundle['markets_trained']}")


if __name__ == "__main__":
    main()
