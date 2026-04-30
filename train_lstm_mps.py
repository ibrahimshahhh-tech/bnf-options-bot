#!/usr/bin/env python3
"""
train_lstm_mps.py — LSTM training on MPS GPU using ALL local data.
Combines: tick data, live candles, historical BNF, yfinance markets.
Fixes hang issue from train_lstm_gpu.py by using vectorized sequence building.
"""

import logging
import pickle
import sys
import time as _time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger("LSTM_MPS")

MODEL_PATH = Path("data/signal_model.pkl")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SEQ_LEN = 60
EPOCHS = 50
BATCH_SIZE = 256

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING — ALL LOCAL SOURCES
# ─────────────────────────────────────────────────────────────────────────────

def load_all_data():
    """Load every piece of data we have."""
    dfs = []

    # 1. Tick data → resample to 1min candles with microstructure
    tick_dir = Path("data/ticks")
    if tick_dir.exists():
        for f in sorted(tick_dir.glob("ticks_*.parquet")):
            try:
                tdf = pd.read_parquet(f)
                if len(tdf) < 100:
                    continue
                # Find price and timestamp columns
                ts_col = next((c for c in tdf.columns if c in ["timestamp", "ts", "date", "datetime"]), None)
                px_col = next((c for c in tdf.columns if c in ["ltp", "last_price", "close", "price"]), None)
                if ts_col and px_col:
                    tdf = tdf.rename(columns={ts_col: "date", px_col: "close"})
                    tdf["date"] = pd.to_datetime(tdf["date"])
                    # Resample to 1min
                    ohlc = tdf.set_index("date")["close"].resample("1min").ohlc().dropna()
                    ohlc.columns = ["open", "high", "low", "close"]
                    if "volume" in tdf.columns:
                        ohlc["volume"] = tdf.set_index("date")["volume"].resample("1min").sum()
                    else:
                        ohlc["volume"] = 1.0
                    ohlc = ohlc.reset_index()
                    ohlc["market"] = f"BNF_ticks_{f.stem}"
                    dfs.append(ohlc)
                    logger.info(f"  Ticks {f.name}: {len(tdf)} ticks → {len(ohlc)} candles")
            except Exception as e:
                logger.warning(f"  Skip {f.name}: {e}")

    # 2. Live candles with microstructure (OBI, CVD, spread)
    candle_dir = Path("data/candles")
    if candle_dir.exists():
        for f in sorted(candle_dir.glob("candles_1m_*.parquet")):
            try:
                cdf = pd.read_parquet(f)
                if len(cdf) < 30:
                    continue
                if isinstance(cdf.index, pd.DatetimeIndex):
                    cdf = cdf.reset_index().rename(columns={"index": "date"})
                if "date" not in cdf.columns and "timestamp" in cdf.columns:
                    cdf = cdf.rename(columns={"timestamp": "date"})
                cdf["market"] = f"BNF_live_{f.stem}"
                dfs.append(cdf)
                logger.info(f"  Live candles {f.name}: {len(cdf)} bars")
            except Exception as e:
                logger.warning(f"  Skip {f.name}: {e}")

    # 3. Historical BNF data
    for p, name in [("data/bnf_min.parquet", "BNF_1min"),
                     ("data/bnf_1min_candles.parquet", "BNF_1min_v2"),
                     ("data/bnf_3min.parquet", "BNF_3min"),
                     ("data/bnf_5min.parquet", "BNF_5min"),
                     ("data/bnf_15min.parquet", "BNF_15min")]:
        if Path(p).exists():
            try:
                hdf = pd.read_parquet(p)
                if isinstance(hdf.index, pd.DatetimeIndex):
                    hdf = hdf.reset_index().rename(columns={"index": "date"})
                hdf["market"] = name
                dfs.append(hdf)
                logger.info(f"  Historical {name}: {len(hdf):,} bars")
            except Exception:
                pass

    # 4. Mega historical (multi-market)
    mega_path = Path("data/mega_historical.parquet")
    if mega_path.exists():
        try:
            mdf = pd.read_parquet(mega_path)
            if "market" not in mdf.columns:
                mdf["market"] = "mega"
            dfs.append(mdf)
            logger.info(f"  Mega historical: {len(mdf):,} bars, {mdf['market'].nunique()} markets")
        except Exception:
            pass

    # 5. Training data parquet
    tp = Path("data/banknifty_training_data.parquet")
    if tp.exists():
        try:
            tpdf = pd.read_parquet(tp)
            if isinstance(tpdf.index, pd.DatetimeIndex):
                tpdf = tpdf.reset_index().rename(columns={"index": "date"})
            tpdf["market"] = "BNF_training"
            dfs.append(tpdf)
            logger.info(f"  Training data: {len(tpdf)} bars")
        except Exception:
            pass

    # 6. Download fresh from yfinance
    import yfinance as yf
    tickers = {
        "BTC-USD": "Bitcoin", "ETH-USD": "Ethereum", "SOL-USD": "Solana",
        "GC=F": "Gold", "CL=F": "Crude", "EURUSD=X": "EURUSD",
        "^GSPC": "SP500", "^IXIC": "Nasdaq", "^NSEBANK": "BankNifty",
        "^NSEI": "Nifty50", "NVDA": "Nvidia", "AAPL": "Apple",
        "RELIANCE.NS": "Reliance", "HDFCBANK.NS": "HDFC", "SBIN.NS": "SBI",
        "SPY": "SPY", "QQQ": "QQQ",
    }
    done = 0
    for ticker, name in tickers.items():
        for tf in [{"interval": "1m", "period": "7d"}, {"interval": "5m", "period": "60d"}]:
            done += 1
            try:
                df = yf.download(ticker, interval=tf["interval"], period=tf["period"],
                                 progress=False, auto_adjust=True, timeout=10)
                if df.empty or len(df) < 60:
                    continue
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df = df.reset_index()
                dc = "Datetime" if "Datetime" in df.columns else "Date"
                df = df.rename(columns={dc: "date", "Open": "open", "High": "high",
                                         "Low": "low", "Close": "close", "Volume": "volume"})
                df["market"] = f"{name}_{tf['interval']}"
                dfs.append(df)
            except Exception:
                pass
            if done % 10 == 0:
                logger.info(f"  yfinance: {done} downloads")

    combined = pd.concat(dfs, ignore_index=True)
    logger.info(f"TOTAL: {len(combined):,} bars | {combined['market'].nunique()} markets")
    return combined


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_COLS = []

def engineer_features(df):
    df = df.copy()
    px = df["close"]

    for n in [1, 3, 5, 10, 20]:
        df[f"ret_{n}"] = px.pct_change(n)

    if "high" in df.columns and "low" in df.columns:
        tr = pd.concat([df["high"]-df["low"],
                        (df["high"]-px.shift(1)).abs(),
                        (df["low"]-px.shift(1)).abs()], axis=1).max(axis=1)
        df["atr_14"] = tr.rolling(14).mean()
    else:
        df["atr_14"] = px.rolling(14).std()
    df["atr_pct"] = df["atr_14"] / (px + 1e-9)

    delta = px.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + gain / (loss + 1e-9)))

    ema9 = px.ewm(span=9, adjust=False).mean()
    ema21 = px.ewm(span=21, adjust=False).mean()
    ema50 = px.ewm(span=50, adjust=False).mean()
    df["ema_cross"] = (ema9 - ema21) / (px + 1e-9)
    df["ema_stack"] = ((ema9 > ema21) & (ema21 > ema50)).astype(float) - \
                      ((ema9 < ema21) & (ema21 < ema50)).astype(float)

    bb_m = px.rolling(20).mean()
    bb_s = px.rolling(20).std()
    df["bb_pct"] = (px - (bb_m - 2*bb_s)) / (4*bb_s + 1e-9)
    df["bb_width"] = (4*bb_s) / (bb_m + 1e-9)
    df["bb_squeeze"] = (df["bb_width"] < df["bb_width"].rolling(50).quantile(0.2)).astype(float)

    ema12 = px.ewm(span=12, adjust=False).mean()
    ema26 = px.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    df["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / (px + 1e-9)

    df["vol_20"] = px.pct_change().rolling(20).std()
    df["vol_60"] = px.pct_change().rolling(60).std()

    if "volume" in df.columns:
        df["vol_ratio"] = df["volume"] / (df["volume"].rolling(20).mean() + 1)
    else:
        df["vol_ratio"] = 1.0

    # Microstructure features if available
    for col in ["obi", "cvd", "spread"]:
        if col not in df.columns:
            df[col] = 0.0

    # Candle features
    if "open" in df.columns:
        o, h, l, c = df["open"], df["high"], df["low"], df["close"]
        rng = (h - l).clip(lower=1e-9)
        df["body_ratio"] = (c - o).abs() / rng
        df["upper_wick"] = (h - c.clip(lower=o)) / rng
        df["lower_wick"] = (c.clip(upper=o) - l) / rng
        df["candle_dir"] = ((c > o).astype(float) - 0.5) * 2
    else:
        df["body_ratio"] = 0.5
        df["upper_wick"] = 0.25
        df["lower_wick"] = 0.25
        df["candle_dir"] = 0.0

    # Label: 5-bar forward return
    future_ret = px.shift(-5) / px - 1
    df["label"] = 0
    df.loc[future_ret > 0.001, "label"] = 1
    df.loc[future_ret < -0.001, "label"] = -1

    return df


SEQ_FEATURES = [
    "ret_1", "ret_3", "ret_5", "ret_10", "ret_20",
    "atr_pct", "rsi_14", "ema_cross", "ema_stack",
    "bb_pct", "bb_width", "bb_squeeze", "macd_hist",
    "vol_20", "vol_60", "vol_ratio",
    "obi", "cvd", "spread",
    "body_ratio", "upper_wick", "lower_wick", "candle_dir",
]


# ─────────────────────────────────────────────────────────────────────────────
# VECTORIZED SEQUENCE BUILDING — no Python for loop (fixes hang)
# ─────────────────────────────────────────────────────────────────────────────

def build_sequences_fast(data_np, labels_np, seq_len=60):
    """Vectorized sequence building using stride tricks. No Python loop."""
    n_samples = len(data_np) - seq_len
    n_features = data_np.shape[1]

    # Use stride tricks for zero-copy sliding window
    strides = (data_np.strides[0], data_np.strides[0], data_np.strides[1])
    shape = (n_samples, seq_len, n_features)
    X = np.lib.stride_tricks.as_strided(data_np, shape=shape, strides=strides)
    # Must copy because stride_tricks creates a view
    X = X.copy()
    y = labels_np[seq_len:].copy()

    # Per-sequence normalization (vectorized)
    means = X.mean(axis=1, keepdims=True)
    stds = X.std(axis=1, keepdims=True) + 1e-8
    X = (X - means) / stds

    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# LSTM MODEL — Attention-based
# ─────────────────────────────────────────────────────────────────────────────

class ScalpingLSTM(nn.Module):
    def __init__(self, input_size, hidden=128, layers=3, classes=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0)
        self.attention = nn.Sequential(
            nn.Linear(hidden, 1),
            nn.Softmax(dim=1),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 32), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(32, classes),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        attn_w = self.attention(out)
        context = (out * attn_w).sum(dim=1)
        return self.head(context)


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train():
    t0 = _time.time()
    logger.info(f"Device: {DEVICE}")

    # Load all data
    combined = load_all_data()

    # Engineer features per market
    logger.info("Engineering features per market...")
    dfs = []
    for market in combined["market"].unique():
        mdf = combined[combined["market"] == market].sort_values("date").reset_index(drop=True)
        if len(mdf) < 100:
            continue
        try:
            mdf = engineer_features(mdf)
            dfs.append(mdf)
        except Exception:
            continue

    df = pd.concat(dfs, ignore_index=True).dropna(subset=["label"])
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    logger.info(f"Engineered: {len(df):,} bars | labels: {df['label'].value_counts().to_dict()}")

    # Select features
    avail = [f for f in SEQ_FEATURES if f in df.columns]
    logger.info(f"LSTM features: {len(avail)} — {avail}")

    # Split 80/20
    split = int(len(df) * 0.8)
    train_df = df.iloc[:split]
    test_df = df.iloc[split:]

    # Build sequences — VECTORIZED (no hang)
    logger.info(f"Building train sequences ({len(train_df):,} bars)...")
    sys.stdout.flush()
    X_train, y_train = build_sequences_fast(
        train_df[avail].values.astype(np.float32),
        train_df["label"].map({-1: 0, 0: 1, 1: 2}).values.astype(np.int64),
        SEQ_LEN
    )
    logger.info(f"Building test sequences ({len(test_df):,} bars)...")
    sys.stdout.flush()
    X_test, y_test = build_sequences_fast(
        test_df[avail].values.astype(np.float32),
        test_df["label"].map({-1: 0, 0: 1, 1: 2}).values.astype(np.int64),
        SEQ_LEN
    )

    logger.info(f"Sequences: train={len(X_train):,} test={len(X_test):,} features={len(avail)}")

    # To tensors
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.LongTensor(y_train)
    X_test_t = torch.FloatTensor(X_test)
    y_test_t = torch.LongTensor(y_test)

    # Class weights
    cw = np.bincount(y_train, minlength=3).astype(float)
    cw[cw == 0] = 1
    class_weights = torch.FloatTensor(len(y_train) / (3 * cw)).to(DEVICE)

    # DataLoader
    train_dl = DataLoader(TensorDataset(X_train_t, y_train_t),
                          batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=False)

    input_size = len(avail)
    model = ScalpingLSTM(input_size=input_size, hidden=128, layers=3).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"LSTM on {DEVICE} | {n_params:,} params | {len(train_dl)} batches/epoch")
    sys.stdout.flush()

    best_loss = float("inf")
    patience = 0
    best_state = None

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            if torch.isnan(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            total_loss += loss.item()
            correct += (logits.argmax(1) == yb).sum().item()
            total += len(yb)

        if DEVICE.type == "mps":
            torch.mps.synchronize()

        avg_loss = total_loss / len(train_dl)
        train_acc = correct / total * 100
        scheduler.step()

        if avg_loss < best_loss:
            best_loss = avg_loss
            patience = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1

        if (epoch + 1) % 5 == 0 or epoch == 0:
            logger.info(f"  Epoch {epoch+1}/{EPOCHS} | loss={avg_loss:.4f} | acc={train_acc:.1f}% | lr={scheduler.get_last_lr()[0]:.6f} | pat={patience}")
            sys.stdout.flush()

        if patience >= 12:
            logger.info(f"  Early stop at epoch {epoch+1}")
            break

    # Load best
    if best_state:
        model.load_state_dict(best_state)
    model = model.cpu()
    model.eval()

    # Evaluate
    inv_map = {0: -1, 1: 0, 2: 1}
    with torch.no_grad():
        proba = torch.softmax(model(X_test_t), dim=1).numpy()
    preds = np.array([inv_map[p] for p in proba.argmax(axis=1)])
    y_true = np.array([inv_map[l] for l in y_test])

    mask = preds != 0
    d = mask.sum()
    wr = (preds[mask] == y_true[mask]).sum() / d * 100 if d > 0 else 0

    hc_mask = (proba.max(axis=1) > 0.60) & (preds != 0)
    hc_n = hc_mask.sum()
    hc_wr = (preds[hc_mask] == y_true[hc_mask]).sum() / hc_n * 100 if hc_n > 0 else 0

    print(f"\n{'='*60}")
    print(f"LSTM MPS RESULTS — {input_size} features, {n_params:,} params")
    print(f"{'='*60}")
    print(f"  Train sequences:     {len(X_train):,}")
    print(f"  Test sequences:      {len(X_test):,}")
    print(f"  Directional signals: {d:,} ({d/len(y_test)*100:.1f}%)")
    print(f"  Overall WR:          {wr:.1f}%")
    print(f"  High-conf (>60%) WR: {hc_wr:.1f}% ({hc_n:,} signals)")
    print(f"  Training time:       {_time.time()-t0:.0f}s")
    print(f"{'='*60}\n")

    # Merge into existing model
    logger.info("Merging LSTM into signal_model.pkl...")
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "rb") as f:
            bundle = pickle.load(f)
    else:
        bundle = {}

    bundle["lstm_bundle"] = {
        "model": model,
        "seq_len": SEQ_LEN,
        "features": avail,
        "input_size": input_size,
    }
    bundle["model_type"] = "ensemble_xgb_lgb_lstm"
    if "metrics" not in bundle:
        bundle["metrics"] = {}
    bundle["metrics"]["lstm_wr"] = round(wr, 2)
    bundle["metrics"]["lstm_hc_wr"] = round(hc_wr, 2)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    logger.info(f"DONE | LSTM merged | WR={wr:.1f}% | HC_WR={hc_wr:.1f}% | {_time.time()-t0:.0f}s")


if __name__ == "__main__":
    train()
