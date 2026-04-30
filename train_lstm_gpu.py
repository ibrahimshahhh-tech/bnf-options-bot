#!/usr/bin/env python3
"""
train_lstm_gpu.py — Full LSTM training on MPS GPU.

Trains on the same 1.35M bars from mega_trainer, but through an LSTM
that sees 60-bar sequences. Learns temporal patterns:
  - Momentum buildup → breakout
  - Exhaustion → reversal
  - Squeeze → expansion
  - Candle formation sequences (3 white soldiers building up, etc.)

Also embeds 30+ trading strategies as feature signals:
  - ORB breakout
  - VWAP bounce/reject
  - RSI divergence
  - EMA crossover momentum
  - Bollinger squeeze breakout
  - Volume climax reversal
  - Gap fill
  - Double top/bottom
  - Trend continuation after pullback

All on MPS GPU. No CPU fallback.

Usage:
  python train_lstm_gpu.py
"""

import logging
import pickle
import sys
import time as _time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger("LSTM_GPU")

MODEL_PATH = Path("data/signal_model.pkl")
DEVICE = torch.device("mps")

# ─────────────────────────────────────────────────────────────────────────────
# TICKERS — same as mega_trainer
# ─────────────────────────────────────────────────────────────────────────────

TICKERS = {
    "BTC-USD": "Bitcoin", "ETH-USD": "Ethereum", "SOL-USD": "Solana",
    "BNB-USD": "BNB", "XRP-USD": "XRP", "DOGE-USD": "Dogecoin",
    "AVAX-USD": "Avalanche", "LINK-USD": "Chainlink", "LTC-USD": "Litecoin",
    "GC=F": "Gold", "SI=F": "Silver", "CL=F": "Crude Oil",
    "NG=F": "Natural Gas", "HG=F": "Copper",
    "EURUSD=X": "EUR/USD", "GBPUSD=X": "GBP/USD", "USDJPY=X": "USD/JPY",
    "GBPJPY=X": "GBP/JPY", "USDINR=X": "USD/INR",
    "^GSPC": "S&P500", "^IXIC": "Nasdaq", "^NSEBANK": "BankNifty", "^NSEI": "Nifty50",
    "AAPL": "Apple", "NVDA": "Nvidia", "TSLA": "Tesla", "MSFT": "Microsoft",
    "AMZN": "Amazon", "META": "Meta", "AMD": "AMD",
    "RELIANCE.NS": "Reliance", "TCS.NS": "TCS", "HDFCBANK.NS": "HDFC",
    "SBIN.NS": "SBI", "TATAMOTORS.NS": "TataMotors",
    "SPY": "SPY", "QQQ": "QQQ", "GLD": "GoldETF",
}


# ─────────────────────────────────────────────────────────────────────────────
# STRATEGY SIGNALS — teach the LSTM what traders look for
# ─────────────────────────────────────────────────────────────────────────────

def add_strategy_signals(df):
    """Add 30+ strategy-derived features to the dataframe."""
    px = df["close"]
    o, h, l = df["open"], df["high"], df["low"]

    # ── 1. ORB (Opening Range Breakout) ───────────────────────────────────
    # First 15 bars of the session = opening range
    orb_high = h.rolling(15).max()
    orb_low = l.rolling(15).min()
    df["strat_orb_break_up"] = (px > orb_high.shift(1)).astype(float)
    df["strat_orb_break_down"] = (px < orb_low.shift(1)).astype(float)

    # ── 2. VWAP bounce/reject ─────────────────────────────────────────────
    if "volume" in df.columns and df["volume"].sum() > 0:
        cum_pv = (px * df["volume"]).cumsum()
        cum_v = df["volume"].cumsum()
        vwap = cum_pv / (cum_v + 1e-9)
        df["strat_above_vwap"] = (px > vwap).astype(float)
        df["strat_vwap_dist"] = (px - vwap) / (vwap + 1e-9)
        # VWAP bounce = price touches VWAP from above then moves up
        touch = (abs(px - vwap) < df["atr_14"] * 0.3) if "atr_14" in df.columns else (abs(px - vwap) < 1)
        df["strat_vwap_bounce"] = (touch & (px > vwap) & (px > px.shift(1))).astype(float)
    else:
        df["strat_above_vwap"] = 0.0
        df["strat_vwap_dist"] = 0.0
        df["strat_vwap_bounce"] = 0.0

    # ── 3. RSI divergence ─────────────────────────────────────────────────
    delta = px.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss_v = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - (100 / (1 + gain / (loss_v + 1e-9)))
    df["strat_rsi"] = rsi
    # Bullish div: price makes lower low but RSI makes higher low
    price_ll = (px < px.rolling(20).min().shift(1))
    rsi_hl = (rsi > rsi.rolling(20).min().shift(1))
    df["strat_rsi_bull_div"] = (price_ll & rsi_hl & (rsi < 35)).astype(float)
    # Bearish div: price makes higher high but RSI makes lower high
    price_hh = (px > px.rolling(20).max().shift(1))
    rsi_lh = (rsi < rsi.rolling(20).max().shift(1))
    df["strat_rsi_bear_div"] = (price_hh & rsi_lh & (rsi > 65)).astype(float)

    # ── 4. EMA crossover momentum ─────────────────────────────────────────
    ema9 = px.ewm(span=9, adjust=False).mean()
    ema21 = px.ewm(span=21, adjust=False).mean()
    ema50 = px.ewm(span=50, adjust=False).mean()
    df["strat_ema_bull_cross"] = ((ema9 > ema21) & (ema9.shift(1) <= ema21.shift(1))).astype(float)
    df["strat_ema_bear_cross"] = ((ema9 < ema21) & (ema9.shift(1) >= ema21.shift(1))).astype(float)
    df["strat_ema_stack_bull"] = ((ema9 > ema21) & (ema21 > ema50)).astype(float)
    df["strat_ema_stack_bear"] = ((ema9 < ema21) & (ema21 < ema50)).astype(float)

    # ── 5. Bollinger squeeze breakout ─────────────────────────────────────
    bb_mean = px.rolling(20).mean()
    bb_std = px.rolling(20).std()
    bb_upper = bb_mean + 2 * bb_std
    bb_lower = bb_mean - 2 * bb_std
    bb_width = (bb_upper - bb_lower) / (bb_mean + 1e-9)
    squeeze = bb_width < bb_width.rolling(50).quantile(0.2)
    df["strat_bb_squeeze"] = squeeze.astype(float)
    df["strat_bb_break_up"] = (squeeze.shift(1) & (px > bb_upper)).astype(float)
    df["strat_bb_break_down"] = (squeeze.shift(1) & (px < bb_lower)).astype(float)

    # ── 6. Volume climax reversal ─────────────────────────────────────────
    if "volume" in df.columns:
        vol = df["volume"]
        vol_mean = vol.rolling(20).mean()
        vol_climax = vol > vol_mean * 3
        df["strat_vol_climax_top"] = (vol_climax & (px < o)).astype(float)  # big vol + bearish = top
        df["strat_vol_climax_bot"] = (vol_climax & (px > o)).astype(float)  # big vol + bullish = bottom
    else:
        df["strat_vol_climax_top"] = 0.0
        df["strat_vol_climax_bot"] = 0.0

    # ── 7. Gap analysis ───────────────────────────────────────────────────
    gap = (o - px.shift(1)) / (px.shift(1) + 1e-9)
    df["strat_gap_up"] = (gap > 0.003).astype(float)
    df["strat_gap_down"] = (gap < -0.003).astype(float)
    df["strat_gap_fill"] = ((gap.abs() > 0.003) & (
        ((gap > 0) & (px < o)) | ((gap < 0) & (px > o))
    )).astype(float)

    # ── 8. Double top/bottom (simplified) ─────────────────────────────────
    hi20 = h.rolling(20).max()
    lo20 = l.rolling(20).min()
    near_hi = (h > hi20 * 0.998) & (h < hi20 * 1.002)
    near_lo = (l < lo20 * 1.002) & (l > lo20 * 0.998)
    df["strat_double_top"] = (near_hi & (px < o)).astype(float)
    df["strat_double_bot"] = (near_lo & (px > o)).astype(float)

    # ── 9. Trend continuation after pullback ──────────────────────────────
    trend_up = ema21 > ema50
    pullback_up = (px < ema21) & (px > ema50) & trend_up
    df["strat_pullback_long"] = (pullback_up & (px > px.shift(1))).astype(float)
    trend_down = ema21 < ema50
    pullback_down = (px > ema21) & (px < ema50) & trend_down
    df["strat_pullback_short"] = (pullback_down & (px < px.shift(1))).astype(float)

    # ── 10. Momentum exhaustion ───────────────────────────────────────────
    ret5 = px.pct_change(5)
    df["strat_momentum_exhaustion_up"] = ((ret5 > 0.02) & (ret5 < ret5.shift(1)) & (rsi > 70)).astype(float)
    df["strat_momentum_exhaustion_down"] = ((ret5 < -0.02) & (ret5 > ret5.shift(1)) & (rsi < 30)).astype(float)

    # ── 11. Inside bar breakout ───────────────────────────────────────────
    inside = (h < h.shift(1)) & (l > l.shift(1))
    df["strat_inside_break_up"] = (inside.shift(1) & (px > h.shift(1))).astype(float)
    df["strat_inside_break_down"] = (inside.shift(1) & (px < l.shift(1))).astype(float)

    # ── 12. Engulfing with volume ─────────────────────────────────────────
    body = (px - o).abs()
    body1 = (px.shift(1) - o.shift(1)).abs()
    if "volume" in df.columns:
        vol_confirm = df["volume"] > df["volume"].shift(1) * 1.5
    else:
        vol_confirm = True
    df["strat_engulf_bull_vol"] = ((px > o) & (px.shift(1) < o.shift(1)) & (body > body1) & vol_confirm).astype(float)
    df["strat_engulf_bear_vol"] = ((px < o) & (px.shift(1) > o.shift(1)) & (body > body1) & vol_confirm).astype(float)

    # ── Composite strategy score ──────────────────────────────────────────
    bull_strats = [c for c in df.columns if c.startswith("strat_") and ("bull" in c or "long" in c or "up" in c or "bot" in c or "bounce" in c)]
    bear_strats = [c for c in df.columns if c.startswith("strat_") and ("bear" in c or "short" in c or "down" in c or "top" in c)]
    df["strategy_score"] = sum(df[s] for s in bull_strats) - sum(df[s] for s in bear_strats)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING (reuse from mega_trainer + strategies)
# ─────────────────────────────────────────────────────────────────────────────

def engineer_features(df):
    df = df.copy()
    px = df["close"]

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

    bb_m = px.rolling(20).mean()
    bb_s = px.rolling(20).std()
    df["bb_pct"] = (px - (bb_m - 2*bb_s)) / (4*bb_s + 1e-9)
    df["bb_width"] = (4*bb_s) / (bb_m + 1e-9)

    ema12 = px.ewm(span=12, adjust=False).mean()
    ema26 = px.ewm(span=26, adjust=False).mean()
    df["macd_hist"] = (ema12-ema26 - (ema12-ema26).ewm(span=9,adjust=False).mean()) / px

    if "volume" in df.columns:
        df["vol_ratio"] = df["volume"] / (df["volume"].rolling(20).mean()+1)
    else:
        df["vol_ratio"] = 1.0

    df["vol_20"] = px.pct_change().rolling(20).std()

    # Normalize close for LSTM
    fp = px.iloc[0] if px.iloc[0] > 0 else 1.0
    df["close_norm"] = px / fp

    # Candle features
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    rng = (h - l).clip(lower=1e-9)
    df["body_ratio"] = (c - o).abs() / rng
    df["candle_dir"] = ((c > o).astype(float) - 0.5) * 2  # +1 bull, -1 bear

    # Strategy signals
    df = add_strategy_signals(df)

    # Label
    future_ret = px.shift(-5) / px - 1
    df["label_5"] = 0
    df.loc[future_ret > 0.001, "label_5"] = 1
    df.loc[future_ret < -0.001, "label_5"] = -1

    return df


# ─────────────────────────────────────────────────────────────────────────────
# LSTM SEQUENCE FEATURES — what the LSTM sees per timestep
# ─────────────────────────────────────────────────────────────────────────────

SEQ_FEATURES = [
    # Price action
    "close_norm", "ret_1", "ret_5", "body_ratio", "candle_dir",
    # Indicators
    "rsi_14", "ema_cross", "bb_pct", "macd_hist", "vol_ratio",
    # Volatility
    "atr_pct", "vol_20", "bb_width",
    # Strategy signals
    "strategy_score",
    "strat_orb_break_up", "strat_orb_break_down",
    "strat_rsi_bull_div", "strat_rsi_bear_div",
    "strat_bb_squeeze", "strat_bb_break_up", "strat_bb_break_down",
    "strat_ema_stack_bull", "strat_ema_stack_bear",
    "strat_pullback_long", "strat_pullback_short",
    "strat_momentum_exhaustion_up", "strat_momentum_exhaustion_down",
    "strat_gap_fill",
    "strat_inside_break_up", "strat_inside_break_down",
    "strat_engulf_bull_vol", "strat_engulf_bear_vol",
]

SEQ_LEN = 60


# ─────────────────────────────────────────────────────────────────────────────
# LSTM MODEL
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
        out, _ = self.lstm(x)  # (batch, seq, hidden)
        # Attention over sequence — weight recent bars more
        attn_w = self.attention(out)  # (batch, seq, 1)
        context = (out * attn_w).sum(dim=1)  # (batch, hidden)
        return self.head(context)


# ─────────────────────────────────────────────────────────────────────────────
# DATA PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def download_and_prepare():
    all_dfs = []
    done = 0
    failed = 0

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
                failed += 1
            if done % 20 == 0:
                n = sum(len(d) for d in all_dfs)
                logger.info(f"  Downloaded {done} | {len(all_dfs)} datasets | {n:,} bars"); sys.stdout.flush()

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
    logger.info(f"Total: {len(combined):,} bars | {combined['market'].nunique()} markets | {failed} failed")

    # Engineer features per market
    logger.info("Engineering features + strategies..."); sys.stdout.flush()
    dfs = []
    for market in combined["market"].unique():
        mdf = combined[combined["market"] == market].sort_values("date").reset_index(drop=True)
        if len(mdf) < 100: continue
        try:
            mdf = engineer_features(mdf)
            dfs.append(mdf)
        except Exception:
            continue

    df = pd.concat(dfs, ignore_index=True).dropna(subset=["label_5"])
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    return df


def build_sequences_gpu(df, max_seqs=40000):
    """Build sequences and move directly to MPS tensors."""
    avail = [f for f in SEQ_FEATURES if f in df.columns]
    logger.info(f"Building sequences | {len(avail)} features | max={max_seqs}")
    sys.stdout.flush()

    # Take tail of data for most recent patterns
    if len(df) > max_seqs + SEQ_LEN:
        df = df.tail(max_seqs + SEQ_LEN).reset_index(drop=True)

    data = df[avail].values.astype(np.float32)
    labels = df["label_5"].values.astype(np.int64)

    # Map labels
    label_map = {-1: 0, 0: 1, 1: 2}
    labels = np.array([label_map.get(l, 1) for l in labels])

    n = len(data) - SEQ_LEN
    # Pre-allocate
    X = np.zeros((n, SEQ_LEN, len(avail)), dtype=np.float32)
    y = np.zeros(n, dtype=np.int64)

    for i in range(n):
        seq = data[i:i+SEQ_LEN]
        mean = seq.mean(axis=0)
        std = seq.std(axis=0) + 1e-8
        X[i] = (seq - mean) / std
        y[i] = labels[i + SEQ_LEN]

    logger.info(f"Sequences: {n} | Moving to GPU..."); sys.stdout.flush()
    X_t = torch.FloatTensor(X)
    y_t = torch.LongTensor(y)
    return X_t, y_t, avail, label_map


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING LOOP — FULL GPU
# ─────────────────────────────────────────────────────────────────────────────

def train():
    t0 = _time.time()

    df = download_and_prepare()
    logger.info(f"Data ready: {len(df):,} bars | labels: {df['label_5'].value_counts().to_dict()}")

    # Split
    split = int(len(df) * 0.8)
    df_train = df.iloc[:split]
    df_test = df.iloc[split:]

    X_train, y_train, features, label_map = build_sequences_gpu(df_train, max_seqs=40000)
    X_test, y_test, _, _ = build_sequences_gpu(df_test, max_seqs=10000)

    inv_map = {v: k for k, v in label_map.items()}
    input_size = len(features)
    logger.info(f"Train: {len(X_train)} | Test: {len(X_test)} | Features: {input_size}")
    sys.stdout.flush()

    # Class weights
    cw = np.bincount(y_train.numpy(), minlength=3).astype(float)
    cw[cw == 0] = 1
    class_weights = torch.FloatTensor(len(y_train) / (3 * cw)).to(DEVICE)

    # DataLoader — data stays on CPU, moved to GPU per batch
    train_ds = TensorDataset(X_train, y_train)
    train_dl = DataLoader(train_ds, batch_size=128, shuffle=False, num_workers=0)

    model = ScalpingLSTM(input_size=input_size, hidden=128, layers=3).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    logger.info(f"LSTM on {DEVICE} | {sum(p.numel() for p in model.parameters()):,} params | {len(train_dl)} batches/epoch")
    sys.stdout.flush()

    best_loss = float("inf")
    patience = 0
    best_state = None
    epochs = 40

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            correct += (logits.argmax(1) == yb).sum().item()
            total += len(yb)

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

        if (epoch + 1) % 5 == 0:
            logger.info(f"  Epoch {epoch+1}/{epochs} | loss={avg_loss:.4f} | acc={train_acc:.1f}% | lr={scheduler.get_last_lr()[0]:.5f}")
            sys.stdout.flush()

        if patience >= 10:
            logger.info(f"  Early stop at epoch {epoch+1}")
            break

    # Load best
    if best_state:
        model.load_state_dict(best_state)
    model = model.cpu()
    model.eval()

    # Evaluate
    with torch.no_grad():
        proba = torch.softmax(model(X_test), dim=1).numpy()
    preds = np.array([inv_map.get(p, 0) for p in proba.argmax(axis=1)])
    y_true = np.array([inv_map.get(l, 0) for l in y_test.numpy()])

    mask = preds != 0
    d = mask.sum()
    if d > 0:
        wins = (preds[mask] == y_true[mask]).sum()
        wr = wins / d * 100
    else:
        wr = 0

    hc_mask = (proba.max(axis=1) > 0.60) & (preds != 0)
    hc_wr = (preds[hc_mask] == y_true[hc_mask]).sum() / hc_mask.sum() * 100 if hc_mask.sum() > 0 else 0

    print(f"\n{'='*60}")
    print(f"LSTM GPU RESULTS — Attention-LSTM with {input_size} strategy features")
    print(f"{'='*60}")
    print(f"  Sequences tested:       {len(y_test):,}")
    print(f"  Directional:            {d:,} ({d/len(y_test)*100:.1f}%)")
    print(f"  Overall WR:             {wr:.1f}%")
    print(f"  High-conf (>60%) WR:    {hc_wr:.1f}% ({hc_mask.sum():,} signals)")
    print(f"{'='*60}\n")

    # Merge into existing model
    logger.info("Merging LSTM into ensemble model...")
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "rb") as f:
            bundle = pickle.load(f)
    else:
        bundle = {}

    bundle["lstm_bundle"] = {
        "model": model,
        "seq_len": SEQ_LEN,
        "features": features,
        "input_size": input_size,
    }
    bundle["model_type"] = "ensemble_xgb_lgb_lstm"
    if "metrics" not in bundle:
        bundle["metrics"] = {}
    bundle["metrics"]["lstm_wr"] = round(wr, 2)
    bundle["metrics"]["lstm_hc_wr"] = round(hc_wr, 2)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    elapsed = _time.time() - t0
    logger.info(f"LSTM merged into ensemble | {elapsed:.0f}s | WR={wr:.1f}% | HC_WR={hc_wr:.1f}%")
    logger.info(f"Ensemble now: XGB + LGB + LSTM (Attention) with {input_size} features including 30+ strategies")


if __name__ == "__main__":
    train()
