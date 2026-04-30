#!/usr/bin/env python3
"""
train_signal_model.py — Train XGBoost + LightGBM + LSTM ensemble signal model.

Three models, one vote:
  1. XGBoost   — tabular features (OBI, CVD, spread, RSI, BB, etc.)
  2. LightGBM  — same features, decorrelated boosting algorithm
  3. LSTM      — raw 60-tick sequences (price, OBI, CVD, spread)

Ensemble: weighted average of probabilities → direction + confidence.

Data sources (in priority order):
  1. data/candles/candles_1m_*.parquet  — live recorded candles (has OBI/CVD/spread)
  2. data/bnf_min.parquet              — Kite historical (OHLCV only, no microstructure)

Usage:
  python train_signal_model.py                    # train all models
  python train_signal_model.py --retrain          # force retrain
  python train_signal_model.py --eval-only        # evaluate existing ensemble
"""

import argparse
import logging
import math
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import lightgbm as lgb

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger("TRAIN")

MODEL_PATH = Path("data/signal_model.pkl")

# ─────────────────────────────────────────────────────────────────────────────
# FEATURE COLUMNS
# ─────────────────────────────────────────────────────────────────────────────

# Tabular features for XGB/LGB
TABULAR_FEATURES = [
    "ret_1", "ret_5", "ret_15", "ret_30",
    "atr_14", "atr_pct",
    "vwap_dist",
    "rsi_14",
    "ema_cross",
    "vol_ratio",
    "bb_pct",
    "hour", "minute_of_day", "day_of_week",
    "is_first_30", "is_last_30",
    "oi_change",
    # Microstructure features (from tick recorder candles)
    "obi_mean", "obi_std", "obi_min", "obi_max",
    "cvd_delta",
    "spread_mean", "spread_max",
    "bid_pressure",
    "tick_count",
]

# LSTM sequence features (per-tick)
LSTM_SEQ_FEATURES = ["close", "obi_mean", "cvd_delta", "spread_mean", "vol_ratio"]
LSTM_SEQ_LEN      = 60  # look back 60 candles (60 minutes)


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING — merges recorded candles + historical
# ─────────────────────────────────────────────────────────────────────────────

def load_recorded_candles() -> pd.DataFrame:
    """Load all daily candle files from tick recorder."""
    candle_dir = Path("data/candles")
    files = sorted(candle_dir.glob("candles_1m_*.parquet"))
    if not files:
        return pd.DataFrame()

    dfs = []
    for f in files:
        try:
            df = pd.read_parquet(f)
            dfs.append(df)
        except Exception as e:
            logger.warning(f"Skipping {f.name}: {e}")

    if not dfs:
        return pd.DataFrame()

    combined = pd.concat(dfs, ignore_index=True)
    logger.info(f"Loaded {len(combined)} recorded candles from {len(files)} files")
    return combined


def load_historical() -> pd.DataFrame:
    """Load Kite historical minute data."""
    for path in ["data/bnf_min.parquet", "data/bnf_minute.parquet", "data/bnf_1min_candles.parquet"]:
        p = Path(path)
        if p.exists():
            df = pd.read_parquet(p)
            logger.info(f"Loaded {len(df)} historical bars from {path}")
            return df
    return pd.DataFrame()


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features to candle dataframe."""
    df = df.copy()

    # Ensure we have 'close' column
    if "close" not in df.columns and "last_price" in df.columns:
        df["close"] = df["last_price"]

    if "close" not in df.columns:
        raise ValueError("No 'close' column found in data")

    px = df["close"]

    # Returns
    df["ret_1"]  = px.pct_change(1)
    df["ret_5"]  = px.pct_change(5)
    df["ret_15"] = px.pct_change(15)
    df["ret_30"] = px.pct_change(30)

    # ATR proxy
    if "high" in df.columns and "low" in df.columns:
        df["atr_14"]  = (df["high"] - df["low"]).rolling(14).mean()
    else:
        df["atr_14"] = px.rolling(14).apply(lambda x: x.max() - x.min(), raw=True)
    df["atr_pct"] = df["atr_14"] / px

    # RSI(14)
    delta  = px.diff()
    gain   = delta.clip(lower=0).rolling(14).mean()
    loss   = (-delta.clip(upper=0)).rolling(14).mean()
    rs     = gain / (loss + 1e-9)
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # EMA cross
    ema9  = px.ewm(span=9, adjust=False).mean()
    ema21 = px.ewm(span=21, adjust=False).mean()
    df["ema_cross"] = (ema9 - ema21) / px

    # Bollinger %B
    bb_mean = px.rolling(20).mean()
    bb_std  = px.rolling(20).std()
    df["bb_pct"] = (px - (bb_mean - 2 * bb_std)) / (4 * bb_std + 1e-9)

    # Volume ratio
    if "volume" in df.columns:
        df["vol_ratio"] = df["volume"] / (df["volume"].rolling(20).mean() + 1)
    elif "vol_ratio" not in df.columns:
        df["vol_ratio"] = 1.0

    # VWAP distance
    if "vwap" in df.columns:
        df["vwap_dist"] = (px - df["vwap"]) / (df["vwap"] + 1e-9)
    elif "vwap_dist" not in df.columns:
        df["vwap_dist"] = 0.0

    # Time features
    if "date" in df.columns:
        ts = pd.to_datetime(df["date"])
        df["hour"]          = ts.dt.hour
        df["minute_of_day"] = ts.dt.hour * 60 + ts.dt.minute
        df["day_of_week"]   = ts.dt.dayofweek
        df["is_first_30"]   = (df["minute_of_day"] < 570).astype(int)
        df["is_last_30"]    = (df["minute_of_day"] > 840).astype(int)

    # Fill missing microstructure columns with 0
    for col in ["obi_mean", "obi_std", "obi_min", "obi_max",
                "cvd_delta", "spread_mean", "spread_max",
                "bid_pressure", "tick_count", "oi_change"]:
        if col not in df.columns:
            df[col] = 0.0

    # Label: direction 5 bars ahead (+1 = up > 0.1%, -1 = down > 0.1%, 0 = flat)
    future_ret = px.shift(-5) / px - 1
    df["label_5"] = 0
    df.loc[future_ret >  0.001, "label_5"] =  1   # LONG
    df.loc[future_ret < -0.001, "label_5"] = -1   # SHORT

    return df


def load_and_prepare() -> pd.DataFrame:
    """Load all data sources, merge, and engineer features."""
    recorded  = load_recorded_candles()
    historical = load_historical()

    # Merge: recorded has microstructure, historical has OHLCV only
    dfs = []
    if not recorded.empty:
        recorded = engineer_features(recorded)
        dfs.append(recorded)
    if not historical.empty:
        historical = engineer_features(historical)
        dfs.append(historical)

    if not dfs:
        raise FileNotFoundError(
            "No data found. Run bot with tick recorder to collect candles, "
            "or run: python data_downloader.py"
        )

    df = pd.concat(dfs, ignore_index=True)
    df = df.dropna(subset=["label_5"])

    # Filter market hours
    if "minute_of_day" in df.columns:
        mask = (df["minute_of_day"] >= 555) & (df["minute_of_day"] <= 885)
        df = df[mask]

    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    logger.info(f"Total training data: {len(df)} bars | labels: {df['label_5'].value_counts().to_dict()}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# WALK-FORWARD SPLIT
# ─────────────────────────────────────────────────────────────────────────────

def walk_forward_split(df, train_ratio=0.80):
    n     = len(df)
    split = int(n * train_ratio)
    return df.iloc[:split].copy(), df.iloc[split:].copy()


# ─────────────────────────────────────────────────────────────────────────────
# MODEL 1: XGBoost
# ─────────────────────────────────────────────────────────────────────────────

def train_xgboost(X_train, y_train, label_map):
    y_mapped = y_train.map(label_map)
    counts   = y_mapped.value_counts()
    total    = len(y_mapped)
    weights  = {k: total / (len(counts) * v) for k, v in counts.items()}
    sw       = y_mapped.map(weights)

    model = xgb.XGBClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
        gamma=1.0, reg_alpha=0.1, reg_lambda=1.0,
        num_class=3, objective="multi:softprob", eval_metric="mlogloss",
        use_label_encoder=False, random_state=42, n_jobs=-1, verbosity=0,
    )
    model.fit(X_train, y_mapped, sample_weight=sw, verbose=False)
    logger.info("XGBoost trained")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# MODEL 2: LightGBM
# ─────────────────────────────────────────────────────────────────────────────

def train_lightgbm(X_train, y_train, label_map):
    y_mapped = y_train.map(label_map)

    model = lgb.LGBMClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
        reg_alpha=0.1, reg_lambda=1.0,
        num_class=3, objective="multiclass", metric="multi_logloss",
        class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1,
    )
    model.fit(X_train, y_mapped, categorical_feature="auto")
    logger.info("LightGBM trained")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# MODEL 3: LSTM (PyTorch)
# ─────────────────────────────────────────────────────────────────────────────

class SeqDataset(Dataset):
    def __init__(self, sequences, labels):
        self.X = torch.FloatTensor(sequences)
        self.y = torch.LongTensor(labels)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, num_classes=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        # x: (batch, seq_len, features)
        out, (h_n, _) = self.lstm(x)
        last = h_n[-1]  # last layer's hidden state
        return self.fc(self.dropout(last))


def build_sequences(df, seq_features, seq_len, label_map):
    """Build sliding window sequences from dataframe."""
    avail = [f for f in seq_features if f in df.columns]
    if len(avail) < 2:
        return np.array([]), np.array([])

    data   = df[avail].values.astype(np.float32)
    labels = df["label_5"].map(label_map).values.astype(np.int64)

    # Normalize per-feature using rolling stats (prevents lookahead)
    # Simple: z-score over the sequence window
    sequences = []
    seq_labels = []
    for i in range(seq_len, len(data)):
        seq = data[i - seq_len:i].copy()
        # Z-score normalize each feature within the window
        mean = seq.mean(axis=0)
        std  = seq.std(axis=0) + 1e-8
        seq  = (seq - mean) / std
        sequences.append(seq)
        seq_labels.append(labels[i])

    return np.array(sequences), np.array(seq_labels)


def train_lstm(df_train, df_test, label_map, seq_features=LSTM_SEQ_FEATURES,
               seq_len=LSTM_SEQ_LEN, epochs=30, batch_size=128, lr=0.001):
    """Train LSTM on sequence data. Returns model + scaler info."""

    X_train_seq, y_train_seq = build_sequences(df_train, seq_features, seq_len, label_map)
    X_test_seq, y_test_seq   = build_sequences(df_test, seq_features, seq_len, label_map)

    if len(X_train_seq) < 100:
        logger.warning(f"Only {len(X_train_seq)} sequences — LSTM needs more data, skipping")
        return None

    avail_features = [f for f in seq_features if f in df_train.columns]
    input_size = len(avail_features)

    device = torch.device("cpu")  # MPS hangs on some operations; CPU is fast enough for this size
    logger.info(f"LSTM training on {device} | {len(X_train_seq)} sequences, {input_size} features")

    # Class weights for imbalanced data
    class_counts = np.bincount(y_train_seq, minlength=3).astype(float)
    class_counts[class_counts == 0] = 1
    class_weights = torch.FloatTensor(len(y_train_seq) / (3 * class_counts)).to(device)

    train_ds = SeqDataset(X_train_seq, y_train_seq)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)

    model = LSTMClassifier(input_size=input_size, hidden_size=64, num_layers=2, num_classes=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    best_loss = float("inf")
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X_batch, y_batch in train_dl:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_dl)
        scheduler.step(avg_loss)

        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= 8:
                logger.info(f"LSTM early stop at epoch {epoch+1}")
                break

        if (epoch + 1) % 10 == 0:
            logger.info(f"  Epoch {epoch+1}/{epochs} | loss={avg_loss:.4f}")

    model.load_state_dict(best_state)
    model.eval()

    # Evaluate
    if len(X_test_seq) > 0:
        with torch.no_grad():
            X_t = torch.FloatTensor(X_test_seq).to(device)
            proba = torch.softmax(model(X_t), dim=1).cpu().numpy()
            preds = proba.argmax(axis=1)
            inv_map = {v: k for k, v in label_map.items()}
            mask = preds != label_map[0]  # non-FLAT predictions (mapped value for 0)
            if mask.sum() > 0:
                directional = mask.sum()
                wins = (preds[mask] == y_test_seq[mask]).sum()
                wr = wins / directional * 100
                logger.info(f"LSTM test | directional={directional} | WR={wr:.1f}%")

    # Move model to CPU for serialization
    model = model.cpu()
    logger.info("LSTM trained")

    return {
        "model":     model,
        "seq_len":   seq_len,
        "features":  avail_features,
        "input_size": input_size,
    }


# ─────────────────────────────────────────────────────────────────────────────
# ENSEMBLE EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def ensemble_predict(xgb_model, lgb_model, lstm_bundle, X_tab, df_seq,
                     label_map, weights=(0.35, 0.35, 0.30)):
    """
    Ensemble prediction from all models.
    Returns (predictions, probabilities) arrays.
    """
    inv_map = {v: k for k, v in label_map.items()}
    w_xgb, w_lgb, w_lstm = weights

    # XGBoost proba
    y_mapped_tab = X_tab.copy()
    xgb_proba = xgb_model.predict_proba(y_mapped_tab)

    # LightGBM proba
    lgb_proba = lgb_model.predict_proba(y_mapped_tab)

    # LSTM proba (or fallback to uniform)
    if lstm_bundle and len(df_seq) > lstm_bundle["seq_len"]:
        seq_features = lstm_bundle["features"]
        seq_len      = lstm_bundle["seq_len"]
        X_seq, _     = build_sequences(df_seq, seq_features, seq_len, label_map)

        if len(X_seq) > 0:
            lstm_model = lstm_bundle["model"]
            lstm_model.eval()
            with torch.no_grad():
                X_t = torch.FloatTensor(X_seq)
                lstm_proba_raw = torch.softmax(lstm_model(X_t), dim=1).numpy()

            # Align lengths — LSTM has fewer predictions (offset by seq_len)
            offset = len(xgb_proba) - len(lstm_proba_raw)
            if offset > 0:
                # Pad LSTM with uniform for the first `offset` rows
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

    # Weighted average
    total_w = w_xgb + w_lgb + w_lstm
    ensemble_proba = (w_xgb * xgb_proba + w_lgb * lgb_proba + w_lstm * lstm_proba) / total_w

    preds_mapped = ensemble_proba.argmax(axis=1)
    preds = np.array([inv_map.get(p, 0) for p in preds_mapped])

    return preds, ensemble_proba


def evaluate_ensemble(preds, proba, y_test, label_map):
    """Evaluate ensemble predictions."""
    inv_map = {v: k for k, v in label_map.items()}

    mask = preds != 0  # directional only
    directional = mask.sum()

    if directional == 0:
        logger.warning("Ensemble predicts FLAT for everything")
        return {}

    wins = (preds[mask] == y_test.values[mask]).sum()
    wr   = wins / directional * 100

    max_proba  = proba.max(axis=1)
    high_conf  = (max_proba > 0.55).sum()
    vhigh_conf = (max_proba > 0.65).sum()

    logger.info(f"\n{'='*55}")
    logger.info(f"ENSEMBLE TEST RESULTS (XGB + LGB + LSTM)")
    logger.info(f"  Test bars:          {len(y_test)}")
    logger.info(f"  Directional sigs:   {directional} ({directional/len(y_test)*100:.1f}%)")
    logger.info(f"  Win Rate:           {wr:.1f}%")
    logger.info(f"  High-conf (>55%):   {high_conf}")
    logger.info(f"  V-high-conf (>65%): {vhigh_conf}")
    logger.info(f"{'='*55}")

    return {
        "win_rate":         round(wr, 2),
        "directional_pct":  round(directional / len(y_test) * 100, 2),
        "high_conf_count":  int(high_conf),
        "vhigh_conf_count": int(vhigh_conf),
        "test_bars":        len(y_test),
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain",   action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    Path("data").mkdir(exist_ok=True)

    if MODEL_PATH.exists() and not args.retrain and not args.eval_only:
        logger.info(f"Model already exists at {MODEL_PATH}. Use --retrain to force.")
        return

    # Load & prepare data
    df = load_and_prepare()

    label_map = {-1: 0, 0: 1, 1: 2}
    inv_map   = {v: k for k, v in label_map.items()}

    # Walk-forward split
    df_train, df_test = walk_forward_split(df)
    logger.info(f"Train: {len(df_train)} | Test: {len(df_test)}")

    # Tabular features
    avail_tab = [c for c in TABULAR_FEATURES if c in df.columns]
    missing   = set(TABULAR_FEATURES) - set(avail_tab)
    if missing:
        logger.info(f"Features not in data (zero-filled): {missing}")

    X_train = df_train[avail_tab].fillna(0)
    X_test  = df_test[avail_tab].fillna(0)
    y_train = df_train["label_5"].astype(int)
    y_test  = df_test["label_5"].astype(int)

    if args.eval_only:
        with open(MODEL_PATH, "rb") as f:
            bundle = pickle.load(f)
        preds, proba = ensemble_predict(
            bundle["xgb_model"], bundle["lgb_model"], bundle.get("lstm_bundle"),
            X_test, df_test, label_map,
        )
        evaluate_ensemble(preds, proba, y_test, label_map)
        return

    # Train all models
    logger.info("Training XGBoost...")
    xgb_model = train_xgboost(X_train, y_train, label_map)

    logger.info("Training LightGBM...")
    lgb_model = train_lightgbm(X_train, y_train, label_map)

    logger.info("Training LSTM...")
    lstm_bundle = train_lstm(df_train, df_test, label_map)

    # Ensemble evaluation
    preds, proba = ensemble_predict(xgb_model, lgb_model, lstm_bundle, X_test, df_test, label_map)
    metrics = evaluate_ensemble(preds, proba, y_test, label_map)

    # Feature importance (XGBoost)
    fi = pd.Series(xgb_model.feature_importances_, index=X_train.columns)
    top5 = fi.nlargest(5)
    logger.info("\nXGBoost top 5 features:")
    for feat, imp in top5.items():
        logger.info(f"  {feat:20s}: {imp:.4f}")

    # Save ensemble bundle
    bundle = {
        "xgb_model":     xgb_model,
        "lgb_model":     lgb_model,
        "lstm_bundle":   lstm_bundle,
        "label_map":     label_map,
        "inv_label_map": inv_map,
        "features":      avail_tab,
        "metrics":       metrics,
        "trained_on":    str(df["date"].max())[:10] if "date" in df.columns else "unknown",
        "n_bars":        len(df_train),
        "model_type":    "ensemble_xgb_lgb_lstm",
        # Backward compat: brain.py reads "model" for XGBoost scoring
        "model":         xgb_model,
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    logger.info(f"\nEnsemble saved → {MODEL_PATH}")
    logger.info(f"Win rate: {metrics.get('win_rate', '?')}%")


if __name__ == "__main__":
    main()
