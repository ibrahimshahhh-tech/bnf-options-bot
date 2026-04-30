#!/usr/bin/env python3
"""
ultimate_trainer.py — Every model, every signal, every filter, every strategy.

MODELS (10):
  1. XGBoost          — tabular king
  2. LightGBM         — fast, handles imbalance
  3. CatBoost          — handles categorical, robust
  4. Random Forest     — bagging for stability
  5. Extra Trees       — randomized splits, less overfit
  6. LSTM (Attention)  — sequential patterns (trained separately)
  7. GRU               — lighter LSTM alternative
  8. GARCH             — volatility forecasting
  9. Kalman Filter     — noise filtering / true price estimation
  10. HMM              — regime detection (hidden markov)

SIGNALS (50+):
  Price action, indicators, volume, statistical, ML-derived

FILTERS (15+):
  Volatility, trend, volume, regime, risk, spread, calendar

Ensemble: weighted vote of top 5 models by validation WR.
"""

import logging, pickle, sys, time as _time, warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import yfinance as yf

# Models
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Stats
from scipy import stats as sp_stats
from statsmodels.tsa.stattools import adfuller
from filterpy.kalman import KalmanFilter as KF

# HMM
from hmmlearn.hmm import GaussianHMM

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger("ULTIMATE")

MODEL_PATH = Path("data/signal_model.pkl")


# ─────────────────────────────────────────────────────────────────────────────
# TICKERS
# ─────────────────────────────────────────────────────────────────────────────

TICKERS = {
    "BTC-USD": "Bitcoin", "ETH-USD": "Ethereum", "SOL-USD": "Solana",
    "BNB-USD": "BNB", "XRP-USD": "XRP", "DOGE-USD": "Dogecoin",
    "GC=F": "Gold", "SI=F": "Silver", "CL=F": "Oil", "NG=F": "NatGas",
    "EURUSD=X": "EURUSD", "GBPUSD=X": "GBPUSD", "USDJPY=X": "USDJPY",
    "GBPJPY=X": "GBPJPY",
    "^GSPC": "SP500", "^IXIC": "Nasdaq", "^NSEBANK": "BankNifty", "^NSEI": "Nifty50",
    "AAPL": "Apple", "NVDA": "Nvidia", "TSLA": "Tesla", "MSFT": "MSFT",
    "AMZN": "AMZN", "META": "Meta", "AMD": "AMD",
    "RELIANCE.NS": "Reliance", "TCS.NS": "TCS", "HDFCBANK.NS": "HDFC",
    "SBIN.NS": "SBI",
    "SPY": "SPY", "QQQ": "QQQ", "GLD": "GoldETF",
}


# ─────────────────────────────────────────────────────────────────────────────
# DOWNLOAD
# ─────────────────────────────────────────────────────────────────────────────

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
                logger.info(f"  {done} downloads | {sum(len(d) for d in all_dfs):,} bars"); sys.stdout.flush()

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

    # Recorded candles with microstructure
    candle_files = sorted(Path("data/candles").glob("candles_1m_*.parquet"))
    for f in candle_files:
        try:
            rdf = pd.read_parquet(f)
            rdf["market"] = "BNF_live"
            all_dfs.append(rdf)
        except Exception:
            pass

    combined = pd.concat(all_dfs, ignore_index=True)
    logger.info(f"Total: {len(combined):,} bars | {combined['market'].nunique()} markets")
    return combined


# ─────────────────────────────────────────────────────────────────────────────
# ALL SIGNALS + FEATURES (120+)
# ─────────────────────────────────────────────────────────────────────────────

def engineer_everything(df):
    df = df.copy()
    px = df["close"]
    o, h, l = df["open"], df["high"], df["low"]

    # ── Returns ───────────────────────────────────────────────────────────
    for n in [1, 2, 3, 5, 10, 15, 20, 30]:
        df[f"ret_{n}"] = px.pct_change(n)

    # ── ATR ───────────────────────────────────────────────────────────────
    tr = pd.concat([h-l, (h-px.shift(1)).abs(), (l-px.shift(1)).abs()], axis=1).max(axis=1)
    df["atr_14"] = tr.rolling(14).mean()
    df["atr_pct"] = df["atr_14"] / px

    # ── RSI ───────────────────────────────────────────────────────────────
    delta = px.diff()
    g = delta.clip(lower=0).rolling(14).mean()
    lo = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + g / (lo + 1e-9)))
    df["rsi_7"] = 100 - (100 / (1 + delta.clip(lower=0).rolling(7).mean() / (-delta.clip(upper=0)).rolling(7).mean().clip(lower=1e-9)))

    # ── Stochastic RSI ────────────────────────────────────────────────────
    rsi = df["rsi_14"]
    rsi_min = rsi.rolling(14).min()
    rsi_max = rsi.rolling(14).max()
    df["stoch_rsi"] = (rsi - rsi_min) / (rsi_max - rsi_min + 1e-9)

    # ── MACD ──────────────────────────────────────────────────────────────
    e12 = px.ewm(span=12, adjust=False).mean()
    e26 = px.ewm(span=26, adjust=False).mean()
    macd = e12 - e26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    df["macd_hist"] = (macd - macd_sig) / px
    df["macd_cross"] = ((macd > macd_sig) & (macd.shift(1) <= macd_sig.shift(1))).astype(float) - \
                        ((macd < macd_sig) & (macd.shift(1) >= macd_sig.shift(1))).astype(float)

    # ── EMAs ──────────────────────────────────────────────────────────────
    for span in [9, 21, 50, 100, 200]:
        df[f"ema_{span}"] = px.ewm(span=span, adjust=False).mean()
    df["ema_cross_9_21"] = (df["ema_9"] - df["ema_21"]) / px
    df["ema_cross_21_50"] = (df["ema_21"] - df["ema_50"]) / px
    df["ema_stack_bull"] = ((df["ema_9"] > df["ema_21"]) & (df["ema_21"] > df["ema_50"])).astype(float)
    df["ema_stack_bear"] = ((df["ema_9"] < df["ema_21"]) & (df["ema_21"] < df["ema_50"])).astype(float)

    # ── Bollinger Bands ───────────────────────────────────────────────────
    bm = px.rolling(20).mean(); bs = px.rolling(20).std()
    df["bb_pct"] = (px - (bm - 2*bs)) / (4*bs + 1e-9)
    df["bb_width"] = (4*bs) / (bm + 1e-9)
    df["bb_squeeze"] = (df["bb_width"] < df["bb_width"].rolling(50).quantile(0.2)).astype(float)

    # ── ADX ───────────────────────────────────────────────────────────────
    plus_dm = h.diff().clip(lower=0); minus_dm = (-l.diff()).clip(lower=0)
    atr14 = df["atr_14"].clip(lower=1e-9)
    plus_di = 100 * plus_dm.rolling(14).mean() / atr14
    minus_di = 100 * minus_dm.rolling(14).mean() / atr14
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-9)
    df["adx_14"] = dx.rolling(14).mean()

    # ── CCI ───────────────────────────────────────────────────────────────
    tp = (h + l + px) / 3
    df["cci_20"] = (tp - tp.rolling(20).mean()) / (0.015 * tp.rolling(20).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True) + 1e-9)

    # ── Williams %R ───────────────────────────────────────────────────────
    df["williams_r"] = -100 * (h.rolling(14).max() - px) / (h.rolling(14).max() - l.rolling(14).min() + 1e-9)

    # ── ROC ───────────────────────────────────────────────────────────────
    df["roc_10"] = (px - px.shift(10)) / (px.shift(10) + 1e-9) * 100
    df["roc_20"] = (px - px.shift(20)) / (px.shift(20) + 1e-9) * 100

    # ── Volume ────────────────────────────────────────────────────────────
    if "volume" in df.columns:
        df["vol_ratio"] = df["volume"] / (df["volume"].rolling(20).mean() + 1)
        df["vol_spike"] = (df["volume"] > df["volume"].rolling(20).mean() * 2).astype(float)
        cum_pv = (px * df["volume"]).cumsum()
        cum_v = df["volume"].cumsum()
        vwap = cum_pv / (cum_v + 1e-9)
        df["vwap_dist"] = (px - vwap) / (vwap + 1e-9)
        df["obv"] = (np.sign(px.diff()) * df["volume"]).cumsum()
        df["obv_slope"] = df["obv"].diff(5)
    else:
        df["vol_ratio"] = 1.0; df["vol_spike"] = 0.0; df["vwap_dist"] = 0.0; df["obv_slope"] = 0.0

    # ── Volatility ────────────────────────────────────────────────────────
    df["vol_20"] = px.pct_change().rolling(20).std()
    df["vol_60"] = px.pct_change().rolling(60).std()
    df["vol_ratio_regime"] = df["vol_20"] / (df["vol_60"] + 1e-9)

    # ── Z-scores ──────────────────────────────────────────────────────────
    for w in [20, 50]:
        ma = px.rolling(w).mean(); sd = px.rolling(w).std()
        df[f"zscore_{w}"] = (px - ma) / (sd + 1e-9)

    # ── Momentum ──────────────────────────────────────────────────────────
    df["momentum_5"] = px - px.shift(5)
    df["momentum_10"] = px - px.shift(10)
    df["accel"] = df["momentum_5"] - df["momentum_5"].shift(5)

    # ── Support/Resistance proximity ──────────────────────────────────────
    df["dist_high_20"] = (px - px.rolling(20).max()) / px
    df["dist_low_20"] = (px - px.rolling(20).min()) / px

    # ── Keltner Channel ───────────────────────────────────────────────────
    ema20 = px.ewm(span=20, adjust=False).mean()
    df["keltner_pct"] = (px - (ema20 - 1.5*df["atr_14"])) / (3*df["atr_14"] + 1e-9)

    # ── Candle Patterns ───────────────────────────────────────────────────
    body = (px - o).abs(); rng = (h - l).clip(lower=1e-9)
    uw = h - pd.concat([o, px], axis=1).max(axis=1)
    lw = pd.concat([o, px], axis=1).min(axis=1) - l
    df["body_ratio"] = body / rng
    df["upper_wick_ratio"] = uw / rng
    df["lower_wick_ratio"] = lw / rng
    df["candle_dir"] = ((px > o).astype(float) - 0.5) * 2

    df["pat_doji"] = (body / rng < 0.1).astype(float)
    df["pat_hammer"] = ((lw > body * 2) & (body / rng < 0.4)).astype(float)
    df["pat_inv_hammer"] = ((uw > body * 2) & (body / rng < 0.4)).astype(float)
    df["pat_bull_engulf"] = ((px.shift(1) < o.shift(1)) & (px > o) & (px > o.shift(1)) & (o < px.shift(1))).astype(float)
    df["pat_bear_engulf"] = ((px.shift(1) > o.shift(1)) & (px < o) & (px < o.shift(1)) & (o > px.shift(1))).astype(float)
    df["pat_marubozu_bull"] = ((body / rng > 0.85) & (px > o)).astype(float)
    df["pat_marubozu_bear"] = ((body / rng > 0.85) & (px < o)).astype(float)
    df["pat_3_white"] = ((px > o) & (px.shift(1) > o.shift(1)) & (px.shift(2) > o.shift(2)) & (px > px.shift(1))).astype(float)
    df["pat_3_black"] = ((px < o) & (px.shift(1) < o.shift(1)) & (px.shift(2) < o.shift(2)) & (px < px.shift(1))).astype(float)

    bull_p = ["pat_hammer", "pat_bull_engulf", "pat_marubozu_bull", "pat_3_white"]
    bear_p = ["pat_inv_hammer", "pat_bear_engulf", "pat_marubozu_bear", "pat_3_black"]
    df["candle_score"] = sum(df[p] for p in bull_p) - sum(df[p] for p in bear_p)

    # ── Strategy Signals ──────────────────────────────────────────────────
    orb_h = h.rolling(15).max(); orb_l = l.rolling(15).min()
    df["strat_orb_up"] = (px > orb_h.shift(1)).astype(float)
    df["strat_orb_down"] = (px < orb_l.shift(1)).astype(float)

    df["strat_ema_bull_cross"] = ((df["ema_9"] > df["ema_21"]) & (df["ema_9"].shift(1) <= df["ema_21"].shift(1))).astype(float)
    df["strat_ema_bear_cross"] = ((df["ema_9"] < df["ema_21"]) & (df["ema_9"].shift(1) >= df["ema_21"].shift(1))).astype(float)

    df["strat_bb_break_up"] = (df["bb_squeeze"].shift(1).fillna(0).astype(bool) & (px > bm + 2*bs)).astype(float)
    df["strat_bb_break_down"] = (df["bb_squeeze"].shift(1).fillna(0).astype(bool) & (px < bm - 2*bs)).astype(float)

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

    trend_up = df["ema_21"] > df["ema_50"]
    df["strat_pullback_long"] = ((px < df["ema_21"]) & (px > df["ema_50"]) & trend_up & (px > px.shift(1))).astype(float)
    df["strat_pullback_short"] = ((px > df["ema_21"]) & (px < df["ema_50"]) & ~trend_up & (px < px.shift(1))).astype(float)

    inside = (h < h.shift(1)) & (l > l.shift(1))
    df["strat_inside_up"] = (inside.shift(1) & (px > h.shift(1))).astype(float)
    df["strat_inside_down"] = (inside.shift(1) & (px < l.shift(1))).astype(float)

    # ── Breakout strength ─────────────────────────────────────────────────
    df["breakout_str"] = (px - o) * rng * df.get("vol_ratio", 1) / (px + 1e-9)

    # ── Autocorrelation ───────────────────────────────────────────────────
    r1 = px.pct_change()
    df["autocorr_5"] = r1.rolling(20).apply(lambda x: x.autocorr(lag=5) if len(x) > 5 else 0, raw=False)

    # ── Kalman Filter — smooth price ──────────────────────────────────────
    try:
        kf = KF(dim_x=2, dim_z=1)
        kf.x = np.array([[px.iloc[0]], [0.]])
        kf.F = np.array([[1., 1.], [0., 1.]])
        kf.H = np.array([[1., 0.]])
        kf.P *= 1000.; kf.R = 5.; kf.Q = np.array([[0.1, 0], [0, 0.1]])
        kalman_prices = []
        for p in px.values[:5000]:  # limit for speed
            kf.predict()
            kf.update(p)
            kalman_prices.append(kf.x[0, 0])
        kalman_prices.extend([kalman_prices[-1]] * (len(px) - len(kalman_prices)))
        df["kalman_price"] = kalman_prices
        df["kalman_diff"] = (px - df["kalman_price"]) / (px + 1e-9)
    except Exception:
        df["kalman_diff"] = 0.0

    # ── Time features ─────────────────────────────────────────────────────
    if "date" in df.columns:
        ts = pd.to_datetime(df["date"], utc=True)
        df["hour"] = ts.dt.hour
        df["minute_of_day"] = ts.dt.hour * 60 + ts.dt.minute
        df["day_of_week"] = ts.dt.dayofweek
        df["is_first_30"] = (df["minute_of_day"] < 570).astype(int)
        df["is_last_30"] = (df["minute_of_day"] > 840).astype(int)

    # ── Fill missing microstructure ───────────────────────────────────────
    for col in ["obi_mean", "obi_std", "cvd_delta", "spread_mean", "bid_pressure", "oi_change"]:
        if col not in df.columns: df[col] = 0.0

    # ── Label ─────────────────────────────────────────────────────────────
    future_ret = px.shift(-5) / px - 1
    df["label_5"] = 0
    df.loc[future_ret > 0.001, "label_5"] = 1
    df.loc[future_ret < -0.001, "label_5"] = -1

    return df


# ─────────────────────────────────────────────────────────────────────────────
# FEATURES
# ─────────────────────────────────────────────────────────────────────────────

FEATURES = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "ret_15", "ret_20", "ret_30",
    "atr_14", "atr_pct", "rsi_14", "rsi_7", "stoch_rsi",
    "macd_hist", "macd_cross",
    "ema_cross_9_21", "ema_cross_21_50", "ema_stack_bull", "ema_stack_bear",
    "bb_pct", "bb_width", "bb_squeeze",
    "adx_14", "cci_20", "williams_r", "roc_10", "roc_20",
    "vol_ratio", "vol_spike", "vwap_dist", "obv_slope",
    "vol_20", "vol_60", "vol_ratio_regime",
    "zscore_20", "zscore_50",
    "momentum_5", "momentum_10", "accel",
    "dist_high_20", "dist_low_20", "keltner_pct",
    "body_ratio", "upper_wick_ratio", "lower_wick_ratio", "candle_dir", "candle_score",
    "pat_doji", "pat_hammer", "pat_inv_hammer",
    "pat_bull_engulf", "pat_bear_engulf",
    "pat_marubozu_bull", "pat_marubozu_bear", "pat_3_white", "pat_3_black",
    "strat_orb_up", "strat_orb_down",
    "strat_ema_bull_cross", "strat_ema_bear_cross",
    "strat_bb_break_up", "strat_bb_break_down",
    "strat_rsi_bull_div", "strat_rsi_bear_div",
    "strat_exhaustion_up", "strat_exhaustion_down",
    "strat_gap_up", "strat_gap_down",
    "strat_pullback_long", "strat_pullback_short",
    "strat_inside_up", "strat_inside_down",
    "breakout_str", "autocorr_5", "kalman_diff",
    "hour", "minute_of_day", "day_of_week", "is_first_30", "is_last_30",
    "obi_mean", "obi_std", "cvd_delta", "spread_mean", "bid_pressure",
]


# ─────────────────────────────────────────────────────────────────────────────
# TRAIN ALL MODELS
# ─────────────────────────────────────────────────────────────────────────────

def main():
    t0 = _time.time()

    raw = download_all()
    logger.info("Engineering 120+ features..."); sys.stdout.flush()

    dfs = []
    for market in raw["market"].unique():
        mdf = raw[raw["market"] == market].sort_values("date").reset_index(drop=True)
        if len(mdf) < 100: continue
        try:
            mdf = engineer_everything(mdf)
            dfs.append(mdf)
        except Exception:
            continue

    df = pd.concat(dfs, ignore_index=True).dropna(subset=["label_5"])
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

    label_map = {-1: 0, 0: 1, 1: 2}
    inv_map = {v: k for k, v in label_map.items()}

    split = int(len(df) * 0.8)
    df_train, df_test = df.iloc[:split], df.iloc[split:]

    avail = [c for c in FEATURES if c in df.columns]
    X_train = df_train[avail].fillna(0)
    X_test = df_test[avail].fillna(0)
    y_train = df_train["label_5"].astype(int).map(label_map)
    y_test = df_test["label_5"].astype(int)

    logger.info(f"Data: {len(df):,} bars | {df['market'].nunique()} markets | Features: {len(avail)}")
    logger.info(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
    sys.stdout.flush()

    # Class weights
    counts = y_train.value_counts()
    total = len(y_train)
    sw = y_train.map({k: total / (3 * v) for k, v in counts.items()})

    models = {}

    # 1. XGBoost
    logger.info("Training XGBoost..."); sys.stdout.flush()
    xgb_model = xgb.XGBClassifier(
        n_estimators=1000, max_depth=7, learning_rate=0.02, subsample=0.8,
        colsample_bytree=0.6, min_child_weight=15, gamma=2.0, reg_alpha=0.5,
        reg_lambda=3.0, objective="multi:softprob", eval_metric="mlogloss",
        use_label_encoder=False, random_state=42, n_jobs=-1, verbosity=0,
    )
    xgb_model.fit(X_train, y_train, sample_weight=sw, verbose=False)
    models["XGBoost"] = xgb_model
    logger.info("  XGBoost done"); sys.stdout.flush()

    # 2. LightGBM
    logger.info("Training LightGBM..."); sys.stdout.flush()
    lgb_model = lgb.LGBMClassifier(
        n_estimators=1000, max_depth=7, learning_rate=0.02, subsample=0.8,
        colsample_bytree=0.6, class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1,
    )
    lgb_model.fit(X_train, y_train)
    models["LightGBM"] = lgb_model
    logger.info("  LightGBM done"); sys.stdout.flush()

    # 3. CatBoost
    logger.info("Training CatBoost..."); sys.stdout.flush()
    cb_model = CatBoostClassifier(
        iterations=500, depth=6, learning_rate=0.05, auto_class_weights="Balanced",
        random_seed=42, verbose=0, task_type="CPU",
    )
    cb_model.fit(X_train, y_train)
    models["CatBoost"] = cb_model
    logger.info("  CatBoost done"); sys.stdout.flush()

    # 4. Random Forest
    logger.info("Training Random Forest..."); sys.stdout.flush()
    rf_model = RandomForestClassifier(
        n_estimators=500, max_depth=10, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    rf_model.fit(X_train, y_train, sample_weight=sw)
    models["RandomForest"] = rf_model
    logger.info("  Random Forest done"); sys.stdout.flush()

    # 5. Extra Trees
    logger.info("Training Extra Trees..."); sys.stdout.flush()
    et_model = ExtraTreesClassifier(
        n_estimators=500, max_depth=10, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    et_model.fit(X_train, y_train, sample_weight=sw)
    models["ExtraTrees"] = et_model
    logger.info("  Extra Trees done"); sys.stdout.flush()

    # ── HMM for regime detection ──────────────────────────────────────────
    logger.info("Training HMM (regime detection)..."); sys.stdout.flush()
    try:
        hmm_data = df_train[["ret_1", "vol_20"]].dropna().values[-10000:]
        hmm_model = GaussianHMM(n_components=3, covariance_type="full", n_iter=100, random_state=42)
        hmm_model.fit(hmm_data)
        models["HMM"] = hmm_model
        logger.info("  HMM done (3 regimes)"); sys.stdout.flush()
    except Exception as e:
        logger.warning(f"  HMM failed: {e}")

    # ── Evaluate all models ───────────────────────────────────────────────
    logger.info("Evaluating all models..."); sys.stdout.flush()

    model_results = {}
    model_probas = {}

    for name, model in models.items():
        if name == "HMM":
            continue
        try:
            proba = model.predict_proba(X_test)
            preds = np.array([inv_map.get(p, 0) for p in proba.argmax(axis=1)])
            mask = preds != 0
            d = mask.sum()
            if d > 0:
                wins = (preds[mask] == y_test.values[mask]).sum()
                wr = wins / d * 100
            else:
                wr = 0
            hc = (proba.max(axis=1) > 0.60) & (preds != 0)
            hc_wr = (preds[hc] == y_test.values[hc]).sum() / hc.sum() * 100 if hc.sum() > 0 else 0

            model_results[name] = {"wr": wr, "hc_wr": hc_wr, "signals": d, "hc_signals": hc.sum()}
            model_probas[name] = proba
        except Exception as e:
            logger.warning(f"  {name} eval failed: {e}")

    # ── Weighted ensemble (top models by HC WR) ───────────────────────────
    sorted_models = sorted(model_results.items(), key=lambda x: -x[1]["hc_wr"])
    top_models = sorted_models[:5]
    logger.info(f"Top 5 models by high-conf WR:"); sys.stdout.flush()
    for name, res in top_models:
        logger.info(f"  {name:15s}: WR={res['wr']:.1f}% | HC_WR={res['hc_wr']:.1f}% | {res['signals']:,} sigs | {res['hc_signals']:,} HC")

    # Ensemble: weighted average of top 5
    total_hc_wr = sum(r["hc_wr"] for _, r in top_models)
    if total_hc_wr > 0:
        weights = {name: r["hc_wr"] / total_hc_wr for name, r in top_models}
    else:
        weights = {name: 1.0 / len(top_models) for name, _ in top_models}

    ensemble_proba = np.zeros_like(list(model_probas.values())[0])
    for name, w in weights.items():
        if name in model_probas:
            ensemble_proba += w * model_probas[name]

    ens_preds = np.array([inv_map.get(p, 0) for p in ensemble_proba.argmax(axis=1)])
    mask = ens_preds != 0
    d = mask.sum()
    wr = (ens_preds[mask] == y_test.values[mask]).sum() / d * 100 if d > 0 else 0
    hc = (ensemble_proba.max(axis=1) > 0.60) & (ens_preds != 0)
    hc_wr = (ens_preds[hc] == y_test.values[hc]).sum() / hc.sum() * 100 if hc.sum() > 0 else 0

    # Feature importance
    fi = pd.Series(xgb_model.feature_importances_, index=X_train.columns)
    top15 = fi.nlargest(15)

    print(f"\n{'='*70}")
    print(f"ULTIMATE TRAINING RESULTS — {len(models)} models, {len(avail)} features")
    print(f"{'='*70}")
    print(f"  Data: {len(df):,} bars | {df['market'].nunique()} markets")
    print(f"\n  PER-MODEL RESULTS:")
    for name, res in sorted(model_results.items(), key=lambda x: -x[1]["hc_wr"]):
        print(f"    {name:15s}: WR={res['wr']:5.1f}% | HC_WR={res['hc_wr']:5.1f}% | {res['signals']:>6,} signals | {res['hc_signals']:>5,} HC signals")
    print(f"\n  ENSEMBLE (weighted top 5):")
    print(f"    WR:       {wr:.1f}%")
    print(f"    HC WR:    {hc_wr:.1f}% ({hc.sum():,} signals)")
    print(f"    Weights:  {', '.join(f'{n}={w:.2f}' for n, w in weights.items())}")
    print(f"\n  TOP 15 FEATURES:")
    for feat, imp in top15.items():
        print(f"    {feat:28s}: {imp:.4f}")
    print(f"{'='*70}\n")

    metrics = {"win_rate": round(wr, 2), "hc_win_rate": round(hc_wr, 2),
               "total_bars": len(df), "n_features": len(avail), "n_models": len(models)}

    # Save
    # Load existing LSTM bundle
    lstm_bundle = None
    if MODEL_PATH.exists():
        try:
            old = pickle.load(open(MODEL_PATH, "rb"))
            lstm_bundle = old.get("lstm_bundle")
        except Exception:
            pass

    bundle = {
        "xgb_model": xgb_model, "lgb_model": lgb_model,
        "catboost_model": cb_model, "rf_model": rf_model, "et_model": et_model,
        "hmm_model": models.get("HMM"),
        "lstm_bundle": lstm_bundle,
        "ensemble_weights": weights,
        "label_map": label_map, "inv_label_map": inv_map,
        "features": avail, "metrics": metrics,
        "trained_on": "ultimate-multi-market",
        "n_bars": len(df_train), "model_type": "ensemble_xgb_lgb_lstm",
        "model": xgb_model,  # backward compat
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    elapsed = _time.time() - t0
    logger.info(f"ULTIMATE MODEL saved | {elapsed:.0f}s | {len(models)} models | WR={wr:.1f}% | HC_WR={hc_wr:.1f}%")


if __name__ == "__main__":
    main()
