#!/usr/bin/env python3
"""
brain.py — Ensemble ML brain (XGBoost + LightGBM + LSTM).

Two roles:
  1. INFERENCE: scores every signal with a 3-model ensemble.
     Low-confidence or disagreeing signals are filtered.
  2. RETRAINING: nightly retrains all models on accumulated data.

The brain doesn't replace signals — it gates them by confidence.
"""

import asyncio
import logging
import pickle
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np

# LSTM model class — must match what was pickled in train_lstm_gpu.py
import torch.nn as _nn

class ScalpingLSTM(_nn.Module):
    def __init__(self, input_size, hidden=128, layers=3, classes=3, dropout=0.3):
        super().__init__()
        self.lstm = _nn.LSTM(input_size, hidden, layers, batch_first=True,
                             dropout=dropout if layers > 1 else 0)
        self.attention = _nn.Sequential(_nn.Linear(hidden, 1), _nn.Softmax(dim=1))
        self.head = _nn.Sequential(
            _nn.LayerNorm(hidden),
            _nn.Linear(hidden, 64), _nn.GELU(), _nn.Dropout(dropout),
            _nn.Linear(64, 32), _nn.GELU(), _nn.Dropout(dropout * 0.5),
            _nn.Linear(32, classes),
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        attn_w = self.attention(out)
        context = (out * attn_w).sum(dim=1)
        return self.head(context)

logger = logging.getLogger("BRAIN")

MODEL_PATH       = Path("data/signal_model.pkl")
CONF_THRESHOLD   = 0.0     # disabled until model proves itself
RETRAIN_HOUR     = 20      # 8 PM IST

# Brain authority thresholds
BRAIN_BLOCK_CONF        = 0.75   # all regimes: only block STRONG disagreement
BRAIN_BLOCK_CONF_CHOP   = 0.65   # CHOP: raised from 0.55 (was blocking 38% of signals)

# Ensemble weights
W_XGB  = 0.35
W_LGB  = 0.35
W_LSTM = 0.30


class MLBrain:
    """
    Ensemble brain: XGBoost + LightGBM + LSTM.
    Falls back to XGBoost-only if ensemble not available.
    """

    def __init__(self):
        self._xgb_model   = None
        self._lgb_model   = None
        self._lstm_bundle = None
        self._label_map   = None
        self._inv_map     = None
        self._features    = []
        self._loaded_at   = 0.0
        self._is_ensemble = False
        self._load()

    def _load(self) -> bool:
        if not MODEL_PATH.exists():
            logger.warning("No ML model found — brain in pass-through mode (all signals allowed)")
            return False
        try:
            with open(MODEL_PATH, "rb") as f:
                bundle = pickle.load(f)

            self._label_map = bundle["label_map"]
            self._inv_map   = bundle.get("inv_label_map", {v: k for k, v in bundle["label_map"].items()})
            self._features  = bundle["features"]
            self._loaded_at = time.time()

            # Ensemble model (new format)
            if bundle.get("model_type") == "ensemble_xgb_lgb_lstm":
                self._xgb_model   = bundle.get("xgb_model")
                self._lgb_model   = bundle.get("lgb_model")
                self._lstm_bundle = bundle.get("lstm_bundle")
                # Extra models from ultimate trainer
                self._cb_model    = bundle.get("catboost_model")
                self._rf_model    = bundle.get("rf_model")
                self._et_model    = bundle.get("et_model")
                self._hmm_model   = bundle.get("hmm_model")
                self._ens_weights = bundle.get("ensemble_weights", {})
                self._is_ensemble = True
                models = ["XGB", "LGB"]
                if self._cb_model: models.append("CB")
                if self._rf_model: models.append("RF")
                if self._et_model: models.append("ET")
                if self._lstm_bundle: models.append("LSTM")
                if self._hmm_model: models.append("HMM")
                n_feat = len(self._features)
                hc_wr = bundle.get("metrics", {}).get("hc_win_rate", "?")
                logger.info(f"Ensemble brain loaded [{'+'.join(models)}] | "
                            f"{n_feat} features | "
                            f"trained={bundle.get('trained_on', '?')} | "
                            f"HC_WR={hc_wr}%")
            else:
                # Legacy single XGBoost model
                self._xgb_model   = bundle["model"]
                self._lgb_model   = None
                self._lstm_bundle = None
                self._is_ensemble = False
                wr = bundle.get("metrics", {}).get("win_rate", "?")
                logger.info(f"Legacy XGB brain loaded | trained={bundle.get('trained_on', '?')} | WR={wr}%")

            return True
        except Exception as e:
            logger.error(f"Brain load failed: {e}")
            return False

    def reload(self):
        self._load()

    def is_loaded(self) -> bool:
        return self._xgb_model is not None

    def score(self, features: dict) -> tuple[int, float]:
        """
        Multi-model ensemble score. Uses all available models with dynamic weights.
        Returns (predicted_direction, confidence). direction: 1=LONG, -1=SHORT, 0=FLAT
        """
        if not self.is_loaded():
            return 0, 0.5

        try:
            x = np.array([[features.get(f, 0.0) for f in self._features]])
            # Guard against NaN/inf in features — replace with 0
            if not np.all(np.isfinite(x)):
                x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

            probas = {}
            # Core models
            probas["XGBoost"] = self._xgb_model.predict_proba(x)[0]
            if self._lgb_model:
                probas["LightGBM"] = self._lgb_model.predict_proba(x)[0]
            if getattr(self, '_cb_model', None):
                probas["CatBoost"] = self._cb_model.predict_proba(x)[0]
            if getattr(self, '_rf_model', None):
                probas["RandomForest"] = self._rf_model.predict_proba(x)[0]
            if getattr(self, '_et_model', None):
                probas["ExtraTrees"] = self._et_model.predict_proba(x)[0]

            # LSTM
            if self._lstm_bundle:
                lstm_p = self._score_lstm(features)
                if lstm_p is not None:
                    probas["LSTM"] = lstm_p

            # Dynamic weights: self-learner overrides if it has data
            try:
                from self_learner import get_learner
                learned_weights = get_learner().get_model_weights()
                if learned_weights:
                    weights = learned_weights
                else:
                    weights = getattr(self, '_ens_weights', {})
            except Exception:
                weights = getattr(self, '_ens_weights', {})
            if not weights:
                weights = {n: 1.0 / len(probas) for n in probas}

            total_w = 0.0
            proba = np.zeros(3)
            for name, p in probas.items():
                w = weights.get(name, 0.1)  # small default weight for unweighted models
                proba += w * p
                total_w += w

            if total_w > 0:
                proba /= total_w

            pred = int(np.argmax(proba))
            conf = float(proba[pred])
            direction = self._inv_map.get(pred, 0)
            return direction, conf

        except Exception as e:
            logger.debug(f"Brain score error: {e}")
            return 0, 0.5

    def _score_lstm(self, features: dict) -> Optional[np.ndarray]:
        """Score using LSTM on buffered sequence data."""
        try:
            import torch

            bundle    = self._lstm_bundle
            model     = bundle["model"]
            seq_len   = bundle["seq_len"]
            seq_feats = bundle["features"]

            # Build a sequence from the price_buffer
            if not hasattr(self, '_seq_buffer'):
                return None
            buf = self._seq_buffer
            if len(buf) < seq_len:
                return None

            # Extract last seq_len rows
            seq = np.array(list(buf))[-seq_len:]
            # Validate feature dimension matches model
            expected_dim = model.lstm.input_size
            if seq.ndim != 2 or seq.shape[1] != expected_dim:
                return None

            # Z-score normalize within window
            mean = seq.mean(axis=0)
            std  = seq.std(axis=0) + 1e-8
            seq  = (seq - mean) / std
            seq  = np.nan_to_num(seq, nan=0.0)

            model.eval()
            with torch.no_grad():
                x = torch.FloatTensor(seq).unsqueeze(0)  # (1, seq_len, features)
                logits = model(x)
                proba = torch.softmax(logits, dim=1).numpy()[0]

            return proba
        except Exception as e:
            logger.debug(f"LSTM score error: {e}")
            return None

    def update_sequence(self, feed_state, opt_state):
        """
        Called periodically to buffer sequence data for LSTM inference.
        Maintains a rolling window of feature vectors.
        """
        if not self._lstm_bundle:
            return

        if not hasattr(self, '_seq_buffer'):
            self._seq_buffer = deque(maxlen=120)

        try:
            seq_feats = self._lstm_bundle["features"]
            row = []
            for feat in seq_feats:
                if feat == "close":
                    row.append(opt_state.latest_price() if opt_state else 0.0)
                elif feat == "obi_mean":
                    row.append(opt_state.obi_mean(20) if opt_state else 0.0)
                elif feat == "cvd_delta":
                    row.append(opt_state.cvd_slope(20) if opt_state else 0.0)
                elif feat == "spread_mean":
                    row.append(opt_state.latest_spread() if opt_state else 0.0)
                elif feat == "vol_ratio":
                    ltq = list(opt_state.ltq_series)[-20:] if opt_state else []
                    if len(ltq) >= 2:
                        avg = np.mean(ltq[:-1])
                        row.append(ltq[-1] / avg if avg > 0 else 1.0)
                    else:
                        row.append(1.0)
                else:
                    row.append(0.0)

            self._seq_buffer.append(row)
        except Exception as e:
            logger.debug(f"Sequence update error: {e}")

    def should_trade(self, signal_dir: str, feed_state, opt_state,
                     regime: str = "CHOP") -> tuple[bool, float]:
        """
        Given a signal direction and live feed state, returns (allow, confidence).
        Uses ensemble scoring.
        """
        if not self.is_loaded():
            return True, 1.0

        try:
            # Update LSTM sequence buffer
            self.update_sequence(feed_state, opt_state)

            features = self._build_live_features(feed_state, opt_state)
            direction, conf = self.score(features)

            if isinstance(direction, str):
                direction = 1 if direction == "LONG" else (-1 if direction == "SHORT" else 0)

            sig_int = 1 if signal_dir == "LONG" else -1
            agrees  = (direction == sig_int)

            model_tag = "ENS" if self._is_ensemble else "XGB"

            if not agrees:
                block_thresh = BRAIN_BLOCK_CONF_CHOP if regime == "CHOP" else BRAIN_BLOCK_CONF
                if conf >= block_thresh:
                    logger.info(
                        f"🧠 {model_tag} BLOCKS {signal_dir} | conf={conf:.2f} >= {block_thresh} [{regime}]"
                    )
                    return False, conf

            logger.info(f"🧠 {model_tag} {'agrees' if agrees else 'disagrees'} {signal_dir} | conf={conf:.2f}")
            return True, conf

        except Exception as e:
            logger.debug(f"should_trade error: {e}")
            return True, 1.0

    def _build_live_features(self, sig_state, opt_state) -> dict:
        """Build feature dict from live FeedState objects."""
        from datetime import datetime

        prices = list(opt_state.prices) if opt_state and opt_state.prices else []
        n      = len(prices)

        if n < 30:
            return {}

        price = prices[-1]

        # Returns
        ret_1  = (prices[-1] - prices[-2])  / prices[-2]  if n >= 2  and prices[-2]  > 0 else 0.0
        ret_5  = (prices[-1] - prices[-6])  / prices[-6]  if n >= 6  and prices[-6]  > 0 else 0.0
        ret_15 = (prices[-1] - prices[-16]) / prices[-16] if n >= 16 and prices[-16] > 0 else 0.0
        ret_30 = (prices[-1] - prices[-31]) / prices[-31] if n >= 31 and prices[-31] > 0 else 0.0

        # ATR proxy
        hi = max(prices[-14:]) if n >= 14 else price
        lo = min(prices[-14:]) if n >= 14 else price
        atr_14  = (hi - lo)
        atr_pct = atr_14 / price if price > 0 else 0.0

        # Volume
        vols     = list(opt_state.ltq_series) if opt_state.ltq_series else []
        vol_ma20 = np.mean(vols[-20:]) if len(vols) >= 20 else 1.0
        vol_ratio = (vols[-1] / vol_ma20) if vol_ma20 > 0 and len(vols) > 0 else 1.0

        # RSI proxy
        changes = np.diff(prices[-15:]) if n >= 15 else [0.0]
        gains   = np.mean([c for c in changes if c > 0] or [0])
        losses  = np.mean([-c for c in changes if c < 0] or [0.001])
        rsi_14  = 100 - (100 / (1 + gains / losses))

        # Bollinger
        bb_prices = prices[-20:] if n >= 20 else prices
        bb_mean   = np.mean(bb_prices)
        bb_std    = np.std(bb_prices)
        bb_upper  = bb_mean + 2 * bb_std
        bb_lower  = bb_mean - 2 * bb_std
        bb_pct    = (price - bb_lower) / (bb_upper - bb_lower + 1e-9)

        # VWAP distance
        vwap_dist = 0.0
        if opt_state.ltq_series and len(opt_state.ltq_series) >= 10:
            vols_snap = list(opt_state.ltq_series)
            min_len   = min(len(vols_snap), len(prices))
            v_arr     = np.array(vols_snap[-min_len:])
            p_arr     = np.array(prices[-min_len:])
            vwap      = np.sum(p_arr * v_arr) / np.sum(v_arr) if v_arr.sum() > 0 else price
            vwap_dist = (price - vwap) / vwap if vwap > 0 else 0.0

        # Time features
        now = datetime.now()
        hour          = now.hour
        minute_of_day = now.hour * 60 + now.minute
        day_of_week   = now.weekday()
        is_first_30   = int(minute_of_day < 570)
        is_last_30    = int(minute_of_day > 840)

        # EMA cross
        ema_9  = float(np.mean(prices[-9:]))  if n >= 9  else price
        ema_21 = float(np.mean(prices[-21:])) if n >= 21 else price
        ema_cross = (ema_9 - ema_21) / price if price > 0 else 0.0

        # Microstructure features (from live feed)
        obi_series = list(opt_state.obi_series)[-60:] if opt_state else []
        obi_arr    = np.array(obi_series) if obi_series else np.array([0.0])
        obi_mean   = float(obi_arr.mean())
        obi_std    = float(obi_arr.std())
        obi_min    = float(obi_arr.min())
        obi_max    = float(obi_arr.max())

        cvd_delta  = opt_state.cvd_slope(20) if opt_state else 0.0
        spread_mean = opt_state.latest_spread() if opt_state else 0.0
        spread_max  = spread_mean  # live = single point

        bid_pressure = 0.5
        tick_count   = len(prices)

        # News sentiment (cached, refreshes every 30 min)
        news_score = self._get_news_score()

        return {
            "ret_1": ret_1, "ret_5": ret_5, "ret_15": ret_15, "ret_30": ret_30,
            "atr_14": atr_14, "atr_pct": atr_pct,
            "vwap_dist": vwap_dist,
            "rsi_14": rsi_14,
            "ema_cross": ema_cross,
            "vol_ratio": vol_ratio,
            "bb_pct": bb_pct,
            "hour": hour,
            "minute_of_day": minute_of_day,
            "day_of_week": day_of_week,
            "is_first_30": is_first_30,
            "is_last_30": is_last_30,
            "oi_change": 0.0,
            # Microstructure
            "obi_mean": obi_mean,
            "obi_std": obi_std,
            "obi_min": obi_min,
            "obi_max": obi_max,
            "cvd_delta": cvd_delta,
            "spread_mean": spread_mean,
            "spread_max": spread_max,
            "bid_pressure": bid_pressure,
            "tick_count": tick_count,
            # News
            "news_score": news_score,
        }

    def _get_news_score(self) -> float:
        """Cached news sentiment — refreshes every 30 min."""
        now = time.time()
        if not hasattr(self, '_news_cache'):
            self._news_cache = {"score": 0.0, "ts": 0}
        if now - self._news_cache["ts"] > 1800:  # 30 min
            try:
                from full_brain_trainer import fetch_news_sentiment
                news = fetch_news_sentiment()
                self._news_cache = {"score": news["score"], "ts": now}
            except Exception:
                pass
        return self._news_cache["score"]


class RetrainingScheduler:
    """Triggers nightly ensemble retraining after market close."""

    def __init__(self, brain: MLBrain):
        self._brain      = brain
        self._last_train = 0.0
        self._running    = False

    async def run(self):
        self._running = True
        logger.info("Retraining scheduler started")
        while self._running:
            try:
                await asyncio.sleep(300)
                now = time.localtime()
                if (now.tm_hour == RETRAIN_HOUR and
                        time.time() - self._last_train > 3600 * 20):
                    logger.info("🔄 Nightly ensemble retrain triggered")
                    await asyncio.to_thread(self._retrain)
                    self._brain.reload()
                    self._last_train = time.time()
            except asyncio.CancelledError:
                return
            except Exception as e:
                logger.error(f"Retrain scheduler: {e}")

    def _retrain(self):
        """Nightly retrain: ultimate_trainer (6 models) + LSTM merge on top.
        Runs both in sequence so the saved model has all 7 components.
        """
        try:
            import subprocess, sys
            cwd = str(Path(__file__).parent)
            # Step 1: ultimate_trainer (XGB+LGB+CB+RF+ET+HMM on all markets)
            r1 = subprocess.run(
                [sys.executable, "ultimate_trainer.py"],
                capture_output=True, text=True, timeout=900, cwd=cwd,
            )
            if r1.returncode == 0:
                logger.info("Nightly retrain step 1: ultimate_trainer done")
            else:
                logger.error(f"Ultimate trainer failed: {r1.stderr[-500:]}")
                return

            # Step 2: train LSTM on MPS and merge into signal_model.pkl
            r2 = subprocess.run(
                [sys.executable, "-c",
                 "import sys; sys.path.insert(0, '.'); "
                 "from train_lstm_mps import train; train()"],
                capture_output=True, text=True, timeout=1800, cwd=cwd,
            )
            if r2.returncode == 0:
                logger.info("Nightly retrain step 2: LSTM merged")
            else:
                logger.warning(f"LSTM merge failed (XGB+LGB still saved): {r2.stderr[-300:]}")

            logger.info("Nightly retrain complete — all 7 models updated")
        except Exception as e:
            logger.error(f"Retrain subprocess error: {e}")

    def stop(self):
        self._running = False


# Singleton
_brain: Optional[MLBrain] = None

def get_brain() -> MLBrain:
    global _brain
    if _brain is None:
        _brain = MLBrain()
    return _brain
