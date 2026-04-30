#!/usr/bin/env python3
"""
technical_engine.py — 12-indicator technical scoring engine for BNF.

Converts futures tick stream → 1-min OHLCV bars, scores each signal
direction across 12 indicators. Returns a composite score [-12, +12].

A LONG signal needs score >= +LONG_MIN_SCORE.
A SHORT signal needs score <= -SHORT_MIN_SCORE.

12 Indicators (each votes +1 bullish / -1 bearish / 0 neutral):
  1.  EMA Stack (9/21/50)          — all three aligned same direction
  2.  Wilder RSI (14)              — momentum confirmation
  3.  MACD Histogram (12/26/9)     — trend acceleration
  4.  Bollinger Bands %B (20,2σ)   — price vs midband
  5.  Session VWAP distance        — above/below session average
  6.  Volume ratio vs MA(20)       — directional volume surge
  7.  Candlestick: Engulfing       — reversal/continuation pattern
  8.  Candlestick: Hammer/Marubozu — single-bar momentum pattern
  9.  ORB breakout                 — opening range (9:15-9:45) direction
  10. Daily Pivot S/R              — price zone relative to pivot levels
  11. Order book bias (OBI)        — live bid/ask pressure from feed
  12. 15-min MTF trend (EMA21)     — higher-timeframe bias
"""

import logging
import time
from collections import deque
from datetime import datetime
from datetime import time as dtime
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger("TECH")

# ── Core indicator primitives ──────────────────────────────────────────────────

class _EMA:
    """EMA with SMA warm-up (standard initialisation)."""
    def __init__(self, period: int):
        self._n     = period
        self._alpha = 2.0 / (period + 1)
        self._val   = None
        self._buf   = []

    def update(self, x: float) -> Optional[float]:
        if self._val is None:
            self._buf.append(x)
            if len(self._buf) >= self._n:
                self._val = sum(self._buf) / self._n
                self._buf = []
        else:
            self._val = x * self._alpha + self._val * (1 - self._alpha)
        return self._val

    @property
    def value(self) -> Optional[float]:
        return self._val

    @property
    def ready(self) -> bool:
        return self._val is not None


class _WilderRSI:
    """True Wilder RSI (smoothed averages, not simple EMA)."""
    def __init__(self, period: int = 14):
        self._n          = period
        self._avg_gain   = None
        self._avg_loss   = None
        self._prev       = None
        self._cnt        = 0
        self._init_g: list[float] = []
        self._init_l: list[float] = []
        self._rsi        = 50.0

    def update(self, price: float) -> float:
        if self._prev is None:
            self._prev = price
            return self._rsi

        delta = price - self._prev
        self._prev = price
        gain  = max(delta, 0.0)
        loss  = max(-delta, 0.0)
        self._cnt += 1

        if self._cnt <= self._n:
            self._init_g.append(gain)
            self._init_l.append(loss)
            if self._cnt == self._n:
                self._avg_gain = sum(self._init_g) / self._n
                self._avg_loss = sum(self._init_l) / self._n
                self._rsi = self._calc()
        else:
            self._avg_gain = (self._avg_gain * (self._n - 1) + gain) / self._n
            self._avg_loss = (self._avg_loss * (self._n - 1) + loss) / self._n
            self._rsi = self._calc()
        return self._rsi

    def _calc(self) -> float:
        if self._avg_loss == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + self._avg_gain / self._avg_loss)

    @property
    def value(self) -> float:
        return self._rsi

    @property
    def ready(self) -> bool:
        return self._cnt >= self._n


class _MACD:
    """MACD(12, 26, 9) — standard parameters."""
    def __init__(self):
        self._fast  = _EMA(12)
        self._slow  = _EMA(26)
        self._sig   = _EMA(9)
        self._hist  = 0.0
        self._phist = 0.0   # previous histogram

    def update(self, price: float) -> tuple[float, float, float]:
        """Returns (macd_line, signal_line, histogram)."""
        fast = self._fast.update(price)
        slow = self._slow.update(price)
        if fast is None or slow is None:
            return 0.0, 0.0, 0.0
        macd_line = fast - slow
        sig_line  = self._sig.update(macd_line)
        if sig_line is None:
            return macd_line, 0.0, 0.0
        self._phist = self._hist
        self._hist  = macd_line - sig_line
        return macd_line, sig_line, self._hist

    @property
    def histogram(self) -> float:
        return self._hist

    @property
    def prev_histogram(self) -> float:
        return self._phist

    @property
    def ready(self) -> bool:
        return self._slow.ready and self._sig.ready


class _BollingerBands:
    """Bollinger Bands — population std (ddof=0), standard for price series."""
    def __init__(self, period: int = 20, mult: float = 2.0):
        self._n     = period
        self._mult  = mult
        self._buf: deque = deque(maxlen=period)

    def update(self, price: float) -> tuple[float, float, float, float]:
        """Returns (upper, mid, lower, pct_b)."""
        self._buf.append(price)
        if len(self._buf) < self._n:
            return price, price, price, 0.5
        arr   = np.array(self._buf)
        mid   = float(arr.mean())
        std   = float(arr.std(ddof=0))
        upper = mid + self._mult * std
        lower = mid - self._mult * std
        rng   = upper - lower + 1e-9
        pct_b = (price - lower) / rng
        return upper, mid, lower, pct_b

    @property
    def ready(self) -> bool:
        return len(self._buf) >= self._n


# ── Bar builder ────────────────────────────────────────────────────────────────

class _BarBuilder:
    """Converts a tick stream to fixed-duration OHLCV bars."""

    def __init__(self, bar_seconds: int = 60, maxbars: int = 200):
        self._secs  = bar_seconds
        self._bars: deque = deque(maxlen=maxbars)
        self._open  = self._high = self._low = self._close = None
        self._vol   = 0.0
        self._ts    = None

    def update(self, price: float, volume: float, ts: float) -> Optional[dict]:
        """Returns completed bar dict if bar just closed, else None."""
        bar_ts = int(ts // self._secs) * self._secs

        if self._ts is None:
            self._ts = bar_ts
            self._open = self._high = self._low = self._close = price
            self._vol  = volume
            return None

        if bar_ts == self._ts:
            self._high  = max(self._high, price)
            self._low   = min(self._low,  price)
            self._close = price
            self._vol  += volume
            return None

        # Bar rolled — emit and start new
        bar = {
            "ts":     self._ts,
            "open":   self._open,
            "high":   self._high,
            "low":    self._low,
            "close":  self._close,
            "volume": self._vol,
        }
        self._bars.append(bar)

        self._ts    = bar_ts
        self._open  = self._high = self._low = self._close = price
        self._vol   = volume
        return bar

    @property
    def bars(self) -> list:
        return list(self._bars)

    @property
    def last_bar(self) -> Optional[dict]:
        return self._bars[-1] if self._bars else None

    @property
    def count(self) -> int:
        return len(self._bars)


# ── Session structures ─────────────────────────────────────────────────────────

class _ORB:
    """
    Opening Range Breakout — tracks 9:15–9:45 IST range.
    After 9:45, price above ORH → +1 (long bias), below ORL → -1 (short bias).
    """
    _START = dtime(9, 15)
    _END   = dtime(9, 45)

    def __init__(self):
        self._high   = None
        self._low    = None
        self._formed = False
        self._date   = None

    def update(self, price: float, ts: float) -> None:
        dt    = datetime.fromtimestamp(ts)
        today = dt.date()
        now   = dt.time()

        if self._date != today:
            self._date   = today
            self._high   = None
            self._low    = None
            self._formed = False

        if self._START <= now <= self._END:
            self._high = max(self._high, price) if self._high else price
            self._low  = min(self._low,  price) if self._low  else price

        if now > self._END and not self._formed and self._high is not None:
            self._formed = True
            rng = self._high - self._low
            logger.info(f"ORB formed | H={self._high:.0f} L={self._low:.0f} range={rng:.0f}pts")

    def score(self, price: float) -> int:
        if not self._formed or self._high is None or self._low is None:
            return 0
        if price > self._high:
            return 1
        if price < self._low:
            return -1
        return 0


class _Pivots:
    """
    Daily floor-trader pivot points from yesterday's BNF futures OHLC.
    Loaded from data/bnf_day.parquet at init.
    """
    BUFFER = 15.0   # pts: within this distance of pivot = neutral

    def __init__(self):
        self._pivot = self._r1 = self._r2 = self._s1 = self._s2 = None
        self._loaded = False
        self._reload()

    def _reload(self) -> None:
        try:
            import pandas as pd
            p = Path("data/bnf_day.parquet")
            if not p.exists():
                return
            df = pd.read_parquet(p)
            if len(df) < 2:
                return
            row = df.iloc[-1]   # most recent closed day
            H, L, C = float(row["high"]), float(row["low"]), float(row["close"])
            P       = (H + L + C) / 3.0
            self._pivot = P
            self._r1    = 2 * P - L
            self._r2    = P + (H - L)
            self._s1    = 2 * P - H
            self._s2    = P - (H - L)
            self._loaded = True
            logger.info(
                f"Pivots | S2={self._s2:.0f} S1={self._s1:.0f} "
                f"P={self._pivot:.0f} R1={self._r1:.0f} R2={self._r2:.0f}"
            )
        except Exception as e:
            logger.warning(f"Pivot load: {e}")

    def score(self, price: float) -> int:
        if not self._loaded or self._pivot is None:
            return 0
        if price > self._pivot + self.BUFFER:
            return 1
        if price < self._pivot - self.BUFFER:
            return -1
        return 0


# ── Candlestick pattern scorer ─────────────────────────────────────────────────

def _candle_score(bars: list) -> tuple[int, int]:
    """
    Returns (engulfing_score, hammer_marubozu_score) each in {-1, 0, +1}.
    Uses the last 2 completed 1-min bars.
    """
    if len(bars) < 2:
        return 0, 0

    p = bars[-2]   # previous bar
    c = bars[-1]   # current bar

    pO, pH, pL, pC = p["open"], p["high"], p["low"],  p["close"]
    cO, cH, cL, cC = c["open"], c["high"], c["low"],  c["close"]

    pBody  = abs(pC - pO)
    cBody  = abs(cC - cO)
    cRange = cH - cL

    engulf = 0
    if cRange > 0.5 and pBody > 0:
        # Bullish engulfing: prev bearish, curr bullish, curr body engulfs prev body
        if pC < pO and cC > cO and cO <= pC and cC >= pO and cBody >= pBody * 0.9:
            engulf = 1
        # Bearish engulfing: prev bullish, curr bearish, curr body engulfs prev body
        elif pC > pO and cC < cO and cO >= pC and cC <= pO and cBody >= pBody * 0.9:
            engulf = -1

    hm = 0
    if cRange > 0.5 and cBody > 0:
        lo_shadow = min(cO, cC) - cL
        up_shadow = cH - max(cO, cC)
        shadow_total = (cRange - cBody) / cRange   # fraction of range that is shadow

        # Hammer: long lower shadow ≥ 2× body, tiny upper shadow → bullish
        if lo_shadow >= 2.0 * cBody and up_shadow <= 0.3 * cBody:
            hm = 1
        # Shooting star: long upper shadow ≥ 2× body, tiny lower shadow → bearish
        elif up_shadow >= 2.0 * cBody and lo_shadow <= 0.3 * cBody:
            hm = -1
        # Marubozu: nearly no shadows (< 5% of range)
        elif shadow_total < 0.05:
            hm = 1 if cC > cO else -1

    return engulf, hm


# ── Main scoring class ─────────────────────────────────────────────────────────

class TechnicalScorer:
    """
    12-indicator technical scoring engine.

    Usage:
        scorer = TechnicalScorer()
        scorer.update_tick(futures_price, ltq_volume)   # on every futures tick
        score, details = scorer.score("LONG", obi=0.12, vwap=51000)
    """

    def __init__(self):
        # Tick-level EMAs (updated every tick — fastest response)
        self._ema9  = _EMA(9)
        self._ema21 = _EMA(21)
        self._ema50 = _EMA(50)

        # Bar-close indicators (updated per 1-min bar)
        self._rsi   = _WilderRSI(period=14)
        self._macd  = _MACD()
        self._bb    = _BollingerBands(period=20, mult=2.0)

        # Bar builders
        self._bars1  = _BarBuilder(bar_seconds=60,  maxbars=200)   # 1-min bars
        self._bars15 = _BarBuilder(bar_seconds=900, maxbars=60)    # 15-min bars

        # 15-min MTF EMA
        self._ema15 = _EMA(21)

        # Cached BB %B from last bar close (avoids corrupting BB state in score())
        self._last_bb_pct: float = 0.5

        # Session structures
        self._orb    = _ORB()
        self._pivots = _Pivots()

        # Volume MA(20) from 1-min bars
        self._vol_ma: deque = deque(maxlen=20)

        # Last known price (for intra-bar scoring)
        self._last_price = 0.0

    # ── Public API ─────────────────────────────────────────────────────────────

    def update_tick(self, price: float, volume: float = 1.0) -> None:
        """
        Feed every futures tick here.
        Updates tick-level EMAs immediately; bar indicators on bar close.
        """
        if price <= 0:
            return

        self._last_price = price
        ts = time.time()

        # Tick-level EMAs — updated every tick for fastest signal
        self._ema9.update(price)
        self._ema21.update(price)
        self._ema50.update(price)

        # ORB range tracking
        self._orb.update(price, ts)

        # 1-min bar indicators — only update on bar close
        bar1 = self._bars1.update(price, volume, ts)
        if bar1:
            c = bar1["close"]
            self._rsi.update(c)
            self._macd.update(c)
            _, _, _, self._last_bb_pct = self._bb.update(c)
            self._vol_ma.append(bar1["volume"])

        # 15-min bar — EMA for MTF trend
        bar15 = self._bars15.update(price, volume, ts)
        if bar15:
            self._ema15.update(bar15["close"])

    def score(
        self,
        direction: str,
        obi:       float,
        vwap:      float,
    ) -> tuple[int, dict]:
        """
        Compute composite score for `direction` ("LONG" or "SHORT").
        Returns (total_score, details_dict).
        Score range: [-12, +12]. Positive = bullish evidence.
        """
        price   = self._last_price
        bars    = self._bars1.bars
        total   = 0
        details: dict = {}

        # ── 1. EMA Stack (9/21/50) ─────────────────────────────────────────
        e9  = self._ema9.value
        e21 = self._ema21.value
        e50 = self._ema50.value
        if e9 is not None and e21 is not None and e50 is not None:
            if e9 > e21 > e50:
                v = 1   # full bull stack
            elif e9 < e21 < e50:
                v = -1  # full bear stack
            elif e9 > e21 and price > e50:
                v = 1   # partial bull
            elif e9 < e21 and price < e50:
                v = -1  # partial bear
            else:
                v = 0
        else:
            v = 0
        total += v
        details["ema_stack"] = v

        # ── 2. Wilder RSI (14) ─────────────────────────────────────────────
        if self._rsi.ready:
            rsi = self._rsi.value
            if rsi > 55:
                v = 1    # bullish momentum
            elif rsi < 45:
                v = -1   # bearish momentum
            else:
                v = 0    # neutral zone — no edge
        else:
            v = 0
        total += v
        details["rsi"] = v

        # ── 3. MACD Histogram ──────────────────────────────────────────────
        if self._macd.ready:
            h     = self._macd.histogram
            h_prv = self._macd.prev_histogram
            if h > 0 and h >= h_prv:
                v = 1    # bullish and holding / rising
            elif h < 0 and h <= h_prv:
                v = -1   # bearish and holding / falling
            elif h > 0:
                v = 1    # bullish but weakening — still counts
            elif h < 0:
                v = -1
            else:
                v = 0
        else:
            v = 0
        total += v
        details["macd"] = v

        # ── 4. Bollinger Bands %B ──────────────────────────────────────────
        if self._bb.ready:
            pct_b = self._last_bb_pct
            if pct_b > 0.55:
                v = 1    # price above midband
            elif pct_b < 0.45:
                v = -1   # price below midband
            else:
                v = 0
        else:
            v = 0
        total += v
        details["bb_pct_b"] = v

        # ── 5. Session VWAP ────────────────────────────────────────────────
        if vwap > 0 and price > 0:
            vdist_pct = (price - vwap) / vwap * 100.0
            if vdist_pct > 0.10:
                v = 1
            elif vdist_pct < -0.10:
                v = -1
            else:
                v = 0
        else:
            v = 0
        total += v
        details["vwap"] = v

        # ── 6. Volume Ratio (directional surge) ───────────────────────────
        if len(self._vol_ma) >= 5 and bars:
            vols = list(self._vol_ma)
            avg_vol  = float(np.mean(vols[:-1])) if len(vols) > 1 else 1.0
            last_vol = bars[-1]["volume"] if bars else 0.0
            if avg_vol > 0:
                ratio = last_vol / avg_vol
                bar_bullish = bars[-1]["close"] > bars[-1]["open"]
                if ratio > 1.4:
                    v = 1 if bar_bullish else -1    # surge confirms bar direction
                elif ratio < 0.5:
                    v = 0   # dead volume — no conviction either way
                else:
                    v = 0
            else:
                v = 0
        else:
            v = 0
        total += v
        details["vol_ratio"] = v

        # ── 7. Candlestick: Engulfing ──────────────────────────────────────
        engulf, hm = _candle_score(bars)
        total += engulf
        details["engulfing"] = engulf

        # ── 8. Candlestick: Hammer / Marubozu ─────────────────────────────
        total += hm
        details["hammer_marubozu"] = hm

        # ── 9. ORB Breakout ────────────────────────────────────────────────
        orb_v = self._orb.score(price)
        total += orb_v
        details["orb"] = orb_v

        # ── 10. Daily Pivot S/R ────────────────────────────────────────────
        piv_v = self._pivots.score(price)
        total += piv_v
        details["pivot"] = piv_v

        # ── 11. Order Book Bias (OBI) ──────────────────────────────────────
        if abs(obi) > 0.05:
            v = 1 if obi > 0 else -1
        else:
            v = 0
        total += v
        details["obi"] = v

        # ── 12. 15-min MTF Trend ───────────────────────────────────────────
        e15 = self._ema15.value
        if e15 and price > 0:
            gap_pct = (price - e15) / e15 * 100.0
            if gap_pct > 0.05:
                v = 1
            elif gap_pct < -0.05:
                v = -1
            else:
                v = 0
        else:
            v = 0
        total += v
        details["mtf_15m"] = v

        details["total"] = total
        return total, details

    def call_put_score(
        self,
        obi:  float,
        vwap: float,
    ) -> tuple[int, int, dict]:
        """
        Returns (call_score, put_score, details) where scores are 0–100.

        Formula: raw_score ∈ [-12, +12] (sum of 12 indicator votes +1/0/-1)
          call_score = (raw + 12) / 24 × 100   (100 = all bullish, 0 = all bearish)
          put_score  = 100 − call_score          (inverse)

        Threshold 80/100 ≈ 8 of 12 indicators agreeing.
        """
        raw, details = self.score("LONG", obi, vwap)   # LONG side vote
        call_score = round((raw + 12) / 24 * 100)
        put_score  = 100 - call_score
        details["call_score"] = call_score
        details["put_score"]  = put_score
        return call_score, put_score, details

    def orb_state(self) -> tuple[bool, float, float]:
        """Returns (formed, orb_high, orb_low) for use in orb_breakout_filter."""
        orb = self._orb
        return (
            orb._formed,
            orb._high if orb._high is not None else 0.0,
            orb._low  if orb._low  is not None else 0.0,
        )

    def seed_orb_from_history(self, kite, futures_token: int) -> bool:
        """
        If bot starts after 9:45 IST, the live tick stream will never populate the ORB.
        Fetch today's 9:15-9:45 minute candles from Kite and pre-seed orb._high/_low/_formed.
        """
        from datetime import timezone, timedelta, date as _date
        IST = timezone(timedelta(hours=5, minutes=30))
        now = datetime.now(IST)

        if now.time() < dtime(9, 45):
            return False   # still within window — live ticks will handle it
        if self._orb._formed:
            return True    # already seeded

        try:
            today   = now.date()
            from_dt = datetime(today.year, today.month, today.day, 9, 14, tzinfo=IST)
            to_dt   = datetime(today.year, today.month, today.day, 9, 46, tzinfo=IST)
            candles = kite.historical_data(futures_token, from_dt, to_dt, "minute")
            if not candles:
                logger.warning("ORB seed: no candles returned from Kite")
                return False
            orb_high = max(c["high"] for c in candles)
            orb_low  = min(c["low"]  for c in candles)
            self._orb._high   = float(orb_high)
            self._orb._low    = float(orb_low)
            self._orb._formed = True
            self._orb._date   = today
            logger.info(f"ORB seeded from history | H={orb_high:.0f} L={orb_low:.0f} range={orb_high-orb_low:.0f}pts")
            return True
        except Exception as e:
            logger.error(f"ORB seed failed: {e}")
            return False
