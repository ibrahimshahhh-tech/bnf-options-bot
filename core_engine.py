#!/usr/bin/env python3
"""
core_engine.py — Dual-loop HFT system with full signal filter chain.
"""

import asyncio
import logging
import math
import time
from dataclasses import dataclass, field
from collections import deque
from enum import Enum
from typing import Optional, Callable

import numpy as np

from zerodha_feed import ZerodhaFeed, FeedState, EMAFilter
from signal_filters import SignalFilterChain
from technical_engine import TechnicalScorer
from entry_variants import EntryVariantManager

logger = logging.getLogger("ENGINE")

WARMUP_SECONDS   = 0
WARMUP_MIN_TICKS = 30   # lowered from 100 — monthly options tick slow, futures tick fast


class Regime(Enum):
    LONG  = "LONG"
    SHORT = "SHORT"
    CHOP  = "CHOP"

class Signal(Enum):
    LONG  = "LONG"
    SHORT = "SHORT"
    NONE  = "NONE"


class VWAPCalculator:
    def __init__(self):
        self._cum_pv = 0.0
        self._cum_v  = 0.0

    def update(self, price: float, volume: float) -> float:
        if volume > 0 and price > 0:
            self._cum_pv += price * volume
            self._cum_v  += volume
        return self.value

    @property
    def value(self) -> float:
        return self._cum_pv / self._cum_v if self._cum_v > 0 else 0.0

    def distance_pct(self, price: float) -> float:
        v = self.value
        return (price - v) / v * 100.0 if v > 0 else 0.0


class ATRCalculator:
    def __init__(self, period: int = 14, sample_every: int = 10):
        self._period       = period
        self._sample_every = sample_every
        self._atr          = 5.0
        self._prev_price   = 0.0
        self._count        = 0
        self._tick_count   = 0
        self._warmup       = []

    def update(self, price: float) -> float:
        if not (price > 0 and math.isfinite(price)):
            return self._atr
        self._tick_count += 1
        if self._tick_count % self._sample_every != 0:
            return self._atr
        if self._prev_price == 0.0:
            self._prev_price = price
            return self._atr
        tr = abs(price - self._prev_price)
        self._prev_price = price
        if tr < 0.05:
            return self._atr
        if self._count < self._period:
            self._warmup.append(tr)
            self._count += 1
            if self._count == self._period:
                self._atr = max(float(np.mean(self._warmup)), 5.0)
            return self._atr
        self._atr = max((self._atr * (self._period - 1) + tr) / self._period, 5.0)
        return self._atr

    @property
    def value(self) -> float:
        return self._atr


class FifteenMinTrendChecker:
    """
    Builds 5-minute OHLC bars from tick prices (futures or options).
    Regime = LONG  when last 2 bars show HH + HL (higher-highs and higher-lows).
    Regime = SHORT when last 2 bars show LH + LL (lower-highs and lower-lows).
    Regime = CHOP  otherwise or while warming up (< 2 completed bars).

    5-min bars + 2-bar confirmation: regime detects in 10 minutes vs 45 minutes
    with 15-min/3-bar. In a sustained intraday move this prevents 35 minutes of
    counter-trend LONG entries while regime stays stuck on CHOP.
    """

    BAR_SECONDS = 5 * 60   # 5 minutes

    def __init__(self):
        self._bars:           list[dict]    = []
        self._current_bar:    Optional[dict] = None
        self._bar_start_ts:   float          = 0.0
        self._regime:         Regime         = Regime.CHOP

    def update(self, price: float, ts: float) -> Regime:
        if self._current_bar is None:
            self._current_bar  = {"open": price, "high": price, "low": price, "close": price}
            self._bar_start_ts = ts
            return self._regime

        if ts - self._bar_start_ts >= self.BAR_SECONDS:
            self._current_bar["close"] = price
            self._bars.append(self._current_bar)
            if len(self._bars) > 10:
                self._bars.pop(0)
            self._current_bar  = {"open": price, "high": price, "low": price, "close": price}
            self._bar_start_ts = ts
            self._regime       = self._classify()
        else:
            if price > self._current_bar["high"]:
                self._current_bar["high"] = price
            if price < self._current_bar["low"]:
                self._current_bar["low"] = price
            self._current_bar["close"] = price

        return self._regime

    def _classify(self) -> Regime:
        if len(self._bars) < 2:
            return Regime.CHOP
        b = self._bars[-2:]
        if (b[1]["high"] > b[0]["high"] and b[1]["low"] > b[0]["low"]):
            return Regime.LONG
        if (b[1]["high"] < b[0]["high"] and b[1]["low"] < b[0]["low"]):
            return Regime.SHORT
        return Regime.CHOP

    @property
    def regime(self) -> Regime:
        return self._regime


@dataclass
class SignalContext:
    signal:           Signal
    token:            int
    price:            float
    obi:              float
    obi_smoothed:     float
    cvd:              float
    cvd_slope:        float
    atr:              float
    vwap:             float
    regime:           Regime
    ts_ns:            int
    spike_obi:        bool
    spread:           float
    best_bid:         float
    best_ask:         float
    session_phase:    str
    recommended_lots: int   = 1
    filter_context:   dict  = field(default_factory=dict)
    entry_variant:    str   = "immediate"   # set by EntryVariantManager before firing
    fut_price:        float = 0.0           # futures price at signal time (for BREAKOUT variant)


def get_session_phase() -> str:
    from datetime import datetime, timezone, timedelta
    IST = timezone(timedelta(hours=5, minutes=30))
    now = datetime.now(IST)
    m   = now.hour * 60 + now.minute
    if   m < 9*60+45:  return "opening"
    elif m < 11*60+30: return "morning"
    elif m < 13*60:    return "midday"
    elif m < 14*60+30: return "afternoon"
    else:               return "closing"


class TickMomentumDetector:
    """
    Event-driven signal engine — fires on every futures websocket tick.

    TWO entry paths:
      1. ORB BREAKOUT (structural primary entry): fires the FIRST time price crosses
         ORB high (LONG) or ORB low (SHORT) after ORB forms at 9:45. Doesn't wait for
         OBI — the cross itself is the signal. Fires at most once per direction per day.

      2. OBI ACCELERATION (re-entry / continuation): last 3 smoothed OBI values
         moving in signal direction + OBI must have crossed zero since last fire.
         Handles subsequent entries throughout the day.

    Both paths go through the full 13-filter chain (ORB position, gap, tech score, etc.).
    """

    OBI_ACCEL_WINDOW  = 3     # consecutive ticks required in same OBI direction
    PRICE_HIST_WINDOW = 2000  # ~2-5 min of futures ticks — direction gate + exhaustion detection

    def __init__(self, engine: "CoreEngine") -> None:
        self._engine              = engine
        self._obi_hist: deque     = deque(maxlen=self.OBI_ACCEL_WINDOW + 1)
        self._fut_price_hist: deque = deque(maxlen=self.PRICE_HIST_WINDOW)
        # Rearm state per direction: True = OBI has crossed zero → ready for next signal
        self._obi_reset_long      = True
        self._obi_reset_short     = True
        self._last_direction: Optional[str] = None
        # ORB breakout tracking — fire structural entry once per direction per day
        self._orb_fired_long:  bool = False
        self._orb_fired_short: bool = False
        self._orb_date: Optional[object] = None

    # ── Called from zerodha_feed._enqueue_tick — inside asyncio loop ─────────

    def on_tick(self, tick) -> None:
        eng = self._engine

        # ── Update running analytics on every futures tick ────────────────────
        fut_price = tick.last_price
        fut_ltq   = tick.last_traded_quantity or 1
        eng._vwap.update(fut_price, fut_ltq)
        eng._tech.update_tick(fut_price, fut_ltq)
        eng._atr.update(fut_price)
        self._fut_price_hist.append(fut_price)

        # Session high/low/open/last tracking
        eng._last_fut_price = fut_price
        if eng._session_open_price == 0.0:
            eng._session_open_price = fut_price
        if fut_price > eng._session_high:
            eng._session_high = fut_price
        if fut_price < eng._session_low:
            eng._session_low = fut_price

        # Compute gap once session open price is known
        if eng._gap_pct == 0.0 and eng._session_open_price > 0 and eng._prev_session_close > 0:
            eng._gap_pct = (eng._session_open_price - eng._prev_session_close) / eng._prev_session_close * 100.0
            logger.info(
                f"📐 Day gap: {eng._gap_pct:+.2f}% | open={eng._session_open_price:.0f} "
                f"prev_close={eng._prev_session_close:.0f}"
            )

        # ── Warmup guard ──────────────────────────────────────────────────────
        elapsed   = time.monotonic() - eng._start_ts
        opt_state = eng._feed.get_state(eng._token)
        if elapsed < WARMUP_SECONDS or not opt_state or len(opt_state.prices) < WARMUP_MIN_TICKS:
            return
        # Block until ATR is computed from real data (not default 5.0)
        if eng._atr.value <= 5.01:
            return

        sig_tok = eng._futures_token or eng._token
        obi_s   = eng._feed.smoothed_obi(sig_tok)

        # ── Track OBI crossing zero (rearm for next signal) ───────────────────
        if self._last_direction == "LONG"  and obi_s <= 0:
            self._obi_reset_long  = True
        if self._last_direction == "SHORT" and obi_s >= 0:
            self._obi_reset_short = True

        # ── Path 1: ORB breakout — structural primary entry ───────────────────
        # Fires the FIRST TIME price crosses ORB high (LONG) or ORB low (SHORT).
        # No OBI acceleration required — the price cross IS the signal.
        # Resets daily. After the first cross, re-entries come from OBI path (Path 2).
        orb_formed, orb_high, orb_low = eng._tech.orb_state()
        if orb_formed and orb_high > 0 and orb_low > 0:
            import datetime as _dt
            today = _dt.date.today()
            if self._orb_date != today:
                self._orb_date        = today
                self._orb_fired_long  = False
                self._orb_fired_short = False

            orb_dir: Optional[str] = None
            if not self._orb_fired_long  and fut_price > orb_high:
                orb_dir = "LONG";  self._orb_fired_long  = True
            elif not self._orb_fired_short and fut_price < orb_low:
                orb_dir = "SHORT"; self._orb_fired_short = True

            if orb_dir is not None:
                logger.info(f"🎯 ORB breakout detected: {orb_dir} | fut={fut_price:.0f} orb_h={orb_high:.0f} orb_l={orb_low:.0f}")
                self._try_fire(orb_dir, fut_price, obi_s, opt_state, sig_tok, eng)
                return

        # ── Path 2: OBI acceleration — re-entry / continuation ───────────────
        self._obi_hist.append(obi_s)
        if len(self._obi_hist) < self.OBI_ACCEL_WINDOW:
            return

        obi_vals  = list(self._obi_hist)[-self.OBI_ACCEL_WINDOW:]
        direction: Optional[str] = None

        net = obi_vals[-1] - obi_vals[0]
        if net > 0 and obi_vals[-1] > eng._obi_thresh:
            direction = "LONG"
        elif net < 0 and obi_vals[-1] < -eng._obi_thresh:
            direction = "SHORT"

        if direction is None:
            return

        # ── Futures price direction gate (OBI path only) ──────────────────────
        if len(self._fut_price_hist) >= self.PRICE_HIST_WINDOW:
            p_old     = self._fut_price_hist[0]
            price_net = fut_price - p_old
            if direction == "LONG"  and price_net <= 0:
                logger.debug(f"Price-gate: OBI LONG but fut moved {price_net:+.1f} — skip")
                return
            if direction == "SHORT" and price_net >= 0:
                logger.debug(f"Price-gate: OBI SHORT but fut moved {price_net:+.1f} — skip")
                return

        # ── OBI-reset rearm check ─────────────────────────────────────────────
        if direction == "LONG"  and not self._obi_reset_long:
            return
        if direction == "SHORT" and not self._obi_reset_short:
            return

        self._try_fire(direction, fut_price, obi_s, opt_state, sig_tok, eng)

    def _try_fire(
        self,
        direction: str,
        fut_price: float,
        obi_s:     float,
        opt_state,
        sig_tok:   int,
        eng:       "CoreEngine",
    ) -> None:
        """Build signal context, run filter chain, fire if passes."""
        sig_state = eng._feed.get_state(sig_tok)
        if sig_state is None or len(sig_state.prices) < 30:
            return

        price = opt_state.latest_price()
        if price <= 0:
            return

        if opt_state.ltq_series:
            eng._opt_vwap.update(price, opt_state.ltq_series[-1])

        ob_spread = opt_state.latest_spread()
        atr       = eng._atr.value
        spread    = ob_spread if ob_spread > 0 else max(atr * 0.05, 1.5)
        obi_raw   = sig_state.latest_obi()
        cvd_slp   = sig_state.cvd_slope(window=20)
        cvd       = sig_state.latest_cvd()

        trade_vwap  = eng._opt_vwap.value if direction == "LONG" else eng._pe_vwap.value
        call_score, put_score, tech_det = eng._tech.call_put_score(obi_s, eng._vwap.value)
        orb_formed, orb_high, orb_low   = eng._tech.orb_state()

        if direction == "SHORT" and eng._pe_token:
            pe_state     = eng._feed.get_state(eng._pe_token)
            trade_price  = pe_state.latest_price()  if (pe_state and pe_state.prices) else price
            trade_spread = pe_state.latest_spread() if (pe_state and pe_state.prices) else spread
            if trade_price <= 0 or trade_spread <= 0:
                trade_price  = price
                trade_spread = spread
        else:
            trade_price  = price
            trade_spread = spread

        passed, reason, fctx = eng._filters.evaluate(
            direction        = direction,
            regime           = eng._regime.value,
            obi_raw          = obi_raw,
            obi_smoothed     = obi_s,
            obi_series       = sig_state.obi_series,
            ltq_series       = sig_state.ltq_series,
            price_series     = opt_state.prices,
            cvd_slope        = cvd_slp,
            spread           = trade_spread,
            premium          = trade_price,
            vwap             = trade_vwap,
            call_score       = call_score,
            put_score        = put_score,
            fut_price_series = list(self._fut_price_hist),
            cvd_series       = sig_state.cvd_series,
            vix              = eng._vix,
            orb_formed       = orb_formed,
            orb_high         = orb_high,
            orb_low          = orb_low,
            fut_price_now    = fut_price,
            gap_pct          = eng._gap_pct,
            atr              = eng._atr.value,
        )

        if not passed:
            now_r = time.monotonic()
            if (reason != eng._last_reject_reason or
                    now_r - eng._last_reject_ts > eng._reject_suppress_s):
                logger.info(f"🚫 Filtered: {reason} | obi={obi_s:.3f} cvd={cvd_slp:.2f}")
                eng._last_reject_reason = reason
                eng._last_reject_ts     = now_r
            return

        # ── Signal passed ─────────────────────────────────────────────────────
        self._last_direction = direction
        if direction == "LONG":
            self._obi_reset_long  = False
        else:
            self._obi_reset_short = False

        best_bid = trade_price - trade_spread / 2
        best_ask = trade_price + trade_spread / 2

        ctx = SignalContext(
            signal           = Signal.LONG if direction == "LONG" else Signal.SHORT,
            token            = eng._pe_token if (direction == "SHORT" and eng._pe_token) else eng._token,
            price            = trade_price,
            obi              = obi_raw,
            obi_smoothed     = obi_s,
            cvd              = cvd,
            cvd_slope        = cvd_slp,
            atr              = atr,
            vwap             = eng._vwap.value,
            regime           = eng._regime,
            ts_ns            = time.time_ns(),
            spike_obi        = abs(obi_raw) > 2.0 * eng._obi_thresh,
            spread           = trade_spread,
            best_bid         = best_bid,
            best_ask         = best_ask,
            session_phase    = get_session_phase(),
            recommended_lots = 1,
            fut_price        = fut_price,
            filter_context   = {**fctx, "call_score": call_score, "put_score": put_score, "tech": tech_det},
        )

        eng._variant_mgr.on_raw_signal(ctx)
        logger.info(
            f"⚡ Signal {direction} | price={trade_price:.1f} obi={obi_s:.3f} "
            f"cvd={cvd_slp:.2f} CALL={call_score} PUT={put_score} regime={eng._regime.value}"
        )

    def notify_trade_closed(self) -> None:
        """After a trade closes, rearm both directions so the next setup fires freely.
        The cooldown filter in signal_filters.py prevents immediate re-entry."""
        self._obi_reset_long  = True
        self._obi_reset_short = True
        self._obi_hist.clear()

    def notify_regime_change(self) -> None:
        """On regime flip, reset rearms so a fresh signal can fire immediately."""
        self._obi_reset_long  = True
        self._obi_reset_short = True
        self._obi_hist.clear()


class CoreEngine:
    # Gap detection is intentionally NOT applied to options.
    #
    # Rationale: GapDetector compares the current price against a previous-session
    # close. For an index or equity this is well-defined. For BNF ATM options it
    # is meaningless: the option premium reprices every day from delta/gamma/theta
    # movement, and today's ATM contract is a different instrument from yesterday's.
    # Comparing them would flag a near-100 % "gap" on every tick and permanently
    # suppress trading.
    #
    # Gap-open risk in the underlying is already mitigated by:
    #   • 90-second + 100-tick warmup before any signal is accepted
    #   • volatility_gate (blocks trading when vol_10 > BNF_VOL_HIGH_CUTOFF)
    #   • RegimeClassifier returning CHOP during high-volatility openings
    #
    # GapDetector is kept in this module for potential future use on the spot index.

    def __init__(
        self,
        feed:             ZerodhaFeed,
        instrument_token: int,
        signal_callback:  Callable[[SignalContext], None],
        obi_threshold:    float = 0.10,   # aligned with BNF_OBI_MIN_STRENGTH in signal_filters
        cvd_slope_thresh: float = 0.5,
        futures_token:    Optional[int] = None,
        pe_token:         Optional[int] = None,
    ):
        self._feed          = feed
        self._token         = instrument_token   # CE options token (premium/spread/price_series)
        self._futures_token = futures_token       # BNF front-month futures (OBI/CVD/VWAP)
        self._pe_token      = pe_token            # PE options token — for PE VWAP (short trades)
        self._signal_cb     = signal_callback
        self._obi_thresh    = obi_threshold
        self._cvd_thresh    = cvd_slope_thresh

        self._regime        = Regime.CHOP
        self._regime_lock   = asyncio.Lock()
        self._trend_checker = FifteenMinTrendChecker()
        self._vwap          = VWAPCalculator()   # futures VWAP — regime/diagnostics
        self._opt_vwap      = VWAPCalculator()   # CE options VWAP — used by LONG vwap_filter
        self._pe_vwap       = VWAPCalculator()   # PE options VWAP — used by SHORT vwap_filter
        self._atr           = ATRCalculator(period=14)
        self._filters       = SignalFilterChain()
        self._tech          = TechnicalScorer()  # 12-indicator technical confirmation
        self._running     = False
        self._start_ts    = time.monotonic()

        self._vix: float = 0.0   # updated by set_vix(); passed to vix_gate filter

        self._last_reject_reason: str   = ""
        self._last_reject_ts:     float = 0.0
        self._reject_suppress_s:  float = 5.0
        self._last_warmup_log:    float = 0.0

        # Session tracking — populated from tick stream; consumed by session_memory.build_and_save
        self._session_open_price: float = 0.0   # first futures tick price of the session
        self._session_high:       float = 0.0   # running session high (futures)
        self._session_low:        float = float("inf")  # running session low (futures)
        self._last_fut_price:     float = 0.0   # most recent futures tick price
        self._regime_log:         list  = []    # sequence of regime values as they change

        # Gap tracking — overnight gap drives structural day bias for gap_direction_filter
        self._prev_session_close: float = self._load_prev_session_close()
        self._gap_pct:            float = 0.0   # set once session_open_price is known

        # Entry variant manager — sits between detector and execution callback
        self._variant_mgr = EntryVariantManager(fire_callback=self._signal_cb)

        # Tick-driven signal detector (registered as listener after feed.start)
        self._momentum_detector = TickMomentumDetector(self)

    def set_vix(self, vix: float) -> None:
        if vix > 0:
            self._vix = vix

    @staticmethod
    def _load_prev_session_close() -> float:
        """Load most recent bnf_close from session memory files."""
        import json
        from pathlib import Path
        mem_dir = Path("data/session_memory")
        if not mem_dir.exists():
            return 0.0
        files = sorted(mem_dir.glob("*.json"))
        if not files:
            return 0.0
        try:
            with open(files[-1]) as f:
                d = json.load(f)
            close = float(d.get("bnf_close", 0.0))
            if close > 0:
                logger.info(f"Prev session close loaded: {close:.0f} (from {files[-1].name})")
            return close
        except Exception:
            return 0.0

    def notify_trade_closed(self, won: bool):
        self._filters.state.on_trade_closed(won)
        # Require OBI to cross zero before the detector fires again —
        # prevents re-entering the same exhausted move immediately after close.
        self._momentum_detector.notify_trade_closed()

    async def run(self):
        self._running = True
        # Register tick listener on futures token (or CE token if no futures).
        # Must be called after feed is constructed but before or after feed.start() —
        # register_tick_listener just appends to a dict; ticks will invoke it once
        # they arrive.
        sig_tok = self._futures_token if self._futures_token else self._token
        self._feed.register_tick_listener(sig_tok, self._momentum_detector.on_tick)
        # Feed ticks to variant manager so it can advance/expire pending signals.
        # Pass futures price as third arg so BREAKOUT variant uses correct price scale.
        self._feed.register_tick_listener(
            sig_tok,
            lambda t: self._variant_mgr.on_tick(
                self._feed.smoothed_obi(sig_tok), t.last_price, t.last_price
            ),
        )
        # Also register CE/PE options listeners for options VWAP updates
        self._feed.register_tick_listener(
            self._token,
            lambda t: self._opt_vwap.update(t.last_price, t.last_traded_quantity or 1)
            if t.last_price > 0 else None,
        )
        if self._pe_token:
            self._feed.register_tick_listener(
                self._pe_token,
                lambda t: self._pe_vwap.update(t.last_price, t.last_traded_quantity or 1)
                if t.last_price > 0 else None,
            )
        await asyncio.gather(
            self._trend_checker_loop(),
            self._diagnostics_loop(),
        )

    def stop(self):
        self._running = False

    async def _diagnostics_loop(self):
        await asyncio.sleep(5)
        while self._running:
            try:
                opt_state = self._feed.get_state(self._token)
                sig_tok   = self._futures_token if self._futures_token else self._token
                sig_state = self._feed.get_state(sig_tok)
                elapsed   = time.monotonic() - self._start_ts
                if opt_state and len(opt_state.prices) > 5:
                    obi_val  = self._feed.smoothed_obi(sig_tok)
                    cvd_val  = sig_state.cvd_slope(window=20) if sig_state and len(sig_state.prices) >= 20 else 0.0
                    # Feed LSTM sequence buffer continuously (not just on signals)
                    try:
                        from brain import get_brain
                        get_brain().update_sequence(sig_state, opt_state)
                    except Exception:
                        pass
                    fut_px   = f" fut={sig_state.latest_price():.1f}" if (self._futures_token and sig_state and sig_state.prices) else ""
                    logger.info(
                        f"📊 DIAG | opt={opt_state.latest_price():.1f}{fut_px} "
                        f"obi={obi_val:.3f} cvd={cvd_val:.2f} "
                        f"atr={self._atr.value:.2f} regime={self._regime.value} "
                        f"ticks={len(opt_state.prices)} uptime={elapsed:.0f}s"
                    )
                    stats = self._filters.get_stats()
                    if stats['total_rejected'] > 0:
                        top = stats['top_rejections'][:3]
                        logger.info(f"🚫 Top rejections: {top}")
                    from event_calendar import next_event_warning
                    ev = next_event_warning()
                    if ev:
                        logger.warning(f"📅 Upcoming event: {ev}")
                else:
                    raw = self._feed._raw_tick_count
                    cbs = self._feed._total_callbacks
                    logger.info(
                        f"📡 Waiting for ticks... elapsed={elapsed:.0f}s | "
                        f"ws_callbacks={cbs} raw_per_token={raw}"
                    )
            except Exception as e:
                logger.debug(f"Diag: {e}")
            await asyncio.sleep(30)

    async def _trend_checker_loop(self):
        """
        Updates regime from 15-min HH/HL bars built on futures price (or CE if no futures).
        Runs every 5s — bars close every 15 min; intra-bar updates only move high/low/close.
        """
        logger.info("15-min trend checker loop started")
        await asyncio.sleep(10.0)
        while self._running:
            try:
                sig_tok   = self._futures_token if self._futures_token else self._token
                sig_state = self._feed.get_state(sig_tok)
                if sig_state and len(sig_state.prices) > 5:
                    price      = sig_state.latest_price()
                    new_regime = self._trend_checker.update(price, time.monotonic())
                    async with self._regime_lock:
                        old          = self._regime
                        self._regime = new_regime
                    if old != new_regime:
                        logger.info(f"🔄 Regime: {old.value} → {new_regime.value} (15-min HH/HL)")
                        self._regime_log.append(new_regime.value)
                        # Fresh regime — clear OBI history so detector starts clean
                        self._momentum_detector.notify_regime_change()
            except Exception as e:
                logger.error(f"Trend checker: {e}", exc_info=True)
            await asyncio.sleep(5.0)

    @property
    def regime(self) -> Regime:
        return self._regime

    @property
    def vwap(self) -> float:
        return self._vwap.value

    @property
    def atr(self) -> float:
        return self._atr.value

    def filter_stats(self) -> dict:
        return self._filters.get_stats()
