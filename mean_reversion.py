#!/usr/bin/env python3
"""
mean_reversion.py — Mean reversion scalper for CHOP regime.

Runs as a second strategy alongside the momentum scalper.
Fades extreme moves back to VWAP when:
  - Price is stretched > 1.5% from session VWAP
  - RSI is overbought (>70) or oversold (<30)
  - OBI is fading (starting to revert)
  - Regime is CHOP (momentum scalper is inactive)
"""

import logging
import time
from collections import deque
from typing import Optional, Callable

import numpy as np

logger = logging.getLogger("MEAN_REV")


class RSICalculator:
    def __init__(self, period: int = 14):
        self._period = period
        self._gains:  deque = deque(maxlen=period * 3)
        self._losses: deque = deque(maxlen=period * 3)
        self._prev   = 0.0
        self._rsi    = 50.0

    def update(self, price: float) -> float:
        if self._prev == 0.0:
            self._prev = price
            return self._rsi
        delta = price - self._prev
        self._gains.append(max(delta, 0))
        self._losses.append(max(-delta, 0))
        self._prev = price
        if len(self._gains) >= self._period:
            avg_gain = np.mean(list(self._gains)[-self._period:])
            avg_loss = np.mean(list(self._losses)[-self._period:])
            if avg_loss == 0:
                self._rsi = 100.0
            else:
                rs = avg_gain / avg_loss
                self._rsi = 100 - (100 / (1 + rs))
        return self._rsi

    @property
    def value(self) -> float:
        return self._rsi


class BollingerBands:
    def __init__(self, period: int = 20, std_mult: float = 2.0):
        self._period   = period
        self._mult     = std_mult
        self._prices:  deque = deque(maxlen=period)

    def update(self, price: float) -> tuple[float, float, float]:
        self._prices.append(price)
        if len(self._prices) < self._period:
            return price, price, price
        arr   = np.array(self._prices)
        mid   = arr.mean()
        std   = arr.std()
        upper = mid + self._mult * std
        lower = mid - self._mult * std
        return upper, mid, lower

    def pct_b(self, price: float) -> float:
        upper, mid, lower = self.update(price)
        rng = upper - lower
        if rng == 0:
            return 0.5
        return (price - lower) / rng


class MeanReversionEngine:
    """
    Second strategy loop. Emits signals only in CHOP regime.
    Designed to be run concurrently with CoreEngine.
    """

    VWAP_STRETCH_PCT = 0.012    # 1.2% from VWAP to trigger
    RSI_OB           = 68       # overbought threshold
    RSI_OS           = 32       # oversold threshold
    BB_OB            = 0.90     # Bollinger %B overbought
    BB_OS            = 0.10     # Bollinger %B oversold
    OBI_FADE_THRESH  = 0.05     # OBI fading (near zero = no conviction)
    MIN_TICKS        = 150      # need more history for mean reversion

    def __init__(
        self,
        feed,
        ce_token:        int,
        pe_token:        int,
        futures_token:   Optional[int],
        signal_callback: Callable,
        vwap_ref,        # shared VWAPCalculator from CoreEngine
        regime_ref,      # shared Regime from CoreEngine
    ):
        self._feed          = feed
        self._ce_token      = ce_token
        self._pe_token      = pe_token
        self._fut_token     = futures_token
        self._signal_cb     = signal_callback
        self._vwap_ref      = vwap_ref
        self._regime_ref    = regime_ref

        self._rsi  = RSICalculator(period=14)
        self._bb   = BollingerBands(period=20)
        self._running       = False
        self._start_ts      = time.monotonic()
        self._last_sig_ts: dict = {"LONG": 0.0, "SHORT": 0.0}
        self._rearm_secs    = 240.0   # 4-min rearm (longer than momentum)

    async def run(self):
        import asyncio
        from core_engine import Regime, Signal, SignalContext, get_session_phase, WARMUP_SECONDS
        self._running = True
        logger.info("Mean reversion loop started")

        while self._running:
            try:
                await asyncio.sleep(0.2)   # 200ms cadence (slower than momentum)

                # Only run in CHOP regime — momentum scalper handles trends
                if self._regime_ref._regime.value != "CHOP":
                    continue

                elapsed = time.monotonic() - self._start_ts
                if elapsed < WARMUP_SECONDS:
                    continue

                sig_tok   = self._fut_token or self._ce_token
                sig_state = self._feed.get_state(sig_tok)
                opt_state = self._feed.get_state(self._ce_token)
                if not sig_state or not opt_state:
                    continue
                if len(opt_state.prices) < self.MIN_TICKS:
                    continue

                price    = opt_state.latest_price()
                fut_px   = sig_state.latest_price() if sig_state.prices else price
                obi_s    = self._feed.smoothed_obi(sig_tok)
                vwap     = self._vwap_ref.value

                if vwap <= 0 or price <= 0 or fut_px <= 0:
                    continue

                # Update indicators on futures price (more liquid)
                rsi    = self._rsi.update(fut_px)
                bb_pct = self._bb.pct_b(fut_px)

                vwap_dist = (fut_px - vwap) / vwap   # + = above VWAP

                direction: Optional[str] = None

                # SHORT: price stretched above VWAP + overbought + OBI fading
                if (vwap_dist >  self.VWAP_STRETCH_PCT and
                        rsi     >  self.RSI_OB and
                        bb_pct  >  self.BB_OB and
                        abs(obi_s) < self.OBI_FADE_THRESH):
                    direction = "SHORT"

                # LONG: price stretched below VWAP + oversold + OBI fading
                elif (vwap_dist < -self.VWAP_STRETCH_PCT and
                        rsi     <  self.RSI_OS and
                        bb_pct  <  self.BB_OS and
                        abs(obi_s) < self.OBI_FADE_THRESH):
                    direction = "LONG"

                if direction is None:
                    continue

                now_ts = time.monotonic()
                if now_ts - self._last_sig_ts[direction] < self._rearm_secs:
                    continue

                self._last_sig_ts[direction] = now_ts

                # ATR proxy: pass 0 — execution will use SL_PCT floor (1% of premium).
                # Previous formula (abs(vwap_dist)*fut_px*0.5) produced futures-scale
                # values (e.g. 288) that made sl_price go deeply negative on options.
                atr_proxy = 0.0

                ctx = SignalContext(
                    signal        = Signal.LONG if direction == "LONG" else Signal.SHORT,
                    token         = self._pe_token if direction == "SHORT" else self._ce_token,
                    price         = price,
                    obi           = obi_s,
                    obi_smoothed  = obi_s,
                    cvd           = 0.0,
                    cvd_slope     = 0.0,
                    atr           = atr_proxy,
                    vwap          = vwap,
                    regime        = self._regime_ref._regime,
                    ts_ns         = time.time_ns(),
                    spike_obi     = False,
                    spread        = opt_state.latest_spread() or 3.0,
                    best_bid      = price - 1.5,
                    best_ask      = price + 1.5,
                    session_phase = get_session_phase(),
                    recommended_lots = 1,
                    filter_context   = {"strategy": "mean_reversion",
                                        "vwap_dist": round(vwap_dist * 100, 2),
                                        "rsi": round(rsi, 1),
                                        "bb_pct": round(bb_pct, 2)},
                )

                logger.info(
                    f"↩️  MeanRev {direction} | vwap_dist={vwap_dist*100:+.1f}% "
                    f"rsi={rsi:.0f} bb={bb_pct:.2f} obi={obi_s:.3f}"
                )
                self._signal_cb(ctx)

            except Exception as e:
                logger.error(f"MeanRev error: {e}", exc_info=True)

    def stop(self):
        self._running = False

    def notify_trade_closed(self, won: bool):
        now = time.monotonic()
        self._last_sig_ts = {"LONG": now, "SHORT": now}
