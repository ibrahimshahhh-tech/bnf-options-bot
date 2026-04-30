#!/usr/bin/env python3
"""
zerodha_feed.py — Ultra-low latency async data engine.
Wraps KiteTicker with async queues, computes OBI, CVD,
maintains O(1) deques, and exposes tick snapshots.
"""

import asyncio
import logging
import math
import time
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from kiteconnect import KiteTicker

logger = logging.getLogger("FEED")


# ─────────────────────────────────────────────────────────────────────────────
# DATA STRUCTURES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DepthLevel:
    price: float
    quantity: int
    orders: int


@dataclass
class OrderBook:
    bids: list[DepthLevel]   # 5 levels
    asks: list[DepthLevel]   # 5 levels

    @property
    def bid_qty_total(self) -> int:
        return sum(d.quantity for d in self.bids)

    @property
    def ask_qty_total(self) -> int:
        return sum(d.quantity for d in self.asks)

    @property
    def spread(self) -> float:
        if self.asks and self.bids:
            return round(self.asks[0].price - self.bids[0].price, 2)
        return 0.0

    @property
    def best_bid(self) -> float:
        return self.bids[0].price if self.bids else 0.0

    @property
    def best_ask(self) -> float:
        return self.asks[0].price if self.asks else 0.0


@dataclass
class Tick:
    instrument_token: int
    last_price: float
    last_traded_quantity: int
    timestamp_ns: int           # nanoseconds epoch
    order_book: Optional[OrderBook]
    obi: float                  # order book imbalance [-1, 1]
    cvd: float                  # cumulative volume delta (running)
    volume: int


@dataclass
class FeedState:
    """Per-instrument ring-buffer state. All deque ops are O(1)."""
    token: int
    prices:     deque = field(default_factory=lambda: deque(maxlen=1000))
    obi_series: deque = field(default_factory=lambda: deque(maxlen=1000))
    cvd_series: deque = field(default_factory=lambda: deque(maxlen=1000))
    ltq_series: deque = field(default_factory=lambda: deque(maxlen=1000))
    ts_series:  deque = field(default_factory=lambda: deque(maxlen=1000))
    _cvd_running:   float = 0.0
    _prev_price:    float = 0.0
    # Not an init param — internal state updated on every tick
    _latest_spread: float = field(init=False, default=0.0)

    def update(self, tick: Tick) -> None:
        self.prices.append(tick.last_price)
        self.obi_series.append(tick.obi)
        self.ltq_series.append(tick.last_traded_quantity)
        self.ts_series.append(tick.timestamp_ns)

        # CVD: classify trade direction by comparing to previous price
        # last_price > prev → aggressive buyer hit ask → add volume
        # last_price < prev → aggressive seller hit bid → subtract volume
        # last_price == prev → ambiguous, skip
        if tick.last_traded_quantity > 0:
            if self._prev_price > 0:
                if tick.last_price > self._prev_price:
                    self._cvd_running += tick.last_traded_quantity
                elif tick.last_price < self._prev_price:
                    self._cvd_running -= tick.last_traded_quantity
                elif tick.order_book:
                    # Flat tick: use order book to classify aggressor side
                    # price >= best_ask → buy aggressor, price <= best_bid → sell aggressor
                    if tick.last_price >= tick.order_book.best_ask > 0:
                        self._cvd_running += tick.last_traded_quantity
                    elif tick.last_price <= tick.order_book.best_bid > 0:
                        self._cvd_running -= tick.last_traded_quantity
        self._prev_price = tick.last_price
        self.cvd_series.append(self._cvd_running)

        # Update live spread from real order book.
        # Cap at 100 pts: BNF ATM options rarely have a genuine spread above ~20-30 pts;
        # values above 100 indicate a bad/stale tick and should be discarded.
        if tick.order_book:
            s = tick.order_book.spread
            if 0 < s < 100:
                self._latest_spread = s

    def latest_spread(self) -> float:
        """Live bid-ask spread from order book. Returns 0.0 if not yet available."""
        return self._latest_spread

    def latest_obi(self) -> float:
        return self.obi_series[-1] if self.obi_series else 0.0

    def latest_cvd(self) -> float:
        return self.cvd_series[-1] if self.cvd_series else 0.0

    def latest_price(self) -> float:
        return self.prices[-1] if self.prices else 0.0

    def cvd_slope(self, window: int = 20) -> float:
        """
        Linear regression slope of CVD over last `window` ticks.
        Returns slope per tick (positive = buying pressure, negative = selling).
        Uses OLS: slope = (n*Σxy - Σx*Σy) / (n*Σx² - (Σx)²)
        """
        if len(self.cvd_series) < window:
            return 0.0
        y = list(self.cvd_series)[-window:]
        x = list(range(window))
        n = window
        sx  = n * (n - 1) / 2          # Σx for 0..n-1
        sx2 = n * (n - 1) * (2*n - 1) / 6  # Σx²
        sy  = sum(y)
        sxy = sum(i * v for i, v in enumerate(y))
        denom = n * sx2 - sx * sx
        if denom == 0:
            return 0.0
        return (n * sxy - sx * sy) / denom

    def obi_mean(self, window: int = 20) -> float:
        if len(self.obi_series) < window:
            return 0.0
        return float(np.mean(list(self.obi_series)[-window:]))

    def price_volatility(self, window: int = 60) -> float:
        """
        Returns rolling standard deviation of log returns over `window` ticks.
        vol = std(log(p[i]/p[i-1])) * sqrt(window)  — annualised not needed here
        """
        if len(self.prices) < window + 1:
            return 0.0
        px = list(self.prices)[-(window+1):]
        log_returns = [
            math.log(px[i] / px[i-1])
            for i in range(1, len(px))
            if px[i-1] > 0 and px[i] > 0
        ]
        if not log_returns:
            return 0.0
        return float(np.std(log_returns))


# ─────────────────────────────────────────────────────────────────────────────
# OBI COMPUTATION  (pure, sub-microsecond)
# ─────────────────────────────────────────────────────────────────────────────

def compute_obi(bid_qty: int, ask_qty: int) -> float:
    """
    Order Book Imbalance:
        OBI = (TotalBidQty - TotalAskQty) / (TotalBidQty + TotalAskQty)
    Range [-1, 1].  +1 = all bids, -1 = all asks.
    """
    total = bid_qty + ask_qty
    if total == 0:
        return 0.0
    return (bid_qty - ask_qty) / total


# ─────────────────────────────────────────────────────────────────────────────
# MICROSTRUCTURE NOISE FILTER
# EMA smoothing of OBI to remove 1-tick noise
# ─────────────────────────────────────────────────────────────────────────────

class EMAFilter:
    def __init__(self, alpha: float = 0.3):
        self._alpha = alpha
        self._value: Optional[float] = None

    def update(self, x: float) -> float:
        if self._value is None:
            self._value = x
        else:
            self._value = self._alpha * x + (1 - self._alpha) * self._value
        return self._value

    @property
    def value(self) -> float:
        return self._value if self._value is not None else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# ASYNC TICK FEED
# ─────────────────────────────────────────────────────────────────────────────

class ZerodhaFeed:
    """
    Async wrapper around KiteTicker.
    Maintains per-instrument FeedState.
    Pushes parsed Tick objects into an asyncio.Queue.
    Tick processing target: < 1ms (pure Python path).
    """

    def __init__(
        self,
        api_key: str,
        access_token: str,
        tokens: list[int],
        tick_queue: asyncio.Queue,
        loop: asyncio.AbstractEventLoop,
    ):
        self._api_key       = api_key
        self._access_token  = access_token
        self._tokens        = tokens
        self._tick_queue    = tick_queue
        self._loop          = loop
        self._ticker: Optional[KiteTicker] = None
        self._states: dict[int, FeedState]  = {t: FeedState(token=t) for t in tokens}
        self._obi_filters: dict[int, EMAFilter] = {t: EMAFilter(alpha=0.3) for t in tokens}
        self._connected       = False
        self._reconnect_delay = 2.0
        self._stop_event      = threading.Event()
        self._raw_tick_count: dict[int, int] = {t: 0 for t in tokens}
        self._total_callbacks = 0   # total _on_ticks calls (any token)
        self._tick_listeners: dict[int, list] = {}  # token → [callable(tick)]

    # ── Public ────────────────────────────────────────────────────────────────

    def register_tick_listener(self, token: int, fn: Callable) -> None:
        """
        Register a sync callback fired on every tick for `token`.
        Callback runs inside the asyncio event loop (safe to call asyncio APIs).
        Call before feed.start().
        """
        self._tick_listeners.setdefault(token, []).append(fn)

    def get_state(self, token: int) -> Optional[FeedState]:
        return self._states.get(token)

    def start(self) -> None:
        """Call from the main thread — launches ticker in background thread."""
        self._build_ticker()
        t = threading.Thread(target=self._run_ticker, daemon=True, name="kite-ws")
        t.start()
        logger.info(f"Feed started for tokens: {self._tokens}")

    def stop(self) -> None:
        self._stop_event.set()
        if self._ticker:
            try:
                self._ticker.stop()
            except Exception:
                pass

    # ── KiteTicker setup ──────────────────────────────────────────────────────

    def _build_ticker(self) -> None:
        self._ticker = KiteTicker(self._api_key, self._access_token)
        self._ticker.on_connect    = self._on_connect
        self._ticker.on_ticks      = self._on_ticks
        self._ticker.on_close      = self._on_close
        self._ticker.on_error      = self._on_error
        self._ticker.on_reconnect  = self._on_reconnect
        self._ticker.on_noreconnect = self._on_noreconnect

    def _run_ticker(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._ticker.connect(threaded=True)
                # block until stop
                self._stop_event.wait()
                break
            except Exception as e:
                logger.error(f"Ticker crashed: {e} — reconnecting in {self._reconnect_delay}s")
                time.sleep(self._reconnect_delay)
                self._reconnect_delay = min(self._reconnect_delay * 2, 60.0)
                self._build_ticker()

    # ── Callbacks (called from KiteTicker's internal thread) ─────────────────

    def _on_connect(self, ws, response) -> None:
        self._connected      = True
        self._reconnect_delay = 2.0
        ws.subscribe(self._tokens)
        ws.set_mode(ws.MODE_FULL, self._tokens)
        logger.info(f"WebSocket connected — subscribed {len(self._tokens)} tokens")

    def _enqueue_tick(self, tick: "Tick") -> None:
        """Runs inside the asyncio event loop (scheduled via call_soon_threadsafe).
        State updates happen here so all deque writes are single-threaded."""
        # Update FeedState and OBI filter inside the asyncio loop — eliminates
        # cross-thread deque mutation that could cause RuntimeError during iteration.
        state = self._states.get(tick.instrument_token)
        if state:
            state.update(tick)
        filt = self._obi_filters.get(tick.instrument_token)
        if filt:
            filt.update(tick.obi)
        try:
            self._tick_queue.put_nowait(tick)
        except asyncio.QueueFull:
            logger.debug(f"tick queue full — dropped {tick.instrument_token}")
        # Patch tick with live CVD from state (parser sets cvd=0, state computes it)
        if state:
            tick.cvd = state.latest_cvd()
        # Fire registered tick listeners — already inside asyncio loop, zero extra latency
        for fn in self._tick_listeners.get(tick.instrument_token, ()):
            try:
                fn(tick)
            except Exception as exc:
                logger.debug(f"tick listener error: {exc}")

    def _on_ticks(self, ws, raw_ticks: list) -> None:
        """
        Called by KiteTicker thread on every tick batch.
        Must be < 1ms per tick — no I/O, no blocking.
        Enqueues parsed Tick into asyncio queue thread-safely.
        """
        _t0 = time.monotonic_ns()
        self._total_callbacks += 1
        for raw in raw_ticks:
            try:
                tok = raw.get("instrument_token")
                if tok and tok in self._raw_tick_count:
                    self._raw_tick_count[tok] += 1
                tick = self._parse_tick(raw)
                if tick is None:
                    continue
                # State update and enqueue both happen inside the asyncio loop
                # via call_soon_threadsafe — no cross-thread deque writes.
                self._loop.call_soon_threadsafe(self._enqueue_tick, tick)
            except Exception as exc:
                logger.warning(f"tick parse error: {exc}")

        _elapsed_us = (time.monotonic_ns() - _t0) / 1_000
        if _elapsed_us > 1000:
            logger.warning(f"Tick batch took {_elapsed_us:.0f}µs > 1ms target")

    def _on_close(self, ws, code, reason) -> None:
        self._connected = False
        logger.warning(f"WebSocket closed: {code} {reason}")

    def _on_error(self, ws, code, reason) -> None:
        logger.error(f"WebSocket error: {code} {reason}")

    def _on_reconnect(self, ws, attempts_count) -> None:
        logger.info(f"WebSocket reconnecting — attempt {attempts_count}")

    def _on_noreconnect(self, ws) -> None:
        logger.critical("WebSocket gave up reconnecting — manual restart needed")

    # ── Tick parser ───────────────────────────────────────────────────────────

    def _parse_tick(self, raw: dict) -> Optional[Tick]:
        token = raw.get("instrument_token")
        if not token:
            return None

        ltp  = float(raw.get("last_price", 0.0))
        ltq  = int(raw.get("last_traded_quantity", 0))
        vol  = int(raw.get("volume", 0))
        ts   = time.time_ns()

        # ── Order book depth ──────────────────────────────────────────────────
        depth = raw.get("depth", {})
        bids_raw = depth.get("buy",  [])
        asks_raw = depth.get("sell", [])

        bids = [
            DepthLevel(
                price    = float(b.get("price", 0)),
                quantity = int(b.get("quantity", 0)),
                orders   = int(b.get("orders", 0)),
            )
            for b in bids_raw[:5]
        ]
        asks = [
            DepthLevel(
                price    = float(a.get("price", 0)),
                quantity = int(a.get("quantity", 0)),
                orders   = int(a.get("orders", 0)),
            )
            for a in asks_raw[:5]
        ]

        ob = OrderBook(bids=bids, asks=asks)
        obi = compute_obi(ob.bid_qty_total, ob.ask_qty_total)

        return Tick(
            instrument_token     = token,
            last_price           = ltp,
            last_traded_quantity = ltq,
            timestamp_ns         = ts,
            order_book           = ob,
            obi                  = obi,
            cvd                  = 0.0,    # filled by FeedState.update()
            volume               = vol,
        )

    # ── Smoothed OBI accessor ─────────────────────────────────────────────────

    def smoothed_obi(self, token: int) -> float:
        filt = self._obi_filters.get(token)
        return filt.value if filt else 0.0
