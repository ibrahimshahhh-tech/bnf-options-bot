#!/usr/bin/env python3
"""
tick_recorder.py — Persists every tick + aggregates 1-min candles to parquet.

Wired into ZerodhaFeed via register_tick_listener(). All I/O runs in a
background thread so the tick path stays < 1ms.

Outputs (daily, auto-rotated):
  data/ticks/ticks_YYYYMMDD.parquet   — raw ticks (OBI, CVD, spread, depth)
  data/candles/candles_1m_YYYYMMDD.parquet — 1-min OHLCV + OBI/CVD features

The candle file is compatible with train_signal_model.py after feature
engineering (see append_features_to_candles()).
"""

import asyncio
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger("RECORDER")

IST = timezone(timedelta(hours=5, minutes=30))

TICK_DIR   = Path("data/ticks")
CANDLE_DIR = Path("data/candles")
TICK_DIR.mkdir(parents=True, exist_ok=True)
CANDLE_DIR.mkdir(parents=True, exist_ok=True)

# ── Flush settings ────────────────────────────────────────────────────────────
TICK_FLUSH_INTERVAL   = 30      # seconds — flush tick buffer to disk
CANDLE_FLUSH_INTERVAL = 65      # seconds — flush completed candles

# ── Parquet schemas ───────────────────────────────────────────────────────────

TICK_SCHEMA = pa.schema([
    ("timestamp_ns",    pa.int64()),
    ("token",           pa.int32()),
    ("price",           pa.float32()),
    ("ltq",             pa.int32()),
    ("volume",          pa.int64()),
    ("obi",             pa.float32()),
    ("cvd",             pa.float64()),
    ("spread",          pa.float32()),
    ("bid_qty",         pa.int64()),
    ("ask_qty",         pa.int64()),
    ("best_bid",        pa.float32()),
    ("best_ask",        pa.float32()),
])

CANDLE_SCHEMA = pa.schema([
    ("date",            pa.timestamp("ms", tz="Asia/Kolkata")),
    ("token",           pa.int32()),
    ("open",            pa.float32()),
    ("high",            pa.float32()),
    ("low",             pa.float32()),
    ("close",           pa.float32()),
    ("volume",          pa.int64()),
    ("tick_count",      pa.int32()),
    ("obi_mean",        pa.float32()),
    ("obi_std",         pa.float32()),
    ("obi_min",         pa.float32()),
    ("obi_max",         pa.float32()),
    ("cvd_start",       pa.float64()),
    ("cvd_end",         pa.float64()),
    ("cvd_delta",       pa.float64()),
    ("spread_mean",     pa.float32()),
    ("spread_max",      pa.float32()),
    ("bid_pressure",    pa.float32()),   # avg bid_qty / (bid_qty + ask_qty)
    ("vwap",            pa.float32()),
])


# ─────────────────────────────────────────────────────────────────────────────
# CANDLE BUILDER — aggregates ticks into 1-min bars
# ─────────────────────────────────────────────────────────────────────────────

class CandleBuilder:
    """Accumulates ticks for a single 1-min candle."""

    def __init__(self, token: int, minute_key: str):
        self.token      = token
        self.minute_key = minute_key   # "HH:MM"
        self.open       = 0.0
        self.high       = -float("inf")
        self.low        = float("inf")
        self.close      = 0.0
        self.volume     = 0
        self.tick_count = 0
        self.obis: list[float]    = []
        self.cvds: list[float]    = []
        self.spreads: list[float] = []
        self.bid_qtys: list[int]  = []
        self.ask_qtys: list[int]  = []
        self.px_vol: list[tuple[float, int]] = []   # (price, ltq) for VWAP
        self.start_ts   = None

    def add_tick(self, price, ltq, vol, obi, cvd, spread, bid_qty, ask_qty, ts_ns):
        if self.tick_count == 0:
            self.open     = price
            self.start_ts = ts_ns
        self.high  = max(self.high, price)
        self.low   = min(self.low, price)
        self.close = price
        self.volume += ltq
        self.tick_count += 1
        self.obis.append(obi)
        self.cvds.append(cvd)
        self.spreads.append(spread)
        self.bid_qtys.append(bid_qty)
        self.ask_qtys.append(ask_qty)
        if ltq > 0:
            self.px_vol.append((price, ltq))

    def to_dict(self) -> dict:
        obi_arr = np.array(self.obis) if self.obis else np.array([0.0])
        bid_t   = sum(self.bid_qtys)
        ask_t   = sum(self.ask_qtys)
        bp      = bid_t / (bid_t + ask_t) if (bid_t + ask_t) > 0 else 0.5

        # VWAP
        if self.px_vol:
            px  = np.array([p for p, v in self.px_vol])
            vol = np.array([v for p, v in self.px_vol])
            vwap = float(np.sum(px * vol) / np.sum(vol)) if vol.sum() > 0 else self.close
        else:
            vwap = self.close

        # Candle timestamp = start of the minute in IST
        now_ist = datetime.now(IST)
        h, m = map(int, self.minute_key.split(":"))
        candle_dt = now_ist.replace(hour=h, minute=m, second=0, microsecond=0)

        return {
            "date":         candle_dt,
            "token":        self.token,
            "open":         self.open,
            "high":         self.high,
            "low":          self.low if self.low != float("inf") else self.open,
            "close":        self.close,
            "volume":       self.volume,
            "tick_count":   self.tick_count,
            "obi_mean":     float(obi_arr.mean()),
            "obi_std":      float(obi_arr.std()),
            "obi_min":      float(obi_arr.min()),
            "obi_max":      float(obi_arr.max()),
            "cvd_start":    self.cvds[0] if self.cvds else 0.0,
            "cvd_end":      self.cvds[-1] if self.cvds else 0.0,
            "cvd_delta":    (self.cvds[-1] - self.cvds[0]) if len(self.cvds) >= 2 else 0.0,
            "spread_mean":  float(np.mean(self.spreads)) if self.spreads else 0.0,
            "spread_max":   float(max(self.spreads)) if self.spreads else 0.0,
            "bid_pressure": float(bp),
            "vwap":         float(vwap),
        }


# ─────────────────────────────────────────────────────────────────────────────
# TICK RECORDER
# ─────────────────────────────────────────────────────────────────────────────

class TickRecorder:
    """
    Registers as a tick listener on ZerodhaFeed.
    Buffers ticks in memory, flushes to daily parquet files periodically.
    Also builds 1-min candles with microstructure features.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop, feed=None):
        self._loop           = loop
        self._feed           = feed   # ZerodhaFeed ref for live CVD from FeedState
        self._tick_buffer:   list[dict] = []
        self._candle_buffer: list[dict] = []
        self._lock           = threading.Lock()
        self._candle_lock    = threading.Lock()
        self._builders:      dict[tuple[int, str], CandleBuilder] = {}  # (token, "HH:MM") → builder
        self._today_str      = datetime.now(IST).strftime("%Y%m%d")
        self._running        = False
        self._flush_task:    Optional[asyncio.Task] = None
        self._tick_count     = 0
        self._candle_count   = 0

    def on_tick(self, tick) -> None:
        """
        Called from asyncio loop (via feed's _enqueue_tick).
        Must be fast — just buffer the data.
        """
        ob = tick.order_book
        bid_qty  = ob.bid_qty_total if ob else 0
        ask_qty  = ob.ask_qty_total if ob else 0
        best_bid = ob.best_bid if ob else 0.0
        best_ask = ob.best_ask if ob else 0.0
        spread   = ob.spread if ob else 0.0

        # Get live CVD from FeedState (tick.cvd may still be 0 from parser)
        cvd_live = tick.cvd
        if self._feed:
            state = self._feed.get_state(tick.instrument_token)
            if state:
                cvd_live = state.latest_cvd()

        row = {
            "timestamp_ns": tick.timestamp_ns,
            "token":        tick.instrument_token,
            "price":        tick.last_price,
            "ltq":          tick.last_traded_quantity,
            "volume":       tick.volume,
            "obi":          tick.obi,
            "cvd":          cvd_live,
            "spread":       spread,
            "bid_qty":      bid_qty,
            "ask_qty":      ask_qty,
            "best_bid":     best_bid,
            "best_ask":     best_ask,
        }

        with self._lock:
            self._tick_buffer.append(row)
            self._tick_count += 1

        # Update candle builder
        now_ist    = datetime.now(IST)
        minute_key = now_ist.strftime("%H:%M")
        builder_key = (tick.instrument_token, minute_key)

        with self._candle_lock:
            if builder_key not in self._builders:
                # New minute — flush previous candle for this token
                prev_keys = [k for k in self._builders if k[0] == tick.instrument_token and k[1] != minute_key]
                for pk in prev_keys:
                    builder = self._builders.pop(pk)
                    if builder.tick_count > 0:
                        self._candle_buffer.append(builder.to_dict())
                        self._candle_count += 1

                self._builders[builder_key] = CandleBuilder(tick.instrument_token, minute_key)

            self._builders[builder_key].add_tick(
                price=tick.last_price,
                ltq=tick.last_traded_quantity,
                vol=tick.volume,
                obi=tick.obi,
                cvd=cvd_live,
                spread=spread,
                bid_qty=bid_qty,
                ask_qty=ask_qty,
                ts_ns=tick.timestamp_ns,
            )

    async def start(self) -> None:
        self._running = True
        self._flush_task = asyncio.create_task(self._flush_loop())
        logger.info("Tick recorder started — storing ticks + 1m candles")

    async def stop(self) -> None:
        self._running = False
        if self._flush_task:
            self._flush_task.cancel()
            try:
                await self._flush_task
            except asyncio.CancelledError:
                pass
        # Final flush
        await asyncio.to_thread(self._flush_ticks)
        # Flush remaining candle builders
        with self._candle_lock:
            for builder in self._builders.values():
                if builder.tick_count > 0:
                    self._candle_buffer.append(builder.to_dict())
            self._builders.clear()
        await asyncio.to_thread(self._flush_candles)
        logger.info(f"Tick recorder stopped — {self._tick_count} ticks, {self._candle_count} candles saved today")

    async def _flush_loop(self) -> None:
        while self._running:
            try:
                await asyncio.sleep(TICK_FLUSH_INTERVAL)
                await asyncio.to_thread(self._flush_ticks)
                await asyncio.sleep(CANDLE_FLUSH_INTERVAL - TICK_FLUSH_INTERVAL)
                await asyncio.to_thread(self._flush_candles)
            except asyncio.CancelledError:
                return
            except Exception as e:
                logger.error(f"Flush loop error: {e}")

    def _flush_ticks(self) -> None:
        with self._lock:
            if not self._tick_buffer:
                return
            rows = self._tick_buffer.copy()
            self._tick_buffer.clear()

        try:
            arrays = {
                "timestamp_ns": pa.array([r["timestamp_ns"] for r in rows], type=pa.int64()),
                "token":        pa.array([r["token"] for r in rows], type=pa.int32()),
                "price":        pa.array([r["price"] for r in rows], type=pa.float32()),
                "ltq":          pa.array([r["ltq"] for r in rows], type=pa.int32()),
                "volume":       pa.array([r["volume"] for r in rows], type=pa.int64()),
                "obi":          pa.array([r["obi"] for r in rows], type=pa.float32()),
                "cvd":          pa.array([r["cvd"] for r in rows], type=pa.float64()),
                "spread":       pa.array([r["spread"] for r in rows], type=pa.float32()),
                "bid_qty":      pa.array([r["bid_qty"] for r in rows], type=pa.int64()),
                "ask_qty":      pa.array([r["ask_qty"] for r in rows], type=pa.int64()),
                "best_bid":     pa.array([r["best_bid"] for r in rows], type=pa.float32()),
                "best_ask":     pa.array([r["best_ask"] for r in rows], type=pa.float32()),
            }
            table = pa.table(arrays, schema=TICK_SCHEMA)

            today = datetime.now(IST).strftime("%Y%m%d")
            path = TICK_DIR / f"ticks_{today}.parquet"
            if path.exists():
                existing = pq.read_table(str(path))
                table = pa.concat_tables([existing, table])

            tmp = path.with_suffix(".tmp.parquet")
            pq.write_table(table, str(tmp), compression="snappy")
            tmp.replace(path)
            logger.debug(f"Flushed {len(rows)} ticks → {path.name} ({len(table)} total)")
        except Exception as e:
            logger.error(f"Tick flush error: {e}")

    def _flush_candles(self) -> None:
        with self._candle_lock:
            if not self._candle_buffer:
                return
            rows = self._candle_buffer.copy()
            self._candle_buffer.clear()

        try:
            arrays = {
                "date":         pa.array([r["date"] for r in rows], type=pa.timestamp("ms", tz="Asia/Kolkata")),
                "token":        pa.array([r["token"] for r in rows], type=pa.int32()),
                "open":         pa.array([r["open"] for r in rows], type=pa.float32()),
                "high":         pa.array([r["high"] for r in rows], type=pa.float32()),
                "low":          pa.array([r["low"] for r in rows], type=pa.float32()),
                "close":        pa.array([r["close"] for r in rows], type=pa.float32()),
                "volume":       pa.array([r["volume"] for r in rows], type=pa.int64()),
                "tick_count":   pa.array([r["tick_count"] for r in rows], type=pa.int32()),
                "obi_mean":     pa.array([r["obi_mean"] for r in rows], type=pa.float32()),
                "obi_std":      pa.array([r["obi_std"] for r in rows], type=pa.float32()),
                "obi_min":      pa.array([r["obi_min"] for r in rows], type=pa.float32()),
                "obi_max":      pa.array([r["obi_max"] for r in rows], type=pa.float32()),
                "cvd_start":    pa.array([r["cvd_start"] for r in rows], type=pa.float64()),
                "cvd_end":      pa.array([r["cvd_end"] for r in rows], type=pa.float64()),
                "cvd_delta":    pa.array([r["cvd_delta"] for r in rows], type=pa.float64()),
                "spread_mean":  pa.array([r["spread_mean"] for r in rows], type=pa.float32()),
                "spread_max":   pa.array([r["spread_max"] for r in rows], type=pa.float32()),
                "bid_pressure": pa.array([r["bid_pressure"] for r in rows], type=pa.float32()),
                "vwap":         pa.array([r["vwap"] for r in rows], type=pa.float32()),
            }
            table = pa.table(arrays, schema=CANDLE_SCHEMA)

            today = datetime.now(IST).strftime("%Y%m%d")
            path = CANDLE_DIR / f"candles_1m_{today}.parquet"
            if path.exists():
                existing = pq.read_table(str(path))
                table = pa.concat_tables([existing, table])

            tmp = path.with_suffix(".tmp.parquet")
            pq.write_table(table, str(tmp), compression="snappy")
            tmp.replace(path)
            logger.debug(f"Flushed {len(rows)} candles → {path.name} ({len(table)} total)")
        except Exception as e:
            logger.error(f"Candle flush error: {e}")

    def get_stats(self) -> dict:
        return {
            "ticks_today":   self._tick_count,
            "candles_today": self._candle_count,
            "tick_buffer":   len(self._tick_buffer),
            "candle_buffer": len(self._candle_buffer),
        }
