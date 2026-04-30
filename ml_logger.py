#!/usr/bin/env python3
"""
ml_logger.py — Async-safe feature snapshot logger.

Fix vs v1:
  - on_trade_opened() is now called from execution._enter() after fill,
    so entry features (OBI, CVD, VWAP at entry) are accurate.
  - Handles missing cvd_series on FeedState gracefully.
  - Parquet append is fully atomic (write new file, rename).
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from zerodha_feed import FeedState

logger = logging.getLogger("MLLOG")

PARQUET_FILE = Path("data/banknifty_training_data.parquet")
PARQUET_FILE.parent.mkdir(exist_ok=True)

SCHEMA = pa.schema([
    ("timestamp_ns",    pa.int64()),
    ("trade_id",        pa.string()),
    ("symbol",          pa.string()),
    ("direction",       pa.string()),
    ("entry_price",     pa.float32()),
    ("exit_price",      pa.float32()),
    ("pnl",             pa.float32()),
    ("won",             pa.bool_()),
    ("hold_seconds",    pa.float32()),
    ("obi_mean",        pa.float32()),
    ("obi_std",         pa.float32()),
    ("obi_min",         pa.float32()),
    ("obi_max",         pa.float32()),
    ("obi_at_entry",    pa.float32()),
    ("cvd_at_entry",    pa.float32()),
    ("cvd_at_exit",     pa.float32()),
    ("cvd_slope",       pa.float32()),
    ("price",           pa.float32()),
    ("vwap",            pa.float32()),
    ("vwap_dist_pct",   pa.float32()),
    ("atr",             pa.float32()),
    ("regime",          pa.int8()),
    ("spread",          pa.float32()),
    ("volume_ratio",    pa.float32()),
    ("hour",            pa.int8()),
    ("minute",          pa.int8()),
    ("weekday",         pa.int8()),
])


@dataclass
class TradeSnapshot:
    trade_id:     str
    symbol:       str
    direction:    str
    entry_price:  float
    entry_ts:     float
    obi_at_entry: float
    cvd_at_entry: float
    vwap:         float
    atr:          float
    regime:       str
    spread:       float


class MLLogger:

    def __init__(self, feed_state: Optional[FeedState] = None) -> None:
        self._feed_state   = feed_state
        self._snapshots:   dict[str, TradeSnapshot] = {}
        self._write_queue: asyncio.Queue = asyncio.Queue()
        self._lock         = asyncio.Lock()
        self._writer_task: Optional[asyncio.Task] = None

    def set_feed_state(self, state: FeedState) -> None:
        """Allow late-binding of feed state."""
        self._feed_state = state

    async def start(self) -> None:
        self._writer_task = asyncio.create_task(self._writer_loop())
        logger.info(f"ML logger started — output: {PARQUET_FILE}")

    async def stop(self) -> None:
        if self._writer_task:
            self._writer_task.cancel()
            try:
                await self._writer_task
            except asyncio.CancelledError:
                pass

    # ── Trade lifecycle hooks ─────────────────────────────────────────────────

    async def on_trade_opened(
        self,
        trade_id:    str,
        symbol:      str,
        direction:   str,
        entry_price: float,
        vwap:        float,
        atr:         float,
        regime:      str,
        spread:      float,
    ) -> None:
        """
        Called immediately after a trade is filled.
        Captures live OBI/CVD from feed at the moment of entry.
        """
        state = self._feed_state
        snap  = TradeSnapshot(
            trade_id     = trade_id,
            symbol       = symbol,
            direction    = direction,
            entry_price  = entry_price,
            entry_ts     = time.monotonic(),
            obi_at_entry = state.latest_obi() if state else 0.0,
            cvd_at_entry = state.latest_cvd() if state else 0.0,
            vwap         = vwap,
            atr          = atr,
            regime       = regime,
            spread       = spread,
        )
        async with self._lock:
            self._snapshots[trade_id] = snap
        logger.debug(f"Snapshot opened for {trade_id} | obi={snap.obi_at_entry:.3f}")

    async def log_feature_snapshot(self, trade) -> None:
        """Called on trade CLOSE. Enriches and queues parquet row."""
        async with self._lock:
            snap = self._snapshots.pop(trade.trade_id, None)

        if snap is None:
            logger.warning(
                f"No open snapshot for {trade.trade_id} — "
                f"on_trade_opened was not called. Using fallback values."
            )
            snap = TradeSnapshot(
                trade_id     = trade.trade_id,
                symbol       = trade.symbol,
                direction    = getattr(trade, "signal_dir", trade.direction),
                entry_price  = trade.fill_price,
                entry_ts     = time.monotonic(),
                obi_at_entry = 0.0,
                cvd_at_entry = 0.0,
                vwap         = 0.0,
                atr          = trade.atr_at_entry,
                regime       = "CHOP",
                spread       = 0.0,
            )

        state = self._feed_state
        hold_s = (trade.exit_ts - trade.entry_ts) if trade.exit_ts else 0.0

        obi_window = list(state.obi_series)[-100:] if state else []
        cvd_window = list(state.cvd_series)[-100:] if (state and hasattr(state, 'cvd_series')) else []
        ltq_window = list(state.ltq_series)[-100:] if state else []

        obi_mean = float(np.mean(obi_window))  if obi_window else 0.0
        obi_std  = float(np.std(obi_window))   if obi_window else 0.0
        obi_min  = float(np.min(obi_window))   if obi_window else 0.0
        obi_max  = float(np.max(obi_window))   if obi_window else 0.0

        cvd_exit  = state.latest_cvd()        if state else 0.0
        cvd_slope = state.cvd_slope(window=20) if state else 0.0

        avg_vol   = float(np.mean(ltq_window[:-1])) if len(ltq_window) > 1 else 1.0
        last_vol  = float(ltq_window[-1])            if ltq_window else 0.0
        vol_ratio = (last_vol / avg_vol) if avg_vol > 0 else 1.0

        vwap      = snap.vwap
        vwap_dist = ((trade.exit_price - vwap) / vwap * 100.0) if vwap > 0 else 0.0

        from datetime import datetime
        now        = datetime.now()
        regime_enc = {"LONG": 1, "SHORT": -1, "CHOP": 0}.get(snap.regime, 0)

        row = {
            "timestamp_ns":  time.time_ns(),
            "trade_id":      trade.trade_id,
            "symbol":        snap.symbol,
            "direction":     snap.direction,
            "entry_price":   float(trade.fill_price),
            "exit_price":    float(trade.exit_price),
            "pnl":           float(trade.pnl),
            "won":           bool(trade.pnl > 0),
            "hold_seconds":  float(hold_s),
            "obi_mean":      float(obi_mean),
            "obi_std":       float(obi_std),
            "obi_min":       float(obi_min),
            "obi_max":       float(obi_max),
            "obi_at_entry":  float(snap.obi_at_entry),
            "cvd_at_entry":  float(snap.cvd_at_entry),
            "cvd_at_exit":   float(cvd_exit),
            "cvd_slope":     float(cvd_slope),
            "price":         float(state.latest_price() if state else trade.exit_price),
            "vwap":          float(vwap),
            "vwap_dist_pct": float(vwap_dist),
            "atr":           float(snap.atr),
            "regime":        int(regime_enc),
            "spread":        float(snap.spread),
            "volume_ratio":  float(vol_ratio),
            "hour":          int(now.hour),
            "minute":        int(now.minute),
            "weekday":       int(now.weekday()),
        }

        await self._write_queue.put(row)
        logger.info(f"Snapshot queued for {trade.trade_id} — PnL=₹{trade.pnl:+.2f}")

    # ── Writer loop ───────────────────────────────────────────────────────────

    async def _writer_loop(self) -> None:
        logger.info("Parquet writer loop started")
        while True:
            try:
                row = await self._write_queue.get()
                await asyncio.to_thread(self._append_to_parquet, row)
                self._write_queue.task_done()
            except asyncio.CancelledError:
                while not self._write_queue.empty():
                    try:
                        row = self._write_queue.get_nowait()
                        self._append_to_parquet(row)
                        self._write_queue.task_done()
                    except Exception:
                        break
                raise
            except Exception as e:
                logger.error(f"Writer loop error: {e}", exc_info=True)

    def _append_to_parquet(self, row: dict) -> None:
        """Atomic append: read existing → concat → write to temp → rename."""
        try:
            arrays = {}
            for field_obj in SCHEMA:
                name  = field_obj.name
                typ   = field_obj.type
                value = row.get(name)

                if pa.types.is_int64(typ):
                    arrays[name] = pa.array([int(value)], type=typ)
                elif pa.types.is_int8(typ):
                    arrays[name] = pa.array([int(value)], type=typ)
                elif pa.types.is_float32(typ):
                    arrays[name] = pa.array([float(value)], type=typ)
                elif pa.types.is_boolean(typ):
                    arrays[name] = pa.array([bool(value)], type=typ)
                elif pa.types.is_string(typ):
                    arrays[name] = pa.array([str(value)], type=typ)
                else:
                    arrays[name] = pa.array([value])

            new_table = pa.table(arrays, schema=SCHEMA)
            tmp_file  = PARQUET_FILE.with_suffix(".tmp.parquet")

            if PARQUET_FILE.exists():
                existing  = pq.read_table(str(PARQUET_FILE))
                combined  = pa.concat_tables([existing, new_table])
            else:
                combined = new_table

            # Write to temp first, then rename (atomic on most filesystems)
            pq.write_table(combined, str(tmp_file), compression="snappy")
            tmp_file.replace(PARQUET_FILE)
            logger.debug(f"Appended to {PARQUET_FILE} ({len(combined)} rows)")

        except Exception as e:
            logger.error(f"Parquet write error: {e}", exc_info=True)
            fallback = Path("data/ml_fallback.jsonl")
            try:
                import json
                with open(fallback, "a") as f:
                    f.write(json.dumps(row, default=str) + "\n")
                logger.info(f"Row saved to fallback {fallback}")
            except Exception as fe:
                logger.error(f"Fallback write failed: {fe}")

    # ── Stats ─────────────────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        try:
            if PARQUET_FILE.exists():
                tbl   = pq.read_table(str(PARQUET_FILE), columns=["pnl", "won"])
                n     = len(tbl)
                pnl   = tbl["pnl"].to_pylist()
                won   = tbl["won"].to_pylist()
                wr    = sum(won) / n * 100 if n > 0 else 0.0
                total = sum(pnl)
                return {"n": n, "win_rate": round(wr, 1), "total_pnl": round(total, 2)}
        except Exception as e:
            logger.error(f"Stats error: {e}")
        return {"n": 0, "win_rate": 0.0, "total_pnl": 0.0}
