#!/usr/bin/env python3
"""
entry_variants.py — Multi-variant entry confirmation system.

Problem being solved:
  OBI spikes to threshold → LONG fires → OBI reverses next tick → SL in seconds.
  Immediate entry buys the peak of micro-spikes. Confirmation filters verify
  the signal holds before committing capital.

Four variants tested in rotation:
  IMMEDIATE    — fire on signal tick (baseline, current behavior)
  CONFIRM_1    — wait 1 tick, re-check OBI still in direction
  BREAKOUT     — enter only if price moves 0.3% in signal direction after signal
  REJECT_FILT  — cancel if next tick OBI reverses direction

Variant selection: round-robin, 5 trades per variant.
Auto-disable: variant with >5 trades and WR < 20% is disabled permanently.
All pending signals expire after 5 ticks (stale signal = no entry).
"""

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Callable

logger = logging.getLogger("VARIANTS")


class EntryVariant(Enum):
    IMMEDIATE   = "immediate"
    CONFIRM_1   = "confirm_1"
    BREAKOUT    = "breakout"
    REJECT_FILT = "reject_filt"


# Rotation order
VARIANT_ORDER = [
    EntryVariant.IMMEDIATE,    # fire immediately — no confirmation delay
]

TRADES_PER_VARIANT    = 5     # rotate after this many trades
MIN_TRADES_TO_DISABLE = 5     # need at least this many before auto-disabling
DISABLE_WR_THRESHOLD  = 0.20  # disable if WR < 20% after min trades
BREAKOUT_PCT          = 0.001 # 0.1% of FUTURES price = ~52pt BNF = confirmed momentum
SIGNAL_EXPIRY_TICKS   = 5     # pending signal cancelled after this many ticks


@dataclass
class VariantStats:
    trades: int = 0
    wins:   int = 0
    losses: int = 0
    total_pnl: float = 0.0
    disabled: bool = False

    @property
    def win_rate(self) -> float:
        return self.wins / self.trades if self.trades > 0 else 0.0

    @property
    def avg_pnl(self) -> float:
        return self.total_pnl / self.trades if self.trades > 0 else 0.0


@dataclass
class PendingSignal:
    direction:      str
    signal_price:   float          # option price at signal (for logging)
    signal_fut_px:  float          # FUTURES price at signal (used by BREAKOUT)
    obi_at_signal:  float
    ctx:            object         # SignalContext
    variant:        EntryVariant
    ticks_left:     int = SIGNAL_EXPIRY_TICKS
    fired:          bool = False


class EntryVariantManager:
    """
    Sits between TickMomentumDetector and execution.
    Receives raw signals, applies confirmation logic, fires confirmed signals.
    Tracks per-variant outcomes and auto-disables losers.
    """

    def __init__(self, fire_callback: Callable):
        self._fire_cb    = fire_callback
        self._pending:   Optional[PendingSignal] = None
        self._stats:     dict[EntryVariant, VariantStats] = {
            v: VariantStats() for v in EntryVariant
        }
        self._active_variant: EntryVariant = VARIANT_ORDER[0]
        self._trades_on_variant: int = 0
        self._last_obi: float = 0.0

        logger.info(f"Entry variants active | starting with: {self._active_variant.value}")

    # ── Called by TickMomentumDetector on raw signal ──────────────────────────

    def on_raw_signal(self, ctx) -> None:
        """Receives raw signal. Applies variant logic before firing."""
        if self._pending and not self._pending.fired:
            # Already have a pending signal — cancel it (new signal supersedes)
            logger.debug(f"Superseded pending {self._pending.direction} signal")
            self._pending = None

        direction   = ctx.signal.value  # "LONG" or "SHORT"
        active      = self._active_variant

        if active == EntryVariant.IMMEDIATE:
            # Fire immediately — no confirmation
            self._fire(ctx, active)
            return

        # All other variants: queue as pending, validate on next ticks
        self._pending = PendingSignal(
            direction      = direction,
            signal_price   = ctx.price,
            signal_fut_px  = getattr(ctx, "fut_price", ctx.price),
            obi_at_signal  = ctx.obi_smoothed,
            ctx            = ctx,
            variant        = active,
        )
        logger.debug(f"Signal pending [{active.value}] dir={direction} obi={ctx.obi_smoothed:.3f}")

    # ── Called on every tick to advance pending signal state ─────────────────

    def on_tick(self, obi_smoothed: float, price: float, fut_price: float = 0.0) -> None:
        """Validate pending signal against current tick. Fire or cancel."""
        self._last_obi = obi_smoothed

        if self._pending is None or self._pending.fired:
            return

        p = self._pending
        p.ticks_left -= 1

        if p.ticks_left <= 0:
            logger.debug(f"Pending signal expired [{p.variant.value}] dir={p.direction}")
            self._pending = None
            return

        is_long  = p.direction == "LONG"
        obi_ok   = obi_smoothed > 0 if is_long else obi_smoothed < 0

        if p.variant == EntryVariant.CONFIRM_1:
            # OBI must still be in signal direction on this tick
            if obi_ok:
                self._fire(p.ctx, p.variant)
            else:
                logger.debug(f"CONFIRM_1 cancelled: OBI reversed obi={obi_smoothed:.3f}")
                self._pending = None

        elif p.variant == EntryVariant.REJECT_FILT:
            # Cancel if OBI flipped to opposite. Fire if OBI maintained.
            obi_reversed = (obi_smoothed < -0.05) if is_long else (obi_smoothed > 0.05)
            if obi_reversed:
                logger.debug(f"REJECT_FILT cancelled: obi reversed to {obi_smoothed:.3f}")
                self._pending = None
            elif obi_ok:
                self._fire(p.ctx, p.variant)

        elif p.variant == EntryVariant.BREAKOUT:
            # FUTURES price must move BREAKOUT_PCT (0.1% = ~52pt BNF) in signal direction.
            # Using futures price prevents getting fooled by option spread noise.
            ref_px = p.signal_fut_px if p.signal_fut_px > 0 else p.signal_price
            cur_px = fut_price if fut_price > 0 else price
            move_pct = (cur_px - ref_px) / ref_px
            if is_long and move_pct >= BREAKOUT_PCT:
                self._fire(p.ctx, p.variant)
            elif not is_long and move_pct <= -BREAKOUT_PCT:
                self._fire(p.ctx, p.variant)
            # else: waiting for breakout, keep pending

    # ── Record trade outcome ──────────────────────────────────────────────────

    def record_outcome(self, variant_name: str, pnl: float, won: bool) -> None:
        try:
            variant = EntryVariant(variant_name)
        except ValueError:
            return

        stats = self._stats[variant]
        stats.trades    += 1
        stats.total_pnl += pnl
        if won:
            stats.wins  += 1
        else:
            stats.losses += 1

        logger.info(
            f"Variant [{variant.value}] outcome={'WIN' if won else 'LOSS'} "
            f"pnl={pnl:+.0f} | WR={stats.win_rate:.0%} trades={stats.trades}"
        )

        # Auto-disable check
        if (not stats.disabled and
                stats.trades >= MIN_TRADES_TO_DISABLE and
                stats.win_rate < DISABLE_WR_THRESHOLD):
            stats.disabled = True
            logger.warning(
                f"🚫 Variant [{variant.value}] AUTO-DISABLED: "
                f"WR={stats.win_rate:.0%} after {stats.trades} trades"
            )

        # Rotate variant after enough trades
        self._trades_on_variant += 1
        if self._trades_on_variant >= TRADES_PER_VARIANT:
            self._rotate_variant()

    def get_stats(self) -> dict:
        return {
            "active_variant": self._active_variant.value,
            "variants": {
                v.value: {
                    "trades":   s.trades,
                    "win_rate": round(s.win_rate * 100, 1),
                    "avg_pnl":  round(s.avg_pnl, 0),
                    "disabled": s.disabled,
                }
                for v, s in self._stats.items()
            }
        }

    # ── Internal ──────────────────────────────────────────────────────────────

    def _fire(self, ctx, variant: EntryVariant) -> None:
        # Tag ctx with variant
        ctx.entry_variant = variant.value
        self._pending = None
        logger.info(f"✅ Entry confirmed [{variant.value}] dir={ctx.signal.value} price={ctx.price:.1f}")
        self._fire_cb(ctx)

    def _rotate_variant(self) -> None:
        self._trades_on_variant = 0
        available = [v for v in VARIANT_ORDER if not self._stats[v].disabled]
        if not available:
            logger.warning("All variants disabled — reverting to IMMEDIATE")
            available = [EntryVariant.IMMEDIATE]
        # Pick next in rotation after current
        try:
            idx = available.index(self._active_variant)
            self._active_variant = available[(idx + 1) % len(available)]
        except ValueError:
            self._active_variant = available[0]
        logger.info(f"🔄 Variant rotated → {self._active_variant.value}")
