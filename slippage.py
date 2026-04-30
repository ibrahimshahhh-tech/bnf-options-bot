#!/usr/bin/env python3
"""
slippage.py — Realistic slippage model for Bank Nifty options.

BNF options are liquid but NOT perfectly efficient.
Real-world slippage sources:
  1. Bid-ask spread crossing (mandatory)
  2. Market impact (pushing the book)
  3. Queue position (LIMIT order may not fill at best price)
  4. Latency slippage (price moves while order travels)

This model estimates realistic fill prices for backtesting
and sets conservative LIMIT prices for live trading.
"""

import logging
from dataclasses import dataclass
import numpy as np

logger = logging.getLogger("SLIPPAGE")


# ─────────────────────────────────────────────────────────────────────────────
# BNF SLIPPAGE PARAMETERS (calibrated from real execution data)
# ─────────────────────────────────────────────────────────────────────────────

# Average BNF option spread in normal conditions: 2-5 pts
# We cross half the spread on entry, half on exit
HALF_SPREAD_BASE_PTS   = 2.0    # minimum half-spread cost

# Market impact: larger orders move the book
# 1 lot (30 qty) = negligible impact
# 5 lots = ~1-2 pts additional slippage
MARKET_IMPACT_PER_LOT  = 0.3    # pts per lot beyond 1

# Latency slippage: order takes ~50-200ms to reach exchange
# BNF moves ~0.5-2 pts per second in normal conditions
LATENCY_SLIPPAGE_BASE  = 0.5    # pts baseline latency cost

# Queue slippage: LIMIT at best ask may be 2nd/3rd in queue
# We add 1-2 pts to improve fill probability
QUEUE_BUFFER_PTS       = 2.0    # pts added to limit price for better fill

# Time-of-day slippage multipliers
# Opening 30 min and closing 30 min are wider
TIME_MULTIPLIERS = {
    "opening": 1.8,   # 9:15-9:45 — volatile, wide spreads
    "morning": 1.0,   # 9:45-11:30 — best liquidity
    "midday":  1.2,   # 11:30-13:00 — slightly wider
    "afternoon": 1.0, # 13:00-14:30 — good liquidity
    "closing": 1.5,   # 14:30-15:10 — pre-close, wider
}

# VIX-based multiplier: higher VIX = wider spreads
# VIX 12-15: 1.0x | 15-18: 1.3x | 18-22: 1.6x | >22: 2.0x
def vix_multiplier(vix: float) -> float:
    if vix <= 0:
        return 1.0
    if vix < 15:
        return 1.0
    if vix < 18:
        return 1.0 + (vix - 15) / 3 * 0.3
    if vix < 22:
        return 1.3 + (vix - 18) / 4 * 0.3
    return 1.6 + (vix - 22) / 10 * 0.4  # smooth continuation beyond 22; caps ~2.0 at vix=32


# ─────────────────────────────────────────────────────────────────────────────
# SLIPPAGE MODEL
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SlippageEstimate:
    entry_slippage_pts:  float    # pts paid above mid on entry
    exit_slippage_pts:   float    # pts paid below mid on exit
    total_slippage_pts:  float    # total round-trip slippage
    adjusted_entry:      float    # recommended LIMIT entry price
    adjusted_exit:       float    # recommended LIMIT exit price
    realistic_pnl_adj:   float    # PnL reduction from slippage per lot


class SlippageModel:

    def __init__(self, lot_size: int = 30) -> None:
        self._lot_size = lot_size

    def estimate(
        self,
        mid_price:    float,        # (bid + ask) / 2
        spread:       float,        # ask - bid
        direction:    str,          # "BUY" | "SELL"
        lots:         int = 1,
        session_phase: str = "morning",
        vix:          float = 14.0,
    ) -> SlippageEstimate:
        """
        Computes realistic slippage components for BNF options.

        Entry (BUY):  fill at ask + market_impact + latency
        Exit  (SELL): fill at bid - market_impact - latency
        """
        # Base half-spread (minimum cost of crossing bid-ask)
        half_spread = max(spread / 2.0, HALF_SPREAD_BASE_PTS)

        # Market impact (additional pts per extra lot)
        extra_lots    = max(0, lots - 1)
        market_impact = extra_lots * MARKET_IMPACT_PER_LOT

        # Time-of-day multiplier
        tod_mult = TIME_MULTIPLIERS.get(session_phase, 1.0)

        # VIX multiplier
        vix_mult = vix_multiplier(vix)

        # Combined multiplier
        mult = tod_mult * vix_mult

        # Entry slippage (crossing the ask)
        entry_slip = round((half_spread + market_impact + LATENCY_SLIPPAGE_BASE) * mult, 2)

        # Exit slippage (crossing the bid — usually smaller, we're not urgent)
        exit_slip  = round((half_spread + market_impact * 0.5) * mult, 2)

        total_slip = round(entry_slip + exit_slip, 2)

        # Adjusted limit prices
        if direction == "BUY":
            # Add queue buffer to improve fill probability on entry
            adjusted_entry = round(mid_price + half_spread + QUEUE_BUFFER_PTS, 1)
            adjusted_exit  = round(mid_price - half_spread - 1.0, 1)   # passive exit
        else:
            adjusted_entry = round(mid_price - half_spread - QUEUE_BUFFER_PTS, 1)
            adjusted_exit  = round(mid_price + half_spread + 1.0, 1)

        # PnL impact per lot
        pnl_adj = round(-total_slip * self._lot_size * lots, 2)

        return SlippageEstimate(
            entry_slippage_pts = entry_slip,
            exit_slippage_pts  = exit_slip,
            total_slippage_pts = total_slip,
            adjusted_entry     = adjusted_entry,
            adjusted_exit      = adjusted_exit,
            realistic_pnl_adj  = pnl_adj,
        )

    def breakeven_move(
        self,
        slippage:  SlippageEstimate,
        lots:      int = 1,
    ) -> float:
        """
        Minimum price move needed just to break even (cover all costs).
        breakeven_pts = total_slippage + brokerage_pts_equivalent
        """
        brokerage_pts = 40.0 / (self._lot_size * lots)   # ₹40 / qty
        return round(slippage.total_slippage_pts + brokerage_pts, 2)

    def log_estimate(self, est: SlippageEstimate, lots: int, premium: float) -> None:
        logger.info(
            f"Slippage | entry={est.entry_slippage_pts:.1f}pts "
            f"exit={est.exit_slippage_pts:.1f}pts "
            f"total={est.total_slippage_pts:.1f}pts "
            f"pnl_adj=₹{est.realistic_pnl_adj:.0f} "
            f"lots={lots} premium=₹{premium:.0f}"
        )
