#!/usr/bin/env python3
"""
lot_sizer.py — Safe auto lot scaling for Bank Nifty options.

Scaling tiers:
  Tier 0 (base):   1 lot  — default
  Tier 1:          2 lots — after 3 consecutive wins + daily PnL > +₹2,000
  Tier 2:          3 lots — after 5 consecutive wins + daily PnL > +₹5,000
  Tier 3:          4 lots — after 7 consecutive wins + daily PnL > +₹10,000

De-scaling (immediate, asymmetric):
  Any loss        → drop 1 tier
  2 consec losses → drop to base
  Daily PnL < 0  → drop to base
  >70% daily loss limit used → base

Fix vs v1: trade_history stores (won, pnl) tuples so Kelly is computed correctly.
"""

import logging
from dataclasses import dataclass

logger = logging.getLogger("LOTSIZER")


@dataclass
class ScalingTier:
    tier:            int
    lots:            int
    min_consec_wins: int
    min_daily_pnl:   float
    label:           str


SCALING_TIERS = [
    ScalingTier(0, 1, 0,  0.0,     "base"),
    ScalingTier(1, 2, 3,  2000.0,  "cautious_scale"),
    ScalingTier(2, 3, 5,  5000.0,  "moderate_scale"),
    ScalingTier(3, 4, 7, 10000.0,  "full_scale"),
]

MAX_LOTS        = 1   # HARD CAP — never trade more than 1 lot in paper mode
BASE_LOTS       = 1
DAILY_LOSS_WARN = 0.70


@dataclass
class SizeDecision:
    lots:         int
    tier:         int
    tier_label:   str
    reason:       str
    reduced_size: bool


class LotSizer:

    def __init__(
        self,
        base_lots:      int   = BASE_LOTS,
        max_lots:       int   = MAX_LOTS,
        max_daily_loss: float = -10000.0,
    ) -> None:
        self._base           = base_lots
        self._max            = min(max_lots, MAX_LOTS)
        self._max_daily_loss = max_daily_loss

        self._current_tier  = 0
        self._consec_wins   = 0
        self._consec_losses = 0
        self._daily_pnl     = 0.0

        # Stores (won: bool, pnl: float) tuples — needed for real Kelly
        self._trade_history: list[tuple[bool, float]] = []

    # ── Update after trade closes ─────────────────────────────────────────────

    def record_outcome(self, won: bool, pnl: float) -> None:
        self._daily_pnl += pnl
        self._trade_history.append((won, pnl))

        if won:
            self._consec_wins   += 1
            self._consec_losses  = 0
            self._try_scale_up()
        else:
            self._consec_losses += 1
            self._consec_wins    = 0
            self._scale_down()

        kelly = self.kelly_fraction()
        logger.info(
            f"LotSizer | {'WIN' if won else 'LOSS'} ₹{pnl:+.0f} "
            f"streak_w={self._consec_wins} streak_l={self._consec_losses} "
            f"daily_pnl=₹{self._daily_pnl:+.0f} tier={self._current_tier} "
            f"kelly={kelly:.2f}"
        )

    def reset_daily(self) -> None:
        self._daily_pnl     = 0.0
        self._consec_wins   = 0
        self._consec_losses = 0
        self._current_tier  = 0
        self._trade_history = []
        logger.info("LotSizer daily reset — back to base lots")

    # ── Get recommended lot size ──────────────────────────────────────────────

    def get_lots(
        self,
        filter_reduce_size: bool = False,
        confidence_score:   int  = 60,
    ) -> SizeDecision:
        # Safety overrides — always return base
        if self._daily_pnl <= -abs(self._max_daily_loss) * DAILY_LOSS_WARN:
            return SizeDecision(self._base, 0, "base", "daily_loss_warning_zone", False)

        if self._consec_losses >= 2:
            return SizeDecision(self._base, 0, "base",
                                f"consec_losses_{self._consec_losses}", False)

        if self._daily_pnl < 0:
            return SizeDecision(self._base, 0, "base", "daily_pnl_negative", False)

        # Kelly cap: never scale beyond kelly-implied safe fraction
        kelly = self.kelly_fraction()
        kelly_max_lots = max(1, min(int(kelly * 10), self._max))  # rough mapping
        if self._current_tier > 0 and kelly > 0 and kelly_max_lots < SCALING_TIERS[self._current_tier].lots:
            safe_tier = max(0, self._current_tier - 1)
            tier = SCALING_TIERS[safe_tier]
            return SizeDecision(
                min(tier.lots, self._max), safe_tier, tier.label,
                f"kelly_cap_{kelly:.2f}", False,
            )

        if filter_reduce_size:
            safe_tier = max(0, self._current_tier - 1)
            tier = SCALING_TIERS[safe_tier]
            return SizeDecision(
                min(tier.lots, self._max), safe_tier, tier.label,
                "filter_reduce_size", True,
            )

        if confidence_score < 70 and self._current_tier > 1:
            tier = SCALING_TIERS[1]
            return SizeDecision(
                min(tier.lots, self._max), 1, tier.label,
                f"low_confidence_{confidence_score}", False,
            )

        tier = SCALING_TIERS[self._current_tier]
        lots = min(tier.lots, self._max, self._base + self._current_tier)
        return SizeDecision(lots, self._current_tier, tier.label, "normal", False)

    # ── Internal scaling logic ────────────────────────────────────────────────

    def _try_scale_up(self) -> None:
        next_idx = self._current_tier + 1
        if next_idx >= len(SCALING_TIERS):
            return
        next_tier = SCALING_TIERS[next_idx]
        if (self._consec_wins >= next_tier.min_consec_wins
                and self._daily_pnl >= next_tier.min_daily_pnl):
            old = self._current_tier
            self._current_tier = next_idx
            logger.info(
                f"🔼 Scale UP: tier {old} → {self._current_tier} "
                f"({next_tier.lots} lots) | wins={self._consec_wins} "
                f"daily_pnl=₹{self._daily_pnl:+.0f}"
            )

    def _scale_down(self) -> None:
        old = self._current_tier
        if self._consec_losses >= 2:
            self._current_tier = 0
        elif self._current_tier > 0:
            self._current_tier -= 1
        if old != self._current_tier:
            new_lots = SCALING_TIERS[self._current_tier].lots
            logger.info(
                f"🔽 Scale DOWN: tier {old} → {self._current_tier} "
                f"({new_lots} lots) | losses={self._consec_losses}"
            )

    # ── Kelly fraction ────────────────────────────────────────────────────────

    def kelly_fraction(self) -> float:
        """
        Full Kelly criterion: f* = (p*(b+1) - 1) / b
          p = win rate
          b = average win / average loss (odds ratio)

        Uses last 20 trades for rolling estimate.
        Returns 0.0 if insufficient data or edge is negative.
        Capped at 0.25 (quarter-Kelly) for safety.
        """
        history = self._trade_history[-20:]
        if len(history) < 10:
            return 0.0

        wins   = [(pnl) for won, pnl in history if won and pnl > 0]
        losses = [abs(pnl) for won, pnl in history if not won and pnl < 0]

        if not wins or not losses:
            return 0.0

        p      = len(wins) / len(history)
        avg_w  = sum(wins) / len(wins)
        avg_l  = sum(losses) / len(losses)

        if avg_l == 0:
            return 0.0

        b      = avg_w / avg_l            # odds ratio
        kelly  = (p * (b + 1) - 1) / b   # full Kelly

        # Never use more than quarter-Kelly — full Kelly is too aggressive
        return max(0.0, min(kelly * 0.25, 0.25))

    # ── Status ────────────────────────────────────────────────────────────────

    def get_status(self) -> dict:
        tier = SCALING_TIERS[self._current_tier]
        return {
            "current_tier":  self._current_tier,
            "current_lots":  tier.lots,
            "tier_label":    tier.label,
            "consec_wins":   self._consec_wins,
            "consec_losses": self._consec_losses,
            "daily_pnl":     round(self._daily_pnl, 2),
            "trades_today":  len(self._trade_history),
            "kelly":         round(self.kelly_fraction(), 3),
        }
