#!/usr/bin/env python3
"""
market_awareness.py — Everything the bot needs to know BEYOND its own instrument.

1. Correlation tracker (Nifty50 → BNF leading/lagging)
2. Options Greeks estimator (delta, theta, IV from price)
3. Market depth intelligence (wall detection, liquidity gaps)
4. Intraday session patterns (morning momentum, lunch chop, etc.)
5. Adaptive filter thresholds (OBI, CVD, tech_score learn from outcomes)

Wired into the signal chain and exit logic.
"""

import logging
import math
import time
from collections import deque
from datetime import datetime, timezone, timedelta
from typing import Optional

import numpy as np

logger = logging.getLogger("AWARE")

IST = timezone(timedelta(hours=5, minutes=30))


# ─────────────────────────────────────────────────────────────────────────────
# 1. OPTIONS GREEKS ESTIMATOR
# ─────────────────────────────────────────────────────────────────────────────

class GreeksEstimator:
    """
    Estimates option Greeks from premium and underlying price.
    No Black-Scholes needed — uses empirical delta from price changes.
    """

    def __init__(self):
        self._premium_history = deque(maxlen=100)
        self._underlying_history = deque(maxlen=100)
        self._delta = 0.5   # start neutral
        self._theta_per_min = 0.0
        self._iv_proxy = 0.0
        self._last_premium = 0.0
        self._last_ts = 0.0

    def update(self, premium: float, underlying: float):
        """Call on every tick with option premium and BNF futures price."""
        now = time.monotonic()

        self._premium_history.append(premium)
        self._underlying_history.append(underlying)

        # Empirical delta: how much did premium move per point of underlying?
        if len(self._premium_history) >= 5 and len(self._underlying_history) >= 5:
            prem_changes = np.diff(list(self._premium_history)[-10:])
            under_changes = np.diff(list(self._underlying_history)[-10:])

            # Delta = d(premium) / d(underlying)
            mask = np.abs(under_changes) > 0.5  # only significant moves
            if mask.sum() >= 3:
                self._delta = np.clip(
                    np.median(prem_changes[mask] / under_changes[mask]),
                    0.05, 0.95
                )

        # Theta estimate: premium decay per minute when underlying is flat
        if self._last_premium > 0 and self._last_ts > 0:
            dt = now - self._last_ts
            if dt > 30:  # every 30s
                # Premium change not explained by underlying move
                expected_prem_change = (underlying - self._underlying_history[-2]) * self._delta if len(self._underlying_history) >= 2 else 0
                actual_prem_change = premium - self._last_premium
                theta_component = actual_prem_change - expected_prem_change
                # Per minute
                self._theta_per_min = theta_component / (dt / 60)
                self._last_premium = premium
                self._last_ts = now

        if self._last_ts == 0:
            self._last_premium = premium
            self._last_ts = now

        # IV proxy: ATR of premium / premium
        if len(self._premium_history) >= 20:
            prem_arr = np.array(list(self._premium_history)[-20:])
            self._iv_proxy = np.std(np.diff(prem_arr)) / (np.mean(prem_arr) + 1e-9)

    @property
    def delta(self) -> float:
        return self._delta

    @property
    def theta_per_min(self) -> float:
        return self._theta_per_min

    @property
    def iv_proxy(self) -> float:
        return self._iv_proxy

    def breakeven_hold_time(self, spread: float, premium: float) -> float:
        """How many minutes can you hold before theta eats the spread?"""
        if self._theta_per_min >= 0:
            return 999  # theta is positive (shouldn't happen) or zero
        return abs(spread / self._theta_per_min) if self._theta_per_min != 0 else 999


# ─────────────────────────────────────────────────────────────────────────────
# 2. MARKET DEPTH INTELLIGENCE
# ─────────────────────────────────────────────────────────────────────────────

class DepthAnalyzer:
    """
    Analyzes 5-level order book for:
    - Bid/ask walls (large qty at a price = support/resistance)
    - Liquidity gaps (thin levels = easy stop hunt)
    - Imbalance acceleration (flow getting stronger/weaker)
    """

    def __init__(self):
        self._obi_history = deque(maxlen=60)
        self._wall_bid = 0.0
        self._wall_ask = 0.0
        self._liquidity_score = 0.0  # 0=thin, 1=thick

    def update_from_tick(self, tick) -> dict:
        """Process a tick's order book. Returns depth features."""
        ob = tick.order_book
        if not ob:
            return {"wall_bid": 0, "wall_ask": 0, "liq_score": 0.5, "depth_imbalance_accel": 0}

        bids = ob.bids
        asks = ob.asks

        # Total quantities
        bid_total = sum(b.quantity for b in bids) if bids else 0
        ask_total = sum(a.quantity for a in asks) if asks else 0

        # Wall detection: any single level > 40% of total = wall
        if bids and bid_total > 0:
            max_bid = max(b.quantity for b in bids)
            self._wall_bid = max_bid / bid_total if max_bid / bid_total > 0.4 else 0
        if asks and ask_total > 0:
            max_ask = max(a.quantity for a in asks)
            self._wall_ask = max_ask / ask_total if max_ask / ask_total > 0.4 else 0

        # Liquidity score: how thick is the book?
        total = bid_total + ask_total
        self._liquidity_score = min(total / 10000, 1.0)  # normalize to [0,1]

        # OBI acceleration
        obi = (bid_total - ask_total) / (bid_total + ask_total + 1)
        self._obi_history.append(obi)
        accel = 0.0
        if len(self._obi_history) >= 10:
            recent = list(self._obi_history)[-5:]
            older = list(self._obi_history)[-10:-5]
            accel = np.mean(recent) - np.mean(older)

        return {
            "wall_bid": self._wall_bid,
            "wall_ask": self._wall_ask,
            "liq_score": self._liquidity_score,
            "depth_imbalance_accel": accel,
        }


# ─────────────────────────────────────────────────────────────────────────────
# 3. CORRELATION TRACKER
# ─────────────────────────────────────────────────────────────────────────────

class CorrelationTracker:
    """
    Tracks BNF correlation with Nifty50.
    When they diverge, it's a signal (BNF will catch up or Nifty will reverse).
    """

    def __init__(self):
        self._bnf_prices = deque(maxlen=200)
        self._nifty_prices = deque(maxlen=200)
        self._correlation = 0.0
        self._divergence = 0.0

    def update(self, bnf_price: float, nifty_price: float):
        self._bnf_prices.append(bnf_price)
        self._nifty_prices.append(nifty_price)

        if len(self._bnf_prices) >= 30:
            bnf = np.array(list(self._bnf_prices)[-30:])
            nifty = np.array(list(self._nifty_prices)[-30:])

            # Returns correlation
            bnf_ret = np.diff(bnf) / np.where(bnf[:-1] != 0, bnf[:-1], 1.0)
            nifty_ret = np.diff(nifty) / np.where(nifty[:-1] != 0, nifty[:-1], 1.0)

            if np.std(bnf_ret) > 0 and np.std(nifty_ret) > 0:
                self._correlation = np.corrcoef(bnf_ret, nifty_ret)[0, 1]

            # Divergence: BNF z-score relative to Nifty movement
            if bnf[0] > 0 and nifty[0] > 0:
                bnf_norm = (bnf - bnf[0]) / bnf[0]
                nifty_norm = (nifty - nifty[0]) / nifty[0]
                self._divergence = (bnf_norm[-1] - nifty_norm[-1]) * 100
            else:
                self._divergence = 0.0

    @property
    def correlation(self) -> float:
        return self._correlation

    @property
    def divergence(self) -> float:
        """Positive = BNF outperforming Nifty, Negative = underperforming."""
        return self._divergence


# ─────────────────────────────────────────────────────────────────────────────
# 4. INTRADAY SESSION PATTERNS
# ─────────────────────────────────────────────────────────────────────────────

class SessionPatterns:
    """
    BNF intraday session knowledge:
    - 9:15-9:30: Gap fill / opening momentum (HIGH volatility)
    - 9:30-10:30: Range expansion (BEST scalping window)
    - 10:30-12:00: Trend continuation or reversal
    - 12:00-13:30: Lunch chop (AVOID)
    - 13:30-14:45: Afternoon trend (GOOD for continuation)
    """

    # Session quality scores (0-1, learned from years of BNF behavior)
    SESSION_SCORES = {
        9: 0.9,    # opening — high vol
        10: 0.9,   # range expansion
        11: 0.7,   # continuation
        12: 0.5,   # midday — let self-learner decide if this hour works
        13: 0.5,   # afternoon
        14: 0.7,   # afternoon trend
    }

    @staticmethod
    def get_session_quality(hour: int) -> float:
        """Returns session quality score 0-1."""
        return SessionPatterns.SESSION_SCORES.get(hour, 0.3)

    @staticmethod
    def get_session_phase(hour: int, minute: int) -> str:
        """Returns human-readable session phase."""
        m = hour * 60 + minute
        if m < 570: return "PRE_MARKET"
        if m < 600: return "OPENING_MOMENTUM"
        if m < 630: return "RANGE_EXPANSION"
        if m < 720: return "TREND_CONTINUATION"
        if m < 810: return "LUNCH_CHOP"
        if m < 870: return "AFTERNOON_TREND"
        if m < 910: return "CLOSING_AUCTION"
        return "POST_MARKET"

    @staticmethod
    def should_trade_now() -> tuple[float, str]:
        """Returns (quality_score, phase_name)."""
        now = datetime.now(IST)
        quality = SessionPatterns.get_session_quality(now.hour)
        phase = SessionPatterns.get_session_phase(now.hour, now.minute)
        return quality, phase


# ─────────────────────────────────────────────────────────────────────────────
# 5. ADAPTIVE FILTER THRESHOLDS
# ─────────────────────────────────────────────────────────────────────────────

class AdaptiveFilters:
    """
    Learns optimal filter thresholds from trade outcomes.
    After each trade, records what the filter values were at entry.
    Over time, finds the thresholds that separate winners from losers.
    """

    def __init__(self):
        self._records = []  # {obi, cvd, tech, momentum, won, pnl}

    def record_entry(self, obi: float, cvd: float, tech_score: float,
                     momentum: float, won: bool, pnl: float):
        self._records.append({
            "obi": obi, "cvd": cvd, "tech": tech_score,
            "momentum": momentum, "won": won, "pnl": pnl,
        })
        # Keep last 200
        self._records = self._records[-200:]

    def get_optimal_thresholds(self) -> dict:
        """Returns learned optimal thresholds."""
        if len(self._records) < 10:
            return {}  # not enough data

        records = self._records
        wins = [r for r in records if r["won"]]
        losses = [r for r in records if not r["won"]]

        if not wins or not losses:
            return {}

        thresholds = {}

        # For each filter, find the value that best separates wins from losses
        for key in ["obi", "cvd", "tech", "momentum"]:
            win_vals = [r[key] for r in wins]
            loss_vals = [r[key] for r in losses]

            win_mean = np.mean(win_vals)
            loss_mean = np.mean(loss_vals)

            # Optimal threshold = midpoint between win and loss averages
            # (biased toward wins — we want to catch winners, not avoid losers)
            optimal = win_mean * 0.7 + loss_mean * 0.3
            thresholds[key] = round(float(optimal), 4)

        return thresholds

    def get_status(self) -> str:
        n = len(self._records)
        opt = self.get_optimal_thresholds()
        return f"AdaptiveFilters: {n} records | optimal: {opt}"


# ─────────────────────────────────────────────────────────────────────────────
# SINGLETON INSTANCES
# ─────────────────────────────────────────────────────────────────────────────

_greeks: Optional[GreeksEstimator] = None
_depth: Optional[DepthAnalyzer] = None
_corr: Optional[CorrelationTracker] = None
_adaptive: Optional[AdaptiveFilters] = None

def get_greeks() -> GreeksEstimator:
    global _greeks
    if _greeks is None: _greeks = GreeksEstimator()
    return _greeks

def get_depth() -> DepthAnalyzer:
    global _depth
    if _depth is None: _depth = DepthAnalyzer()
    return _depth

def get_correlation() -> CorrelationTracker:
    global _corr
    if _corr is None: _corr = CorrelationTracker()
    return _corr

def get_adaptive_filters() -> AdaptiveFilters:
    global _adaptive
    if _adaptive is None: _adaptive = AdaptiveFilters()
    return _adaptive
