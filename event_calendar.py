#!/usr/bin/env python3
"""
event_calendar.py — Scheduled event blackout windows for BNF scalping.

Philosophy:
  Sentiment APIs are useless for scalping (15-30min free-tier delay, market
  has already moved). This module does one thing only: block trading during
  known high-impact scheduled windows where option premiums behave erratically.

Blackout categories:
  FULL    — no trading the entire session (RBI MPC decision day, Union Budget)
  MORNING — block 09:15–11:00 (post-FOMC open, overnight macro shock)
  WINDOW  — block ±30 min around a specific time (India CPI, US CPI)
  EXPIRY  — every Thursday after 14:00 (BNF weekly gamma risk)

To add new events: append to SCHEDULED_EVENTS below.
Format: (date, start_time_IST, end_time_IST, label)
"""

import logging
from datetime import date, datetime, time as dtime
from typing import Optional

logger = logging.getLogger("CALENDAR")

# ─────────────────────────────────────────────────────────────────────────────
# SCHEDULED EVENTS  (all times IST)
# Update this list at the start of each month.
# ─────────────────────────────────────────────────────────────────────────────

SCHEDULED_EVENTS: list[tuple[date, dtime, dtime, str]] = [

    # ── RBI Monetary Policy Committee ─────────────────────────────────────────
    # Rate decision announced ~10:00 IST; press conf ~12:00; full day volatile.
    # Source: rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx
    # (date(2026, 4,  9), dtime( 9, 15), dtime(15, 10), "RBI_MPC_Apr2026"),  # disabled — user wants to trade
    (date(2026, 6,  6), dtime( 9, 15), dtime(15, 10), "RBI_MPC_Jun2026"),
    (date(2026, 8,  6), dtime( 9, 15), dtime(15, 10), "RBI_MPC_Aug2026"),

    # ── US Federal Reserve FOMC ───────────────────────────────────────────────
    # Statement at ~01:30–02:30 IST; BNF gaps at open and reverses all morning.
    # Block morning session on the day AFTER FOMC (IST calendar day after).
    (date(2026, 3, 20), dtime( 9, 15), dtime(12,  0), "FOMC_Mar2026"),   # already passed, kept for reference
    (date(2026, 5,  8), dtime( 9, 15), dtime(12,  0), "FOMC_May2026"),
    (date(2026, 6, 19), dtime( 9, 15), dtime(12,  0), "FOMC_Jun2026"),
    (date(2026, 7, 31), dtime( 9, 15), dtime(12,  0), "FOMC_Jul2026"),

    # ── India CPI (Consumer Price Index) ─────────────────────────────────────
    # Released ~18:00 IST. BNF reacts at next morning open.
    # Block 09:15–10:30 on release morning.
    (date(2026, 4, 14), dtime( 9, 15), dtime(10, 30), "India_CPI_Apr2026"),
    (date(2026, 5, 13), dtime( 9, 15), dtime(10, 30), "India_CPI_May2026"),
    (date(2026, 6, 12), dtime( 9, 15), dtime(10, 30), "India_CPI_Jun2026"),
    (date(2026, 7, 14), dtime( 9, 15), dtime(10, 30), "India_CPI_Jul2026"),

    # ── US CPI ────────────────────────────────────────────────────────────────
    # Released ~18:30 IST. Strong USD/INR + global risk-off → BNF gap opens.
    # Block 09:15–10:30 on release morning.
    # (date(2026, 4, 10), dtime( 9, 15), dtime(10, 30), "US_CPI_Apr2026"),  # disabled — user wants to trade
    (date(2026, 5, 13), dtime( 9, 15), dtime(10, 30), "US_CPI_May2026"),
    (date(2026, 6, 11), dtime( 9, 15), dtime(10, 30), "US_CPI_Jun2026"),
    (date(2026, 7, 14), dtime( 9, 15), dtime(10, 30), "US_CPI_Jul2026"),

    # ── US Non-Farm Payrolls ──────────────────────────────────────────────────
    # First Friday of each month, ~18:30 IST. Affects global risk appetite.
    (date(2026, 4,  3), dtime( 9, 15), dtime(10, 30), "US_NFP_Apr2026"),
    (date(2026, 5,  1), dtime( 9, 15), dtime(10, 30), "US_NFP_May2026"),
    (date(2026, 6,  5), dtime( 9, 15), dtime(10, 30), "US_NFP_Jun2026"),
    (date(2026, 7,  2), dtime( 9, 15), dtime(10, 30), "US_NFP_Jul2026"),

    # ── India GDP ─────────────────────────────────────────────────────────────
    # Released last day of the month after quarter end (~17:30 IST).
    (date(2026, 5, 29), dtime( 9, 15), dtime(10, 30), "India_GDP_Q4FY26"),

    # ── NSE/BSE Monthly Expiry (last Thursday of month) ───────────────────────
    # Monthly contracts expire — heavier gamma than weekly. Block from 13:30.
    (date(2026, 4, 30), dtime(13, 30), dtime(15, 10), "NSE_Monthly_Expiry_Apr2026"),
    (date(2026, 5, 28), dtime(13, 30), dtime(15, 10), "NSE_Monthly_Expiry_May2026"),
    (date(2026, 6, 25), dtime(13, 30), dtime(15, 10), "NSE_Monthly_Expiry_Jun2026"),
    (date(2026, 7, 30), dtime(13, 30), dtime(15, 10), "NSE_Monthly_Expiry_Jul2026"),

    # ── US PPI ────────────────────────────────────────────────────────────
    # 0_Apr2026"),
    # 0_May2026"),
    # 0_Jun2026"),

    # ── ECB Rate Decision ─────────────────────────────────────────────────
    # ECB/BOJ/PPI/RetailSales — minor BNF impact, don't block
    # (date(2026, 4, 17), dtime( 9, 15), dtime(11,  0), "ECB_Rate_Apr2026"),
    # 0_Jun2026"),
    # 0_Jul2026"),

    # ── BOJ (Bank of Japan) ───────────────────────────────────────────────
    # 0Apr2026"),
    # 0Jun2026"),

    # ── China PMI ─────────────────────────────────────────────────────────
    # China PMI — removed, doesn't affect BNF meaningfully
    # (date(2026, 4,  1), dtime( 9, 15), dtime(10,  0), "China_PMI_Apr2026"),
    # (date(2026, 5,  1), dtime( 9, 15), dtime(10,  0), "China_PMI_May2026"),

    # ── US Retail Sales ───────────────────────────────────────────────────
    # 0_Apr2026"),
    # 0_May2026"),

    # ── India IIP/WPI ─────────────────────────────────────────────────────
    # 0_WPI_Apr2026"),
    # 0_WPI_May2026"),

    # ── US ISM Manufacturing ──────────────────────────────────────────────
    # US ISM — removed, doesn't affect BNF meaningfully
    # (date(2026, 4,  1), dtime( 9, 15), dtime(10, 30), "US_ISM_Apr2026"),
    # (date(2026, 5,  1), dtime( 9, 15), dtime(10, 30), "US_ISM_May2026"),

    # ── Jackson Hole ──────────────────────────────────────────────────────
    (date(2026, 8, 28), dtime( 9, 15), dtime(12,  0), "JacksonHole_2026"),

    # ── India Budget 2027 ─────────────────────────────────────────────────
    (date(2027, 2,  1), dtime( 9, 15), dtime(15, 10), "India_Budget_2027"),
]


class EventCalendar:
    """
    Checks whether the current time falls inside a scheduled blackout window.

    Also handles weekly BNF expiry (every Wednesday after 14:00) which is
    NOT hardcoded above because it recurs every week.
    """

    def __init__(self):
        self._last_log_event: Optional[str] = None

    def check(self, now: Optional[datetime] = None) -> tuple[bool, str]:
        """
        DISABLED — hardcoded blackouts replaced with adaptive volatility detection.
        The bot now detects high-vol regimes from VIX/ATR/spread in real-time
        and reduces lot size automatically (via self_learner.get_lot_multiplier).
        Never blocks trading based on calendar.
        """
        return False, ""

    def next_event(self, now: Optional[datetime] = None) -> Optional[str]:
        """Returns label of the next upcoming event within 7 days, or None."""
        if now is None:
            now = datetime.now()
        today = now.date()
        upcoming = []
        for ev_date, ev_start, _, label in SCHEDULED_EVENTS:
            if ev_date >= today:
                days_away = (ev_date - today).days
                if days_away <= 7:
                    upcoming.append((days_away, label))
        if not upcoming:
            return None
        upcoming.sort()
        days, label = upcoming[0]
        return f"{label} in {days}d" if days > 0 else f"{label} TODAY"


# Module-level singleton
_calendar = EventCalendar()


def is_event_blackout() -> tuple[bool, str]:
    """Convenience function — call from anywhere."""
    return _calendar.check()


def next_event_warning() -> Optional[str]:
    return _calendar.next_event()
