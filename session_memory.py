#!/usr/bin/env python3
"""
session_memory.py — Persistent session state across restarts.

Loads the most recent session file on startup. Logs a structured confirmation
so the operator can verify prior context was loaded before trusting live signals.

Fail-fast: if the file exists but is corrupted/unreadable → abort startup.
If no file exists (genuinely first session) → warn and continue with cold start.

Session files live in: data/session_memory/YYYY-MM-DD.json
Written by: build_session_memory() called at EOD shutdown.
"""

import json
import logging
import time
from datetime import date, timedelta
from pathlib import Path

logger = logging.getLogger("SESSION_MEM")

SESSION_DIR = Path("data/session_memory")


def load_latest() -> dict | None:
    """
    Load the most recent session file (last 7 days).
    Returns the parsed dict, or None if no file found (cold start).
    Raises RuntimeError if a file exists but cannot be parsed (fail-fast).
    """
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    today = date.today()

    for delta in range(7):
        d    = today - timedelta(days=delta)
        path = SESSION_DIR / f"{d}.json"
        if path.exists():
            try:
                with open(path) as f:
                    data = json.load(f)
                # Basic integrity check
                required = {"date", "thresholds_active", "trades", "carry_forward"}
                missing = required - data.keys()
                if missing:
                    raise ValueError(f"Session file missing keys: {missing}")
                return data
            except Exception as e:
                raise RuntimeError(
                    f"SESSION MEMORY FILE CORRUPTED: {path} — {e}\n"
                    f"Fix or delete it before starting. Do not silently continue."
                ) from e

    return None   # No file found — genuine cold start


def log_session_context(data: dict) -> None:
    """
    Emit the structured log line the operator monitors for readiness confirmation.
    Format: SESSION MEMORY LOADED: YYYY-MM-DD | trades=N | rejected=N | pnl=₹N | carry=[items]
    """
    session_date   = data.get("date", "?")
    trades         = len(data.get("trades", []))
    rejected_total = data.get("rejected_signals_summary", {}).get("total_rejected", "?")
    pnl            = data.get("daily_pnl", 0)
    carry          = data.get("carry_forward", {})
    warnings       = list(carry.get("thresholds_to_watch", {}).keys())

    logger.info(
        f"SESSION MEMORY LOADED: {session_date} | "
        f"trades={trades} | rejected={rejected_total} | pnl=₹{pnl:+.0f} | "
        f"watch={warnings}"
    )

    # Log winning pattern for operator awareness
    for trade in data.get("trades", []):
        if trade.get("exit_type") == "TP":
            wp = trade.get("winning_pattern", {})
            logger.info(
                f"PRIOR WIN PATTERN: {trade.get('direction','?')} @ {trade.get('entry_time','?')} "
                f"vel={trade.get('signal_conditions', {}).get('net_60tick_velocity', '?')}pts "
                f"drop_hi={trade.get('signal_conditions', {}).get('drop_from_session_high', '?')}pts "
                f"regime={trade.get('signal_conditions', {}).get('regime', '?')} "
                f"pnl=₹{trade.get('pnl', 0):+.0f}"
            )

    # Log known weakness
    weakness = carry.get("known_weakness", "")
    if weakness:
        logger.warning(f"KNOWN WEAKNESS: {weakness}")


def build_and_save(
    trades: list,
    rejected_summary: dict,
    daily_pnl: float,
    bnf_open: float,
    bnf_high: float,
    bnf_low: float,
    bnf_close: float,
    regime_sequence: list,
    vix: float,
    notes: str = "",
) -> Path:
    """
    Called at EOD shutdown to persist today's session.
    Returns the path written.
    """
    from signal_filters import (
        MOMENTUM_VELOCITY_CHOP, MOMENTUM_VELOCITY_TREND, MOMENTUM_WINDOW,
        EXHAUSTION_THRESHOLD_PTS, EXHAUSTION_THRESHOLD_TREND,
        POST_TRADE_COOLDOWN_S, POST_LOSS_COOLDOWN_S,
    )
    from execution import ExecutionEngine
    from core_engine import TickMomentumDetector, WARMUP_MIN_TICKS

    today = date.today()
    path  = SESSION_DIR / f"{today}.json"

    payload = {
        "date": str(today),
        "session_range": {"written_at": time.strftime("%H:%M:%S")},
        "bnf_open": bnf_open,
        "bnf_session_high": bnf_high,
        "bnf_session_low": bnf_low,
        "bnf_close": bnf_close,
        "vix": vix,
        "regime_sequence": regime_sequence,
        "thresholds_active": {
            "MOMENTUM_VELOCITY_CHOP":    MOMENTUM_VELOCITY_CHOP,
            "MOMENTUM_VELOCITY_TREND":   MOMENTUM_VELOCITY_TREND,
            "MOMENTUM_WINDOW_TICKS":     MOMENTUM_WINDOW,
            "EXHAUSTION_CHOP_PTS":       EXHAUSTION_THRESHOLD_PTS,
            "EXHAUSTION_TREND_PTS":      EXHAUSTION_THRESHOLD_TREND,
            "WARMUP_MIN_TICKS":          WARMUP_MIN_TICKS,
            "SL_PCT":                    ExecutionEngine.SL_PCT,
            "TP_PCT":                    ExecutionEngine.TP_PCT,
            "LIQUID_WINDOW_END":         "14:40:00",
        },
        "trades":                trades,
        "rejected_signals_summary": rejected_summary,
        "daily_pnl":             daily_pnl,
        "trades_taken":          len(trades),
        "trades_won":            sum(1 for t in trades if t.get("exit_type") == "TP"),
        "win_rate":              (sum(1 for t in trades if t.get("exit_type") == "TP") / len(trades)) if trades else 0,
        "session_notes":         notes,
        "carry_forward": {
            "filters_validated": ["momentum_quality", "exhaustion", "deceleration"],
            "known_weakness":    "Continuation-biased. V-recovery after gap-down can SL first SHORT of session.",
            "thresholds_to_watch": {
                "20pt_velocity_CHOP": "May be too strict if VIX>30 or slow tick day",
                "150pt_exhaustion_SHORT": "Not heavily validated — monitor first 5 trades",
            },
        },
    }

    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info(f"SESSION MEMORY SAVED: {path}")
    return path
