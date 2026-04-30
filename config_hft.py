#!/usr/bin/env python3
"""
config_hft.py — Loads ALL credentials from .env file.
NEVER hardcode credentials in this file.
Run:  cp .env.template .env   then fill in your values.
"""

import os
from pathlib import Path

# ── Load .env ─────────────────────────────────────────────────────────────────
_env_path = Path(__file__).parent / ".env"
if not _env_path.exists():
    raise RuntimeError(
        "\n\n  .env file not found!\n"
        "  Run:  cp .env.template .env\n"
        "  Then fill in your real credentials.\n"
    )

try:
    from dotenv import load_dotenv
    load_dotenv(_env_path, override=False)
except ImportError:
    # Manual parse if python-dotenv not installed
    for _line in _env_path.read_text().splitlines():
        _line = _line.strip()
        if not _line or _line.startswith("#") or "=" not in _line:
            continue
        _k, _, _v = _line.partition("=")
        _k = _k.strip()
        _v = _v.strip().strip('"').strip("'")
        if _k and not os.environ.get(_k):
            os.environ[_k] = _v

# ── Validate required keys (Telegram is optional — bot runs without it) ────────
_REQUIRED = [
    "KITE_API_KEY",
    "KITE_API_SECRET",
    "ZERODHA_USER_ID",
    "ZERODHA_PASSWORD",
    "ZERODHA_TOTP_KEY",
]

_OPTIONAL = [
    "TELEGRAM_BOT_TOKEN",   # bot runs without Telegram — alerts disabled
    "TELEGRAM_CHAT_ID",
]

_missing = [k for k in _REQUIRED if not os.environ.get(k)]
if _missing:
    raise RuntimeError(
        f"\n\nMissing required environment variables: {_missing}\n"
        f"Add them to your .env file.\n"
    )

# ── Read-only convenience aliases ─────────────────────────────────────────────
KITE_API_KEY       = os.environ["KITE_API_KEY"]
KITE_API_SECRET    = os.environ["KITE_API_SECRET"]
ZERODHA_USER_ID    = os.environ["ZERODHA_USER_ID"]
ZERODHA_PASSWORD   = os.environ["ZERODHA_PASSWORD"]
ZERODHA_TOTP_KEY   = os.environ["ZERODHA_TOTP_KEY"]
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID   = os.environ.get("TELEGRAM_CHAT_ID", "")
