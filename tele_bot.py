#!/usr/bin/env python3
"""
tele_bot.py — Async Telegram bot using HTTP API directly.
Commands: /status /debug /filters /trades /ml /lots /panic /help

Fix vs v1:
  - /trades reads from data/trades.json (now actually written by execution.py)
  - /lots shows lot sizer status + Kelly fraction
  - /debug shows warmup state when ticks are insufficient
"""

import asyncio
import json
import logging
import os
import time
import threading
import requests
from pathlib import Path
from typing import Optional, Callable

import config_hft  # noqa

logger = logging.getLogger("TELEBOT")

TOKEN   = os.environ.get("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")


def send_telegram(text: str) -> bool:
    if not TOKEN or not CHAT_ID:
        print("[TG] " + text[:120])
        return False
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{TOKEN}/sendMessage",
            json={"chat_id": CHAT_ID, "text": text, "parse_mode": "HTML"},
            timeout=10,
        )
        if r.status_code != 200:
            # Retry without HTML parse mode if Telegram rejects the markup
            logger.warning(f"TG send failed {r.status_code}: {r.text[:200]} — retrying plain")
            r2 = requests.post(
                f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                json={"chat_id": CHAT_ID, "text": text},
                timeout=10,
            )
            return r2.status_code == 200
        return True
    except Exception as e:
        logger.error(f"TG send error: {e}")
        return False


async def send_telegram_async(text: str) -> bool:
    return await asyncio.to_thread(send_telegram, text)


class CommandListener:
    def __init__(self, engine_ref=None, execution_ref=None, risk_ref=None,
                 ml_logger_ref=None, panic_callback=None, loop=None):
        self._engine    = engine_ref
        self._execution = execution_ref
        self._risk      = risk_ref
        self._ml        = ml_logger_ref
        self._panic_cb  = panic_callback
        self._loop      = loop
        self._offset    = self._load_offset()
        self._running   = False
        self._start_ts  = time.time()

    @staticmethod
    def _offset_file() -> Path:
        return Path("data/tg_offset.txt")

    def _load_offset(self) -> int:
        try:
            f = self._offset_file()
            if f.exists():
                return int(f.read_text().strip())
        except Exception:
            pass
        return 0

    def _save_offset(self, offset: int) -> None:
        try:
            self._offset_file().write_text(str(offset))
        except Exception:
            pass

    def start(self):
        self._running = True
        t = threading.Thread(target=self._poll_loop, daemon=True, name="tg-cmd")
        t.start()
        logger.info(f"Telegram command listener started (chat_id={CHAT_ID})")

    def stop(self):
        self._running = False

    def _poll_loop(self):
        while self._running:
            try:
                r = requests.get(
                    f"https://api.telegram.org/bot{TOKEN}/getUpdates",
                    params={"offset": self._offset, "timeout": 5},
                    timeout=12,
                )
                if r.status_code == 200:
                    for upd in r.json().get("result", []):
                        self._offset = upd["update_id"] + 1
                        self._save_offset(self._offset)
                        self._handle(upd)
            except Exception as e:
                logger.debug(f"Poll error: {e}")
            time.sleep(2)

    def _handle(self, upd: dict):
        msg  = upd.get("message", {})
        text = msg.get("text", "").strip()
        cid  = str(msg.get("chat", {}).get("id", ""))
        if cid != CHAT_ID or not text.startswith("/"):
            return
        cmd = text.split()[0].lower().lstrip("/").split("@")[0]
        logger.info(f"Command: /{cmd}")
        handlers = {
            "status":  self._status,
            "debug":   self._debug,
            "filters": self._filter_stats,
            "trades":  self._trades,
            "ml":      self._ml_status,
            "lots":    self._lots_status,
            "panic":   self._panic,
            "help":    self._help,
            "start":   self._help,
        }
        fn = handlers.get(cmd)
        if fn:
            try:
                fn()
            except Exception as e:
                import traceback
                send_telegram(f"Error in /{cmd}: {e}\n{traceback.format_exc()[-400:]}")
        else:
            send_telegram(f"Unknown: /{cmd}\nUse /help")

    def _help(self):
        send_telegram(
            "<b>🤖 BNF HFT Bot Commands</b>\n"
            "/status  — MTM, regime, VIX, position, brain state\n"
            "/debug   — live OBI/CVD/ATR/price + signal readiness\n"
            "/filters — what is blocking trades right now\n"
            "/trades  — today's closed trades + P&L\n"
            "/lots    — lot sizer + Kelly fraction\n"
            "/ml      — brain models, features, data collection\n"
            "/panic   — 🚨 emergency shutdown (closes all)\n"
            "\n7 models | 85 features | VIX-adaptive exits"
        )

    def _status(self):
        uptime = int(time.time() - self._start_ts)
        h, r   = divmod(uptime, 3600)
        m, s   = divmod(r, 60)
        fsm    = self._execution.state.name if self._execution else "?"
        regime = self._engine.regime.value  if self._engine    else "?"
        mtm    = f"₹{self._execution.mtm:+,.2f}" if self._execution else "₹0"
        cb     = self._risk.get_status()    if self._risk      else {}

        trade_info = "No open position"
        if self._execution and self._execution.current_trade:
            t = self._execution.current_trade
            if t.state.name == "FILLED":
                sig_dir = getattr(t, "signal_dir", t.direction)
                trade_info = (
                    f"{sig_dir} {t.symbol}\n"
                    f"Entry: ₹{t.fill_price:.1f} | SL: ₹{t.sl_price:.1f} "
                    f"| TP: ₹{t.target_price:.1f}"
                )

        # Futures OBI/price — shown when engine has a futures token wired
        fut_line = ""
        if self._engine and hasattr(self._engine, '_futures_token') and self._engine._futures_token:
            try:
                feed      = self._engine._feed
                fut_tok   = self._engine._futures_token
                fut_state = feed.get_state(fut_tok)
                if fut_state and fut_state.prices:
                    fut_px  = fut_state.latest_price()
                    fut_obi = feed.smoothed_obi(fut_tok)
                    fut_line = f"\nFut:    ₹{fut_px:.1f} | OBI: {fut_obi:+.3f}"
            except Exception:
                pass

        # VIX level + warning
        vix_val  = getattr(self._execution, '_vix', 0.0) if self._execution else 0.0
        vix_warn = " 🚫 TRADING BLOCKED" if vix_val >= 22.0 else (" ⚠️ elevated" if vix_val >= 16.0 else "")
        vix_line = f"VIX:    {vix_val:.1f}{vix_warn}" if vix_val > 0 else ""

        # Upcoming calendar event
        from event_calendar import next_event_warning
        ev_line = f"Event:  📅 {next_event_warning()}" if next_event_warning() else ""

        # Brain state
        try:
            from brain import get_brain
            br = get_brain()
            bm = []
            if br._xgb_model: bm.append("XGB")
            if br._lgb_model: bm.append("LGB")
            if getattr(br, '_cb_model', None): bm.append("CB")
            if getattr(br, '_rf_model', None): bm.append("RF")
            if br._lstm_bundle: bm.append("LSTM")
            if getattr(br, '_hmm_model', None): bm.append("HMM")
            brain_line = f"🧠 {'+'.join(bm)} | {len(br._features)} features"
        except Exception:
            brain_line = "🧠 Error loading"

        lines = [
            f"<b>STATUS</b> | {h}h {m}m {s}s",
            brain_line,
            f"FSM:    {fsm}",
            f"Regime: {regime}",
            f"MTM:    {mtm}",
            f"Trades: {cb.get('trade_count', 0)} | WR: {cb.get('recent_wr', 0)}%",
            f"Paused: {'YES' if cb.get('paused') else 'No'}",
            f"Position: {trade_info}",
        ]
        if vix_line: lines.append(vix_line)
        if ev_line:  lines.append(ev_line)
        if fut_line: lines.append(fut_line)
        send_telegram("\n".join(lines))

    def _debug(self):
        engine    = self._engine
        execution = self._execution
        if not engine:
            send_telegram("Engine not connected."); return
        try:
            feed      = engine._feed
            opt_token = engine._token
            # Use futures token for OBI/CVD when wired — that's the actual signal source
            sig_token = getattr(engine, '_futures_token', None) or opt_token
            opt_state = feed.get_state(opt_token)
            sig_state = feed.get_state(sig_token)
            # Fall back to options state if futures not ready
            if sig_state is None or len(sig_state.prices) < 2:
                sig_state = opt_state
                sig_token = opt_token

            if not opt_state or len(opt_state.prices) < 2:
                from core_engine import WARMUP_SECONDS, WARMUP_MIN_TICKS
                import time as _time
                elapsed = _time.monotonic() - engine._start_ts
                ticks   = len(opt_state.prices) if opt_state else 0
                send_telegram(
                    f"⏳ <b>Warming up</b>\n"
                    f"Elapsed: {elapsed:.0f}s / {WARMUP_SECONDS}s\n"
                    f"Ticks:   {ticks} / {WARMUP_MIN_TICKS}"
                )
                return

            opt_price = opt_state.latest_price()
            obi_raw   = sig_state.latest_obi()
            obi_s     = feed.smoothed_obi(sig_token)
            cvd_slp   = sig_state.cvd_slope(window=20)
            atr       = engine.atr
            vwap      = engine.vwap
            regime    = engine.regime.value
            opt_ticks = len(opt_state.prices)
            sig_ticks = len(sig_state.prices)
            fsm       = execution.state.name if execution else "?"

            obi_ok = abs(obi_s)   > engine._obi_thresh
            cvd_ok = abs(cvd_slp) > engine._cvd_thresh

            src_label = "FUT" if (getattr(engine, '_futures_token', None) and sig_token != opt_token) else "CE"
            lines = [
                f"<b>LIVE DEBUG</b> (signal src: {src_label})",
                f"Opt price:  ₹{opt_price:.1f}  ({opt_ticks} ticks)",
            ]
            if src_label == "FUT":
                lines.append(f"Fut price:  ₹{sig_state.latest_price():.1f}  ({sig_ticks} ticks)")
            # Tech score
            try:
                call_sc, put_sc, _ = engine._tech.call_put_score(obi_s, vwap)
            except Exception:
                call_sc = put_sc = 0

            vix_val  = getattr(execution, '_vix', 0.0) if execution else 0.0
            vix_warn = " 🚫 BLOCKED" if vix_val >= 22.0 else (" ⚠️" if vix_val >= 16.0 else "")

            # ORB state
            try:
                orb_formed, orb_h, orb_l = engine._tech.orb_state()
                if orb_formed:
                    orb_str = f"✅ formed H={orb_h:.0f} L={orb_l:.0f}"
                else:
                    orb_str = "⏳ not yet (before 9:45)"
            except Exception:
                orb_str = "?"

            # Gap info
            gap_pct = getattr(engine, '_gap_pct', 0.0)
            if gap_pct != 0.0:
                gap_bias = "SHORT bias" if gap_pct < 0 else "LONG bias"
                gap_str  = f"{gap_pct:+.2f}% ({gap_bias})"
            else:
                gap_str  = "computing..."

            lines += [
                f"OBI raw:    {obi_raw:.4f}",
                f"OBI smooth: {obi_s:.4f}  {'✅' if obi_ok else '❌ (need >' + str(engine._obi_thresh) + ')'}",
                f"CVD slope:  {cvd_slp:.3f}  {'✅' if cvd_ok else '❌ (need >' + str(engine._cvd_thresh) + ')'}",
                f"ATR:        {atr:.2f}",
                f"VWAP:       ₹{vwap:.1f}",
                f"VIX:        {vix_val:.1f}{vix_warn}",
                f"ORB:        {orb_str}",
                f"Gap:        {gap_str}",
                f"Regime:     {regime}",
                f"FSM:        {fsm}",
                "---",
            ]

            if obi_ok and cvd_ok:
                lines.append("⚡ RAW SIGNAL ACTIVE — check /filters for what's blocking")
            else:
                lines.append("No raw signal yet — waiting for OBI+CVD spike")

            send_telegram("\n".join(lines))
        except Exception as e:
            send_telegram(f"Debug error: {e}")

    def _filter_stats(self):
        engine = self._engine
        if not engine:
            send_telegram("Engine not connected."); return
        try:
            stats   = engine.filter_stats()
            passed  = stats.get("passed", 0)
            total_r = stats.get("total_rejected", 0)
            top     = stats.get("top_rejections", [])[:8]

            lines = [
                "<b>Filter Stats</b>",
                f"Passed: {passed} | Rejected: {total_r}",
                "---",
            ]
            if top:
                for reason, count in top:
                    lines.append(f"{count}x  {reason}")
            else:
                lines.append("No rejections yet — signals may not be reaching filters")
                lines.append("Use /debug to check raw OBI/CVD")

            # Variant stats
            try:
                vstats = engine._variant_mgr.get_stats()
                lines.append("---")
                lines.append(f"<b>Entry Variants</b> (active: {vstats['active_variant']})")
                for vname, vs in vstats["variants"].items():
                    dis = " [OFF]" if vs["disabled"] else ""
                    lines.append(
                        f"{vname}: {vs['trades']}t WR={vs['win_rate']}% "
                        f"avg={vs['avg_pnl']:+.0f}{dis}"
                    )
            except Exception:
                pass

            send_telegram("\n".join(lines))
        except Exception as e:
            send_telegram(f"Filter stats error: {e}")

    def _trades(self):
        """Read from data/trades.json — written by execution.py on every trade close."""
        f = Path("data/trades.json")
        if not f.exists():
            send_telegram("No trades file yet — no trades closed today."); return
        try:
            data   = json.loads(f.read_text())
            from datetime import datetime
            today  = str(datetime.now().date())
            trades = [t for t in data.get("trades", []) if t.get("date") == today]
            if not trades:
                send_telegram(f"No trades closed today ({today})"); return

            lines  = [f"<b>Trades {today}</b>"]
            total  = 0.0
            for t in trades[-15:]:
                icon  = "✅" if t.get("outcome") == "WIN" else "❌"
                pnl   = t.get("pnl", 0)
                total += pnl
                mode  = "📝" if t.get("paper") else "⚡"
                lines.append(
                    f"{icon}{mode} {t.get('time','?')[:5]} "
                    f"{t.get('direction','?')} {t.get('symbol','')[:20]}\n"
                    f"  ₹{t.get('entry',0):.0f}→₹{t.get('exit',0):.0f} "
                    f"PnL: ₹{pnl:+.0f} ({t.get('exit_reason','?')})"
                )

            wins   = sum(1 for t in trades if t.get("outcome") == "WIN")
            wr     = wins / len(trades) * 100 if trades else 0
            lines.append(f"\n<b>Total: ₹{total:+,.2f} | {len(trades)} trades | WR: {wr:.0f}%</b>")
            send_telegram("\n".join(lines))
        except Exception as e:
            send_telegram(f"Trades error: {e}")

    def _lots_status(self):
        if not self._execution:
            send_telegram("Execution not connected."); return
        s = self._execution.lot_sizer_status()
        lines = [
            "<b>Lot Sizer Status</b>",
            f"Current: {s['current_lots']} lot(s) (Tier {s['current_tier']}: {s['tier_label']})",
            f"Win streak: {s['consec_wins']} | Loss streak: {s['consec_losses']}",
            f"Daily PnL: ₹{s['daily_pnl']:+,.2f}",
            f"Trades: {s['trades_today']}",
            f"Kelly fraction: {s['kelly']:.3f}",
        ]
        send_telegram("\n".join(lines))

    def _ml_status(self):
        lines = []
        # Brain status
        try:
            from brain import get_brain
            b = get_brain()
            models = []
            if b._xgb_model: models.append("XGB")
            if b._lgb_model: models.append("LGB")
            if b._lstm_bundle: models.append("LSTM")
            lines.append(f"<b>🧠 Brain: {'+'.join(models) if models else 'OFF'}</b>")
            lines.append(f"Features: {len(b._features)} tabular" + (f" + {b._lstm_bundle['input_size']} LSTM" if b._lstm_bundle else ""))
            lines.append(f"Ensemble: {'YES' if b._is_ensemble else 'NO'}")
        except Exception as e:
            lines.append(f"Brain: error {e}")

        # ML logger
        if self._ml:
            s = self._ml.get_stats()
            lines.append(f"\n<b>📊 Trade Logger</b>")
            lines.append(f"Samples: {s['n']}")
            lines.append(f"Win Rate: {s['win_rate']}%")
            lines.append(f"Total PnL: ₹{s['total_pnl']:+,.2f}")
        else:
            lines.append("ML logger: not connected")

        # Tick recorder stats
        try:
            from pathlib import Path
            ticks = list(Path("data/ticks").glob("*.parquet"))
            candles = list(Path("data/candles").glob("*.parquet"))
            lines.append(f"\n<b>📝 Data Collection</b>")
            lines.append(f"Tick files: {len(ticks)}")
            lines.append(f"Candle files: {len(candles)}")
        except Exception:
            pass

        # Self-learner status
        try:
            from self_learner import get_learner
            lines.append(f"\n{get_learner().get_status()}")
        except Exception:
            pass

        send_telegram("\n".join(lines))

    def _panic(self):
        send_telegram("🚨 PANIC SHUTDOWN triggered — closing all positions")
        if self._panic_cb and self._loop:
            asyncio.run_coroutine_threadsafe(self._panic_cb(), self._loop)


class TelegramBot:
    def __init__(self, token, chat_id, engine_ref=None, execution_ref=None,
                 risk_ref=None, ml_logger_ref=None, panic_callback=None):
        self._token     = token
        self._chat_id   = chat_id
        self._engine    = engine_ref
        self._execution = execution_ref
        self._risk      = risk_ref
        self._ml        = ml_logger_ref
        self._panic_cb  = panic_callback
        self._listener  = None

    async def start(self):
        if not TOKEN or not CHAT_ID:
            logger.warning("Telegram token/chat_id missing"); return
        loop = asyncio.get_event_loop()
        self._listener = CommandListener(
            engine_ref     = self._engine,
            execution_ref  = self._execution,
            risk_ref       = self._risk,
            ml_logger_ref  = self._ml,
            panic_callback = self._panic_cb,
            loop           = loop,
        )
        self._listener.start()
        await send_telegram_async(
            "<b>🤖 BNF HFT Bot Online</b>\n"
            "7 models | 85 features | HC WR 85%\n"
            "Commands: /status /debug /filters /trades /lots /ml /panic"
        )
        logger.info("Telegram bot started")

    async def stop(self):
        if self._listener:
            self._listener.stop()

    async def send(self, text: str) -> bool:
        return await send_telegram_async(text)

    def send_sync(self, text: str):
        threading.Thread(target=send_telegram, args=(text,), daemon=True).start()
