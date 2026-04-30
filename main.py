#!/usr/bin/env python3
"""
main.py — CLI entry point for BNF HFT Scalping Bot.

Usage:
  python main.py --mode paper
  python main.py --mode live
  python main.py --mode backtest

Fixes vs v1:
  - Token freshness checked at startup (auto re-login if stale)
  - Both CE and PE ATM options loaded at startup
  - CE token used as OBI/CVD signal source
  - Execution engine selects CE for LONG signals, PE for SHORT signals
  - ML logger wired to execution engine properly (on_trade_opened called)
  - Feed subscribes to both CE and PE tokens
"""

import argparse
import asyncio
import json
import logging
import logging.handlers
import os
import signal
import sys
import time
from datetime import date, datetime, time as dtime, timezone
from pathlib import Path
from typing import Optional

import config_hft  # noqa — side effect: loads .env → os.environ

from kiteconnect import KiteConnect

# ─────────────────────────────────────────────────────────────────────────────
# STRUCTURED JSON LOGGING
# ─────────────────────────────────────────────────────────────────────────────

class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        obj = {
            "ts":     datetime.now(timezone.utc).isoformat(),
            "level":  record.levelname,
            "logger": record.name,
            "msg":    record.getMessage(),
        }
        if record.exc_info:
            obj["exc"] = self.formatException(record.exc_info)
        return json.dumps(obj)


def setup_logging(log_level: str = "INFO") -> None:
    Path("logs").mkdir(exist_ok=True)
    Path("data").mkdir(exist_ok=True)

    root = logging.getLogger()
    root.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(asctime)s | %(name)-10s | %(message)s"))
    root.addHandler(ch)

    fh = logging.handlers.RotatingFileHandler(
        "logs/bnf_hft.jsonl", maxBytes=50 * 1024 * 1024, backupCount=5
    )
    fh.setFormatter(JsonFormatter())
    root.addHandler(fh)


logger = logging.getLogger("MAIN")

# ─────────────────────────────────────────────────────────────────────────────
# SESSION SCHEDULE (IST)
# ─────────────────────────────────────────────────────────────────────────────

SESSION_START = dtime(9, 15)
ENTRY_START   = dtime(9, 16)
ENTRY_STOP    = dtime(14, 45)
HARD_EXIT     = dtime(15, 10)
SESSION_END   = dtime(15, 30)

# ─────────────────────────────────────────────────────────────────────────────
# NSE HOLIDAY CALENDAR
# Source: NSE official circular (updated annually).
# Includes all trading holidays where the exchange is fully closed.
# ─────────────────────────────────────────────────────────────────────────────

NSE_HOLIDAYS: frozenset = frozenset({
    # 2025
    date(2025, 2, 26),   # Mahashivratri
    date(2025, 3, 14),   # Holi
    date(2025, 3, 31),   # Id-Ul-Fitr (Ramzan Eid)
    date(2025, 4, 10),   # Shri Ram Navami
    date(2025, 4, 14),   # Dr. Baba Saheb Ambedkar Jayanti
    date(2025, 4, 18),   # Good Friday
    date(2025, 5,  1),   # Maharashtra Day
    date(2025, 8, 15),   # Independence Day
    date(2025, 8, 27),   # Ganesh Chaturthi
    date(2025, 10,  2),  # Gandhi Jayanti / Mahatma Gandhi Jayanti
    date(2025, 10, 21),  # Diwali Laxmi Pujan
    date(2025, 10, 22),  # Diwali Balipratipada
    date(2025, 11,  5),  # Guru Nanak Jayanti
    date(2025, 12, 25),  # Christmas
    # 2026  (expand as NSE publishes the circular)
    date(2026, 1, 26),   # Republic Day
    date(2026, 3, 20),   # Holi
    date(2026, 3, 26),   # Shri Ram Navami
    date(2026, 4,  3),   # Good Friday
    date(2026, 4, 14),   # Dr. Baba Saheb Ambedkar Jayanti
    date(2026, 5,  1),   # Maharashtra Day
    date(2026, 8, 15),   # Independence Day
    date(2026, 10,  2),  # Gandhi Jayanti
    date(2026, 12, 25),  # Christmas
})


def within_entry_window() -> bool:
    from datetime import timezone, timedelta
    IST = timezone(timedelta(hours=5, minutes=30))
    now = datetime.now(IST).time()
    return ENTRY_START <= now < ENTRY_STOP


def is_trading_day() -> bool:
    today = date.today()
    if today.weekday() >= 5:          # Saturday / Sunday
        return False
    if today in NSE_HOLIDAYS:         # NSE exchange holiday
        return False
    return True


# ─────────────────────────────────────────────────────────────────────────────
# ARGUMENT PARSER
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BNF HFT Scalping Bot — Bank Nifty Options",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode",          choices=["live", "paper", "backtest"],
                        default="paper")
    parser.add_argument("--lot-size",      type=int,   default=30)
    parser.add_argument("--lots",          type=int,   default=1)
    parser.add_argument("--obi-threshold", type=float, default=0.10)
    parser.add_argument("--cvd-slope",     type=float, default=2.0)
    parser.add_argument("--max-daily-loss",type=float, default=-5000.0)
    parser.add_argument("--log-level",     choices=["DEBUG","INFO","WARNING","ERROR"],
                        default="INFO")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# INSTRUMENT SELECTOR — loads ATM CE and PE
# ─────────────────────────────────────────────────────────────────────────────

def get_bnf_atm_option(kite: KiteConnect, option_type: str) -> dict | None:
    """
    Returns {symbol, token, strike, expiry, premium, lot_size, spot}
    for the best scalping-grade BNF weekly option.

    Scalper logic:
      - CE: pick slightly OTM (1 strike above spot) — high gamma, ₹200-600 premium
      - PE: pick slightly OTM (1 strike below spot) — high gamma, ₹200-600 premium
      - Both sides get similar premium range so SL/trail work symmetrically
      - If best OTM premium is outside ₹100-800, walk strikes until we find one
    """
    import pandas as pd
    from datetime import date

    PREMIUM_MIN = 50.0    # below this: too cheap, spread kills you
    PREMIUM_MAX = 2500.0  # monthly options run higher, allow it
    PREMIUM_IDEAL = 400.0 # sweet spot for BNF scalping
    STALE_THRESHOLD = 30.0  # premium below this for near-ATM = stale pre-market quote

    try:
        instruments = kite.instruments("NFO")
        df          = pd.DataFrame(instruments)

        bnf = df[
            (df["name"] == "BANKNIFTY") &
            (df["instrument_type"] == option_type)
        ].copy()

        if bnf.empty:
            logger.error(f"No BANKNIFTY {option_type} options found")
            return None

        bnf["expiry_date"] = pd.to_datetime(bnf["expiry"]).dt.date
        today = date.today()

        upcoming = (
            bnf[bnf["expiry_date"] >= today]["expiry_date"]
            .drop_duplicates().sort_values().tolist()
        )
        if not upcoming:
            return None

        # Prefer Wednesday weekly; fall back to nearest
        wednesdays = [e for e in upcoming if e.weekday() == 2]
        expiry     = wednesdays[0] if wednesdays else upcoming[0]

        # Live spot
        q    = kite.quote(["NSE:NIFTY BANK"])
        spot = q["NSE:NIFTY BANK"]["last_price"]

        chain = bnf[bnf["expiry_date"] == expiry].copy()
        chain = chain.sort_values("strike").reset_index(drop=True)

        # ── Scalper strike selection ──────────────────────────────────────
        # CE: start 1 strike OTM (above spot), walk further OTM until premium fits
        # PE: start 1 strike OTM (below spot), walk further OTM until premium fits
        atm_strike = round(spot / 100) * 100

        if option_type == "CE":
            # Slightly OTM CE: strikes above spot, sorted nearest first
            candidates = chain[chain["strike"] >= atm_strike].sort_values("strike")
        else:
            # Slightly OTM PE: strikes below spot, sorted nearest first
            candidates = chain[chain["strike"] <= atm_strike].sort_values("strike", ascending=False)

        if candidates.empty:
            logger.error(f"No {option_type} candidates near spot {spot}")
            return None

        # Try up to 5 strikes to find ideal premium range
        best_row = None
        best_premium = 0.0
        best_diff = float("inf")

        # Batch quote up to 5 candidates
        top5 = candidates.head(5)
        symbols_to_quote = [f"NFO:{row['tradingsymbol']}" for _, row in top5.iterrows()]
        quotes = kite.quote(symbols_to_quote)

        for _, row in top5.iterrows():
            sym = row["tradingsymbol"]
            key = f"NFO:{sym}"
            if key not in quotes:
                continue
            prem = float(quotes[key]["last_price"])
            if prem <= 0:
                continue

            # Skip stale pre-market quotes (near-ATM option with ₹15 premium = not real)
            strike_dist = abs(row["strike"] - spot)
            if prem < STALE_THRESHOLD and strike_dist < 500:
                logger.warning(
                    f"Skipping {sym}: premium ₹{prem:.1f} looks stale "
                    f"(strike {strike_dist:.0f}pts from spot)"
                )
                continue

            # Pick the strike with premium closest to ideal, within bounds
            diff = abs(prem - PREMIUM_IDEAL)
            if PREMIUM_MIN <= prem <= PREMIUM_MAX and diff < best_diff:
                best_diff = diff
                best_row = row
                best_premium = prem

        # Fallback: if nothing in ideal range (stale market), take nearest with any valid premium
        if best_row is None:
            for _, row in top5.iterrows():
                sym = row["tradingsymbol"]
                key = f"NFO:{sym}"
                if key in quotes:
                    prem = float(quotes[key]["last_price"])
                    if prem > STALE_THRESHOLD:
                        best_row = row
                        best_premium = prem
                        break

        # Last resort: just take nearest, even if stale — market will update it
        if best_row is None:
            for _, row in top5.iterrows():
                sym = row["tradingsymbol"]
                key = f"NFO:{sym}"
                if key in quotes and float(quotes[key]["last_price"]) > 0:
                    best_row = row
                    best_premium = float(quotes[key]["last_price"])
                    logger.warning(f"Using {sym} with stale premium ₹{best_premium:.1f} — will update on first tick")
                    break

        if best_row is None:
            logger.error(f"No valid {option_type} option found near spot {spot}")
            return None

        row    = best_row
        symbol = row["tradingsymbol"]
        token  = int(row["instrument_token"])
        strike = float(row["strike"])

        lot_sz = int(row.get("lot_size", 30))
        if lot_sz <= 0:
            lot_sz = 30

        otm_pts = abs(strike - spot)
        logger.info(
            f"ATM {option_type}: {symbol} | strike={strike:.0f} | "
            f"OTM={otm_pts:.0f}pts | expiry={expiry} | "
            f"premium=₹{best_premium:.1f} | token={token} | lot={lot_sz}"
        )
        return {
            "symbol":   symbol,
            "token":    token,
            "strike":   strike,
            "expiry":   expiry,
            "premium":  float(best_premium),
            "lot_size": lot_sz,
            "spot":     spot,
        }
    except Exception as e:
        logger.error(f"get_bnf_atm_option({option_type}): {e}")
        return None


def get_bnf_futures(kite: KiteConnect) -> dict | None:
    """
    Returns {symbol, token, expiry, price} for the BNF front-month futures contract.
    Front-month = nearest expiry that hasn't expired yet.
    Futures are 15-20× more liquid than ATM options and are the real price-discovery venue.
    """
    import pandas as pd
    from datetime import date

    try:
        instruments = kite.instruments("NFO")
        df          = pd.DataFrame(instruments)

        fut = df[
            (df["name"] == "BANKNIFTY") &
            (df["instrument_type"] == "FUT")
        ].copy()

        if fut.empty:
            logger.error("No BANKNIFTY futures found")
            return None

        fut["expiry_date"] = pd.to_datetime(fut["expiry"]).dt.date
        today    = date.today()
        upcoming = fut[fut["expiry_date"] >= today].sort_values("expiry_date")

        if upcoming.empty:
            logger.error("No unexpired BANKNIFTY futures")
            return None

        row    = upcoming.iloc[0]
        symbol = row["tradingsymbol"]
        token  = int(row["instrument_token"])
        expiry = row["expiry_date"]

        q     = kite.quote([f"NFO:{symbol}"])
        price = float(q[f"NFO:{symbol}"]["last_price"])

        logger.info(
            f"BNF Futures: {symbol} | expiry={expiry} | "
            f"price=₹{price:.1f} | token={token}"
        )
        return {"symbol": symbol, "token": token, "expiry": expiry, "price": price}

    except Exception as e:
        logger.error(f"get_bnf_futures: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────

class BotOrchestrator:

    def __init__(self, args: argparse.Namespace, kite: KiteConnect) -> None:
        self._args     = args
        self._kite     = kite
        self._loop     = asyncio.get_event_loop()
        self._shutdown = asyncio.Event()

        self._feed:      Optional[object] = None
        self._engine:    Optional[object] = None
        self._mean_rev:  Optional[object] = None
        self._execution: Optional[object] = None
        self._risk:      Optional[object] = None
        self._ml_logger: Optional[object] = None
        self._tele_bot:  Optional[object] = None
        self._panic:     Optional[object] = None
        self._brain:     Optional[object] = None
        self._retrain:   Optional[object] = None
        self._recorder:  Optional[object] = None

        self._ce_instr:  Optional[dict] = None
        self._pe_instr:  Optional[dict] = None
        self._fut_instr: Optional[dict] = None
        self._paper = args.mode != "live"

    async def setup(self) -> bool:
        from zerodha_feed    import ZerodhaFeed
        from core_engine     import CoreEngine
        from execution       import ExecutionEngine, RiskEngine, PanicShutdown
        from ml_logger       import MLLogger
        from tele_bot        import TelegramBot
        from mean_reversion  import MeanReversionEngine
        from brain           import get_brain, RetrainingScheduler
        from tick_recorder   import TickRecorder

        logger.info(f"Setting up BNF HFT bot | mode={self._args.mode}")

        # ── Load CE, PE ATM options and BNF front-month futures ───────────────
        self._ce_instr, self._pe_instr, self._fut_instr = await asyncio.gather(
            asyncio.to_thread(get_bnf_atm_option, self._kite, "CE"),
            asyncio.to_thread(get_bnf_atm_option, self._kite, "PE"),
            asyncio.to_thread(get_bnf_futures,    self._kite),
        )

        if not self._ce_instr or not self._pe_instr:
            logger.error("Failed to find ATM CE or PE option")
            return False

        ce_token  = self._ce_instr["token"]
        pe_token  = self._pe_instr["token"]
        fut_token = self._fut_instr["token"] if self._fut_instr else None

        # Subscribe CE + PE + futures (futures is primary OBI/CVD signal source)
        tokens = [ce_token, pe_token]
        if fut_token:
            tokens.append(fut_token)
            logger.info(f"Futures feed: {self._fut_instr['symbol']} token={fut_token}")
        else:
            logger.warning("Futures instrument not found — falling back to CE options OBI/CVD")

        # CE options token is used for premium/spread/price_series in filters
        signal_token = ce_token

        # ── Tick queue ────────────────────────────────────────────────────────
        tick_queue = asyncio.Queue(maxsize=10_000)

        # ── Feed ──────────────────────────────────────────────────────────────
        api_key      = os.environ["KITE_API_KEY"]
        access_token = Path("access_token.txt").read_text().strip()

        self._feed = ZerodhaFeed(
            api_key      = api_key,
            access_token = access_token,
            tokens       = tokens,   # subscribe both CE and PE
            tick_queue   = tick_queue,
            loop         = self._loop,
        )

        # ── Tick recorder — stores every tick + builds 1-min candles ────────
        self._recorder = TickRecorder(loop=self._loop, feed=self._feed)
        for tok in tokens:
            self._feed.register_tick_listener(tok, self._recorder.on_tick)
        logger.info(f"Tick recorder registered for {len(tokens)} tokens")

        # ── Market awareness — Greeks, depth, correlation, session ────────
        from market_awareness import get_greeks, get_depth, get_correlation, SessionPatterns

        # Wire Greeks + depth analyzer to CE option ticks
        def _awareness_tick(tick):
            # Greeks: track option premium vs futures
            if tick.instrument_token == ce_token:
                fut_state = self._feed.get_state(fut_token) if fut_token else None
                fut_price = fut_state.latest_price() if fut_state and fut_state.prices else 0
                if fut_price > 0:
                    get_greeks().update(tick.last_price, fut_price)
            # Depth analysis on every tick
            get_depth().update_from_tick(tick)

        for tok in tokens:
            self._feed.register_tick_listener(tok, _awareness_tick)

        # Correlation: fetch Nifty50 price periodically (in VIX refresh loop)
        logger.info("Market awareness wired: Greeks + Depth + Correlation + Session")

        # ── Panic shutdown ────────────────────────────────────────────────────
        self._panic = PanicShutdown(kite=self._kite, loop=self._loop)

        async def _panic_cb():
            if self._tele_bot:
                await self._tele_bot.send("🚨 <b>PANIC SHUTDOWN</b> triggered")
            await self._panic.execute()
            self._shutdown.set()

        # ── Risk engine ───────────────────────────────────────────────────────
        self._risk = RiskEngine(
            max_daily_drawdown = self._args.max_daily_loss,
            panic_callback     = _panic_cb,
        )

        # ── Execution engine ──────────────────────────────────────────────────
        self._execution = ExecutionEngine(
            kite           = self._kite,
            risk           = self._risk,
            ce_instrument  = self._ce_instr,
            pe_instrument  = self._pe_instr,
            exchange       = "NFO",
            lots           = self._args.lots,
            paper          = self._paper,
            panic_callback = _panic_cb,
        )

        # Wire feed states for CE, PE (and futures for diagnostics)
        self._execution.set_feed_state(ce_token, self._feed.get_state(ce_token))
        self._execution.set_feed_state(pe_token, self._feed.get_state(pe_token))
        if fut_token:
            self._execution.set_feed_state(fut_token, self._feed.get_state(fut_token))

        # ── ML Logger ─────────────────────────────────────────────────────────
        # Use CE feed state as primary (OBI/CVD logged from CE)
        self._ml_logger = MLLogger(feed_state=self._feed.get_state(signal_token))
        self._execution.set_ml_logger(self._ml_logger)

        async def _on_trade_closed(trade):
            await self._ml_logger.log_feature_snapshot(trade)

        self._execution.set_trade_closed_callback(_on_trade_closed)

        # ── ML Brain ──────────────────────────────────────────────────────────
        self._brain    = get_brain()
        self._retrain  = RetrainingScheduler(self._brain)

        # Signal callback — gated by trading window + event calendar + brain confidence
        async def _signal_cb_async(ctx):
            if not within_entry_window():
                logger.debug("Signal outside entry window — skipped")
                return

            from event_calendar import is_event_blackout
            blocked, cal_reason = is_event_blackout()
            if blocked:
                logger.info(f"📅 Calendar blocked signal: {cal_reason}")
                return

            sig_dir   = ctx.signal.value   # "LONG" or "SHORT"
            sig_state = self._feed.get_state(fut_token or ce_token)
            opt_state = self._feed.get_state(ce_token)
            regime    = self._engine._regime.value if self._engine else "CHOP"

            # Self-learner gate — blocks based on learned patterns
            from self_learner import get_learner
            from datetime import timezone as _tz, timedelta as _td
            _now_ist = datetime.now(_tz(_td(hours=5, minutes=30)))
            _vix = self._execution._vix if self._execution else 15.0

            # Brain ensemble gating — scores signal, blocks low-confidence
            allow, conf = self._brain.should_trade(sig_dir, sig_state, opt_state, regime)
            if not allow:
                logger.info(f"🧠 Brain blocked {sig_dir} | conf={conf:.2f} [{regime}]")
                return

            # Session quality gate — avoid lunch chop
            from market_awareness import SessionPatterns
            sq, phase = SessionPatterns.should_trade_now()
            if sq < 0.35:
                logger.debug(f"Session quality {sq:.1f} ({phase}) — skipped")
                return

            # Self-learner gate — stats-based blocking
            learner = get_learner()
            learner_ok, learner_reason = learner.should_trade(
                direction=sig_dir, regime=regime, vix=_vix,
                hour=_now_ist.hour, confidence=conf,
            )
            if not learner_ok:
                logger.info(f"📚 Learner blocked: {learner_reason}")
                return

            # RL agent — OBSERVES every signal, only BLOCKS after 50 live trades
            try:
                from rl_learner import get_rl_learner
                rl = get_rl_learner()
                if rl.is_loaded() and len(learner._trade_log) >= 200:  # RL needs 200+ live trades to be reliable
                    rl_ok, rl_conf = rl.should_trade({
                        "brain_confidence": conf, "direction": sig_dir, "regime": regime,
                        "vix": _vix, "hour": _now_ist.hour,
                        "tech_score": getattr(ctx, "tech_score", 50),
                        "obi": sig_state.latest_obi() if sig_state else 0,
                        "cvd_slope": sig_state.cvd_slope(10) if sig_state else 0,
                        "atr_pct": ctx.atr / ctx.price * 100 if ctx.price > 0 else 0,
                        "vol_20": sig_state.price_volatility(20) if sig_state else 0,
                        "recent_wr": 0.5, "recent_pnl": learner._state.get("total_pnl", 0),
                        "streak": learner._state.get("streak", {}).get("current", 0),
                    })
                    if not rl_ok:
                        logger.info(f"🤖 RL blocked {sig_dir} | conf={rl_conf:.2f}")
                        return
            except Exception:
                pass

            # Pass brain confidence to execution for lot sizing
            if not hasattr(ctx, 'filter_context') or ctx.filter_context is None:
                ctx.filter_context = {}
            ctx.filter_context["brain_confidence"] = conf

            await self._execution.on_signal(ctx)

        def _signal_cb_sync(ctx):
            asyncio.create_task(_signal_cb_async(ctx))

        self._engine = CoreEngine(
            feed             = self._feed,
            instrument_token = signal_token,
            signal_callback  = _signal_cb_sync,
            obi_threshold    = self._args.obi_threshold,
            cvd_slope_thresh = self._args.cvd_slope,
            futures_token    = fut_token,
            pe_token         = pe_token,
        )

        # ── Mean Reversion Engine ─────────────────────────────────────────────
        self._mean_rev = MeanReversionEngine(
            feed             = self._feed,
            ce_token         = ce_token,
            pe_token         = pe_token,
            futures_token    = fut_token,
            signal_callback  = _signal_cb_sync,   # same brain-gated callback
            vwap_ref         = self._engine._vwap,
            regime_ref       = self._engine,
        )

        self._execution.set_engine_callback(self._engine.notify_trade_closed)
        if self._mean_rev:
            self._execution.set_mean_rev_callback(self._mean_rev.notify_trade_closed)
        self._execution._variant_reporter = self._engine._variant_mgr.record_outcome

        # ── ORB: seed from Kite history if bot started after 9:45 IST ────────
        if self._engine and self._fut_instr:
            try:
                await asyncio.to_thread(
                    self._engine._tech.seed_orb_from_history,
                    self._kite,
                    self._fut_instr["token"],
                )
            except Exception as e:
                logger.warning(f"ORB seed: {e}")

        # ── India VIX: fetch live and seed execution + signal filter engines ──
        try:
            vix = await asyncio.to_thread(self._fetch_india_vix)
            if vix > 0:
                self._execution.set_vix(vix)
                if self._engine:
                    self._engine.set_vix(vix)
        except Exception as e:
            logger.warning(f"VIX fetch failed: {e} — using default 14.0")

        # ── Telegram bot ──────────────────────────────────────────────────────
        tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
        tg_chat  = os.environ.get("TELEGRAM_CHAT_ID", "")

        if tg_token and tg_chat:
            self._tele_bot = TelegramBot(
                token         = tg_token,
                chat_id       = tg_chat,
                engine_ref    = self._engine,
                execution_ref = self._execution,
                risk_ref      = self._risk,
                ml_logger_ref = self._ml_logger,
                panic_callback = _panic_cb,
            )
        else:
            logger.warning("Telegram credentials missing — bot disabled")

        # Adaptive premium cap: 3× max entry premium
        import signal_filters as _sf
        max_entry_prem = max(self._ce_instr["premium"], self._pe_instr["premium"])
        _sf.BNF_MAX_PREMIUM = max(5000.0, max_entry_prem * 3)
        logger.info(f"Premium cap set to ₹{_sf.BNF_MAX_PREMIUM:.0f} (3× ₹{max_entry_prem:.0f})")

        logger.info(
            f"Setup complete | CE: {self._ce_instr['symbol']} | "
            f"PE: {self._pe_instr['symbol']}"
        )
        return True

    async def run(self) -> None:
        if not await self.setup():
            logger.critical("Setup failed — exiting")
            return

        self._feed.start()
        await asyncio.sleep(2.0)   # let WebSocket connect

        if self._tele_bot:
            await self._tele_bot.start()

        await self._ml_logger.start()
        if self._recorder:
            await self._recorder.start()

        mode_str = "PAPER 📝" if self._paper else "LIVE ⚡"
        logger.info(
            f"BNF HFT Bot running | {mode_str} | "
            f"CE: {self._ce_instr['symbol']} | PE: {self._pe_instr['symbol']} | "
            f"session {SESSION_START}–{HARD_EXIT}"
        )

        if self._tele_bot:
            fut_line = (
                f"Fut: <code>{self._fut_instr['symbol']}</code> ₹{self._fut_instr['price']:.1f} [OBI/CVD source]\n"
                if self._fut_instr else "Fut: ⚠️ not found — using CE options OBI/CVD\n"
            )
            vix_now  = self._execution._vix
            vix_line = (
                f"VIX: {vix_now:.1f} ⚠️ elevated\n"
                if vix_now >= 16.0 else
                f"VIX: {vix_now:.1f}\n"
            )
            from event_calendar import next_event_warning
            ev       = next_event_warning()
            ev_line  = f"📅 Upcoming: {ev}\n" if ev else ""
            # Build brain model list
            brain_models = []
            if self._brain._xgb_model: brain_models.append("XGB")
            if self._brain._lgb_model: brain_models.append("LGB")
            if getattr(self._brain, '_cb_model', None): brain_models.append("CB")
            if getattr(self._brain, '_rf_model', None): brain_models.append("RF")
            if getattr(self._brain, '_et_model', None): brain_models.append("ET")
            if self._brain._lstm_bundle: brain_models.append("LSTM")
            if getattr(self._brain, '_hmm_model', None): brain_models.append("HMM")
            brain_str = "+".join(brain_models) if brain_models else "OFF"
            # Read actual HC WR from model metrics
            import pickle as _pkl
            try:
                with open("data/signal_model.pkl", "rb") as _f:
                    _bundle = _pkl.load(_f)
                hc_wr = _bundle.get("metrics", {}).get("hc_win_rate", "?")
                trained_on = _bundle.get("trained_on", "?")
                n_bars = _bundle.get("n_bars", 0)
            except Exception:
                hc_wr = "?"; trained_on = "?"; n_bars = 0

            # Self-learner state
            from self_learner import get_learner as _gl
            _sl = _gl()
            sl_trades = len(_sl._trade_log)
            sl_thresh = _sl._state.get("dynamic_conf_threshold", 0.40)

            await self._tele_bot.send(
                f"🚀 <b>BNF HFT Bot Started [{mode_str}]</b>\n"
                f"CE: <code>{self._ce_instr['symbol']}</code> ₹{self._ce_instr['premium']:.1f}\n"
                f"PE: <code>{self._pe_instr['symbol']}</code> ₹{self._pe_instr['premium']:.1f}\n"
                f"{fut_line}"
                f"{vix_line}"
                f"{ev_line}"
                f"\n🧠 <b>Brain: {brain_str}</b> 🟢\n"
                f"Models: {len(brain_models)} | Features: {len(self._brain._features)}\n"
                f"HC WR: {hc_wr}% | Trained: {trained_on} ({n_bars:,} bars)\n"
                f"\n⚡ <b>Exits (VIX-adaptive, self-learning)</b>\n"
                f"SCALP_TP | TRAIL_SL | FLOW_EXIT | DEAD_TRADE\n"
                f"SL: {int(self._execution.SL_PCT*100)}% | Greeks: theta-aware\n"
                f"\n🛡 <b>Gates</b>\n"
                f"13 filters + Brain + Self-learner (thresh={sl_thresh})\n"
                f"Session quality + Calendar + News sentiment\n"
                f"\n📊 Self-learner: {sl_trades} trades in memory\n"
                f"Max loss: ₹{abs(self._args.max_daily_loss):,.0f} | Max trades: 50/day\n"
                f"📡 Tick recorder: ON | 🗓 Calendar: ON | 📰 News: ON"
            )

        engine_task   = asyncio.create_task(self._engine.run())
        meanrev_task  = asyncio.create_task(self._mean_rev.run())
        retrain_task  = asyncio.create_task(self._retrain.run())
        eod_task      = asyncio.create_task(self._eod_watcher())
        tick_task     = asyncio.create_task(self._tick_consumer())
        vix_task      = asyncio.create_task(self._vix_refresh_loop())

        all_tasks = [engine_task, meanrev_task, retrain_task, eod_task, tick_task, vix_task]

        try:
            await asyncio.wait(
                [*all_tasks, asyncio.create_task(self._shutdown.wait())],
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            self._engine.stop()
            self._mean_rev.stop()
            self._retrain.stop()
            for t in all_tasks:
                t.cancel()
            await asyncio.gather(*all_tasks, return_exceptions=True)
            self._feed.stop()
            if self._recorder:
                await self._recorder.stop()
            if self._ml_logger:
                await self._ml_logger.stop()
            if self._tele_bot:
                await self._tele_bot.send("🔴 Bot stopped cleanly.")
                await self._tele_bot.stop()

            # ── Persist session memory for next restart ───────────────────────
            try:
                import session_memory as _smem
                exec_state  = self._execution
                engine_state = self._engine
                trades_log  = getattr(exec_state, '_closed_trades', [])
                filter_stats = engine_state._filters.get_stats() if engine_state else {}
                rej_summary = {
                    "total_rejected": filter_stats.get("total_rejected", 0),
                    "top_rejections": filter_stats.get("top_rejections", []),
                }
                raw_low = getattr(engine_state, '_session_low', 0)
                _smem.build_and_save(
                    trades          = trades_log,
                    rejected_summary = rej_summary,
                    daily_pnl       = exec_state.mtm if exec_state else 0,
                    bnf_open        = getattr(engine_state, '_session_open_price', 0),
                    bnf_high        = getattr(engine_state, '_session_high', 0),
                    bnf_low         = 0 if (raw_low == float("inf") or raw_low is None) else raw_low,
                    bnf_close       = getattr(engine_state, '_last_fut_price', 0),
                    regime_sequence = getattr(engine_state, '_regime_log', []),
                    vix             = getattr(exec_state, '_vix', 0),
                )
            except Exception as _e:
                logger.error(f"Session memory save failed: {_e}")

            logger.info("Bot shutdown complete")

    async def _tick_consumer(self) -> None:
        from zerodha_feed import Tick
        queue = getattr(self._feed, '_tick_queue', None)
        if queue is None:
            return
        while True:
            try:
                tick: Tick = await asyncio.wait_for(queue.get(), timeout=1.0)
                queue.task_done()
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.debug(f"Tick consumer: {e}")

    async def _eod_watcher(self) -> None:
        from datetime import timezone, timedelta
        IST = timezone(timedelta(hours=5, minutes=30))
        while True:
            await asyncio.sleep(30)
            now = datetime.now(IST).time()
            if now >= HARD_EXIT:
                logger.info("Hard exit time reached — forcing EOD exit")
                if self._execution:
                    await self._execution.eod_exit()
                await asyncio.sleep(120)
                self._shutdown.set()
                return

    # ── Helper: fetch India VIX ───────────────────────────────────────────────

    def _fetch_india_vix(self) -> float:
        """Returns India VIX last price, or 0.0 on failure."""
        try:
            q = self._kite.quote(["NSE:INDIA VIX"])
            return float(q["NSE:INDIA VIX"]["last_price"])
        except Exception as e:
            logger.debug(f"VIX quote: {e}")
            return 0.0

    # ── Background loop: refresh VIX every 5 minutes ─────────────────────────

    async def _vix_refresh_loop(self) -> None:
        """
        Keeps India VIX current so the slippage model uses a realistic estimate.
        Polls every 5 minutes during market hours.
        """
        await asyncio.sleep(300.0)   # first refresh 5 min after startup
        while True:
            try:
                vix = await asyncio.to_thread(self._fetch_india_vix)
                if vix > 0 and self._execution:
                    self._execution.set_vix(vix)
                if vix > 0 and self._engine:
                    self._engine.set_vix(vix)
                # Also update Nifty50 correlation
                try:
                    from market_awareness import get_correlation
                    nifty_q = await asyncio.to_thread(
                        lambda: self._kite.quote(["NSE:NIFTY 50"])
                    )
                    nifty_price = nifty_q.get("NSE:NIFTY 50", {}).get("last_price", 0)
                    fut_state = self._feed.get_state(self._fut_instr["token"]) if self._fut_instr else None
                    bnf_price = fut_state.latest_price() if fut_state and fut_state.prices else 0
                    if nifty_price > 0 and bnf_price > 0:
                        get_correlation().update(bnf_price, nifty_price)
                except Exception:
                    pass
            except asyncio.CancelledError:
                return
            except Exception as e:
                logger.debug(f"VIX refresh: {e}")
            await asyncio.sleep(300.0)

    def request_shutdown(self) -> None:
        logger.info("Shutdown requested via signal")
        self._shutdown.set()


# ─────────────────────────────────────────────────────────────────────────────
# BACKTEST
# ─────────────────────────────────────────────────────────────────────────────

async def run_backtest(args: argparse.Namespace) -> None:
    import pandas as pd
    data_file = Path("data/banknifty_training_data.parquet")
    if not data_file.exists():
        logger.error(
            "No training data at data/banknifty_training_data.parquet. "
            "Run in paper mode first."
        )
        return

    try:
        import pyarrow.parquet as pq
        df = pq.read_table(str(data_file)).to_pandas()
    except Exception as e:
        logger.error(f"Failed to read training data: {e}")
        return

    logger.info(f"Backtest: {len(df)} records loaded")
    total_pnl = wins = losses = 0
    for _, row in df.iterrows():
        pnl = float(row.get("pnl", 0))
        total_pnl += pnl
        wins   += int(pnl > 0)
        losses += int(pnl < 0)

    n  = wins + losses
    wr = wins / n * 100 if n > 0 else 0.0
    print(f"\n{'─'*40}")
    print(f"BACKTEST RESULTS ({n} trades)")
    print(f"Win Rate:  {wr:.1f}%")
    print(f"Total P&L: ₹{total_pnl:+,.2f}")
    if n > 0:
        print(f"Avg P&L:   ₹{total_pnl/n:+,.2f}")
    print(f"{'─'*40}\n")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

_LOCKFILE = Path("/tmp/bnf_hft.lock")

def _acquire_lock() -> None:
    """Prevent multiple bot instances from running simultaneously."""
    if _LOCKFILE.exists():
        try:
            pid = int(_LOCKFILE.read_text().strip())
            # Check if the PID is actually alive
            os.kill(pid, 0)
            logger.critical(
                f"Another instance is already running (PID {pid}). "
                f"Kill it first: kill {pid}"
            )
            sys.exit(1)
        except (ProcessLookupError, ValueError):
            # Stale lock — previous process died without cleanup
            logger.warning(f"Stale lock found (PID in file no longer running) — removing")
    _LOCKFILE.write_text(str(os.getpid()))

def _release_lock() -> None:
    try:
        _LOCKFILE.unlink(missing_ok=True)
    except Exception:
        pass


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    logger.info(f"BNF HFT Scalping Bot | mode={args.mode}")

    if args.mode == "backtest":
        asyncio.run(run_backtest(args))
        return

    # ── Session memory: load prior session, fail-fast on corruption ──────────
    import session_memory as _smem
    try:
        _prior = _smem.load_latest()
        if _prior:
            _smem.log_session_context(_prior)
        else:
            logger.warning("SESSION MEMORY: no prior file found — cold start")
    except RuntimeError as e:
        logger.critical(str(e))
        sys.exit(1)

    _acquire_lock()

    # ── Token: check freshness, auto re-login if stale ────────────────────────
    from auto_login_hft import load_or_refresh_token
    try:
        access_token = load_or_refresh_token()
    except RuntimeError as e:
        logger.critical(f"Token refresh failed: {e}")
        sys.exit(1)

    # ── Build KiteConnect ─────────────────────────────────────────────────────
    api_key = os.environ.get("KITE_API_KEY", "")
    if not api_key:
        logger.critical("KITE_API_KEY not set")
        sys.exit(1)

    kite = KiteConnect(api_key=api_key)
    kite.set_access_token(access_token)

    # ── Verify session ────────────────────────────────────────────────────────
    try:
        profile = kite.profile()
        logger.info(f"Kite session valid — user: {profile.get('user_name', '?')}")
    except Exception as e:
        logger.critical(f"Kite session invalid after refresh: {e}")
        sys.exit(1)

    # ── Check market hours (all comparisons in IST) ───────────────────────────
    from datetime import timezone, timedelta
    IST      = timezone(timedelta(hours=5, minutes=30))
    now_ist  = datetime.now(IST)
    now_time = now_ist.time()

    if not is_trading_day():
        logger.warning("Today is not a trading day (weekend/holiday). Running anyway.")
    if now_time < SESSION_START:
        target = now_ist.replace(hour=9, minute=15, second=0, microsecond=0)
        delta  = (target - now_ist).total_seconds()
        wait_s = max(0, int(delta))
        logger.info(f"Market not open yet (IST {now_time.strftime('%H:%M')}) — sleeping {wait_s//60}m {wait_s%60}s")
        from tele_bot import send_telegram, CommandListener
        import asyncio as _asyncio
        mode_str = "PAPER 📝" if args.mode == "paper" else "LIVE ⚡"
        send_telegram(
            f"🟡 <b>BNF HFT Bot Online [{mode_str}]</b>\n"
            f"Kite session valid — user: {profile.get('user_name', '?')}\n"
            f"Market opens at 09:15 IST — bot sleeping {wait_s//60}m {wait_s%60}s"
        )
        _pre_listener = CommandListener(loop=_asyncio.new_event_loop())
        _pre_listener.start()
        time.sleep(wait_s)
        _pre_listener.stop()

    # ── Async loop ────────────────────────────────────────────────────────────
    loop         = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    orchestrator = BotOrchestrator(args=args, kite=kite)

    def _handle_signal(signum, frame):
        logger.info(f"Signal {signum} received")
        loop.call_soon_threadsafe(orchestrator.request_shutdown)

    signal.signal(signal.SIGINT,  _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        loop.run_until_complete(orchestrator.run())
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt — shutting down")
    finally:
        pending = asyncio.all_tasks(loop)
        for task in pending:
            task.cancel()
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        loop.close()
        logger.info("Event loop closed")
        _release_lock()


if __name__ == "__main__":
    main()
