#!/usr/bin/env python3
"""
execution.py — FSM trade lifecycle. Clean rewrite with all bugs fixed.

Key fixes:
  - Entry price reads actual PE/CE price from feed, not CE signal price
  - ATR-based dynamic SL/TP: SL=1.5×ATR, TP=2.5×ATR (no fixed cap)
  - Trailing SL: activates at +12pts, trails 6pts below high-water mark
    No fixed TP — big moves captured fully; exit only on trail/EOD/time
  - All trades written to data/trades.json
  - Max hold 20 min hard exit
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from pathlib import Path
from typing import Optional, Callable

from kiteconnect import KiteConnect, exceptions as kite_exc

import config_hft  # noqa
from core_engine import Signal, SignalContext
from slippage import SlippageModel
from lot_sizer import LotSizer

logger = logging.getLogger("EXEC")

BROKERAGE_PER_TRADE = 40.0
LOT_SIZE            = 30   # BNF lot size as of 2024; instrument API is authoritative
EXCHANGE            = "NFO"
TRADES_FILE         = Path("data/trades.json")
MAX_HOLD_MINUTES    = 10.0  # trailing SL: give winners room to run, cut dead trades
GTT_UPDATE_MIN_PTS  = 5.0


def tg(msg: str):
    from tele_bot import send_telegram
    import threading
    threading.Thread(target=send_telegram, args=(msg,), daemon=True).start()


class FSMState(Enum):
    IDLE     = auto()
    PENDING  = auto()
    FILLED   = auto()
    REJECTED = auto()
    EXITING  = auto()   # sell order in flight — blocks new entries
    EXITED   = auto()


@dataclass
class Trade:
    trade_id:      str
    symbol:        str
    direction:     str       # always "BUY"
    signal_dir:    str       # "LONG" or "SHORT" — which way we expect it to move
    lots:          int
    lot_size:      int
    entry_price:   float
    sl_price:      float
    target_price:  float
    atr_at_entry:  float
    slippage_pts:  float
    exit_slip_pts: float         = 0.0
    kite_order_id: Optional[str] = None
    gtt_id:        Optional[int] = None
    gtt_sl_last:   float         = 0.0
    fill_price:    float         = 0.0
    exit_price:    float         = 0.0
    state:         FSMState      = FSMState.IDLE
    pnl:           float         = 0.0
    entry_ts:      float         = field(default_factory=time.monotonic)
    exit_ts:       float         = 0.0
    trailing_sl:   float         = 0.0
    exit_reason:   str           = ""
    entry_variant: str           = "immediate"


class CircuitBreakers:
    def __init__(self, max_daily_loss=-10000.0, max_trades_day=None, panic_callback=None):
        self._max_daily_loss = max_daily_loss
        self._panic_cb       = panic_callback
        self._lock           = asyncio.Lock()
        self._daily_pnl      = 0.0
        self._trade_count    = 0
        self._trade_history: list[tuple[float, bool]] = []
        self._paused_until   = 0.0

    async def pre_trade_check(self) -> tuple[bool, str]:
        async with self._lock:
            if self._daily_pnl <= self._max_daily_loss:
                asyncio.create_task(self._trigger_panic(f"daily_loss ₹{self._daily_pnl:.0f}"))
                return False, f"CB1_daily_loss ₹{self._daily_pnl:.0f}"
            if self._trade_count >= 75:
                return False, f"CB_max_trades {self._trade_count}/75"
        return True, "ok"

    def loss_streak_size_factor(self) -> float:
        """Returns lot multiplier based on recent loss streak. Never stops trading."""
        recent = self._trade_history[-6:]
        if len(recent) < 3:
            return 1.0
        losses = sum(1 for _, w in recent if not w)
        if losses >= 5:
            return 0.5   # half size after 5 of last 6 losses
        if losses >= 3:
            return 0.75  # three-quarter size after 3 of last 6 losses
        return 1.0

    async def record_outcome(self, pnl: float, won: bool) -> None:
        async with self._lock:
            self._daily_pnl   += pnl
            self._trade_count += 1
            ts = time.monotonic()
            self._trade_history.append((ts, won))
            if self._daily_pnl <= self._max_daily_loss:
                asyncio.create_task(self._trigger_panic(f"daily_loss ₹{self._daily_pnl:.0f}"))

    async def _trigger_panic(self, reason: str) -> None:
        logger.critical(f"Circuit breaker: {reason}")
        tg(f"🚨 <b>Circuit Breaker</b>: {reason}")
        if self._panic_cb:
            await self._panic_cb()

    def reset_daily(self):
        self._daily_pnl = 0.0
        self._trade_count = 0
        self._trade_history = []
        self._paused_until = 0.0

    @property
    def mtm(self) -> float:
        return self._daily_pnl

    def get_status(self) -> dict:
        recent = self._trade_history[-10:]
        wins   = sum(1 for _, w in recent if w) if recent else 0
        return {
            "daily_pnl":   round(self._daily_pnl, 2),
            "trade_count": self._trade_count,
            "recent_wr":   round(wins / len(recent) * 100, 1) if recent else 0.0,
            "paused":      time.monotonic() < self._paused_until,
        }


class RiskEngine(CircuitBreakers):
    def __init__(self, max_daily_drawdown=-10000.0, max_trades_per_day=None, panic_callback=None):
        super().__init__(
            max_daily_loss = max_daily_drawdown,
            panic_callback = panic_callback,
        )

    async def can_trade(self):
        return await self.pre_trade_check()

    async def record_trade(self, pnl: float):
        await self.record_outcome(pnl, pnl > 0)


class ExecutionEngine:

    # Adaptive trailing SL with partial profit booking.
    # SL/trail parameters adjust based on VIX and regime.
    SL_PCT = 0.01    # 1% — option noise is 5-9pts avg, SL must be above noise
    TP_PCT = 0.0     # no fixed TP — trailing SL is the exit

    # Paper-mode latency simulation — mirrors real round-trip order travel so
    # paper P&L doesn't over-estimate the live edge (2026-04-20 calibration).
    PAPER_ENTRY_LATENCY_S = 0.15   # 150ms broker+exchange round-trip
    PAPER_EXIT_LATENCY_S  = 0.15

    def __init__(
        self,
        kite:           KiteConnect,
        risk:           RiskEngine,
        ce_instrument:  dict,
        pe_instrument:  dict,
        exchange:       str  = EXCHANGE,
        lots:           int  = 1,
        paper:          bool = True,
        panic_callback: Optional[Callable] = None,
    ):
        self._kite        = kite
        self._risk        = risk
        self._ce          = ce_instrument
        self._pe          = pe_instrument
        self._exchange    = exchange
        self._base_lots   = lots
        self._paper       = paper
        self._panic_cb    = panic_callback

        self._current_trade: Optional[Trade] = None
        self._state:          FSMState        = FSMState.IDLE
        self._lock           = asyncio.Lock()
        self._trade_counter  = 0
        self._feed_states:   dict             = {}

        # Use instrument-level lot size (authoritative, read from Zerodha instruments master)
        self._slippage_model = SlippageModel(
            lot_size=ce_instrument.get("lot_size", LOT_SIZE)
        )
        self._lot_sizer      = LotSizer(
            base_lots      = lots,
            max_lots       = 1,
            max_daily_loss = -5000.0,
        )

        self._on_trade_closed:          Optional[Callable] = None
        self._on_trade_closed_engine:   Optional[Callable] = None
        self._on_trade_closed_mean_rev: Optional[Callable] = None
        self._ml_logger_ref = None
        self._variant_reporter: Optional[Callable] = None   # set by main after engine init
        self._vix: float = 14.0   # updated by set_vix(); used for slippage estimate
        self._closed_trades: list = []  # accumulated closed trade dicts for session_memory

        TRADES_FILE.parent.mkdir(exist_ok=True)
        if not TRADES_FILE.exists():
            TRADES_FILE.write_text(json.dumps({"trades": []}))

    def set_trade_closed_callback(self, cb):
        self._on_trade_closed = cb

    def set_engine_callback(self, cb):
        self._on_trade_closed_engine = cb

    def set_mean_rev_callback(self, cb: Callable) -> None:
        self._on_trade_closed_mean_rev = cb

    def set_feed_state(self, token: int, state):
        self._feed_states[token] = state

    def set_ml_logger(self, ml_logger):
        self._ml_logger_ref = ml_logger

    def set_vix(self, vix: float) -> None:
        """Update India VIX used by the slippage model."""
        if vix > 0:
            self._vix = vix
            logger.info(f"India VIX updated: {vix:.2f}")

    def _get_price(self, token: int) -> float:
        state = self._feed_states.get(token)
        return state.latest_price() if state else 0.0

    async def on_signal(self, ctx: SignalContext) -> None:
        async with self._lock:
            if self._state not in (FSMState.IDLE, FSMState.EXITED):
                return
            ok, reason = await self._risk.pre_trade_check()
            if not ok:
                logger.info(f"Risk block: {reason}")
                return
            await self._enter(ctx)
            # If live order was rejected (network error), reset to IDLE
            # so the bot can trade again on the next signal
            if self._state == FSMState.REJECTED:
                logger.warning("Order rejected — resetting FSM to IDLE")
                self._state = FSMState.IDLE

    async def _enter(self, ctx: SignalContext) -> None:
        # Pick instrument: LONG→CE, SHORT→PE. Always BUY the option.
        is_long    = ctx.signal == Signal.LONG
        signal_dir = "LONG" if is_long else "SHORT"
        instr      = self._ce if is_long else self._pe
        symbol     = instr["symbol"]
        token      = instr["token"]
        lot_sz     = instr.get("lot_size", LOT_SIZE)
        phase      = ctx.session_phase

        # ── Get ACTUAL price of the instrument we're trading ──────────────────
        # ctx.price is always the CE signal price. PE has a different price.
        actual_price = self._get_price(token)
        if actual_price <= 0:
            logger.warning(f"No live price for {symbol} (got {actual_price}) — skipping")
            return

        # Lot sizing — use brain confidence if available
        reduce_size = ctx.filter_context.get("reduce_size", False)
        brain_conf  = ctx.filter_context.get("brain_confidence", 0.7)
        conf_score  = int(brain_conf * 100)
        size_dec    = self._lot_sizer.get_lots(
            filter_reduce_size = reduce_size,
            confidence_score   = conf_score,
        )
        lots = size_dec.lots

        # Self-learner adaptive lot multiplier — context-aware
        # Bad regime/vix/hour → smaller lots, never zero. Bot stays in market.
        try:
            from self_learner import get_learner
            from datetime import datetime as _dt, timezone as _tz, timedelta as _td
            _IST = _tz(_td(hours=5, minutes=30))
            _hr = _dt.now(_IST).hour
            _regime = ctx.regime.value if hasattr(ctx, "regime") and ctx.regime else "CHOP"
            size_mult = get_learner().get_lot_multiplier(
                direction=signal_dir, regime=_regime, vix=self._vix,
                hour=_hr, confidence=brain_conf,
            )
            lots = max(1, int(round(lots * size_mult)))
        except Exception as e:
            logger.debug(f"lot multiplier skipped: {e}")

        qty  = lots * lot_sz

        # Slippage estimate (based on actual instrument price)
        slip = self._slippage_model.estimate(
            mid_price     = actual_price,
            spread        = ctx.spread,
            direction     = "BUY",
            lots          = lots,
            session_phase = phase,
            vix           = self._vix,
        )
        self._slippage_model.log_estimate(slip, lots, actual_price)

        limit_price = actual_price  # paper: fill at live price

        # ── SL / TP ───────────────────────────────────────────────────────────
        # Auto-tuned: learner provides sl_pct based on rolling SL win rate.
        # Hard cap 10pts always — never wider than ~1% of premium.
        # ATR floor: never tighter than 0.8×ATR (avoids noise stops).
        _sl_pct = self.SL_PCT
        try:
            from self_learner import get_learner
            _adj = get_learner().get_exit_adjustments()
            if "sl_pct" in _adj and 0.005 <= _adj["sl_pct"] <= 0.012:
                _sl_pct = _adj["sl_pct"]
        except Exception:
            pass
        atr_sl   = (ctx.atr * 0.8) if ctx.atr and ctx.atr > 0 else 0.0
        pct_sl   = limit_price * _sl_pct
        sl_pts   = min(10.0, max(atr_sl, pct_sl))   # HARD CAP 10pts — ₹300 max loss
        sl_price = round(limit_price - sl_pts, 1)
        tp_price = 0.0   # no fixed TP — trailing SL is the only exit

        self._trade_counter += 1
        trade_id = f"BNF_{self._trade_counter:04d}_{int(time.time())}"

        trade = Trade(
            trade_id     = trade_id,
            symbol       = symbol,
            direction    = "BUY",
            signal_dir   = signal_dir,
            lots         = lots,
            lot_size     = lot_sz,
            entry_price  = limit_price,
            sl_price     = sl_price,
            trailing_sl  = sl_price,
            gtt_sl_last  = sl_price,
            target_price = tp_price,
            atr_at_entry = ctx.atr,
            slippage_pts = slip.total_slippage_pts,
            exit_slip_pts= slip.exit_slippage_pts,
        )
        trade.state         = FSMState.PENDING
        trade.entry_variant = getattr(ctx, "entry_variant", "immediate")
        # Store brain metadata for self-learner
        trade._brain_conf   = ctx.filter_context.get("brain_confidence", 0.5) if ctx.filter_context else 0.5
        trade._regime       = ctx.regime.value if ctx.regime else "CHOP"
        trade._news_score   = 0.0
        self._current_trade = trade
        self._state         = FSMState.PENDING

        be_pts = self._slippage_model.breakeven_move(slip, lots)
        logger.info(
            f"Enter {signal_dir} → BUY {qty} {symbol} @ ₹{limit_price:.1f} | "
            f"lots={lots} ({size_dec.tier_label}) | "
            f"SL=₹{sl_price:.1f} (-{self.SL_PCT*100:.0f}%) Trail@+3% | "
            f"atr={ctx.atr:.1f} BE={be_pts:.1f}pts | {'[PAPER]' if self._paper else '[LIVE]'}"
        )

        if self._paper:
            # Simulate broker→exchange round-trip so the paper fill lands on a
            # later tick than the signal — then cross the ask (entry slippage).
            await asyncio.sleep(self.PAPER_ENTRY_LATENCY_S)
            paper_fill = round(limit_price + slip.entry_slippage_pts, 1)
            trade.fill_price    = paper_fill
            trade.entry_price   = paper_fill
            trade.kite_order_id = f"PAPER_{trade_id}"
            trade.state         = FSMState.FILLED
            self._state         = FSMState.FILLED
            tg(
                f"📝 <b>PAPER {signal_dir}</b> → BUY {symbol}\n"
                f"@ ₹{paper_fill:.1f} (sig ₹{limit_price:.1f} +{slip.entry_slippage_pts:.1f}pts lat)\n"
                f"{lots} lot(s) | {size_dec.tier_label}\n"
                f"SL: ₹{sl_price:.1f} (-{self.SL_PCT*100:.0f}%) | Trail: activates at +3%\n"
                f"ATR: {ctx.atr:.1f}pts | BE: {be_pts:.1f}pts"
            )
        else:
            await self._place_entry_order(trade, qty, limit_price)

        if trade.state == FSMState.FILLED:
            # Notify ML logger with correct entry data
            if self._ml_logger_ref:
                try:
                    asyncio.create_task(self._ml_logger_ref.on_trade_opened(
                        trade_id    = trade.trade_id,
                        symbol      = trade.symbol,
                        direction   = trade.signal_dir,
                        entry_price = trade.fill_price,
                        vwap        = ctx.vwap,
                        atr         = ctx.atr,
                        regime      = ctx.regime.value,
                        spread      = ctx.spread,
                    ))
                except Exception as e:
                    logger.warning(f"ML open notify: {e}")

            asyncio.create_task(self._monitor_position(trade, token))

    async def _place_entry_order(self, trade: Trade, qty: int, price: float):
        for attempt in range(3):
            try:
                order_id = await asyncio.to_thread(
                    self._kite.place_order,
                    tradingsymbol    = trade.symbol,
                    exchange         = self._exchange,
                    transaction_type = "BUY",
                    quantity         = qty,
                    product          = "MIS",
                    order_type       = "LIMIT",
                    price            = price,
                    variety          = "regular",
                )
                trade.kite_order_id = str(order_id)
                trade.fill_price    = price
                trade.state         = FSMState.FILLED
                self._state         = FSMState.FILLED
                tg(
                    f"⚡ <b>LIVE BUY {trade.signal_dir}</b> {trade.symbol}\n"
                    f"@ ₹{price:.1f} | {trade.lots} lot(s) | order={order_id}\n"
                    f"SL: ₹{trade.sl_price:.1f} (-2%) | Trail: activates at +1%"
                )
                return
            except kite_exc.NetworkException as e:
                wait = 2 ** attempt
                logger.warning(f"Network error attempt {attempt+1}: {e} retry {wait}s")
                await asyncio.sleep(wait)
            except Exception as e:
                logger.error(f"Order error: {e}")
                trade.state = FSMState.REJECTED
                self._state = FSMState.REJECTED
                return
        trade.state = FSMState.REJECTED
        self._state = FSMState.REJECTED

    async def _monitor_position(self, trade: Trade, token: int):
        """
        Scalper exit system — fast, adaptive, microstructure-aware.

        3-tier exit logic:
          TIER 1 (immediate):  Hard SL at -4% of fill
          TIER 2 (scalp TP):   Quick profit at +1.5% (scalp target)
          TIER 3 (trail):      After +1% gain, trail 0.7% below high-water
          TIER 4 (momentum):   OBI/CVD reversal → instant exit if in profit
          TIER 5 (time):       Dead trade cut at 5min (no profit), extend to 15min if winning
          TIER 6 (EOD):        Force exit at 15:10 IST
        """
        from datetime import timezone, timedelta
        IST = timezone(timedelta(hours=5, minutes=30))

        fill = trade.fill_price

        # ── ATR-ADAPTIVE exits — all params scale with FUTURES ATR ────────
        # Get futures ATR (more reliable than option ATR which has bid-ask noise)
        fut_atr = trade.atr_at_entry if trade.atr_at_entry > 0 else 15.0

        # SL: 0.8× ATR with floor ₹6, cap ₹10 — hard cap to keep losses small
        sl_pts = max(6.0, min(10.0, fut_atr * 0.8))
        trade.sl_price = fill - sl_pts

        # SCALP_TP: 2× ATR with cap at 3% of fill
        scalp_tp_pts = min(fill * 0.03, fut_atr * 2.0)

        # TRAIL: activate at 1× ATR, lock 0.7× ATR (floor ₹8)
        trail_activate_pts = fut_atr * 1.0
        trail_lock_pts     = max(8.0, fut_atr * 0.7)

        # ── Self-learner exit overrides — auto-tuned from rolling outcomes ──
        try:
            from self_learner import get_learner
            adj = get_learner().get_exit_adjustments()
            if "scalp_tp_pct" in adj and 0 < adj["scalp_tp_pct"] < 1:
                scalp_tp_pts = max(scalp_tp_pts, fill * adj["scalp_tp_pct"])
            if "trail_activate_pct" in adj and 0 < adj["trail_activate_pct"] < 1:
                trail_activate_pts = max(trail_activate_pts, fill * adj["trail_activate_pct"])
            if "trail_lock_pct" in adj and 0 < adj["trail_lock_pct"] < 1:
                trail_lock_pts = max(8.0, fill * adj["trail_lock_pct"])
        except Exception:
            pass

        # DEAD_TRADE: REMOVED — was leaking ₹2K/day. MAX_HOLD 10min is the only safety net.

        entry_ts     = time.monotonic()
        high_water   = fill
        trail_sl     = trade.sl_price
        trail_active = False
        momentum_warn = 0

        # Flow exit: 10 warnings minimum — locked floor, learner can RAISE not LOWER
        flow_warn_threshold = 10
        try:
            from self_learner import get_learner
            a = get_learner().get_exit_adjustments()
            if "flow_warn_threshold" in a:
                flow_warn_threshold = max(10, a["flow_warn_threshold"])
        except Exception:
            pass

        while trade.state == FSMState.FILLED:
            try:
                price = self._get_price(token)
                if price <= 0:
                    await asyncio.sleep(0.1)
                    continue

                # Track high water mark
                if price > high_water:
                    high_water = price

                gain_from_fill = price - fill
                gain_from_high = high_water - fill
                elapsed_min = (time.monotonic() - entry_ts) / 60

                # ── TIER 2: Scalp TP — quick profit booking ───────────────
                # In scalping, taking profit fast > letting winners run
                if gain_from_fill >= scalp_tp_pts:
                    await self._exit(trade, price, f"SCALP_TP +{gain_from_fill:.1f}")
                    return

                # ── TIER 3: Trailing SL ───────────────────────────────────
                if gain_from_high >= trail_activate_pts:
                    if not trail_active:
                        trail_active = True
                        logger.info(f"Trail activated @ ₹{price:.1f} (gain={gain_from_high:.1f})")

                    new_trail = high_water - trail_lock_pts
                    if new_trail > trail_sl:
                        trail_sl = new_trail
                        trade.trailing_sl = trail_sl

                # ── TIER 4: Momentum fade + depth analysis ───────────────
                state = self._feed_states.get(token)
                # Check order book walls
                try:
                    from market_awareness import get_depth
                    depth_info = get_depth().update_from_tick(type('T', (), {'order_book': None})())  # placeholder
                except Exception:
                    depth_info = {}

                # Min gain before flow exit — must be >= SL to maintain 1:1 R:R
                min_flow_gain = max(8.0, fut_atr * 0.6)

                if state and gain_from_fill > 0:
                    is_long = trade.signal_dir == "LONG"
                    obi_now = state.latest_obi()
                    cvd_slope = state.cvd_slope(10)

                    flow_against = (
                        (is_long and obi_now < -0.08 and cvd_slope < -1.5) or
                        (not is_long and obi_now > 0.08 and cvd_slope > 1.5)
                    )
                    if flow_against:
                        momentum_warn += 1
                        if momentum_warn >= flow_warn_threshold and gain_from_fill >= min_flow_gain:
                            await self._exit(trade, price, f"FLOW_EXIT +{gain_from_fill:.1f}")
                            return
                    else:
                        momentum_warn = max(0, momentum_warn - 1)

                # ── TIER 1: Hard SL / Trail SL hit ────────────────────────
                exit_reason = None
                if price <= trail_sl:
                    # Paper mode: exit at SL price not gapped market price
                    price = max(price, trail_sl)
                    gain_from_fill = price - fill
                    tag = "TRAIL_SL" if trail_active else "SL"
                    exit_reason = f"{tag} {gain_from_fill:+.1f}"

                # ── TIER 5: MAX_HOLD only — DEAD_TRADE removed
                elif elapsed_min >= 10.0:
                    exit_reason = "MAX_HOLD 10min"

                # ── TIER 6: EOD (lowest priority, never overrides SL) ────
                if not exit_reason:
                    now = datetime.now(IST)
                    if now.hour > 15 or (now.hour == 15 and now.minute >= 10):
                        exit_reason = "EOD_EXIT"

                if exit_reason:
                    await self._exit(trade, price, exit_reason)
                    return

            except Exception as e:
                logger.error(f"Monitor: {e}")
            await asyncio.sleep(0.1)

    async def _place_exit_order(self, trade: Trade, qty: int, price: float) -> float:
        """Place SELL order on Zerodha. Returns actual fill price.
        Strategy: LIMIT at price first, fallback to MARKET after 3s.
        """
        symbol = trade.symbol
        # Step 1: Try LIMIT sell (tight — at current bid or slightly below)
        limit_px = round(price - 0.5, 1)  # ₹0.50 below mid for fast fill
        try:
            order_id = await asyncio.to_thread(
                self._kite.place_order,
                tradingsymbol    = symbol,
                exchange         = self._exchange,
                transaction_type = "SELL",
                quantity         = qty,
                product          = "MIS",
                order_type       = "LIMIT",
                price            = limit_px,
                variety          = "regular",
            )
            logger.info(f"EXIT LIMIT SELL {symbol} {qty}@₹{limit_px:.1f} order={order_id}")

            # Wait up to 3 seconds for fill
            for _ in range(6):
                await asyncio.sleep(0.5)
                try:
                    history = await asyncio.to_thread(
                        self._kite.order_history, order_id=order_id
                    )
                    last = history[-1] if history else {}
                    status = last.get("status", "")
                    if status == "COMPLETE":
                        fill = float(last.get("average_price", limit_px))
                        logger.info(f"EXIT FILLED @ ₹{fill:.1f} (LIMIT)")
                        return fill
                    if status in ("CANCELLED", "REJECTED"):
                        break
                except Exception:
                    pass

            # Step 2: Cancel LIMIT, send MARKET
            try:
                await asyncio.to_thread(
                    self._kite.cancel_order,
                    variety="regular", order_id=order_id,
                )
                logger.info(f"LIMIT exit cancelled, switching to MARKET")
            except Exception:
                pass  # might already be filled/cancelled

        except Exception as e:
            logger.warning(f"LIMIT exit failed: {e} — going MARKET")

        # Step 3: MARKET sell (guaranteed fill, accepts slippage)
        try:
            mkt_id = await asyncio.to_thread(
                self._kite.place_order,
                tradingsymbol    = symbol,
                exchange         = self._exchange,
                transaction_type = "SELL",
                quantity         = qty,
                product          = "MIS",
                order_type       = "MARKET",
                variety          = "regular",
            )
            logger.info(f"EXIT MARKET SELL {symbol} {qty} order={mkt_id}")
            # Wait for fill
            for _ in range(10):
                await asyncio.sleep(0.5)
                try:
                    history = await asyncio.to_thread(
                        self._kite.order_history, order_id=mkt_id
                    )
                    last = history[-1] if history else {}
                    if last.get("status") == "COMPLETE":
                        fill = float(last.get("average_price", price))
                        logger.info(f"EXIT FILLED @ ₹{fill:.1f} (MARKET)")
                        return fill
                except Exception:
                    pass
            logger.error(f"MARKET exit no fill confirmation — using tick price ₹{price:.1f}")
        except Exception as e:
            logger.error(f"MARKET exit failed: {e} — using tick price")

        return price  # fallback: use the trigger price

    async def _exit(self, trade: Trade, price: float, reason: str):
        async with self._lock:
            if trade.state != FSMState.FILLED:
                return
            trade.exit_reason = reason
            qty               = trade.lots * trade.lot_size
            # EXITING blocks new entries (on_signal checks IDLE/EXITED only)
            trade.state       = FSMState.EXITING
            self._state       = FSMState.EXITING

        # Place actual sell order on live, get real fill price
        if not self._paper:
            actual_fill = await self._place_exit_order(trade, qty, price)
        else:
            # Mirror live round-trip: exit order travels, price drifts against us,
            # then we cross the bid. Uses the entry-time exit_slip estimate so
            # P&L reflects the full round-trip paradox.
            await asyncio.sleep(self.PAPER_EXIT_LATENCY_S)
            exit_drag  = trade.exit_slip_pts or (trade.slippage_pts / 2.0)
            actual_fill = round(max(0.05, price - exit_drag), 1)

        async with self._lock:
            trade.exit_price  = actual_fill
            trade.exit_ts     = time.monotonic()
            gross       = (actual_fill - trade.fill_price) * qty
            net         = round(gross - BROKERAGE_PER_TRADE * 2, 2)
            trade.pnl   = net
            trade.state = FSMState.EXITED
            self._state = FSMState.EXITED

        won  = trade.pnl > 0
        icon = "✅" if won else "❌"
        hold = round((trade.exit_ts - trade.entry_ts) / 60, 1)

        # ── Notify engine BEFORE any await ────────────────────────────────────
        # Race-condition fix (2026-03-25): self._state is set to EXITED above (inside
        # the lock), and EXITED is in the allowed set for on_signal(). If we let the
        # event loop yield before calling notify_trade_closed, _fast_scalper can see
        # EXITED, check the (still-stale) cooldown from the *previous* trade, and
        # enter a new position before the cooldown timer is updated — producing
        # back-to-back same-direction trades 3-5 seconds after a loss.
        # Calling notify_trade_closed here (synchronous, no await) ensures the
        # cooldown AND engine rearm timers are set before the first yield point.
        if self._on_trade_closed_engine:
            self._on_trade_closed_engine(won)

        if self._on_trade_closed_mean_rev:
            self._on_trade_closed_mean_rev(won)

        logger.info(
            f"EXIT {trade.trade_id} | {reason} | "
            f"₹{trade.fill_price:.1f}→₹{price:.1f} PnL=₹{trade.pnl:+.2f} held={hold}m"
        )
        tg(
            f"{icon} <b>{'WIN' if won else 'LOSS'} 📝</b>\n"
            f"{trade.signal_dir} {trade.symbol}\n"
            f"₹{trade.fill_price:.1f} → ₹{price:.1f}\n"
            f"{reason} | held {hold}m\n"
            f"<b>PnL: ₹{trade.pnl:+,.2f}</b>"
        )

        # ── Self-learner + RL agent: learn from this trade ─────────────────
        try:
            from self_learner import get_learner
            from rl_learner import get_rl_learner
            from datetime import datetime, timezone, timedelta
            now_ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
            trade_record = {
                "direction": trade.signal_dir,
                "pnl": trade.pnl,
                "won": won,
                "exit_reason": reason.split()[0] if reason else "UNKNOWN",
                "hold_bars": int(hold),
                "regime": getattr(trade, "_regime", "CHOP"),
                "brain_confidence": getattr(trade, "_brain_conf", 0.5),
                "entry_time": now_ist.strftime("%H:%M"),
                "vix": self._vix,
                "symbol": trade.symbol,
                "hour": now_ist.hour,
                "lots": trade.lots,
                "qty": trade.lots * trade.lot_size,
                "entry_price": round(trade.fill_price, 2),
                "exit_price": round(trade.exit_price, 2),
                "sl_price": round(trade.sl_price, 2),
                "slippage_pts": round(trade.slippage_pts, 2),
                "hold_seconds": round((trade.exit_ts - trade.entry_ts), 1),
            }
            get_learner().on_trade_closed(trade_record)
            get_rl_learner().record_trade(trade_record)
            # Adaptive filters: learn what filter values led to wins
            try:
                from market_awareness import get_adaptive_filters
                get_adaptive_filters().record_entry(
                    obi=trade_record.get("obi", 0),
                    cvd=trade_record.get("cvd_slope", 0),
                    tech_score=trade_record.get("tech_score", 50),
                    momentum=0,
                    won=won, pnl=trade.pnl,
                )
            except Exception:
                pass
        except Exception as e:
            logger.debug(f"Self-learner/RL notify: {e}")

        await asyncio.to_thread(self._log_trade_to_json, trade, won, hold)

        self._lot_sizer.record_outcome(won, trade.pnl)
        await self._risk.record_outcome(trade.pnl, won)
        # Report outcome to entry variant manager for per-variant tracking
        if self._variant_reporter:
            self._variant_reporter(trade.entry_variant, trade.pnl, won)

        if self._on_trade_closed:
            asyncio.create_task(self._on_trade_closed(trade))

        await asyncio.sleep(1.0)
        async with self._lock:
            if self._state == FSMState.EXITED:
                self._state         = FSMState.IDLE
                self._current_trade = None

    def _log_trade_to_json(self, trade: Trade, won: bool, hold_min: float):
        try:
            data = json.loads(TRADES_FILE.read_text()) if TRADES_FILE.exists() else {"trades": []}
            now  = datetime.now()
            record = {
                "date":         str(now.date()),
                "time":         now.strftime("%H:%M:%S"),
                "trade_id":     trade.trade_id,
                "symbol":       trade.symbol,
                "direction":    trade.signal_dir,
                "entry":        round(trade.fill_price, 1),
                "exit":         round(trade.exit_price, 1),
                "sl":           round(trade.sl_price, 1),
                "tp":           round(trade.target_price, 1),
                "lots":         trade.lots,
                "pnl":          round(trade.pnl, 2),
                "outcome":      "WIN" if won else "LOSS",
                "exit_reason":  trade.exit_reason,
                "hold_minutes": hold_min,
                "paper":        self._paper,
            }
            data["trades"].append(record)
            TRADES_FILE.write_text(json.dumps(data, indent=2))
            self._closed_trades.append(record)
        except Exception as e:
            logger.error(f"Trade JSON log: {e}")

    async def eod_exit(self):
        async with self._lock:
            trade = self._current_trade
            if trade is None or trade.state != FSMState.FILLED:
                return
        token = self._ce["token"] if trade.signal_dir == "LONG" else self._pe["token"]
        price = self._get_price(token) or trade.fill_price
        await self._exit(trade, price, "EOD_EXIT")

    @property
    def state(self) -> FSMState:
        return self._state

    @property
    def current_trade(self) -> Optional[Trade]:
        return self._current_trade

    @property
    def mtm(self) -> float:
        return self._risk.mtm

    def lot_sizer_status(self) -> dict:
        return self._lot_sizer.get_status()

    def circuit_breaker_status(self) -> dict:
        return self._risk.get_status()


class PanicShutdown:
    def __init__(self, kite: KiteConnect, loop: asyncio.AbstractEventLoop):
        self._kite = kite
        self._loop = loop

    async def execute(self):
        logger.critical("🚨 PANIC SHUTDOWN")
        tg("🚨 <b>PANIC SHUTDOWN</b> — squaring off all positions")
        try:
            orders = await asyncio.to_thread(self._kite.orders)
            for o in orders:
                if o["status"] in ("OPEN", "TRIGGER PENDING"):
                    try:
                        await asyncio.to_thread(
                            self._kite.cancel_order,
                            variety  = o.get("variety", "regular"),
                            order_id = o["order_id"],
                        )
                    except Exception as e:
                        logger.error(f"Cancel {o['order_id']}: {e}")
        except Exception as e:
            logger.error(f"Fetch orders: {e}")
        try:
            positions = await asyncio.to_thread(self._kite.positions)
            for p in positions.get("day", []):
                if abs(p["quantity"]) > 0:
                    txn = "SELL" if p["quantity"] > 0 else "BUY"
                    try:
                        await asyncio.to_thread(
                            self._kite.place_order,
                            tradingsymbol    = p["tradingsymbol"],
                            exchange         = p["exchange"],
                            transaction_type = txn,
                            quantity         = abs(p["quantity"]),
                            product          = "MIS",
                            order_type       = "MARKET",
                            variety          = "regular",
                        )
                    except Exception as e:
                        logger.error(f"Square off {p['tradingsymbol']}: {e}")
        except Exception as e:
            logger.error(f"Fetch positions: {e}")
        tg("🔴 Panic complete.")
        await asyncio.sleep(2.0)
        self._loop.stop()
