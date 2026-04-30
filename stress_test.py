"""
Stress test: replay 2 days of REAL recorded ticks through fixed signal chain.
Tests all 24 bug fixes against actual market data from Apr 1-2.
"""
import numpy as np
import pyarrow.parquet as pq
from collections import deque, defaultdict
from dataclasses import dataclass
import math

from brain import get_brain
from self_learner import get_learner
from core_engine import ATRCalculator

FUT_TOKEN = 17072130  # BNF futures

@dataclass
class SimTrade:
    direction: str = ""
    entry_price: float = 0.0
    entry_ts: float = 0.0
    fill_price: float = 0.0
    atr_at_entry: float = 0.0
    exit_price: float = 0.0
    exit_reason: str = ""
    pnl: float = 0.0
    hold_seconds: float = 0.0

def run_day(day_label: str, ticks_path: str):
    table = pq.read_table(ticks_path)
    ts_arr = table.column("timestamp_ns").to_pylist()
    tok_arr = table.column("token").to_pylist()
    px_arr = table.column("price").to_pylist()
    ltq_arr = table.column("ltq").to_pylist()
    obi_arr = table.column("obi").to_pylist()
    spread_arr = table.column("spread").to_pylist()
    cvd_arr = table.column("cvd").to_pylist()
    n = len(ts_arr)

    # State
    atr = ATRCalculator(period=14, sample_every=3)
    fut_prices = deque(maxlen=2000)
    opt_prices = deque(maxlen=200)
    obi_series = deque(maxlen=200)
    ltq_series = deque(maxlen=200)
    cvd_vals = deque(maxlen=200)

    # Discover option tokens
    opt_tokens = {t for t in set(tok_arr) if t != FUT_TOKEN}

    brain = get_brain()
    adj = get_learner().get_exit_adjustments()

    trades = []
    current = None
    trade_count = 0
    last_trade_ts = 0.0
    last_trade_won = True
    sig_gen = 0
    sig_pass = 0
    sig_block = defaultdict(int)
    high_water = 0.0
    trail_active = False
    trail_sl = 0.0
    momentum_warn = 0

    for i in range(n):
        token = tok_arr[i]
        price = px_arr[i]
        ts_s = ts_arr[i] / 1e9

        if price <= 0 or not math.isfinite(price):
            continue

        # Option tick → update series
        if token != FUT_TOKEN:
            opt_prices.append(price)
            ltq_series.append(ltq_arr[i])
            obi_series.append(obi_arr[i])
            cvd_vals.append(cvd_arr[i])

            # Monitor trade on option ticks too
            if current and token in opt_tokens:
                elapsed_s = ts_s - current.entry_ts
                elapsed_min = elapsed_s / 60
                gain = price - current.fill_price
                fut_atr = current.atr_at_entry

                # ATR-adaptive params
                sl_pts = max(10.0, min(40.0, fut_atr * 1.5))
                scalp_tp_pts = min(current.fill_price * 0.03, fut_atr * 2.0)
                trail_activate_pts = fut_atr * 1.0
                trail_lock_pts = max(8.0, fut_atr * 0.7)

                # Self-learner overrides (with ATR floors)
                if "scalp_tp_pct" in adj and 0 < adj["scalp_tp_pct"] < 1:
                    scalp_tp_pts = max(scalp_tp_pts, current.fill_price * adj["scalp_tp_pct"])
                if "trail_lock_pct" in adj and 0 < adj["trail_lock_pct"] < 1:
                    trail_lock_pts = max(8.0, current.fill_price * adj["trail_lock_pct"])

                dead_min = float(adj.get("dead_trade_min", 7.0))

                # Track high water
                if price > high_water:
                    high_water = price
                gain_from_high = high_water - current.fill_price

                # Trail activation
                if gain_from_high >= trail_activate_pts and not trail_active:
                    trail_active = True
                if trail_active:
                    new_trail = high_water - trail_lock_pts
                    if new_trail > trail_sl:
                        trail_sl = new_trail

                # Flow exit (OBI + CVD against position)
                if len(obi_series) > 0 and gain > 0:
                    obi_now = obi_series[-1]
                    cvd_now = cvd_vals[-1] if cvd_vals else 0
                    is_long = current.direction == "LONG"
                    flow_against = (
                        (is_long and obi_now < -0.08) or
                        (not is_long and obi_now > 0.08)
                    )
                    if flow_against:
                        momentum_warn += 1
                        flow_thresh = adj.get("flow_warn_threshold", 7)
                        if momentum_warn >= flow_thresh:
                            _close(current, price, ts_s, f"FLOW_EXIT +{gain:.1f}", trades)
                            current, high_water, trail_active, trail_sl, momentum_warn = None, 0, False, 0, 0
                            last_trade_ts = ts_s
                            last_trade_won = trades[-1].pnl > 0
                            continue
                    else:
                        momentum_warn = max(0, momentum_warn - 1)

                exit_reason = None
                # SL / Trail SL
                effective_sl = trail_sl if trail_active else (current.fill_price - sl_pts)
                if price <= effective_sl:
                    tag = "TRAIL_SL" if trail_active else "SL"
                    exit_reason = f"{tag} {gain:+.1f}"
                # SCALP_TP
                elif gain >= scalp_tp_pts:
                    exit_reason = f"SCALP_TP +{gain:.1f}"
                # DEAD_TRADE
                elif elapsed_min >= dead_min and gain <= 0:
                    exit_reason = f"DEAD_TRADE {dead_min:.0f}min"
                # MAX_HOLD
                elif elapsed_min >= dead_min * 3:
                    exit_reason = f"MAX_HOLD {dead_min*3:.0f}min"

                if exit_reason:
                    _close(current, price, ts_s, exit_reason, trades)
                    current, high_water, trail_active, trail_sl, momentum_warn = None, 0, False, 0, 0
                    last_trade_ts = ts_s
                    last_trade_won = trades[-1].pnl > 0
            continue

        # ── Futures tick ──────────────────────────────────────────────
        atr.update(price)
        fut_prices.append(price)

        if atr.value <= 5.01 or len(fut_prices) < 30:
            continue

        # Skip if trade open
        if current is not None:
            continue

        # Every 5th tick — signal generation
        if len(fut_prices) % 5 != 0:
            continue

        # Need option data
        if not opt_prices:
            continue

        opt_price = opt_prices[-1]
        if opt_price <= 0:
            continue

        # OBI direction
        if not obi_series:
            continue
        obi = obi_series[-1]
        if obi > 0.12:
            direction = "LONG"
        elif obi < -0.12:
            direction = "SHORT"
        else:
            continue

        sig_gen += 1

        # ── FILTER CHAIN ──────────────────────────────────────────────

        # Cooldown
        cooldown = 90.0 if not last_trade_won else 60.0
        if ts_s - last_trade_ts < cooldown:
            sig_block["cooldown"] += 1
            continue

        # Trade cap
        if trade_count >= 75:
            sig_block["trade_cap"] += 1
            continue

        # Premium
        if opt_price > 5000:
            sig_block["premium"] += 1
            continue

        # Spread (2% of premium)
        recent_spread = spread_arr[i] if i < len(spread_arr) else 10
        max_spread = max(5.0, opt_price * 0.02)
        if recent_spread > max_spread:
            sig_block["spread"] += 1
            continue

        # Momentum (0.7× ATR)
        if len(fut_prices) >= 60:
            vel = abs(fut_prices[-1] - fut_prices[-60])
            vel_thresh = max(5.0, atr.value * 0.7)
            if vel < vel_thresh:
                sig_block["momentum"] += 1
                continue

        # Tech score proxy (OBI strength)
        tech = min(100, int(abs(obi) * 100 + 35))
        if tech < 58:
            sig_block["tech_score"] += 1
            continue

        # Brain gating
        if brain.is_loaded():
            try:
                feats = brain._build_live_features(
                    list(opt_prices), None, direction,
                    type('S', (), {'ltq_series': ltq_series, 'prices': opt_prices})()
                )
                if feats:
                    pred, conf = brain._ensemble_predict(feats)
                    brain_dir = {1: "LONG", -1: "SHORT"}.get(pred, "HOLD")
                    if brain_dir != direction and conf >= 0.65:
                        sig_block["brain"] += 1
                        continue
            except Exception:
                pass

        # ── ENTER TRADE ───────────────────────────────────────────────
        sig_pass += 1
        trade_count += 1
        current = SimTrade(
            direction=direction,
            entry_price=opt_price,
            entry_ts=ts_s,
            fill_price=opt_price,
            atr_at_entry=atr.value,
        )
        high_water = opt_price
        trail_active = False
        trail_sl = opt_price - max(10.0, min(40.0, atr.value * 1.5))
        momentum_warn = 0

    # Close any open trade
    if current and opt_prices:
        _close(current, opt_prices[-1], ts_s, "EOD_EXIT", trades)

    return trades, sig_gen, sig_pass, sig_block


def _close(trade, price, ts_s, reason, trades_list):
    trade.exit_price = price
    trade.exit_reason = reason
    trade.hold_seconds = ts_s - trade.entry_ts
    gross = (price - trade.fill_price) * 25
    trade.pnl = round(gross - 84, 2)  # brokerage both sides
    trades_list.append(trade)


def print_results(label, trades, sig_gen, sig_pass, sig_block):
    print(f"\n{'─'*60}")
    print(f"  {label}")
    print(f"{'─'*60}")

    wins = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl <= 0]
    total_pnl = sum(t.pnl for t in trades)

    print(f"\n  Signals: {sig_gen} generated → {sig_pass} passed ({sig_pass/max(sig_gen,1)*100:.0f}%)")
    if sig_block:
        print(f"  Blocked:")
        for k, v in sorted(sig_block.items(), key=lambda x: -x[1]):
            print(f"    {k:20s} {v:5d}")

    print(f"\n  Trades: {len(trades)} | {len(wins)}W {len(losses)}L | WR: {len(wins)/max(len(trades),1)*100:.1f}%")
    print(f"  Net PnL: ₹{total_pnl:+,.0f}")

    if not trades:
        return total_pnl

    # Exit breakdown
    exits = defaultdict(lambda: {"n": 0, "pnl": 0, "w": 0})
    for t in trades:
        k = t.exit_reason.split()[0]
        exits[k]["n"] += 1
        exits[k]["pnl"] += t.pnl
        if t.pnl > 0:
            exits[k]["w"] += 1

    print(f"\n  Exit breakdown:")
    for k, v in sorted(exits.items(), key=lambda x: -x[1]["pnl"]):
        wr = v["w"]/v["n"]*100 if v["n"] else 0
        print(f"    {k:15s} {v['n']:3d}t  WR:{wr:5.1f}%  ₹{v['pnl']:+,.0f}")

    # Hold time
    short = [t for t in trades if t.hold_seconds < 30]
    long_ = [t for t in trades if t.hold_seconds >= 120]
    print(f"\n  Hold <30s: {len(short)}t ₹{sum(t.pnl for t in short):+,.0f}")
    print(f"  Hold >2m:  {len(long_)}t ₹{sum(t.pnl for t in long_):+,.0f}")

    # Extremes
    s = sorted(trades, key=lambda t: t.pnl)
    print(f"\n  Worst: {s[0].exit_reason} ₹{s[0].pnl:+,.0f} ({s[0].hold_seconds:.0f}s)")
    print(f"  Best:  {s[-1].exit_reason} ₹{s[-1].pnl:+,.0f} ({s[-1].hold_seconds:.0f}s)")

    # PnL curve
    running = worst = best = 0
    for t in trades:
        running += t.pnl
        worst = min(worst, running)
        best = max(best, running)
    print(f"\n  Peak: ₹{best:+,.0f} | Trough: ₹{worst:+,.0f} | Final: ₹{running:+,.0f}")

    return total_pnl


if __name__ == "__main__":
    print("=" * 60)
    print("  STRESS TEST — Replay real ticks with all 24 fixes")
    print("=" * 60)

    combined_pnl = 0
    for label, path in [
        ("Day 1 — Apr 1 (flat day, ₹-804 actual)",
         "data/ticks/ticks_20260401.parquet"),
        ("Day 2 — Apr 2 (gap-down -2.47%, ₹+920 actual)",
         "data/ticks/ticks_20260402.parquet"),
    ]:
        trades, sg, sp, sb = run_day(label, path)
        pnl = print_results(label, trades, sg, sp, sb)
        combined_pnl += pnl

    print(f"\n{'='*60}")
    print(f"  COMBINED: ₹{combined_pnl:+,.0f}")
    print(f"  (Actual was: ₹+116)")
    print(f"{'='*60}")
