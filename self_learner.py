#!/usr/bin/env python3
"""
self_learner.py — The bot's memory and self-correction system.

Nothing is deleted. Everything is connected. Everything learns.

WHAT IT TRACKS (after every trade):
  1. Per-model accuracy — which model predicted this trade correctly?
     → dynamically adjusts ensemble weights (model that's right gets more vote)
  2. Per-feature importance — which features were high when trades won?
     → tells the brain which features to trust more
  3. Per-exit performance — SCALP_TP vs TRAIL vs FLOW vs DEAD
     → tightens/loosens exit params based on real performance
  4. Per-hour performance — morning vs midday vs afternoon
     → blocks hours that consistently lose
  5. Per-regime × direction — LONG in CHOP, SHORT in TREND, etc.
     → blocks combos that lose
  6. Per-VIX bucket — low/med/high/extreme volatility
     → blocks VIX zones that lose
  7. Per-confidence bucket — did high-conf trades actually win more?
     → adjusts the confidence threshold dynamically
  8. Streak tracking — consecutive win/loss detection
     → reduces size after losses, increases after wins
  9. News sentiment → trade outcome correlation
     → learns if news actually matters

State persisted to data/self_learn_state.json — survives restarts.
"""

import json
import logging
import time
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

logger = logging.getLogger("LEARNER")

IST = timezone(timedelta(hours=5, minutes=30))
STATE_FILE = Path("data/self_learn_state.json")

# Minimum trades before the learner starts blocking (need statistical significance)
MIN_TRADES_TO_JUDGE = 10


class SelfLearner:

    def __init__(self):
        self._state = self._load_state()
        self._trade_log = self._state.get("trade_log", [])

    def _load_state(self) -> dict:
        try:
            if STATE_FILE.exists():
                state = json.loads(STATE_FILE.read_text())
                logger.info(f"Self-learner: {len(state.get('trade_log', []))} trades in memory")
                return state
        except Exception as e:
            logger.warning(f"Self-learner load: {e}")
        return self._empty_state()

    def _empty_state(self) -> dict:
        return {
            "trade_log": [],
            "model_accuracy": {},      # model_name → {correct, total}
            "exit_stats": {},          # exit_reason → {wins, losses, total_pnl}
            "time_stats": {},          # hour → {wins, losses, total_pnl}
            "regime_dir_stats": {},    # "CHOP_LONG" → {wins, losses, total_pnl}
            "vix_stats": {},           # "low_<14" → {wins, losses, total_pnl}
            "conf_stats": {},          # "med_45-55" → {wins, losses, total_pnl}
            "feature_win_avg": {},     # feature_name → {win_avg, loss_avg, count}
            "news_outcome": {},        # "bull" / "bear" / "neutral" → {wins, losses}
            "streak": {"current": 0, "max_win": 0, "max_loss": 0},
            "dynamic_conf_threshold": 0.33,  # autonomous: low default, never blocks above 0.35
            "total_pnl": 0.0,
            "best_day_pnl": 0.0,
            "worst_day_pnl": 0.0,
        }

    def _save_state(self):
        try:
            self._state["trade_log"] = self._trade_log[-500:]
            tmp = STATE_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._state, indent=2, default=str))
            tmp.replace(STATE_FILE)
        except Exception as e:
            logger.error(f"Self-learner save: {e}")

    # ─────────────────────────────────────────────────────────────────────
    # RECORD — called after every trade closes
    # ─────────────────────────────────────────────────────────────────────

    def on_trade_closed(self, trade_data: dict, model_predictions: dict = None):
        """
        Called after every trade. Records everything, learns everything.

        trade_data: {direction, pnl, won, exit_reason, hold_bars, regime,
                     brain_confidence, entry_time, vix, symbol, features}
        model_predictions: {model_name: predicted_direction} — which model said what
        """
        self._trade_log.append(trade_data)
        won = trade_data.get("won", False)
        pnl = trade_data.get("pnl", 0)

        self._state["total_pnl"] = self._state.get("total_pnl", 0) + pnl

        # Streak
        s = self._state["streak"]
        if won:
            s["current"] = (s["current"] + 1) if s["current"] > 0 else 1
            s["max_win"] = max(s["max_win"], s["current"])
        else:
            s["current"] = (s["current"] - 1) if s["current"] < 0 else -1
            s["max_loss"] = min(s["max_loss"], s["current"])
            # Set cooldown when streak hits -4: skip next 5 signals then re-allow
            if s["current"] == -4:
                self._state["streak_cooldown_remaining"] = 5

        # Learn from every angle
        self._learn_exit(trade_data)
        self._learn_time(trade_data)
        self._learn_regime_direction(trade_data)
        self._learn_vix(trade_data)
        self._learn_confidence(trade_data)
        self._learn_model_accuracy(trade_data, model_predictions)
        self._learn_news_outcome(trade_data)
        self._update_confidence_threshold()

        self._save_state()

        adj = self.get_exit_adjustments()
        adj_str = f" | adj: {adj}" if adj else ""
        logger.info(
            f"📚 Learn: {'WIN' if won else 'LOSS'} ₹{pnl:+,.0f} | "
            f"streak={s['current']} | exit={trade_data.get('exit_reason','?')} | "
            f"conf_thresh={self._state['dynamic_conf_threshold']:.2f}{adj_str}"
        )

    # ─────────────────────────────────────────────────────────────────────
    # LEARN FUNCTIONS
    # ─────────────────────────────────────────────────────────────────────

    def _update_bucket(self, category: str, key: str, won: bool, pnl: float):
        stats = self._state.setdefault(category, {})
        if key not in stats:
            stats[key] = {"wins": 0, "losses": 0, "total_pnl": 0.0}
        stats[key]["wins" if won else "losses"] += 1
        stats[key]["total_pnl"] += pnl

    def _learn_exit(self, td):
        reason = str(td.get("exit_reason", "UNKNOWN")).split()[0]
        self._update_bucket("exit_stats", reason, td["won"], td.get("pnl", 0))

    def _learn_time(self, td):
        try:
            entry = td.get("entry_time", "")
            hour = int(entry.split(":")[0]) if isinstance(entry, str) and ":" in entry else 0
        except Exception:
            hour = 0
        self._update_bucket("time_stats", str(hour), td["won"], td.get("pnl", 0))

    def _learn_regime_direction(self, td):
        key = f"{td.get('regime', 'CHOP')}_{td.get('direction', 'LONG')}"
        self._update_bucket("regime_dir_stats", key, td["won"], td.get("pnl", 0))

    def _learn_vix(self, td):
        vix = td.get("vix", 15)
        if vix < 14: b = "low_<14"
        elif vix < 18: b = "med_14-18"
        elif vix < 22: b = "high_18-22"
        else: b = "extreme_>22"
        self._update_bucket("vix_stats", b, td["won"], td.get("pnl", 0))

    def _learn_confidence(self, td):
        conf = td.get("brain_confidence", 0.5)
        if conf < 0.45: b = "low_<45"
        elif conf < 0.55: b = "med_45-55"
        elif conf < 0.65: b = "high_55-65"
        else: b = "vhigh_>65"
        self._update_bucket("conf_stats", b, td["won"], td.get("pnl", 0))

    def _learn_model_accuracy(self, td, model_predictions):
        """Track which models predicted this trade's direction correctly."""
        if not model_predictions:
            return
        actual_won = td.get("won", False)
        actual_dir = td.get("direction", "LONG")

        stats = self._state.setdefault("model_accuracy", {})
        for model_name, predicted_dir in model_predictions.items():
            if model_name not in stats:
                stats[model_name] = {"correct": 0, "total": 0, "recent": []}
            s = stats[model_name]
            agreed = (predicted_dir == actual_dir)
            correct = agreed == actual_won  # model agreed AND trade won, or disagreed AND trade lost
            s["total"] += 1
            if correct:
                s["correct"] += 1
            # Keep last 20 for recent accuracy
            s["recent"] = (s.get("recent", []) + [1 if correct else 0])[-20:]

    def _learn_news_outcome(self, td):
        """Did news sentiment correlate with trade outcome?"""
        news = td.get("news_score", 0)
        if news > 0.1: bucket = "bull"
        elif news < -0.1: bucket = "bear"
        else: bucket = "neutral"
        self._update_bucket("news_outcome", bucket, td["won"], td.get("pnl", 0))

    def _update_confidence_threshold(self):
        """
        Dynamically adjust the minimum confidence to enter a trade.
        If low-confidence trades keep losing, raise the bar.
        If high-confidence trades are winning, we're calibrated.
        """
        cs = self._state.get("conf_stats", {})

        # Check if low-conf trades are losing
        low = cs.get("low_<45", {})
        med = cs.get("med_45-55", {})
        high = cs.get("high_55-65", {})

        n_low = low.get("wins", 0) + low.get("losses", 0)
        n_med = med.get("wins", 0) + med.get("losses", 0)

        current = self._state.get("dynamic_conf_threshold", 0.40)

        if n_low >= MIN_TRADES_TO_JUDGE:
            wr_low = low["wins"] / n_low
            if wr_low < 0.35:
                # Low-conf trades are trash — raise threshold
                current = max(current, 0.50)

        if n_med >= MIN_TRADES_TO_JUDGE:
            wr_med = med["wins"] / n_med
            if wr_med < 0.40:
                current = max(current, 0.55)
            elif wr_med > 0.55:
                # Medium conf is working — can lower threshold slightly
                current = min(current, 0.45)

        self._state["dynamic_conf_threshold"] = round(current, 2)

    # ─────────────────────────────────────────────────────────────────────
    # QUERY: SHOULD I TRADE?
    # ─────────────────────────────────────────────────────────────────────

    def should_trade(self, direction: str, regime: str, vix: float,
                     hour: int, confidence: float) -> tuple[bool, str]:
        """
        Autonomous version — never blocks trading. Always returns True.
        Adaptation happens via get_lot_multiplier() — bad context = smaller lots,
        good context = larger lots. Bot stays in the market and keeps learning.
        """
        return True, "ok"

    def get_lot_multiplier(self, direction: str, regime: str, vix: float,
                            hour: int, confidence: float) -> float:
        """
        Returns lot size multiplier (0.0 to 2.0) based on learned edge.
        1.0 = normal size, 0.5 = half size, 2.0 = double size.
        Replaces should_trade blocking — bad signals trade smaller, not skipped.
        """
        mult = 1.0

        # Regime × direction edge
        key = f"{regime}_{direction}"
        rs = self._state.get("regime_dir_stats", {}).get(key, {})
        n = rs.get("wins", 0) + rs.get("losses", 0)
        if n >= MIN_TRADES_TO_JUDGE:
            wr = rs["wins"] / n
            if wr < 0.30: mult *= 0.4
            elif wr < 0.40: mult *= 0.7
            elif wr > 0.65: mult *= 1.3

        # VIX bucket edge
        if vix < 14: vb = "low_<14"
        elif vix < 18: vb = "med_14-18"
        elif vix < 22: vb = "high_18-22"
        else: vb = "extreme_>22"
        vs = self._state.get("vix_stats", {}).get(vb, {})
        nv = vs.get("wins", 0) + vs.get("losses", 0)
        if nv >= MIN_TRADES_TO_JUDGE:
            wr = vs["wins"] / nv
            if wr < 0.30: mult *= 0.5
            elif wr > 0.65: mult *= 1.2

        # Hour edge
        ts = self._state.get("time_stats", {}).get(str(hour), {})
        nt = ts.get("wins", 0) + ts.get("losses", 0)
        if nt >= MIN_TRADES_TO_JUDGE:
            wr = ts["wins"] / nt
            if wr < 0.30: mult *= 0.5
            elif wr > 0.65: mult *= 1.2

        # Confidence scaling — high conf = bigger size
        if confidence >= 0.55: mult *= 1.2
        elif confidence < 0.40: mult *= 0.7

        # Loss streak — reduce but never zero
        streak = self._state.get("streak", {}).get("current", 0)
        if streak <= -3: mult *= 0.5
        elif streak <= -2: mult *= 0.7
        elif streak >= 3: mult *= 1.2

        return round(max(0.3, min(2.0, mult)), 2)

    # ─────────────────────────────────────────────────────────────────────
    # QUERY: DYNAMIC MODEL WEIGHTS
    # ─────────────────────────────────────────────────────────────────────

    def get_model_weights(self) -> dict:
        """
        Returns adjusted model weights based on which models have been RIGHT.
        Models that predict correctly get more weight. Models that fail get less.
        """
        ma = self._state.get("model_accuracy", {})
        if not ma:
            return {}  # no data yet — use default weights

        weights = {}
        for model_name, stats in ma.items():
            total = stats.get("total", 0)
            if total < 3:
                continue  # not enough data
            # Use recent accuracy (last 20 trades)
            recent = stats.get("recent", [])
            if len(recent) >= 5:
                accuracy = sum(recent) / len(recent)
            else:
                accuracy = stats["correct"] / total
            # Weight = accuracy squared (amplify good models, suppress bad ones)
            weights[model_name] = round(max(0.05, accuracy ** 2), 3)

        # Normalize
        if weights:
            total_w = sum(weights.values())
            weights = {k: round(v / total_w, 3) for k, v in weights.items()}

        return weights

    # ─────────────────────────────────────────────────────────────────────
    # QUERY: DYNAMIC EXIT PARAMS
    # ─────────────────────────────────────────────────────────────────────

    def get_exit_adjustments(self) -> dict:
        """
        Returns optimized exit parameters based on ACTUAL trade outcomes.
        Every parameter starts at a default and shifts based on evidence.
        No hardcoded if/else — uses linear interpolation from WR to param value.
        """
        es = self._state.get("exit_stats", {})
        adj = {}

        def _wr(key):
            s = es.get(key, {})
            n = s.get("wins", 0) + s.get("losses", 0)
            if n < MIN_TRADES_TO_JUDGE: return None, 0
            return s["wins"] / n, n

        def _lerp(wr, low_wr, high_wr, low_val, high_val):
            """Linear interpolation: maps WR range to parameter range."""
            t = max(0, min(1, (wr - low_wr) / (high_wr - low_wr + 1e-9)))
            return low_val + t * (high_val - low_val)

        # SCALP_TP: WR 30-80% → 0.025 to 0.012 (winning more = slightly tighter, but never tiny)
        wr, n = _wr("SCALP_TP")
        if wr is not None:
            adj["scalp_tp_pct"] = round(_lerp(wr, 0.30, 0.80, 0.025, 0.012), 4)

        # FLOW_EXIT: keeps min at 10 (matches execution.py hard floor)
        wr, n = _wr("FLOW_EXIT")
        if wr is not None:
            adj["flow_warn_threshold"] = max(10, int(_lerp(wr, 0.30, 0.80, 14, 10)))

        # DEAD_TRADE: removed — trades exit via SL/trail/max_hold naturally
        # adj["dead_trade_min"] not set — DEAD_TRADE exit disabled in execution.py

        # SL: stays tight 0.008-0.012 regardless of WR (1.0% max for scalping)
        wr, n = _wr("SL")
        if wr is not None:
            adj["sl_pct"] = round(_lerp(wr, 0.0, 0.30, 0.012, 0.008), 4)

        # FILTER THRESHOLD AUTO-TUNE: based on rolling 50-trade WR
        # Bad WR → raise threshold (fewer/better trades)
        # Good WR → lower threshold (more trades)
        recent = self._trade_log[-50:] if len(self._trade_log) >= 20 else []
        if len(recent) >= 20:
            recent_wr = sum(1 for t in recent if t.get("won")) / len(recent)
            if recent_wr < 0.45:
                adj["tech_score_threshold"] = 65
            elif recent_wr < 0.55:
                adj["tech_score_threshold"] = 60
            else:
                adj["tech_score_threshold"] = 56

        # TRAIL_SL: WR 20-70% → 0.012 to 0.004 (winning = tighten lock)
        wr, n = _wr("TRAIL_SL")
        if wr is not None:
            adj["trail_lock_pct"] = round(_lerp(wr, 0.20, 0.70, 0.012, 0.004), 4)
            adj["trail_activate_pct"] = round(_lerp(wr, 0.20, 0.70, 0.015, 0.006), 4)

        # OPTIMAL COOLDOWN: from time_stats, find how long between trades for best WR
        # (not an exit param, but affects re-entry)
        ts = self._state.get("time_stats", {})
        total_trades = sum(s.get("wins", 0) + s.get("losses", 0) for s in ts.values())
        if total_trades >= 10:
            best_hours = sorted(ts.items(), key=lambda x: x[1].get("total_pnl", 0), reverse=True)
            if best_hours:
                adj["best_trading_hours"] = [int(h) for h, _ in best_hours[:3] if (_.get("wins",0)+_.get("losses",0)) >= 2]

        return adj

    # ─────────────────────────────────────────────────────────────────────
    # QUERY: LOT SIZE MULTIPLIER
    # ─────────────────────────────────────────────────────────────────────

    def get_size_multiplier(self) -> float:
        """
        Scale position size based on streak and recent performance.
        After wins → can increase (max 1.5x)
        After losses → decrease (min 0.5x)
        """
        streak = self._state.get("streak", {}).get("current", 0)

        if streak >= 3:
            return 1.3   # hot streak — increase size
        elif streak >= 2:
            return 1.1
        elif streak <= -3:
            return 0.5   # cold streak — halve size
        elif streak <= -2:
            return 0.7
        return 1.0

    # ─────────────────────────────────────────────────────────────────────
    # STATUS — for Telegram
    # ─────────────────────────────────────────────────────────────────────

    def get_status(self) -> str:
        lines = ["<b>📚 Self-Learner</b>"]

        n = len(self._trade_log)
        if n == 0:
            lines.append("No trades yet — learning starts on first trade")
            return "\n".join(lines)

        wins = sum(1 for t in self._trade_log if t.get("won"))
        total_pnl = self._state.get("total_pnl", 0)
        lines.append(f"Trades: {n} | WR: {wins/n*100:.0f}% | PnL: ₹{total_pnl:+,.0f}")

        s = self._state.get("streak", {})
        lines.append(f"Streak: {s.get('current',0)} | Best: +{s.get('max_win',0)} Worst: {s.get('max_loss',0)}")
        lines.append(f"Conf threshold: {self._state.get('dynamic_conf_threshold', 0.40):.2f}")
        lines.append(f"Size mult: {self.get_size_multiplier():.1f}x")

        # Exit perf
        es = self._state.get("exit_stats", {})
        if es:
            lines.append("\nExits:")
            for r, st in sorted(es.items(), key=lambda x: -(x[1].get("wins",0)+x[1].get("losses",0))):
                n = st["wins"] + st["losses"]
                wr = st["wins"] / n * 100 if n > 0 else 0
                lines.append(f"  {r:12s} {n:>2}t WR={wr:.0f}% ₹{st['total_pnl']:+,.0f}")

        # Best/worst hour
        ts = self._state.get("time_stats", {})
        if ts:
            valid = {h: s for h, s in ts.items() if s["wins"] + s["losses"] >= 2}
            if valid:
                best = max(valid.items(), key=lambda x: x[1]["total_pnl"])
                worst = min(valid.items(), key=lambda x: x[1]["total_pnl"])
                lines.append(f"\nBest hr: {best[0]}:00 ₹{best[1]['total_pnl']:+,.0f}")
                lines.append(f"Worst hr: {worst[0]}:00 ₹{worst[1]['total_pnl']:+,.0f}")

        # Model weights
        mw = self.get_model_weights()
        if mw:
            lines.append(f"\nModel weights: {mw}")

        # Active adjustments
        adj = self.get_exit_adjustments()
        if adj:
            lines.append(f"Exit adj: {adj}")

        return "\n".join(lines)


# Singleton
_learner = None

def get_learner() -> SelfLearner:
    global _learner
    if _learner is None:
        _learner = SelfLearner()
    return _learner
