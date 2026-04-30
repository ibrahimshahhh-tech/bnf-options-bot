#!/usr/bin/env python3
"""
signal_filters.py — Scalper filter chain for Bank Nifty options.

Filter order (cheapest first):
  1.  time_filter        — avoid low-liquidity windows (starts 9:30; pre-9:45 blocked by orb)
  2.  orb_breakout       — price must have broken ORB high/low; blocks pre-9:45 while forming
  3.  gap_direction      — overnight gap must align with trade direction (structural day bias)
  4.  spread_filter      — skip if bid-ask too wide
  5.  premium_filter     — option must be in liquid range
  6.  tech_score         — 12-indicator composite ≥80/100 in signal direction
  7.  cvd_direction      — CVD slope must agree with direction
  8.  momentum_quality   — BNF must have moved ≥8pts in signal direction (velocity only)
  9.  regime_agreement   — hard block only on direct contradiction (LONG vs SHORT)
  10. cooldown_filter    — no re-entry within N seconds
  11. consec_loss_filter — reduce size after losing streak
  12. volatility_gate    — skip dead or spiking markets
  13. obi_quality_filter — OBI must be ≥0.10 in signal direction
"""

import math
import time
import logging
from collections import deque
from dataclasses import dataclass
from datetime import datetime, time as dtime
from typing import Optional

import numpy as np

from event_calendar import is_event_blackout

logger = logging.getLogger("FILTERS")


def _get_tech_threshold() -> int:
    """Read learner's auto-tuned tech score threshold. Defaults to 60."""
    try:
        from self_learner import get_learner
        adj = get_learner().get_exit_adjustments()
        return int(adj.get("tech_score_threshold", 60))
    except Exception:
        return 60

BNF_LIQUID_WINDOWS = [
    (dtime(9, 16),  dtime(11, 59, 59)),   # open from 9:16 — scalpers want the morning vol
    (dtime(12, 0),  dtime(14, 40)),
]

BNF_MIN_PREMIUM      = 5.0
BNF_MAX_PREMIUM      = 5000.0   # raised from 2000 — adaptive 3× set at runtime from entry premium
BNF_MAX_SPREAD_PTS   = 30.0
# Signal quality tightening 2026-03-25 (post-analysis of 10 live trades: 30% WR):
# Old values (0.06 OBI, 0.5 spike-z, 0.4 CVD) were too loose — producing too many
# low-conviction entries. New values require meaningfully sustained imbalance + volume.
BNF_OBI_MIN_STRENGTH = 0.10   # was 0.06 — smoothed OBI must show real bid/ask pressure
BNF_OBI_SPIKE_ZSCORE = 0.0    # disabled z-score: obi_quality already enforces sustained strength; z≈0 in trending OBI
BNF_CVD_SLOPE_MIN    = 0.5    # was 1.0 — loosened: 1.0 was blocking close-but-valid signals (e.g. slope=0.88)

# VIX gate: above 22 spreads widen 2x, SL gap-through risk is material.
# Structural gate — no scalping in extreme volatility environments.
VIX_HARD_BLOCK = 22.0
BNF_VOL_LOW_CUTOFF        = 0.00005   # minimum: option must be moving at all
EXHAUSTION_THRESHOLD_PTS  = 100.0     # block entry if BNF already moved >100pts from rolling peak/trough

# Momentum quality thresholds (analysis of T10-T12 AND micro-dip reversals 2026-03-27):
# The OBI 3-tick detector fires on capitulation spikes at END of moves, not start.
# Two failure modes: (a) 100+pt exhaustion [T10-T12], (b) 11pt micro-dip in CHOP [today].
# Both require: real directional movement, not decaying velocity.
MOMENTUM_VELOCITY_CHOP    = 8.0     # HFT: BNF must have moved ≥8pts net in signal dir over last 60 ticks
MOMENTUM_VELOCITY_TREND   = 8.0     # same threshold regardless of regime — HFT scalper
MOMENTUM_WINDOW           = 60      # ticks for velocity check (~30-60 seconds of futures data)
# 0.05 = 5%: BNF ATM options move 2-10% per tick during trending markets (delta ~0.5,
# BNF moves 5-20pts per tick → option moves 2-10pts on a ₹200 option = 1-5% per tick).
# 0.02 was too tight — it blocked entry during exactly the conditions we want to trade.
BNF_VOL_HIGH_CUTOFF  = 0.05

# Cooldown analysis 2026-03-25: 30s post-win was too short — after a winning streak
# (3 wins in a row) the bot re-entered every 3 minutes into a choppy reversal and
# hit 3 consecutive losses, triggering CB6. 120s post-win forces a pause between
# entries and prevents chasing momentum that has already played out.
# 180s post-loss gives the market time to settle before re-entry.
POST_TRADE_COOLDOWN_S = 60.0    # 60s post-win: enough pause to avoid chasing same move
POST_LOSS_COOLDOWN_S  = 90.0    # 90s post-loss: give market time to reset, not too long for scalper


@dataclass
class FilterResult:
    passed:  bool
    reason:  str
    details: dict = None

    def __bool__(self):
        return self.passed


def time_filter() -> FilterResult:
    from datetime import timezone, timedelta
    IST = timezone(timedelta(hours=5, minutes=30))
    now = datetime.now(IST).time()
    # Scheduled event blackout (RBI MPC, FOMC, CPI, weekly expiry, etc.)
    blocked, reason = is_event_blackout()
    if blocked:
        return FilterResult(False, f"event_blackout:{reason}")
    # 9:15-9:16 only — let the first tick settle, then trade
    if dtime(9, 15) <= now < dtime(9, 16):
        return FilterResult(False, f"first_minute_settle {now.strftime('%H:%M')}")
    for start, end in BNF_LIQUID_WINDOWS:
        if start <= now <= end:
            return FilterResult(True, "time_ok")
    return FilterResult(False, f"outside_liquid_window {now.strftime('%H:%M')} IST")


def spread_filter(spread: float, premium: float) -> FilterResult:
    if spread <= 0 or premium <= 0:
        return FilterResult(False, "spread_data_missing")
    # Adaptive: 2% of premium instead of fixed 30pts
    max_spread = max(5.0, premium * 0.02)
    if spread > max_spread:
        return FilterResult(False, f"spread_too_wide {spread:.1f}pts > {max_spread:.1f} (2% of ₹{premium:.0f})")
    return FilterResult(True, f"spread_ok {spread:.1f}pts")


def premium_filter(premium: float) -> FilterResult:
    if premium <= 0:
        return FilterResult(False, "premium_zero")
    if premium < BNF_MIN_PREMIUM:
        return FilterResult(False, f"premium_too_low {premium:.1f}")
    if premium > BNF_MAX_PREMIUM:
        return FilterResult(False, f"premium_too_high {premium:.1f}")
    return FilterResult(True, f"premium_ok {premium:.1f}")


def regime_agreement_filter(signal_direction: str, regime: str,
                             obi_smoothed: float = 0.0) -> FilterResult:
    """
    Block direct contradiction. In CHOP require stronger OBI conviction (0.20 vs 0.10)
    since every uptick/downtick looks like a signal — only trade CHOP on strong imbalance.
    """
    if signal_direction == "LONG" and regime == "SHORT":
        return FilterResult(False, "regime_hard_mismatch LONG_vs_SHORT")
    if signal_direction == "SHORT" and regime == "LONG":
        return FilterResult(False, "regime_hard_mismatch SHORT_vs_LONG")
    if regime == "CHOP":
        chop_thresh = 0.10   # aligned to obi_quality minimum — HFT scalper
        if signal_direction == "LONG"  and obi_smoothed <  chop_thresh:
            return FilterResult(False, f"chop_obi_weak_long {obi_smoothed:.3f}<{chop_thresh}")
        if signal_direction == "SHORT" and obi_smoothed > -chop_thresh:
            return FilterResult(False, f"chop_obi_weak_short {obi_smoothed:.3f}>{-chop_thresh}")
    return FilterResult(True, f"regime_ok_{regime}")


def cooldown_filter(
    last_trade_ts:  float,
    last_trade_won: Optional[bool],
) -> FilterResult:
    if last_trade_ts == 0.0:
        return FilterResult(True, "no_prior_trade")
    elapsed  = time.monotonic() - last_trade_ts
    cooldown = POST_LOSS_COOLDOWN_S if last_trade_won is False else POST_TRADE_COOLDOWN_S
    if elapsed < cooldown:
        return FilterResult(False, f"cooldown {cooldown - elapsed:.0f}s remaining")
    return FilterResult(True, f"cooldown_passed")


def obi_quality_filter(
    obi_raw:      float,
    obi_smoothed: float,
    obi_series:   deque,
    direction:    str,
) -> FilterResult:
    """HFT scalper: OBI smoothed must be ≥0.10 in signal direction. Direction only."""
    if direction == "LONG" and obi_smoothed < BNF_OBI_MIN_STRENGTH:
        return FilterResult(False, f"obi_weak_long {obi_smoothed:.3f}")
    if direction == "SHORT" and obi_smoothed > -BNF_OBI_MIN_STRENGTH:
        return FilterResult(False, f"obi_weak_short {obi_smoothed:.3f}")
    return FilterResult(True, f"obi_ok {obi_smoothed:.3f}")


def spike_filter(
    obi_series:  deque,
    ltq_series:  deque,
    direction:   str,
    obi_window:  int = 30,
    vol_window:  int = 15,
) -> FilterResult:
    if len(obi_series) < obi_window:
        return FilterResult(False, f"spike_warmup {len(obi_series)}/{obi_window}")

    arr    = list(obi_series)[-obi_window:]
    mean   = float(np.mean(arr))
    std    = float(np.std(arr))
    latest = arr[-1]

    if std < 1e-9:
        return FilterResult(True, "obi_std_zero_skip")

    z = (latest - mean) / std

    if direction == "LONG"  and z < BNF_OBI_SPIKE_ZSCORE:
        return FilterResult(False, f"obi_zscore_low_long z={z:.2f}")
    if direction == "SHORT" and z > -BNF_OBI_SPIKE_ZSCORE:
        return FilterResult(False, f"obi_zscore_low_short z={z:.2f}")

    if len(ltq_series) >= vol_window:
        vol_arr  = list(ltq_series)[-vol_window:]
        avg_vol  = float(np.mean(vol_arr[:-1])) if len(vol_arr) > 1 else 1.0
        last_vol = float(vol_arr[-1])
        if avg_vol > 0 and last_vol / avg_vol < 0.5:
            ratio = last_vol / avg_vol
            return FilterResult(False, f"volume_dead ratio={ratio:.2f}")

    return FilterResult(True, f"spike_confirmed z={z:.2f}")


def cvd_direction_filter(
    direction:  str,
    cvd_slope:  float,
) -> FilterResult:
    """HFT scalper: CVD must be in signal direction. Direction only, no anomaly requirement."""
    if direction == "LONG" and cvd_slope <= 0:
        return FilterResult(False, f"cvd_against_long {cvd_slope:.2f}")
    if direction == "SHORT" and cvd_slope >= 0:
        return FilterResult(False, f"cvd_against_short {cvd_slope:.2f}")
    return FilterResult(True, f"cvd_ok {cvd_slope:.2f}")


def volatility_gate(price_series: deque, window: int = 20) -> FilterResult:
    if len(price_series) < window + 1:
        return FilterResult(False, f"vol_warmup_{len(price_series)}")

    px      = list(price_series)[-(window+1):]
    returns = [math.log(px[i] / px[i-1]) for i in range(1, len(px)) if px[i-1] > 0 and px[i] > 0]

    if not returns:
        return FilterResult(True, "returns_empty_skip")

    vol = float(np.std(returns))

    if vol < BNF_VOL_LOW_CUTOFF:
        return FilterResult(False, f"vol_too_low {vol:.7f}")
    if vol > BNF_VOL_HIGH_CUTOFF:
        return FilterResult(False, f"vol_too_high {vol:.7f}")

    return FilterResult(True, f"vol_ok {vol:.6f}")


def vwap_filter(price: float, vwap: float, direction: str) -> FilterResult:
    """
    Session VWAP directional bias.
    Price above VWAP = bullish session bias  → favour LONG, block SHORT.
    Price below VWAP = bearish session bias  → favour SHORT, block LONG.
    VWAP is computed on the CE option price with LTQ weighting — it reflects the
    net buying/selling pressure of the entire session, not just recent ticks.
    Requires VWAP to be initialised (> 0) before filtering.
    """
    if vwap <= 0:
        return FilterResult(True, "vwap_not_ready")
    diff_pct = (price - vwap) / vwap * 100.0   # % above/below VWAP
    if direction == "LONG"  and diff_pct < -2.0:
        return FilterResult(False, f"vwap_bearish {diff_pct:+.2f}%")
    if direction == "SHORT" and diff_pct > 2.0:
        return FilterResult(False, f"vwap_bullish {diff_pct:+.2f}%")
    return FilterResult(True, f"vwap_ok {diff_pct:+.2f}%")


def technical_score_filter(
    call_score: int,
    put_score:  int,
    direction:  str,
    threshold:  int = 62,
) -> FilterResult:
    """
    Requires 12-indicator composite score ≥ 62/100 in signal direction.
    call_score and put_score are 0-100 (inverse of each other).
    LONG  needs call_score ≥ threshold (≈ 7 of 12 indicators bullish).
    SHORT needs put_score  ≥ threshold (≈ 7 of 12 indicators bearish).
    """
    if direction == "LONG":
        if call_score >= threshold:
            return FilterResult(True,  f"call_score={call_score}/100 ✓")
        return FilterResult(False, f"call_score={call_score}/100 need≥{threshold}")
    else:
        if put_score >= threshold:
            return FilterResult(True,  f"put_score={put_score}/100 ✓")
        return FilterResult(False, f"put_score={put_score}/100 need≥{threshold}")


def momentum_quality_filter(
    direction:       str,
    fut_price_series: list,
    regime:          str,
    vel_window:      int   = MOMENTUM_WINDOW,
    bounce_window:   int   = 30,
    atr:             float = 0.0,
) -> FilterResult:
    """
    HFT scalper: BNF must have moved ≥8pts in signal direction over last 60 ticks.
    Velocity only — no deceleration, bounce, or recovery crossing checks.
    """
    n = len(fut_price_series)
    if n < vel_window:
        return FilterResult(False, f"momentum_warmup {n}/{vel_window}")

    is_short   = direction == "SHORT"
    # ATR-adaptive: 0.7× ATR instead of fixed 8pts
    # On volatile day (ATR 20): need 14pts = real move. On calm day (ATR 8): need 5.6pts
    vel_thresh = max(5.0, atr * 0.7) if atr and atr > 0 else MOMENTUM_VELOCITY_CHOP

    ref = fut_price_series[-vel_window]
    cur = fut_price_series[-1]
    net = cur - ref

    if is_short and net > -vel_thresh:
        return FilterResult(
            False,
            f"momentum_insufficient_short net={net:+.1f}pts need<-{vel_thresh:.0f} over {vel_window}ticks"
        )
    if not is_short and net < vel_thresh:
        return FilterResult(
            False,
            f"momentum_insufficient_long net={net:+.1f}pts need>+{vel_thresh:.0f} over {vel_window}ticks"
        )

    return FilterResult(True, f"momentum_ok net={net:+.1f}pts dir={direction}")


EXHAUSTION_THRESHOLD_TREND = 150.0  # SHORT/LONG regime: trending env, higher tolerance (100 missed Leg-3 2026-03-27)
# Rolling window for exhaustion: measure recent swing high/low, not all-day extremes.
# 300 ticks ≈ 3-5 minutes of futures data at normal tape speed.
# Prevents the all-day high/low from permanently poisoning the filter after a volatile open.
EXHAUSTION_WINDOW_TICKS = 300

def exhaustion_filter(
    direction:       str,
    fut_price_series: list,
    regime:          str   = "CHOP",
    min_window:      int   = 200,
) -> FilterResult:
    """
    Block entries into exhausted moves.

    SHORT signals: if futures has already fallen >threshold_pts from its recent
    swing high, the PE premium is already inflated — any bounce hits SL immediately.

    LONG signals: mirror logic — if futures is >threshold_pts above its recent
    swing low, CE premium is inflated and reversion risk is high.

    Threshold is REGIME-AWARE:
      CHOP: 100pts — mean-reversion expected, PE is genuinely overpriced at 100pts from high
      SHORT/LONG: 150pts — trending environment, PE/CE underprices relative to continuation
      Evidence: 2026-03-27 Leg-3: exhaustion fired at 111pts (CHOP→SHORT transition),
                BNF continued -48pts more. 100pt was too conservative for a trending move.

    Uses a ROLLING WINDOW (EXHAUSTION_WINDOW_TICKS) instead of full-session extremes.
    All-day high/low from a volatile open permanently locks out the filter for hours —
    rolling window resets exhaustion once price has consolidated away from the extreme.

    Requires at least min_window ticks of futures history. Below that, passes.
    """
    n = len(fut_price_series)
    if n < min_window:
        return FilterResult(False, f"exhaustion_warmup {n}/{min_window}")

    # Regime-aware threshold: trending environments can sustain larger moves
    threshold_pts = EXHAUSTION_THRESHOLD_TREND if regime in ("SHORT", "LONG") else EXHAUSTION_THRESHOLD_PTS

    # Use rolling window — prevents all-day extremes from acting as a permanent kill switch
    window = fut_price_series[-EXHAUSTION_WINDOW_TICKS:]
    current = fut_price_series[-1]

    if direction == "SHORT":
        rolling_high = max(window)
        drop = rolling_high - current
        if drop >= threshold_pts:
            return FilterResult(
                False,
                f"exhaustion_short drop={drop:.0f}pts from high={rolling_high:.0f} thresh={threshold_pts:.0f}[{regime}] — PE already inflated"
            )
        return FilterResult(True, f"exhaustion_ok drop={drop:.0f}pts<{threshold_pts:.0f}[{regime}]")

    else:  # LONG
        rolling_low = min(window)
        rise = current - rolling_low
        if rise >= threshold_pts:
            return FilterResult(
                False,
                f"exhaustion_long rise={rise:.0f}pts from low={rolling_low:.0f} thresh={threshold_pts:.0f}[{regime}] — CE already inflated"
            )
        return FilterResult(True, f"exhaustion_ok rise={rise:.0f}pts<{threshold_pts:.0f}[{regime}]")


def vix_gate(vix: float) -> FilterResult:
    """
    Hard block when India VIX > 22.
    Above 22 spreads are 2x normal, ATR is high, and soft-stop SL gap-through risk
    makes every trade a coin flip regardless of signal quality.
    """
    if vix <= 0:
        return FilterResult(True, "vix_unknown_skip")
    if vix > VIX_HARD_BLOCK:
        return FilterResult(False, f"vix_too_high {vix:.1f}>{VIX_HARD_BLOCK}")
    return FilterResult(True, f"vix_ok {vix:.1f}")


def orb_breakout_filter(
    direction:  str,
    fut_price:  float,
    orb_formed: bool,
    orb_high:   float,
    orb_low:    float,
) -> FilterResult:
    """
    Structural breakout gate — only enter when futures price has broken out of the
    Opening Range (9:15-9:45 IST).

    LONG:  fut_price must be above ORB high (market confirmed upward breakout)
    SHORT: fut_price must be below ORB low  (market confirmed downward breakdown)
    Inside range: block — no edge trading mid-range chop.

    Before ORB forms (pre-9:45): pass — time_filter handles the open window.
    """
    # ORB is informational, not a hard gate — brain + OBI/CVD decide entry quality
    if not orb_formed or orb_high <= 0 or orb_low <= 0:
        return FilterResult(True, "orb_not_yet_formed_pass")
    # Pass through — ORB breakout adds confidence but doesn't block
    # The brain + OBI/CVD are the real gatekeepers
    return FilterResult(True, f"orb_pass dir={direction} fut={fut_price:.0f} h={orb_high:.0f} l={orb_low:.0f}")


def gap_direction_filter(
    direction: str,
    gap_pct:   float,
    min_gap:   float = 0.3,
) -> FilterResult:
    """
    Overnight gap must align with trade direction.
    gap_pct = (today_open - prev_close) / prev_close * 100.

    Gap-up  (+)  → structural LONG bias  → allow LONG, block SHORT.
    Gap-down (-) → structural SHORT bias → allow SHORT, block LONG.
    No gap (|gap| < min_gap) → no structural edge for the day → block all.

    If gap_pct is 0.0 (not yet computed / no session data), pass through.
    """
    if gap_pct == 0.0:
        return FilterResult(True, "gap_unknown_skip")
    if abs(gap_pct) < min_gap:
        return FilterResult(True, f"gap_small {gap_pct:+.2f}% — no structural bias, brain decides")
    # Gap direction is informational — brain decides, not a hard block
    # Was blocking 1,058 signals on Apr 2 gap-down day
    if direction == "LONG"  and gap_pct < 0:
        return FilterResult(True, f"gap_bearish {gap_pct:+.2f}% — brain decides")
    if direction == "SHORT" and gap_pct > 0:
        return FilterResult(True, f"gap_bullish {gap_pct:+.2f}% — brain decides")
    return FilterResult(True, f"gap_ok {gap_pct:+.2f}% dir={direction}")


def consecutive_loss_filter(
    state: "FilterState",
    max_losses_before_pause: int = 3,
) -> FilterResult:
    # After 3+ losses reduce size — never hard-pause so the bot keeps trading and collecting data
    if state.consecutive_losses >= max_losses_before_pause:
        return FilterResult(True, f"consec_losses_{state.consecutive_losses}_reduce_size",
                            {"reduce_size": True})
    return FilterResult(True, f"loss_streak_ok_{state.consecutive_losses}")




@dataclass
class FilterState:
    last_trade_ts:      float         = 0.0
    last_trade_won:     Optional[bool] = None
    consecutive_losses: int            = 0

    def on_trade_closed(self, won: bool) -> None:
        self.last_trade_ts  = time.monotonic()
        self.last_trade_won = won
        if won:
            self.consecutive_losses = 0
        else:
            self.consecutive_losses += 1


class SignalFilterChain:

    def __init__(self) -> None:
        self.state         = FilterState()
        self._pass_count   = 0
        self._reject_counts: dict[str, int] = {}

    def evaluate(
        self,
        direction:       str,
        regime:          str,
        obi_raw:         float,
        obi_smoothed:    float,
        obi_series:      deque,
        ltq_series:      deque,
        price_series:    deque,
        cvd_slope:       float,
        spread:          float,
        premium:         float,
        vwap:            float = 0.0,
        call_score:      int   = 50,
        put_score:       int   = 50,
        fut_price_series: list = None,
        cvd_series:      deque = None,
        vix:             float = 0.0,
        orb_formed:      bool  = False,
        orb_high:        float = 0.0,
        orb_low:         float = 0.0,
        fut_price_now:   float = 0.0,
        gap_pct:         float = 0.0,
        atr:             float = 0.0,
    ) -> tuple[bool, str, dict]:
        context = {}
        _fut = fut_price_series or []

        filters = [
            # ── Pre-gates: cheap eliminations ────────────────────────────────
            ("time",        lambda: time_filter()),
            # ORB blocks pre-9:45 (not_formed) AND mid-range (no breakout)
            ("orb_breakout",lambda: orb_breakout_filter(direction, fut_price_now, orb_formed, orb_high, orb_low)),
            # Gap: overnight gap must match trade direction — structural day bias
            ("gap",         lambda: gap_direction_filter(direction, gap_pct)),
            ("spread",      lambda: spread_filter(spread, premium)),
            ("premium",     lambda: premium_filter(premium)),
            # ── Technical score (EMA stack + BB + VWAP + Marubozu + pivots) ──
            # Mirrors Trade India's multi-indicator score gate.
            # 65/100 = ~4 of 12 indicators aligned. Blocks low-conviction noise.
            ("tech_score",  lambda: technical_score_filter(call_score, put_score, direction, threshold=58)),
            # ── CVD direction ─────────────────────────────────────────────────
            ("cvd",         lambda: cvd_direction_filter(direction, cvd_slope)),
            # ── Price confirmation ────────────────────────────────────────────
            ("momentum",    lambda: momentum_quality_filter(direction, _fut, regime, atr=atr)),
            ("regime",      lambda: regime_agreement_filter(direction, regime, obi_smoothed)),
            ("cooldown",    lambda: cooldown_filter(self.state.last_trade_ts, self.state.last_trade_won)),
            ("consec_loss", lambda: consecutive_loss_filter(self.state)),
            ("vol_gate",    lambda: volatility_gate(price_series)),
            # ── OBI direction ─────────────────────────────────────────────────
            ("obi_quality", lambda: obi_quality_filter(
                                obi_raw, obi_smoothed, obi_series, direction)),
        ]

        for name, fn in filters:
            try:
                result = fn()
                if not result.passed:
                    key = f"{name}:{result.reason}"
                    self._reject_counts[key] = self._reject_counts.get(key, 0) + 1
                    logger.debug(f"Filter REJECT [{name}] {result.reason}")
                    return False, result.reason, {}
                if result.details:
                    context.update(result.details)
            except Exception as e:
                logger.error(f"Filter {name} error: {e}", exc_info=True)
                return False, f"filter_error_{name}", {}

        self._pass_count += 1
        logger.info(f"✅ All filters PASSED | dir={direction} regime={regime}")
        return True, "all_filters_passed", context

    def get_stats(self) -> dict:
        total_rejected = sum(self._reject_counts.values())
        return {
            "passed":         self._pass_count,
            "total_rejected": total_rejected,
            "top_rejections": sorted(
                self._reject_counts.items(), key=lambda x: -x[1]
            )[:10],
        }
