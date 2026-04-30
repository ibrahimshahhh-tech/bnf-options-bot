#!/usr/bin/env python3
"""
backtest_engine.py — Vectorized backtester for BNF options strategies.

Simulates the current OBI+CVD strategy (and ML signals) on historical
1-minute BNF Futures data, applying realistic option premium approximation,
slippage, and transaction costs.

Usage:
  python backtest_engine.py --data data/bnf_minute.parquet
  python backtest_engine.py --data data/bnf_minute.parquet --use-ml
  python backtest_engine.py --data data/bnf_minute.parquet --strategy mean_reversion
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger("BACKTEST")

# ── Constants ─────────────────────────────────────────────────────────────────
LOT_SIZE       = 30
BROKERAGE      = 40.0          # ₹40 per leg (Zerodha flat + STT approximation)
SLIPPAGE_PCT   = 0.003         # 0.3% entry/exit slippage on option premium
ATM_DELTA      = 0.50          # ATM option ≈ 0.5 delta
THETA_PER_MIN  = 0.008         # ~0.8% premium decay per minute (conservative)
MIN_PREMIUM    = 30.0          # don't trade options below ₹30
MAX_HOLD_MINS  = 20
INITIAL_CAPITAL = 500_000      # ₹5 lakh starting capital


# ── Option premium approximation ──────────────────────────────────────────────

def approx_option_premium(fut_price: float, atr: float, vix: float = 16.0) -> float:
    """
    Approximate ATM option premium using simplified BSM intuition.
    Premium ≈ 0.4 × ATR_daily × sqrt(T) where T = days to expiry proxy.
    For scalping we just need a realistic entry price, not exact BSM.
    """
    daily_vol = (vix / 100) / np.sqrt(252)
    approx    = fut_price * daily_vol * 0.5   # ATM straddle ≈ 1σ daily move
    return max(approx, MIN_PREMIUM)


def simulate_option_pnl(
    entry_fut:   float,
    exit_fut:    float,
    direction:   str,    # LONG or SHORT
    premium:     float,
    hold_mins:   int,
) -> float:
    """
    P&L on one BNF option trade (always BUY — we buy CE for LONG, PE for SHORT).
    delta_pnl  = Δ_underlying × ATM_delta
    theta_loss = premium × THETA_PER_MIN × hold_mins
    """
    fut_move = exit_fut - entry_fut
    if direction == "SHORT":
        fut_move = -fut_move      # PE appreciates when underlying falls

    delta_pnl  =  fut_move * ATM_DELTA
    theta_loss =  premium  * THETA_PER_MIN * hold_mins
    slip       =  premium  * SLIPPAGE_PCT * 2    # entry + exit

    raw_pnl    = delta_pnl - theta_loss - slip
    net_pnl    = raw_pnl * LOT_SIZE - BROKERAGE * 2
    return net_pnl


# ── Signal generators ─────────────────────────────────────────────────────────

def momentum_signals(df: pd.DataFrame, obi_thresh=0.08, cvd_thresh=1.0) -> pd.Series:
    """
    Approximate OBI+CVD momentum signals on 1-min bars.
    Proxies: OBI ≈ (volume × ret direction) / total_volume (Lee-Ready tick rule)
    CVD slope ≈ cumulative signed volume slope over 20 bars
    """
    ret    = df["close"].diff()
    # Lee-Ready tick rule: up-tick → buy volume, down-tick → sell volume
    signed_vol = np.where(ret > 0, df["volume"], np.where(ret < 0, -df["volume"], 0))

    # OBI proxy: rolling net signed volume / total volume
    roll_signed = pd.Series(signed_vol, index=df.index).rolling(5).sum()
    roll_total  = df["volume"].rolling(5).sum().replace(0, 1)
    obi_proxy   = roll_signed / roll_total

    # CVD slope: linear regression slope of cumulative signed vol over 20 bars
    cvd = pd.Series(signed_vol, index=df.index).cumsum()
    def slope20(s):
        if len(s) < 20:
            return 0.0
        x = np.arange(len(s))
        return np.polyfit(x, s.values, 1)[0]
    cvd_slope = cvd.rolling(20).apply(slope20, raw=False)

    signals = pd.Series(0, index=df.index)
    signals[( obi_proxy >  obi_thresh) & ( cvd_slope >  cvd_thresh)] =  1   # LONG
    signals[( obi_proxy < -obi_thresh) & ( cvd_slope < -cvd_thresh)] = -1   # SHORT
    return signals


def mean_reversion_signals(df: pd.DataFrame) -> pd.Series:
    """
    Buy oversold / sell overbought when price stretched from VWAP in CHOP regime.
    Entry: price > 1.5% from VWAP + RSI extremes
    Direction: fade the move (revert to VWAP)
    """
    signals  = pd.Series(0, index=df.index)
    vwap_dist = df.get("vwap_dist", pd.Series(0, index=df.index))
    rsi       = df.get("rsi_14",    pd.Series(50, index=df.index))
    bb_pct    = df.get("bb_pct",    pd.Series(0.5, index=df.index))

    # SHORT when stretched above VWAP + overbought
    signals[(vwap_dist > 0.015) & (rsi > 70) & (bb_pct > 0.9)] = -1
    # LONG when stretched below VWAP + oversold
    signals[(vwap_dist < -0.015) & (rsi < 30) & (bb_pct < 0.1)] = 1
    return signals


def breakout_signals(df: pd.DataFrame) -> pd.Series:
    """
    Breakout above/below 20-bar high/low with volume confirmation.
    """
    signals   = pd.Series(0, index=df.index)
    high20    = df["high"].rolling(20).max().shift(1)
    low20     = df["low"].rolling(20).min().shift(1)
    vol_surge = df.get("vol_ratio", pd.Series(1, index=df.index)) > 1.5

    signals[(df["close"] > high20) & vol_surge] =  1
    signals[(df["close"] < low20)  & vol_surge] = -1
    return signals


def ml_signals(df: pd.DataFrame) -> pd.Series:
    """Load trained ML signal model and generate signals."""
    model_path = Path("data/signal_model.pkl")
    if not model_path.exists():
        logger.warning("ML model not found — run train_signal_model.py first")
        return pd.Series(0, index=df.index)
    try:
        import pickle
        with open(model_path, "rb") as f:
            bundle = pickle.load(f)
        model    = bundle["model"]
        features = bundle["features"]
        avail    = [c for c in features if c in df.columns]
        X        = df[avail].fillna(0)
        preds    = model.predict(X)
        return pd.Series(preds, index=df.index)
    except Exception as e:
        logger.error(f"ML signal error: {e}")
        return pd.Series(0, index=df.index)


# ── Core backtester ───────────────────────────────────────────────────────────

def run_backtest(
    df:         pd.DataFrame,
    signals:    pd.Series,
    strategy:   str = "momentum",
    lot_size:   int = LOT_SIZE,
    sl_atr_mult: float = 1.5,
    tp_atr_mult: float = 2.5,
    session_start: int = 570,   # 9:30 in minutes-of-day
    session_end:   int = 885,   # 14:45
) -> dict:
    """
    Vectorized simulation of trades based on signal series.
    Returns trade log and summary statistics.
    """
    df = df.copy()
    df["signal"] = signals.values

    # Only trade within session hours
    if "minute_of_day" in df.columns:
        df.loc[(df["minute_of_day"] < session_start) |
               (df["minute_of_day"] > session_end), "signal"] = 0

    trades     = []
    capital    = INITIAL_CAPITAL
    in_trade   = False
    entry_idx  = None
    direction  = None
    sl_price   = None
    tp_price   = None
    entry_fut  = None
    premium    = None
    cooldown   = 0

    for i in range(len(df)):
        row = df.iloc[i]

        if cooldown > 0:
            cooldown -= 1
            continue

        if not in_trade:
            sig = int(row["signal"])
            if sig == 0:
                continue

            direction  = "LONG" if sig == 1 else "SHORT"
            entry_fut  = float(row["close"])
            atr        = float(row.get("atr_14", entry_fut * 0.005))
            premium    = approx_option_premium(entry_fut, atr)
            if premium < MIN_PREMIUM:
                continue

            sl_pts = max(15, min(sl_atr_mult * atr * ATM_DELTA, 50))
            tp_pts = max(25, min(tp_atr_mult * atr * ATM_DELTA, 80))

            sl_price  = premium - sl_pts
            tp_price  = premium + tp_pts
            entry_idx = i
            in_trade  = True

        else:
            current_fut = float(row["close"])
            fut_move    = current_fut - entry_fut
            if direction == "SHORT":
                fut_move = -fut_move
            current_premium = premium + fut_move * ATM_DELTA
            hold_mins = i - entry_idx

            exit_reason = None
            if current_premium <= sl_price:
                exit_reason = "SL"
            elif current_premium >= tp_price:
                exit_reason = "TP"
            elif hold_mins >= MAX_HOLD_MINS:
                exit_reason = "TIME"
            elif "minute_of_day" in df.columns and row["minute_of_day"] >= 885:
                exit_reason = "EOD"

            if exit_reason:
                exit_fut  = current_fut
                pnl       = simulate_option_pnl(entry_fut, exit_fut, direction, premium, hold_mins)
                capital  += pnl
                won       = pnl > 0

                trades.append({
                    "entry_time":  df.iloc[entry_idx]["date"] if "date" in df.columns else entry_idx,
                    "exit_time":   row.get("date", i),
                    "strategy":    strategy,
                    "direction":   direction,
                    "entry_fut":   entry_fut,
                    "exit_fut":    exit_fut,
                    "premium":     round(premium, 1),
                    "hold_mins":   hold_mins,
                    "pnl":         round(pnl, 2),
                    "won":         won,
                    "exit_reason": exit_reason,
                    "capital":     round(capital, 2),
                })

                in_trade = False
                direction = None
                cooldown  = 3   # 3-bar cooldown after exit

    return _summarise(trades, capital)


def _summarise(trades: list, final_capital: float) -> dict:
    if not trades:
        return {"trades": [], "summary": {"total_trades": 0}}

    df_t  = pd.DataFrame(trades)
    wins  = df_t["won"].sum()
    n     = len(df_t)
    wr    = wins / n * 100 if n > 0 else 0
    total = df_t["pnl"].sum()
    avg   = df_t["pnl"].mean()
    best  = df_t["pnl"].max()
    worst = df_t["pnl"].min()

    # Max drawdown
    cum   = df_t["pnl"].cumsum()
    roll_max = cum.cummax()
    dd    = (cum - roll_max).min()

    # Profit factor
    gross_win  = df_t[df_t["pnl"] > 0]["pnl"].sum()
    gross_loss = df_t[df_t["pnl"] < 0]["pnl"].abs().sum()
    pf = gross_win / gross_loss if gross_loss > 0 else float("inf")

    # Sharpe (daily returns proxy)
    daily = df_t.groupby(df_t["entry_time"].astype(str).str[:10])["pnl"].sum()
    sharpe = (daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else 0

    summary = {
        "total_trades":   n,
        "win_rate":       round(wr, 1),
        "total_pnl":      round(total, 2),
        "avg_pnl":        round(avg, 2),
        "best_trade":     round(best, 2),
        "worst_trade":    round(worst, 2),
        "max_drawdown":   round(dd, 2),
        "profit_factor":  round(pf, 2),
        "sharpe":         round(sharpe, 2),
        "final_capital":  round(final_capital, 2),
        "return_pct":     round((final_capital - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100, 2),
        "by_exit": df_t.groupby("exit_reason")["pnl"].agg(["count","sum","mean"]).to_dict(),
    }
    return {"trades": df_t.to_dict("records"), "summary": summary}


def print_report(result: dict, label: str = "") -> None:
    s = result["summary"]
    if not s.get("total_trades"):
        print(f"\n{label}: No trades generated")
        return

    print(f"\n{'═'*55}")
    print(f"  {label} BACKTEST RESULTS")
    print(f"{'═'*55}")
    print(f"  Total Trades:    {s['total_trades']}")
    print(f"  Win Rate:        {s['win_rate']}%")
    print(f"  Total P&L:       ₹{s['total_pnl']:+,.0f}")
    print(f"  Avg per Trade:   ₹{s['avg_pnl']:+,.0f}")
    print(f"  Best / Worst:    ₹{s['best_trade']:+,.0f} / ₹{s['worst_trade']:+,.0f}")
    print(f"  Max Drawdown:    ₹{s['max_drawdown']:,.0f}")
    print(f"  Profit Factor:   {s['profit_factor']:.2f}")
    print(f"  Sharpe Ratio:    {s['sharpe']:.2f}")
    print(f"  Return:          {s['return_pct']:+.1f}% on ₹{INITIAL_CAPITAL:,.0f}")
    print(f"{'─'*55}")
    if "by_exit" in s:
        print("  Exit breakdown:")
        counts = s["by_exit"].get("count", {})
        totals = s["by_exit"].get("sum", {})
        for reason, cnt in counts.items():
            print(f"    {reason:8s}: {int(cnt)} trades  ₹{totals.get(reason,0):+,.0f}")
    print(f"{'═'*55}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",     default="data/bnf_minute.parquet")
    parser.add_argument("--strategy", default="all",
                        choices=["momentum","mean_reversion","breakout","ml","all"])
    parser.add_argument("--use-ml",   action="store_true")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        # Try alternate naming
        for alt in ["data/bnf_minute.parquet", "data/bnf_min.parquet", "data/bnf_1min.parquet"]:
            if Path(alt).exists():
                data_path = Path(alt)
                break
        else:
            logger.error(f"Data file not found. Run: python data_downloader.py")
            return

    logger.info(f"Loading {data_path}")
    df = pd.read_parquet(data_path)
    logger.info(f"Loaded {len(df)} bars from {df['date'].min()} to {df['date'].max()}")

    strategies = {
        "momentum":      lambda: momentum_signals(df),
        "mean_reversion":lambda: mean_reversion_signals(df),
        "breakout":      lambda: breakout_signals(df),
        "ml":            lambda: ml_signals(df),
    }

    to_run = list(strategies.keys()) if args.strategy == "all" else [args.strategy]

    for name in to_run:
        logger.info(f"Running {name} strategy...")
        sigs   = strategies[name]()
        result = run_backtest(df, sigs, strategy=name)
        print_report(result, name.upper())

        # Save trade log
        if result["trades"]:
            out = Path(f"data/backtest_{name}.parquet")
            pd.DataFrame(result["trades"]).to_parquet(out, index=False)
            logger.info(f"Trade log → {out}")


if __name__ == "__main__":
    main()
