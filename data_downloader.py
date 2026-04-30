#!/usr/bin/env python3
"""
data_downloader.py — Downloads historical BNF Futures + VIX data from Zerodha.

Usage:
  python data_downloader.py --days 60        # last 60 days, 1-min bars
  python data_downloader.py --days 730 --interval day  # 2 years, daily
  python data_downloader.py --full           # max history across all intervals

Outputs:
  data/bnf_1min.parquet     — 1-minute OHLCV (up to 60 days)
  data/bnf_5min.parquet     — 5-minute OHLCV (up to 100 days)
  data/bnf_15min.parquet    — 15-minute OHLCV (up to 200 days)
  data/bnf_day.parquet      — daily OHLCV (up to 2000 days)
  data/vix_day.parquet      — India VIX daily
"""

import argparse
import logging
import os
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import config_hft  # loads .env

from kiteconnect import KiteConnect
from auto_login_hft import load_or_refresh_token

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger("DOWNLOADER")

# Zerodha historical data limits per interval
INTERVAL_LIMITS = {
    "minute":   60,
    "3minute":  100,
    "5minute":  100,
    "15minute": 200,
    "60minute": 400,
    "day":      2000,
}

BNF_FUT_TOKEN  = 13235458   # BANKNIFTY26MARFUT — refresh if expired
VIX_TOKEN      = 264969     # NSE:INDIA VIX


def get_bnf_continuous_token(kite: KiteConnect) -> int:
    """Get the current front-month BNF futures token."""
    instruments = kite.instruments("NFO")
    df = pd.DataFrame(instruments)
    fut = df[(df["name"] == "BANKNIFTY") & (df["instrument_type"] == "FUT")].copy()
    fut["expiry_date"] = pd.to_datetime(fut["expiry"]).dt.date
    today = date.today()
    upcoming = fut[fut["expiry_date"] >= today].sort_values("expiry_date")
    if upcoming.empty:
        raise RuntimeError("No BNF futures found")
    row = upcoming.iloc[0]
    logger.info(f"BNF futures: {row['tradingsymbol']} token={row['instrument_token']}")
    return int(row["instrument_token"])


def download_historical(
    kite: KiteConnect,
    token: int,
    interval: str,
    days: int,
    label: str,
) -> pd.DataFrame:
    """Download historical data in chunks (Zerodha limits per request)."""
    end   = datetime.now()
    start = end - timedelta(days=days)
    all_chunks = []
    chunk_days = 30 if interval == "minute" else 60

    current_start = start
    while current_start < end:
        current_end = min(current_start + timedelta(days=chunk_days), end)
        try:
            data = kite.historical_data(
                instrument_token = token,
                from_date        = current_start.strftime("%Y-%m-%d %H:%M:%S"),
                to_date          = current_end.strftime("%Y-%m-%d %H:%M:%S"),
                interval         = interval,
                continuous       = False,
                oi               = True,
            )
            if data:
                all_chunks.append(pd.DataFrame(data))
                logger.info(f"  {label} {interval}: {current_start.date()} → {current_end.date()} — {len(data)} bars")
        except Exception as e:
            logger.warning(f"  Chunk failed {current_start.date()}→{current_end.date()}: {e}")
        current_start = current_end + timedelta(minutes=1)
        time.sleep(0.35)   # Zerodha rate limit: 3 req/sec

    if not all_chunks:
        return pd.DataFrame()

    df = pd.concat(all_chunks, ignore_index=True)
    df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add technical features to OHLCV data for model training."""
    if df.empty or len(df) < 50:
        return df

    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    v = df["volume"].astype(float)

    # Returns
    df["ret_1"]  = c.pct_change(1)
    df["ret_5"]  = c.pct_change(5)
    df["ret_15"] = c.pct_change(15)
    df["ret_30"] = c.pct_change(30)

    # ATR
    tr = pd.concat([
        h - l,
        (h - c.shift(1)).abs(),
        (l - c.shift(1)).abs(),
    ], axis=1).max(axis=1)
    df["atr_14"]  = tr.ewm(span=14).mean()
    df["atr_pct"] = df["atr_14"] / c

    # VWAP (session, reset daily)
    df["date_only"] = df["date"].dt.date
    df["cum_pv"] = (c * v).groupby(df["date_only"]).cumsum()
    df["cum_v"]  = v.groupby(df["date_only"]).cumsum()
    df["vwap"]   = df["cum_pv"] / df["cum_v"].replace(0, float("nan"))
    df["vwap_dist"] = (c - df["vwap"]) / df["vwap"]

    # Momentum
    df["rsi_14"] = _rsi(c, 14)
    df["ema_9"]  = c.ewm(span=9).mean()
    df["ema_21"] = c.ewm(span=21).mean()
    df["ema_cross"] = (df["ema_9"] - df["ema_21"]) / c

    # Volume
    df["vol_ma20"]  = v.rolling(20).mean()
    df["vol_ratio"] = v / df["vol_ma20"].replace(0, float("nan"))

    # Bollinger bands
    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    df["bb_upper"] = sma20 + 2 * std20
    df["bb_lower"] = sma20 - 2 * std20
    df["bb_pct"]   = (c - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"]).replace(0, float("nan"))

    # OI change (if available)
    if "oi" in df.columns:
        df["oi_change"] = df["oi"].pct_change(1)

    # Time features
    df["hour"]        = df["date"].dt.hour
    df["minute_of_day"] = df["date"].dt.hour * 60 + df["date"].dt.minute
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_first_30"] = (df["minute_of_day"] < 570).astype(int)   # before 9:30
    df["is_last_30"]  = (df["minute_of_day"] > 840).astype(int)   # after 14:00

    # Target: direction 5 bars ahead (for training)
    df["future_ret_5"]  = c.shift(-5) / c - 1
    df["future_ret_15"] = c.shift(-15) / c - 1

    # Label: LONG=1, SHORT=-1, FLAT=0
    threshold = df["atr_14"] / c * 0.5   # 0.5× ATR as meaningful move
    df["label_5"]  = 0
    df.loc[df["future_ret_5"]  >  threshold, "label_5"]  =  1
    df.loc[df["future_ret_5"]  < -threshold, "label_5"]  = -1

    df["label_15"] = 0
    df.loc[df["future_ret_15"] >  threshold * 2, "label_15"] =  1
    df.loc[df["future_ret_15"] < -threshold * 2, "label_15"] = -1

    df.drop(columns=["date_only", "cum_pv", "cum_v"], inplace=True, errors="ignore")
    return df


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).ewm(span=period).mean()
    loss  = (-delta.clip(upper=0)).ewm(span=period).mean()
    rs    = gain / loss.replace(0, float("nan"))
    return 100 - (100 / (1 + rs))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days",     type=int, default=60)
    parser.add_argument("--interval", default="minute",
                        choices=list(INTERVAL_LIMITS.keys()))
    parser.add_argument("--full",     action="store_true",
                        help="Download all intervals at max history")
    args = parser.parse_args()

    Path("data").mkdir(exist_ok=True)

    access_token = load_or_refresh_token()
    kite = KiteConnect(api_key=os.environ["KITE_API_KEY"])
    kite.set_access_token(access_token)

    bnf_token = get_bnf_continuous_token(kite)

    intervals_to_run = (
        list(INTERVAL_LIMITS.items()) if args.full
        else [(args.interval, min(args.days, INTERVAL_LIMITS[args.interval]))]
    )

    for interval, max_days in intervals_to_run:
        logger.info(f"\n{'='*50}")
        logger.info(f"Downloading BNF {interval} — {max_days} days")

        df = download_historical(kite, bnf_token, interval, max_days, "BNF")
        if df.empty:
            logger.warning(f"No data for {interval}")
            continue

        df = add_features(df)
        out = Path(f"data/bnf_{interval.replace('minute','min')}.parquet")
        df.to_parquet(out, index=False)
        logger.info(f"Saved {len(df)} bars → {out}")

    # VIX daily
    logger.info("\nDownloading India VIX daily")
    try:
        vix_df = download_historical(kite, VIX_TOKEN, "day", 2000, "VIX")
        if not vix_df.empty:
            vix_df.to_parquet("data/vix_day.parquet", index=False)
            logger.info(f"Saved {len(vix_df)} VIX bars → data/vix_day.parquet")
    except Exception as e:
        logger.warning(f"VIX download failed: {e}")

    logger.info("\nDone. Run: python train_signal_model.py")


if __name__ == "__main__":
    main()
