# bnf-options-bot

High-frequency intraday options bot for **Bank Nifty (BNF) weekly ATM options** on the Indian market via Zerodha Kite Connect.

> **Status:** research / personal-use code. Read [DISCLAIMER.md](DISCLAIMER.md) before running anything.

---

## What it does

Scans BNF futures + spot every few seconds, picks weekly ATM CE/PE strikes, and runs entries through a **7-model ensemble** (XGBoost, LightGBM, CatBoost, RandomForest, ExtraTrees, HMM regime model, LSTM) with a reinforcement-learning self-learner on top.

Exit logic combines:
- ATR-adaptive stop loss (capped)
- Scalper take-profit ladders
- Flow-exit when momentum dies
- Hard time-stop at session end

Telegram bot exposes runtime controls (`/status`, `/pnl`, `/risk`, `/live`, `/paper`, `/stop`) so config is hot-reloadable without restarts.

## Layout

```
main.py                  entry point: market loop + scan + execute
core_engine.py           signal evaluation pipeline
brain.py                 ensemble inference (7 models)
signal_filters.py        ATR / volume / VIX / regime gating
execution.py             order placement + bracket SL/TP
self_learner.py          per-trade RL adaptation
market_awareness.py      regime + index-level context
session_memory.py        intraday state across restarts
auto_login_hft.py        Zerodha auto-login (Selenium + TOTP)
zerodha_feed.py          tick / candle WebSocket feed
tele_bot.py              Telegram command surface
config_hft.py            static config + risk limits
backtest_*.py            offline replay engines
train_*.py               ensemble + LSTM trainers
edge_finder.py           signal/edge discovery on historical data
```

## Setup

### 1. Install
```bash
pip install -r requirements_hft.txt
```

### 2. Credentials — copy `.env.example` to `.env` and fill
```bash
cp .env.example .env
# edit .env with your Kite + Telegram creds
```

You need:
- Zerodha Kite Connect API key + secret ([developers.kite.trade](https://developers.kite.trade))
- Zerodha login (user id, password, TOTP secret) for auto-login
- A Telegram bot token from [@BotFather](https://t.me/botfather) and your chat id

### 3. Train models (one-time)
```bash
python data_downloader.py     # pulls BNF historical
python full_brain_trainer.py  # trains XGB+LGB+CB+RF+ET+HMM
python train_lstm_mps.py      # trains LSTM (Apple Silicon GPU)
```

### 4. Run
```bash
python main.py
```
Runs in paper mode by default. Send `/live` on Telegram to flip to live (or edit `runtime.json`).

## Risk

Defaults are tuned for **₹25k-₹100k capital, 1 lot at a time, hard daily loss limit at -₹2.5k**. If you change capital, re-tune `config_hft.py`.

## Notes

This bot reflects a real journey of trying to find an edge in BNF options — most days it loses money. The structure (ensemble, self-learner, ATR-adaptive exits, hot-reloadable config) is what's interesting, not the P&L.

## License

MIT — see [LICENSE](LICENSE).
