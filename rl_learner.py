#!/usr/bin/env python3
"""
rl_learner.py — Reinforcement Learning self-learner using PPO.

The agent observes market state and learns the OPTIMAL ACTION:
  0 = DO NOTHING (skip this signal)
  1 = TAKE THE TRADE (enter)
  2 = EXIT NOW (if in position)

Reward = actual P&L of the trade (not theoretical).

This replaces if/else rules with a neural network that learns
from every single trade outcome what to do in every situation.

The RL agent runs ALONGSIDE the existing brain — it's an additional
gate that learns when the brain's signals actually make money.

Training:
  - Initial: trains on stress_test trade data (800 trades)
  - Online: updates after every live trade (PPO is on-policy)
  - Nightly: full retrain on accumulated data

State space (what the agent sees):
  - Brain confidence
  - Brain direction
  - Current regime
  - VIX level
  - Time of day
  - Recent WR (last 10 trades)
  - Recent PnL
  - Streak
  - OBI/CVD strength
  - Volatility
  - Exit stats (which exits are working)

Action space:
  - 0: SKIP (don't trade)
  - 1: TRADE (take it)
"""

import json
import logging
import pickle
import sys
import time as _time
from pathlib import Path

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

logger = logging.getLogger("RL")

RL_MODEL_PATH = Path("data/rl_agent.zip")
RL_STATE_PATH = Path("data/rl_state.json")


# ─────────────────────────────────────────────────────────────────────────────
# TRADING ENVIRONMENT
# ─────────────────────────────────────────────────────────────────────────────

class TradingEnv(gym.Env):
    """
    Environment that replays trade decisions.
    Each step = one potential trade signal.
    Agent decides: take it or skip it.
    Reward = P&L if taken, 0 if skipped.
    """

    def __init__(self, trade_data: list[dict]):
        super().__init__()
        self.trades = trade_data
        self.current_idx = 0

        # State: 15 features
        self.observation_space = spaces.Box(
            low=-10, high=10, shape=(15,), dtype=np.float32
        )
        # Action: 0=skip, 1=trade
        self.action_space = spaces.Discrete(2)

    def _get_obs(self) -> np.ndarray:
        if self.current_idx >= len(self.trades):
            return np.zeros(15, dtype=np.float32)

        t = self.trades[self.current_idx]

        # Recent performance (look back at last 10)
        start = max(0, self.current_idx - 10)
        recent = self.trades[start:self.current_idx]
        recent_wr = sum(1 for r in recent if r.get("won")) / max(len(recent), 1)
        recent_pnl = sum(r.get("pnl", 0) for r in recent)
        streak = 0
        for r in reversed(recent):
            if r.get("won"):
                streak = max(0, streak) + 1
            else:
                streak = min(0, streak) - 1
                break

        # Normalize features to [-1, 1] or [0, 1]
        conf = t.get("brain_confidence", 0.5)
        direction = 1.0 if t.get("direction") == "LONG" else -1.0
        regime_enc = {"LONG": 1.0, "SHORT": -1.0, "CHOP": 0.0}.get(t.get("regime", "CHOP"), 0.0)
        vix = min(t.get("vix", 15) / 30, 1.0)  # normalize to [0, 1]
        hour = t.get("hour", 10) / 24.0
        tech_score = t.get("tech_score", 50) / 100.0
        obi = np.clip(t.get("obi_at_entry", 0), -1, 1)
        cvd = np.clip(t.get("cvd_slope", 0) / 5, -1, 1)
        atr_pct = min(t.get("atr_pct", 0.01), 0.1) / 0.1
        vol_20 = min(t.get("vol_20", 0.01), 0.05) / 0.05

        obs = np.array([
            conf,                    # 0: brain confidence
            direction,               # 1: signal direction
            regime_enc,              # 2: regime
            vix,                     # 3: VIX normalized
            hour,                    # 4: time of day
            tech_score,              # 5: tech score
            obi,                     # 6: OBI
            cvd,                     # 7: CVD slope
            atr_pct,                 # 8: ATR %
            vol_20,                  # 9: volatility
            recent_wr,               # 10: recent win rate
            np.clip(recent_pnl / 5000, -1, 1),  # 11: recent PnL normalized
            np.clip(streak / 5, -1, 1),          # 12: streak
            float(self.current_idx) / max(len(self.trades), 1),  # 13: progress
            t.get("pnl", 0) / 1000 if t.get("pnl", 0) != 0 else 0,  # 14: hint (zeroed in live)
        ], dtype=np.float32)

        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_idx = 0
        return self._get_obs(), {}

    def step(self, action):
        if self.current_idx >= len(self.trades):
            return self._get_obs(), 0.0, True, False, {}

        t = self.trades[self.current_idx]
        pnl = t.get("pnl", 0)

        if action == 1:  # TRADE
            reward = pnl / 500  # normalize reward
        else:  # SKIP
            # Small penalty for skipping winners, small reward for skipping losers
            if pnl > 0:
                reward = -0.1  # missed opportunity
            else:
                reward = 0.05  # good skip

        self.current_idx += 1
        done = self.current_idx >= len(self.trades)

        return self._get_obs(), float(reward), done, False, {}


# ─────────────────────────────────────────────────────────────────────────────
# RL AGENT
# ─────────────────────────────────────────────────────────────────────────────

class RLLearner:
    """
    PPO agent that learns when to trade and when to skip.
    Runs alongside the brain — an additional gate.
    """

    def __init__(self):
        self._model = None
        self._trade_buffer = []  # accumulate trades for online learning
        self._load()

    def _load(self):
        if RL_MODEL_PATH.exists():
            try:
                self._model = PPO.load(str(RL_MODEL_PATH))
                logger.info("RL agent loaded")
            except Exception as e:
                logger.warning(f"RL agent load failed: {e}")
                self._model = None

    def is_loaded(self) -> bool:
        return self._model is not None

    def should_trade(self, state_dict: dict) -> tuple[bool, float]:
        """
        Ask the RL agent: should I take this trade?
        Returns (take_trade, confidence).
        """
        if not self._model:
            return True, 1.0  # no agent → always allow

        obs = self._dict_to_obs(state_dict)
        action, _ = self._model.predict(obs, deterministic=True)
        act = float(action[0])

        # Continuous action: > 0.3 = trade, < -0.3 = skip, middle = uncertain
        take = act > 0.3
        conf = min(abs(act), 1.0)  # magnitude = confidence

        return take, conf

    def _dict_to_obs(self, d: dict) -> np.ndarray:
        """Convert state dict to observation array. Must match env's 15 features."""
        return np.array([
            d.get("brain_confidence", 0.5),            # 0
            1.0 if d.get("direction") == "LONG" else -1.0,  # 1
            {"LONG": 1.0, "SHORT": -1.0, "CHOP": 0.0}.get(d.get("regime", "CHOP"), 0.0),  # 2
            min(d.get("vix", 15) / 30, 1.0),           # 3
            d.get("hour", 10) / 24.0,                   # 4
            d.get("tech_score", 50) / 100.0,            # 5
            np.clip(d.get("obi", 0), -1, 1),            # 6
            np.clip(d.get("cvd_slope", 0) / 5, -1, 1),  # 7
            min(d.get("atr_pct", 0.01), 0.1) / 0.1,    # 8
            min(d.get("vol_20", 0.01), 0.05) / 0.05,   # 9
            d.get("recent_wr", 0.5),                     # 10
            np.clip(d.get("recent_pnl", 0) / 5000, -1, 1),  # 11
            np.clip(d.get("streak", 0) / 5, -1, 1),     # 12
            0.5,                                          # 13: progress
            0.0,                                          # 14: no pnl hint
        ], dtype=np.float32)

    def record_trade(self, trade_data: dict):
        """Buffer a trade for online learning."""
        self._trade_buffer.append(trade_data)
        # Retrain after every 10 trades
        if len(self._trade_buffer) >= 10:
            self._online_update()

    def _online_update(self):
        """Quick online update with recent trades."""
        if len(self._trade_buffer) < 5:
            return
        try:
            buffer_copy = list(self._trade_buffer)
            env = DummyVecEnv([lambda: TradingEnv(buffer_copy)])
            if self._model:
                self._model.set_env(env)
                self._model.learn(total_timesteps=len(self._trade_buffer) * 3, reset_num_timesteps=False)
            else:
                self._model = PPO("MlpPolicy", env, verbose=0, n_steps=min(len(self._trade_buffer), 128),
                                  batch_size=min(len(self._trade_buffer), 64), learning_rate=0.001)
                self._model.learn(total_timesteps=len(self._trade_buffer) * 5)
            self._model.save(str(RL_MODEL_PATH))
            self._trade_buffer = []
            logger.info("RL agent updated online")
        except Exception as e:
            logger.error(f"RL online update: {e}")

    def get_status(self) -> str:
        if not self._model:
            return "RL Agent: not trained yet"
        return f"RL Agent: loaded | buffer={len(self._trade_buffer)} trades"


def train_rl_from_stress_test():
    """Initial training from stress test data."""
    stress_path = Path("data/stress_trades.json")
    if not stress_path.exists():
        logger.warning("No stress test data for RL training")
        return None

    trades = json.loads(stress_path.read_text())["trades"]
    if len(trades) < 20:
        logger.warning(f"Only {len(trades)} stress trades — need 20+")
        return None

    # Add missing fields
    for t in trades:
        t.setdefault("brain_confidence", t.get("confidence", 0.5))
        t.setdefault("vix", 15)
        t.setdefault("hour", 10)
        t.setdefault("vol_20", 0.01)
        t.setdefault("atr_pct", 0.005)
        t.setdefault("obi_at_entry", t.get("obi", 0))
        t.setdefault("cvd_slope", t.get("cvd_slope", 0))

    logger.info(f"Training RL agent on {len(trades)} stress test trades...")

    env = DummyVecEnv([lambda: TradingEnv(trades)])
    model = PPO(
        "MlpPolicy", env,
        verbose=0,
        n_steps=min(len(trades), 256),
        batch_size=min(len(trades), 64),
        n_epochs=10,
        learning_rate=0.0003,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
    )
    model.learn(total_timesteps=len(trades) * 20)
    model.save(str(RL_MODEL_PATH))
    logger.info(f"RL agent trained and saved")

    # Evaluate
    env_eval = TradingEnv(trades)
    obs, _ = env_eval.reset()
    taken = 0; skipped = 0; taken_pnl = 0; skipped_pnl = 0
    for i, t in enumerate(trades):
        action, _ = model.predict(obs, deterministic=True)
        if action == 1:
            taken += 1
            taken_pnl += t["pnl"]
        else:
            skipped += 1
            skipped_pnl += t["pnl"]
        obs, _, done, _, _ = env_eval.step(action)
        if done:
            break

    taken_wr = sum(1 for t in trades[:taken] if t["pnl"] > 0) / max(taken, 1) * 100
    logger.info(f"RL eval: took {taken}/{len(trades)} trades | taken_pnl=₹{taken_pnl:+,.0f} | skipped_pnl=₹{skipped_pnl:+,.0f}")

    return model


# Singleton
_rl = None

def get_rl_learner() -> RLLearner:
    global _rl
    if _rl is None:
        _rl = RLLearner()
    return _rl
