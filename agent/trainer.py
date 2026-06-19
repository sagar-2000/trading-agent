import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import random
import torch
import mlflow
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback

from env.trading_env import TradingEnv
from data.fetcher import load_stock_data
from config import (
    STOCK_UNIVERSE, TRAIN_START, TRAIN_END, VAL_START, VAL_END,
    TOTAL_TIMESTEPS, LEARNING_RATE, N_STEPS, BATCH_SIZE,
)

DEVICE = "cpu"
print(f"[trainer] Using device: {DEVICE}")


# ── Single-stock env factory ───────────────────────────────────────────────────

def make_env(df: pd.DataFrame, mode: str = "train", use_signals: bool = False):
    return lambda: TradingEnv(df, mode=mode, use_signals=use_signals)


# ── Multi-stock env: each reset() picks a random stock ────────────────────────

class MultiStockEnv(TradingEnv):
    """
    Wraps TradingEnv to randomly pick a different stock on every episode reset.
    The agent sees the same observation space regardless of which stock it's on,
    so it's forced to learn patterns that generalize across all stocks.
    """

    def __init__(self, stock_dfs: dict, mode: str = "train", use_signals: bool = False):
        self.stock_dfs = stock_dfs          # {ticker: DataFrame}
        self.tickers   = list(stock_dfs.keys())
        self.current_ticker = self.tickers[0]
        # Initialize parent with first stock
        super().__init__(stock_dfs[self.tickers[0]], mode=mode, use_signals=use_signals)

    def reset(self, seed=None, options=None):
        # Pick a random stock for this episode
        self.current_ticker = random.choice(self.tickers)
        self.df = self.stock_dfs[self.current_ticker].reset_index(drop=True)
        return super().reset(seed=seed, options=options)


def make_multi_env(stock_dfs: dict, mode: str = "train", use_signals: bool = False):
    return lambda: MultiStockEnv(stock_dfs, mode=mode, use_signals=use_signals)


# ── Training functions ─────────────────────────────────────────────────────────

def train(ticker: str = "NVDA", use_signals: bool = False):
    """Single-stock training."""
    run_name = f"{ticker}_{'signals' if use_signals else 'price_only'}"
    _run(run_name, tickers=[ticker], use_signals=use_signals)


def train_multi(tickers: list = STOCK_UNIVERSE, use_signals: bool = False):
    """Multi-stock training — agent sees all tickers, one per episode."""
    run_name = f"multi_{'signals' if use_signals else 'price_only'}"
    _run(run_name, tickers=tickers, use_signals=use_signals, multi=True)


def _run(run_name: str, tickers: list, use_signals: bool = False, multi: bool = False):
    os.makedirs(f"models/{run_name}_best", exist_ok=True)
    os.makedirs(f"models/{run_name}_checkpoints", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    print(f"[trainer] Loading data for: {tickers}")
    all_data = load_stock_data(tickers)

    # Split each ticker into train / val
    train_dfs, val_dfs = {}, {}
    for t, df in all_data.items():
        train_dfs[t] = df[(df.index >= TRAIN_START) & (df.index <= TRAIN_END)].copy()
        val_dfs[t]   = df[(df.index >= VAL_START)   & (df.index <= VAL_END)].copy()
        print(f"  {t}: train={len(train_dfs[t])} rows | val={len(val_dfs[t])} rows")

    # Build envs
    if multi:
        # 4 parallel envs, each randomly picks a stock each episode
        n_envs = min(4, len(tickers))
        train_env = DummyVecEnv([make_multi_env(train_dfs, "train", use_signals)] * n_envs)
        # Eval on a single fixed stock (NVDA) for consistent comparison
        eval_stock = "NVDA" if "NVDA" in val_dfs else tickers[0]
        eval_env   = DummyVecEnv([make_env(val_dfs[eval_stock], "val", use_signals)])
        print(f"[trainer] Multi-stock training | {n_envs} parallel envs | eval on {eval_stock}")
    else:
        ticker = tickers[0]
        train_env = DummyVecEnv([make_env(train_dfs[ticker], "train", use_signals)])
        eval_env  = DummyVecEnv([make_env(val_dfs[ticker],   "val",   use_signals)])

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"models/{run_name}_best",
        log_path=f"logs/{run_name}_eval",
        eval_freq=10_000,
        deterministic=True,
        render=False,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=f"models/{run_name}_checkpoints",
        name_prefix="ppo",
    )

    mlflow.set_experiment("trading-agent")
    with mlflow.start_run(run_name=f"PPO_{run_name}"):
        mlflow.log_params({
            "tickers":         str(tickers),
            "multi_stock":     multi,
            "use_signals":     use_signals,
            "total_timesteps": TOTAL_TIMESTEPS,
            "learning_rate":   LEARNING_RATE,
            "n_steps":         N_STEPS,
            "batch_size":      BATCH_SIZE,
        })

        model = PPO(
            "MlpPolicy",
            train_env,
            verbose=1,
            learning_rate=LEARNING_RATE,
            n_steps=N_STEPS,
            batch_size=BATCH_SIZE,
            n_epochs=10,
            gamma=0.95,
            gae_lambda=0.9,
            clip_range=0.3,
            ent_coef=0.01,
            device=DEVICE,
            tensorboard_log=f"logs/{run_name}_tensorboard",
            policy_kwargs=dict(net_arch=[256, 128, 64]),  # bigger network for multi-stock
        )

        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=[eval_callback, checkpoint_callback],
        )

        model.save(f"models/{run_name}_final")
        mlflow.log_artifact(f"models/{run_name}_final.zip")
        print(f"[trainer] Saved model → models/{run_name}_final.zip")

    return model


if __name__ == "__main__":
    train_multi()
