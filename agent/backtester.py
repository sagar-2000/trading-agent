import pandas as pd
import numpy as np
from stable_baselines3 import PPO
from env.trading_env import TradingEnv
from data.fetcher import load_stock_data
from ai_layer.signal_cache import compute_proxy_signals
from config import VAL_START, VAL_END, INITIAL_BALANCE


def backtest(ticker: str, model_path: str, use_signals: bool = True):
    data = load_stock_data([ticker])
    df = data[ticker]
    if use_signals:
        df = compute_proxy_signals(df)
    val_df = df[(df.index >= VAL_START) & (df.index <= VAL_END)].copy()

    print(f"[backtest] {ticker} | {len(val_df)} rows on validation set")

    env = TradingEnv(val_df, mode="val", use_signals=use_signals)
    model = PPO.load(model_path)

    obs, _ = env.reset()
    portfolio_values = [INITIAL_BALANCE]
    actions_taken = []

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, info = env.step(int(action))
        portfolio_values.append(info["portfolio_value"])
        actions_taken.append({"step": info["step"], "action": int(action)})
        if done:
            break

    results = _compute_metrics(portfolio_values, val_df)
    _print_report(ticker, results, env.trade_log)
    return results, env.trade_log


def _compute_metrics(portfolio_values: list, df: pd.DataFrame) -> dict:
    values = np.array(portfolio_values)
    returns = np.diff(values) / values[:-1]

    total_return = (values[-1] - values[0]) / values[0] * 100
    sharpe = np.mean(returns) / (np.std(returns) + 1e-9) * np.sqrt(252)

    peak = np.maximum.accumulate(values)
    drawdowns = (peak - values) / peak
    max_drawdown = drawdowns.max() * 100

    # Buy & hold benchmark
    bh_return = (df["close"].iloc[-1] - df["close"].iloc[0]) / df["close"].iloc[0] * 100

    return {
        "final_value": round(values[-1], 2),
        "total_return_pct": round(total_return, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown_pct": round(max_drawdown, 2),
        "buy_hold_return_pct": round(bh_return, 2),
        "alpha": round(total_return - bh_return, 2),
    }


def _print_report(ticker: str, metrics: dict, trade_log: list):
    print(f"\n{'='*50}")
    print(f"  Backtest Report — {ticker}")
    print(f"{'='*50}")
    print(f"  Final Portfolio Value : ${metrics['final_value']:,.2f}")
    print(f"  Total Return          : {metrics['total_return_pct']}%")
    print(f"  Buy & Hold Return     : {metrics['buy_hold_return_pct']}%")
    print(f"  Alpha                 : {metrics['alpha']}%")
    print(f"  Sharpe Ratio          : {metrics['sharpe_ratio']}")
    print(f"  Max Drawdown          : {metrics['max_drawdown_pct']}%")
    print(f"  Total Trades          : {len(trade_log)}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    backtest("NVDA", "models/NVDA_final")
