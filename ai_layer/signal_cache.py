"""
Pre-computes and caches Claude signals for historical training data.

For each date in the training window, we simulate what Claude would have said
by using only news available ON or BEFORE that date (no look-ahead bias).

Since calling Claude for 1000+ historical dates would be expensive and slow,
we use a lightweight rule-based approximation for training:
  - RSI < 30  → sentiment -0.6 (oversold = bearish signal)
  - RSI > 70  → sentiment +0.6 (overbought momentum)
  - MACD hist > 0 and rising → bullish
  - BB position < 0.2 → near lower band, potential reversal
  - Volume spike (>2x avg) → catalyst_flag = 1

In live trading, real Claude signals replace these approximations.
This gives the RL agent the right *shape* of signal to learn from.
"""

import numpy as np
import pandas as pd


REGIME_MAP = {
    "trending_up":   1.0,
    "trending_down": -1.0,
    "ranging":       0.0,
    "volatile":      0.0,
}

CONFIDENCE_MAP = {
    "high":   1.0,
    "medium": 0.5,
    "low":    0.2,
}


def compute_proxy_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add 4 Claude-proxy signal columns to a price dataframe.
    These approximate what Claude would output for each historical date.

    Columns added:
      - ai_sentiment    : float -1.0 to 1.0
      - ai_confidence   : float 0.0 to 1.0
      - ai_regime       : float -1.0 (bear) to 1.0 (bull)
      - ai_catalyst     : float 0.0 or 1.0
    """
    df = df.copy()

    close  = df["close"]
    rsi    = df.get("rsi", pd.Series(50, index=df.index))
    macd_h = df.get("macd_hist", pd.Series(0, index=df.index))
    bb_pos = _bb_position(df)
    vol    = df.get("volume", pd.Series(1, index=df.index))
    vol_ma = vol.rolling(20, min_periods=1).mean()

    # ── Sentiment: combines RSI, MACD, BB position ────────────────────────
    rsi_signal  = (rsi - 50) / 50            # -1 to +1
    macd_signal = np.sign(macd_h) * np.minimum(np.abs(macd_h / (close + 1e-9)) * 50, 1.0)
    bb_signal   = (bb_pos - 0.5) * 2        # -1 (at lower) to +1 (at upper)

    sentiment = (rsi_signal * 0.4 + macd_signal * 0.4 + bb_signal * 0.2)
    df["ai_sentiment"] = sentiment.clip(-1.0, 1.0).fillna(0.0)

    # ── Confidence: higher when signals agree ─────────────────────────────
    agreement = (np.sign(rsi_signal) == np.sign(macd_signal)).astype(float)
    strong     = (np.abs(sentiment) > 0.4).astype(float)
    df["ai_confidence"] = ((agreement * 0.5 + strong * 0.5)).fillna(0.2)

    # ── Regime: based on 50-day trend direction ───────────────────────────
    ma50  = close.rolling(50, min_periods=10).mean()
    trend = np.sign(close - ma50)
    df["ai_regime"] = trend.fillna(0.0)

    # ── Catalyst: volume spike > 2x average ──────────────────────────────
    df["ai_catalyst"] = ((vol / (vol_ma + 1e-9)) > 2.0).astype(float).fillna(0.0)

    return df


def inject_live_signal(df: pd.DataFrame, signal: dict, date: str) -> pd.DataFrame:
    """
    Overwrite proxy signals for a specific date with real Claude output.
    Used in live/paper trading to inject today's actual Claude signal.
    """
    df = df.copy()
    if date not in df.index:
        return df

    watchlist = signal.get("watchlist", [])
    ticker_signal = watchlist[0] if watchlist else {}

    df.loc[date, "ai_sentiment"]  = float(ticker_signal.get("sentiment_score", 0.0))
    df.loc[date, "ai_confidence"] = CONFIDENCE_MAP.get(ticker_signal.get("confidence", "low"), 0.2)
    df.loc[date, "ai_regime"]     = REGIME_MAP.get(signal.get("market_regime", "ranging"), 0.0)
    df.loc[date, "ai_catalyst"]   = 1.0 if ticker_signal.get("time_horizon") != "avoid" else 0.0

    return df


def _bb_position(df: pd.DataFrame) -> pd.Series:
    bb_up = df.get("bb_upper", df["close"])
    bb_lo = df.get("bb_lower", df["close"])
    return (df["close"] - bb_lo) / (bb_up - bb_lo + 1e-9)
