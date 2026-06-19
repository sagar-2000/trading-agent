import os
import math
import yfinance as yf
import pandas as pd
import ta
from config import STOCK_UNIVERSE, TRAIN_START, VAL_END, INTERVAL


def fetch_ohlcv(ticker: str, start: str, end: str, interval: str = "1d") -> pd.DataFrame:
    df = yf.download(ticker, start=start, end=end, interval=interval, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower() for c in df.columns]
    df.dropna(inplace=True)
    return df


def fetch_ohlcv_batch(tickers: list, start: str, end: str, interval: str = "1d") -> dict:
    """Download all tickers in one API call to avoid rate limiting."""
    import time
    for attempt in range(4):
        try:
            raw = yf.download(
                tickers, start=start, end=end,
                interval=interval, progress=False,
                auto_adjust=True, group_by="ticker",
                repair=False,
            )
            if raw.empty:
                raise ValueError("Empty response from yfinance")

            result = {}
            for ticker in tickers:
                try:
                    if len(tickers) == 1:
                        df = raw.copy()
                    else:
                        df = raw[ticker].copy()
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = df.columns.get_level_values(0)
                    df.columns = [c.lower() for c in df.columns]
                    df.dropna(inplace=True)
                    if not df.empty:
                        result[ticker] = df
                        print(f"  {ticker}: {len(df)} rows")
                    else:
                        print(f"  {ticker}: empty after dropna — skipping")
                except Exception as te:
                    print(f"  {ticker}: parse error — {te}")
            return result
        except Exception as e:
            wait = 60 * (attempt + 1)
            print(f"[batch fetch] attempt {attempt+1}/4 failed: {e}")
            print(f"  → waiting {wait}s before retry (Yahoo Finance rate limit)...")
            time.sleep(wait)
    return {}


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Trend
    df["ema_9"]  = ta.trend.EMAIndicator(close, window=9).ema_indicator()
    df["ema_21"] = ta.trend.EMAIndicator(close, window=21).ema_indicator()
    df["ema_50"] = ta.trend.EMAIndicator(close, window=50).ema_indicator()

    # Momentum
    df["rsi"] = ta.momentum.RSIIndicator(close, window=14).rsi()
    macd = ta.trend.MACD(close, window_fast=12, window_slow=26, window_sign=9)
    df["macd"]        = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_hist"]   = macd.macd_diff()

    # Volatility
    bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_mid"]   = bb.bollinger_mavg()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / (df["bb_mid"] + 1e-9)
    df["atr"]      = ta.volatility.AverageTrueRange(high, low, close, window=14).average_true_range()

    # Volume
    df["obv"] = ta.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()

    # Price-derived
    df["returns"]      = close.pct_change()
    df["log_returns"]  = df["returns"].apply(lambda x: math.log(1 + x) if not math.isnan(x) else 0)
    df["volatility_20"] = df["returns"].rolling(20).std()

    df.dropna(inplace=True)
    return df


def load_stock_data(
    tickers: list = STOCK_UNIVERSE,
    start: str = TRAIN_START,
    end: str = VAL_END,
    interval: str = INTERVAL,
    save: bool = True,
) -> dict:
    os.makedirs("data/raw", exist_ok=True)
    data = {}

    # Load any already-cached tickers
    missing = []
    for ticker in tickers:
        cache_path = f"data/raw/{ticker}_{interval}.csv"
        if os.path.exists(cache_path):
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            print(f"[cache] {ticker}: {len(df)} rows")
            data[ticker] = df
        else:
            missing.append(ticker)

    if not missing:
        return data

    # Download all missing tickers in a single batch call
    print(f"[fetch] Downloading {missing} in one batch request...")
    raw_batch = fetch_ohlcv_batch(missing, start, end, interval)

    for ticker, df in raw_batch.items():
        try:
            df = add_indicators(df)
            if save:
                df.to_csv(f"data/raw/{ticker}_{interval}.csv")
            data[ticker] = df
        except Exception as e:
            print(f"  [skip] {ticker} — indicator error: {e}")

    failed = [t for t in missing if t not in data]
    if failed:
        print(f"[warning] Failed to load: {failed}")

    return data


if __name__ == "__main__":
    data = load_stock_data(["NVDA"])
    df = data["NVDA"]
    print(f"\nNVDA: {len(df)} rows, {df.shape[1]} features")
    print(df[["close", "rsi", "macd", "bb_width", "atr", "returns"]].tail(5))
