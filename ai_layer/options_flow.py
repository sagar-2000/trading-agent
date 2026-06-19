"""
Unusual options flow detector using yfinance (free, no API key needed).

Looks for:
  - Put/call volume ratio (bearish vs bullish pressure)
  - Unusual volume vs open interest (smart money activity)
"""

import logging
import yfinance as yf
from config import STOCK_UNIVERSE

logger = logging.getLogger(__name__)

HIGH_PC_RATIO = 1.5   # put/call > 1.5 = bearish
LOW_PC_RATIO  = 0.5   # put/call < 0.5 = bullish
VOL_OI_THRESH = 2.0   # volume/OI > 2x = unusual activity
MIN_VOL       = 100   # ignore contracts with tiny volume


def analyze_flow(ticker: str) -> dict:
    """
    Analyze options flow for a ticker using yfinance.
    Returns signal dict with bullish/bearish/neutral/unavailable.
    """
    try:
        tk = yf.Ticker(ticker)
        expirations = tk.options
        if not expirations:
            return _no_data(ticker, "No options expirations found")

        # Use nearest expiry
        chain = tk.option_chain(expirations[0])
        calls = chain.calls
        puts  = chain.puts

        call_vol = int(calls["volume"].fillna(0).sum())
        put_vol  = int(puts["volume"].fillna(0).sum())
        total    = call_vol + put_vol

        if total == 0:
            return _no_data(ticker, "No options volume today")

        pc_ratio = put_vol / (call_vol + 1e-9)

        # Detect unusual vol/OI contracts
        unusual_count = 0
        for df in [calls, puts]:
            for _, row in df.iterrows():
                vol = row.get("volume", 0) or 0
                oi  = row.get("openInterest", 0) or 0
                if oi > 0 and vol >= MIN_VOL and (vol / oi) > VOL_OI_THRESH:
                    unusual_count += 1

        unusual = unusual_count >= 3

        if pc_ratio > HIGH_PC_RATIO:
            signal = "bearish"
            reason = f"High put/call ratio {pc_ratio:.2f} (puts={put_vol:,} vs calls={call_vol:,})"
        elif pc_ratio < LOW_PC_RATIO:
            signal = "bullish"
            reason = f"Low put/call ratio {pc_ratio:.2f} (calls={call_vol:,} dominating)"
        else:
            signal = "neutral"
            reason = f"Put/call ratio {pc_ratio:.2f} — balanced flow"

        if unusual:
            reason += f" | {unusual_count} contracts with unusual vol/OI"

        return {
            "signal":      signal,
            "pc_ratio":    round(pc_ratio, 2),
            "call_volume": call_vol,
            "put_volume":  put_vol,
            "unusual":     unusual,
            "reason":      reason,
        }

    except Exception as e:
        logger.warning(f"[options] {ticker} failed: {e}")
        return _no_data(ticker, str(e))


def _no_data(ticker: str, reason: str) -> dict:
    return {
        "signal": "unavailable", "pc_ratio": None,
        "call_volume": 0, "put_volume": 0,
        "unusual": False, "reason": reason,
    }


def flow_context(tickers: list = STOCK_UNIVERSE) -> dict:
    return {ticker: analyze_flow(ticker) for ticker in tickers}


def format_for_telegram(context: dict) -> str:
    lines = ["*Options Flow:*"]
    found = False
    for ticker, info in context.items():
        if info["signal"] in ("bullish", "bearish"):
            found = True
            icon = "📈" if info["signal"] == "bullish" else "📉"
            lines.append(f"  {icon} *{ticker}*: {info['reason']}")
    if not found:
        lines.append("  No unusual options activity detected")
    return "\n".join(lines)


if __name__ == "__main__":
    ctx = flow_context(["NVDA", "META", "AAPL"])
    for ticker, info in ctx.items():
        print(f"{ticker}: {info['signal']} | {info['reason']}")
