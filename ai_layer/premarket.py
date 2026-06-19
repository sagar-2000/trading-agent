"""
Pre-market gap detection using Alpaca historical bars.

A gap up/down before market open is a strong signal:
  - Gap up  > +2% on news = bullish momentum likely to continue
  - Gap down > -2% on news = bearish, avoid buying
"""

import logging
from datetime import date, timedelta
from config import STOCK_UNIVERSE

logger = logging.getLogger(__name__)

GAP_BULLISH_THRESH = 0.02   # +2% gap up = bullish
GAP_BEARISH_THRESH = -0.02  # -2% gap down = bearish


def get_premarket_gap(ticker: str, broker) -> dict:
    """
    Compare today's pre-market price to yesterday's close.
    Returns gap percentage and signal.
    """
    try:
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame
        from datetime import datetime, timezone

        today     = date.today()
        yesterday = today - timedelta(days=3)  # go back 3 days to handle weekends

        # Get last 2 daily bars (yesterday's close)
        req = StockBarsRequest(
            symbol_or_symbols=ticker,
            timeframe=TimeFrame.Day,
            start=yesterday.isoformat(),
            end=today.isoformat(),
        )
        bars = broker.data.get_stock_bars(req)
        try:
            bar_list = bars[ticker]
        except (KeyError, TypeError):
            bar_list = []

        if not bar_list:
            return _no_data(ticker, "No daily bars")

        prev_close = float(bar_list[-1].close)

        # Get current price as pre-market proxy
        current_price = broker.get_latest_price(ticker)
        gap_pct = (current_price - prev_close) / prev_close

        if gap_pct >= GAP_BULLISH_THRESH:
            signal = "bullish"
            reason = f"Gap UP {gap_pct:+.1%} (${prev_close:.2f} → ${current_price:.2f})"
        elif gap_pct <= GAP_BEARISH_THRESH:
            signal = "bearish"
            reason = f"Gap DOWN {gap_pct:+.1%} (${prev_close:.2f} → ${current_price:.2f})"
        else:
            signal = "neutral"
            reason = f"Flat {gap_pct:+.1%} from previous close"

        return {
            "signal":       signal,
            "gap_pct":      round(gap_pct * 100, 2),
            "prev_close":   prev_close,
            "current":      current_price,
            "reason":       reason,
        }

    except Exception as e:
        logger.warning(f"[premarket] {ticker} failed: {e}")
        return _no_data(ticker, str(e))


def _no_data(ticker: str, reason: str) -> dict:
    return {
        "signal": "neutral", "gap_pct": 0.0,
        "prev_close": 0.0, "current": 0.0, "reason": reason,
    }


def premarket_context(tickers: list, broker) -> dict:
    return {ticker: get_premarket_gap(ticker, broker) for ticker in tickers}


def format_for_telegram(context: dict) -> str:
    lines = ["*Pre-Market Gaps:*"]
    found = False
    for ticker, info in context.items():
        if info["signal"] != "neutral":
            found = True
            icon = "⬆️" if info["signal"] == "bullish" else "⬇️"
            lines.append(f"  {icon} *{ticker}*: {info['reason']}")
    if not found:
        lines.append("  No significant pre-market gaps")
    return "\n".join(lines)


if __name__ == "__main__":
    from broker.broker import AlpacaBroker
    broker = AlpacaBroker()
    ctx = premarket_context(STOCK_UNIVERSE, broker)
    for t, info in ctx.items():
        print(f"{t}: {info['signal']} | {info['reason']}")
