"""
Sector momentum filter using SPY and QQQ.

If the broad market is down significantly, avoid new buys entirely.
This prevents the bot from buying into a market-wide selloff.
"""

import logging
from datetime import date, timedelta
from config import STOCK_UNIVERSE

logger = logging.getLogger(__name__)

SPY_DOWN_THRESHOLD = -0.015   # -1.5% SPY = bad market day, no new buys
QQQ_DOWN_THRESHOLD = -0.020   # -2.0% QQQ = tech selloff, no new tech buys
TECH_TICKERS = {"AAPL", "NVDA", "MSFT", "META", "GOOGL", "AMZN"}

# Sector ETF → display name + tickers in our universe that belong to it
SECTOR_ETFS = {
    "XLK":  {"name": "Technology",           "tickers": ["AAPL", "MSFT", "NVDA"]},
    "XLC":  {"name": "Communication Svcs",   "tickers": ["META", "GOOGL"]},
    "XLY":  {"name": "Consumer Discretionary","tickers": ["AMZN", "TSLA"]},
}


def get_sector_momentum(broker) -> dict:
    """
    Fetch daily % change for each sector ETF.
    Returns { "XLK": {"name":..., "chg_pct":..., "signal":..., "tickers":[...]}, ... }
    """
    try:
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame
        from datetime import date, timedelta

        today     = date.today()
        lookback  = today - timedelta(days=5)
        results   = {}

        for etf, meta in SECTOR_ETFS.items():
            req = StockBarsRequest(
                symbol_or_symbols=etf,
                timeframe=TimeFrame.Day,
                start=lookback.isoformat(),
                end=today.isoformat(),
            )
            bars = broker.data.get_stock_bars(req)
            try:
                bar_list = bars[etf]
            except (KeyError, TypeError):
                bar_list = []

            if len(bar_list) >= 2:
                prev = float(bar_list[-2].close)
                curr = float(bar_list[-1].close)
                chg  = (curr - prev) / prev * 100
            else:
                chg = 0.0

            if chg >= 0.5:
                signal = "bullish"
            elif chg <= -0.5:
                signal = "bearish"
            else:
                signal = "neutral"

            results[etf] = {
                "name":    meta["name"],
                "chg_pct": round(chg, 2),
                "signal":  signal,
                "tickers": meta["tickers"],
            }

        logger.info(f"[sector] {[(e, v['chg_pct']) for e, v in results.items()]}")
        return results

    except Exception as e:
        logger.warning(f"[sector] Fetch failed: {e}")
        return {}


def get_market_momentum(broker) -> dict:
    """
    Check SPY and QQQ daily change.
    Returns regime dict with ok_to_buy flag.
    """
    try:
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        today     = date.today()
        yesterday = today - timedelta(days=3)

        results = {}
        for symbol in ["SPY", "QQQ"]:
            req = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Day,
                start=yesterday.isoformat(),
                end=today.isoformat(),
            )
            bars     = broker.data.get_stock_bars(req)
            try:
                bar_list = bars[symbol]
            except (KeyError, TypeError):
                bar_list = []

            if len(bar_list) >= 2:
                prev  = float(bar_list[-2].close)
                curr  = float(bar_list[-1].close)
                chg   = (curr - prev) / prev
            elif len(bar_list) == 1:
                # Market just opened — use open vs prev close approximation
                curr  = broker.get_latest_price(symbol)
                prev  = float(bar_list[-1].close)
                chg   = (curr - prev) / prev
            else:
                chg = 0.0

            results[symbol] = round(chg * 100, 2)

        spy_chg = results.get("SPY", 0) / 100
        qqq_chg = results.get("QQQ", 0) / 100

        market_down  = spy_chg <= SPY_DOWN_THRESHOLD
        tech_down    = qqq_chg <= QQQ_DOWN_THRESHOLD

        if market_down and tech_down:
            regime  = "risk_off"
            reason  = f"SPY {spy_chg:+.1%} and QQQ {qqq_chg:+.1%} — broad selloff, no new buys"
            ok_to_buy_all  = False
            ok_to_buy_tech = False
        elif market_down:
            regime  = "market_weak"
            reason  = f"SPY {spy_chg:+.1%} — market weak, caution advised"
            ok_to_buy_all  = False
            ok_to_buy_tech = False
        elif tech_down:
            regime  = "tech_weak"
            reason  = f"QQQ {qqq_chg:+.1%} — tech sector weak, avoiding tech stocks"
            ok_to_buy_all  = True
            ok_to_buy_tech = False
        else:
            regime  = "normal"
            reason  = f"SPY {spy_chg:+.1%} QQQ {qqq_chg:+.1%} — market healthy"
            ok_to_buy_all  = True
            ok_to_buy_tech = True

        logger.info(f"[regime] {regime} | {reason}")

        return {
            "regime":          regime,
            "reason":          reason,
            "spy_chg":         results.get("SPY", 0),
            "qqq_chg":         results.get("QQQ", 0),
            "ok_to_buy_all":   ok_to_buy_all,
            "ok_to_buy_tech":  ok_to_buy_tech,
        }

    except Exception as e:
        logger.warning(f"[regime] Market momentum check failed: {e}")
        return {
            "regime": "unknown", "reason": str(e),
            "spy_chg": 0, "qqq_chg": 0,
            "ok_to_buy_all": True, "ok_to_buy_tech": True,
        }


def is_ok_to_buy(ticker: str, momentum: dict) -> tuple[bool, str]:
    """Returns (ok_to_buy, reason) for a specific ticker given market momentum."""
    if not momentum.get("ok_to_buy_all", True):
        return False, f"Market regime: {momentum['reason']}"
    if ticker in TECH_TICKERS and not momentum.get("ok_to_buy_tech", True):
        return False, f"Tech sector weak: {momentum['reason']}"
    return True, "ok"


def format_sector_for_telegram(sectors: dict) -> str:
    if not sectors:
        return "*Sector Momentum:*\n  No sector data available"
    lines = ["*Sector Momentum:*"]
    for etf, info in sectors.items():
        icon = "⬆️" if info["signal"] == "bullish" else ("⬇️" if info["signal"] == "bearish" else "➡️")
        lines.append(f"  {icon} {etf} ({info['name']}): `{info['chg_pct']:+.2f}%`")
    return "\n".join(lines)


def format_for_telegram(momentum: dict) -> str:
    regime = momentum.get("regime", "unknown").replace("_", " ").title()
    spy = momentum.get("spy_chg", 0)
    qqq = momentum.get("qqq_chg", 0)
    icon = "✅" if momentum.get("ok_to_buy_all") else "🚫"
    return (f"*Market Momentum:*\n"
            f"  {icon} {regime} | SPY `{spy:+.2f}%` QQQ `{qqq:+.2f}%`\n"
            f"  _{momentum.get('reason', '')}_")


if __name__ == "__main__":
    from broker.broker import AlpacaBroker
    broker = AlpacaBroker()
    m = get_market_momentum(broker)
    print(m)
