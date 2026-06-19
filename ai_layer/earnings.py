"""
Earnings calendar via Finnhub.

Provides two things:
  1. is_earnings_week(ticker)  — True if earnings within 5 days either side
  2. earnings_context(tickers) — dict summary passed into Claude's prompt
"""

import logging
from datetime import date, timedelta
import finnhub
from config import FINNHUB_API_KEY, STOCK_UNIVERSE

logger = logging.getLogger(__name__)
client = finnhub.Client(api_key=FINNHUB_API_KEY)

DANGER_DAYS_BEFORE = 2   # avoid buying within 2 days of earnings
DANGER_DAYS_AFTER  = 1   # avoid holding 1 day after (gap risk)


def get_earnings_dates(ticker: str, lookahead_days: int = 30) -> list[dict]:
    """Return upcoming earnings for ticker within lookahead window."""
    try:
        today = date.today()
        end   = today + timedelta(days=lookahead_days)
        data  = client.earnings_calendar(
            symbol=ticker,
            _from=today.isoformat(),
            to=end.isoformat(),
        )
        results = []
        for e in data.get("earningsCalendar", []):
            results.append({
                "ticker": ticker,
                "date":   e.get("date"),
                "hour":   e.get("hour", "unknown"),  # bmo=before open, amc=after close
                "eps_est": e.get("epsEstimate"),
            })
        return results
    except Exception as ex:
        logger.warning(f"[earnings] {ticker} lookup failed: {ex}")
        return []


def earnings_risk(ticker: str) -> dict:
    """
    Returns:
      {
        "has_upcoming": bool,
        "days_until":   int | None,
        "date":         str | None,
        "hour":         str | None,
        "avoid":        bool,   # True if within danger window
        "reason":       str,
      }
    """
    upcoming = get_earnings_dates(ticker, lookahead_days=7)

    if not upcoming:
        return {
            "has_upcoming": False,
            "days_until":   None,
            "date":         None,
            "hour":         None,
            "avoid":        False,
            "reason":       "No earnings in next 7 days",
        }

    today  = date.today()
    entry  = upcoming[0]
    e_date = date.fromisoformat(entry["date"])
    days_until = (e_date - today).days

    avoid = -DANGER_DAYS_AFTER <= days_until <= DANGER_DAYS_BEFORE

    if days_until < 0:
        reason = f"Earnings were {abs(days_until)}d ago — post-earnings gap risk"
    elif days_until == 0:
        reason = f"Earnings TODAY ({entry['hour']}) — do not trade"
    else:
        reason = f"Earnings in {days_until}d on {entry['date']} ({entry['hour']})"

    return {
        "has_upcoming": True,
        "days_until":   days_until,
        "date":         entry["date"],
        "hour":         entry["hour"],
        "avoid":        avoid,
        "reason":       reason,
    }


def earnings_context(tickers: list = STOCK_UNIVERSE) -> dict:
    """
    Returns a dict {ticker: earnings_risk_dict} for all tickers.
    Used to inject earnings awareness into Claude's prompt and the trade gate.
    """
    context = {}
    for ticker in tickers:
        context[ticker] = earnings_risk(ticker)
        if context[ticker]["has_upcoming"]:
            logger.info(f"[earnings] {ticker}: {context[ticker]['reason']}")
    return context


def format_for_telegram(context: dict) -> str:
    """Format earnings context into a Telegram-friendly string."""
    lines = ["*Earnings Calendar:*"]
    any_risk = False
    for ticker, info in context.items():
        if info["has_upcoming"]:
            any_risk = True
            flag = "⚠️ AVOID" if info["avoid"] else "📅"
            lines.append(f"  {flag} *{ticker}*: {info['reason']}")
    if not any_risk:
        lines.append("  No earnings risk this week")
    return "\n".join(lines)


if __name__ == "__main__":
    ctx = earnings_context()
    for ticker, info in ctx.items():
        print(f"{ticker}: {info['reason']} | avoid={info['avoid']}")
