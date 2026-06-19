"""
Finnhub news fetcher.
Pulls company-specific and general market news, deduplicates, and returns
clean headline lists ready for Claude to analyze.
"""

import time
import logging
import requests
from datetime import datetime, timedelta
from config import FINNHUB_API_KEY, STOCK_UNIVERSE

logger = logging.getLogger(__name__)

BASE_URL = "https://finnhub.io/api/v1"


def _get(endpoint: str, params: dict) -> dict | list:
    params["token"] = FINNHUB_API_KEY
    resp = requests.get(f"{BASE_URL}{endpoint}", params=params, timeout=10)
    resp.raise_for_status()
    return resp.json()


def fetch_company_news(ticker: str, days_back: int = 1) -> list[dict]:
    """Fetch recent news articles for a specific ticker."""
    today = datetime.utcnow().date()
    from_date = (today - timedelta(days=days_back)).isoformat()
    to_date = today.isoformat()

    try:
        articles = _get("/company-news", {
            "symbol": ticker,
            "from": from_date,
            "to": to_date,
        })
        return _clean(articles, ticker)
    except Exception as e:
        logger.warning(f"[news] Failed to fetch news for {ticker}: {e}")
        return []


def fetch_market_news(category: str = "general") -> list[dict]:
    """Fetch broad market news (general, forex, crypto, merger)."""
    try:
        articles = _get("/news", {"category": category})
        return _clean(articles[:20])  # cap at 20 for general news
    except Exception as e:
        logger.warning(f"[news] Failed to fetch market news: {e}")
        return []


def fetch_sentiment(ticker: str) -> dict:
    """Sentiment endpoint is a Finnhub paid feature — return empty, Claude handles sentiment."""
    return {"ticker": ticker, "buzz_score": 0, "sentiment_score": 0}


def fetch_all_universe_news(tickers: list = STOCK_UNIVERSE, delay: float = 1.1) -> dict:
    """
    Fetch news + sentiment for every ticker in the universe.
    Respects Finnhub's 60 calls/min rate limit with a delay between calls.
    Returns {ticker: {"headlines": [...], "sentiment": {...}}}
    """
    results = {}
    for ticker in tickers:
        logger.info(f"[news] Fetching {ticker}...")
        headlines = fetch_company_news(ticker)
        sentiment = fetch_sentiment(ticker)
        results[ticker] = {
            "headlines": headlines,
            "sentiment": sentiment,
        }
        time.sleep(delay)  # stay within 60 calls/min

    market = fetch_market_news("general")
    results["_market"] = {"headlines": market, "sentiment": {}}
    return results


def _clean(articles: list, ticker: str = None) -> list[dict]:
    """Normalize and deduplicate articles."""
    seen = set()
    clean = []
    for a in articles:
        headline = a.get("headline", "").strip()
        if not headline or headline in seen:
            continue
        seen.add(headline)
        clean.append({
            "ticker": ticker or a.get("related", ""),
            "headline": headline,
            "summary": a.get("summary", "")[:300],
            "source": a.get("source", ""),
            "url": a.get("url", ""),
            "datetime": datetime.utcfromtimestamp(a.get("datetime", 0)).isoformat(),
        })
    return clean


if __name__ == "__main__":
    print("── Company News: NVDA ──")
    news = fetch_company_news("NVDA")
    for n in news[:3]:
        print(f"  [{n['source']}] {n['headline']}")

    print("\n── Sentiment: NVDA ──")
    s = fetch_sentiment("NVDA")
    print(f"  Score: {s['sentiment_score']} | Buzz: {s['buzz_score']}")

    print("\n── Market News ──")
    market = fetch_market_news()
    for n in market[:3]:
        print(f"  [{n['source']}] {n['headline']}")
