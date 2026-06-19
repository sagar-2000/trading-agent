"""
Reddit WSB sentiment scraper — no API key needed.
Uses Reddit's public JSON endpoint to scan r/wallstreetbets for ticker mentions.
"""

import re
import logging
import requests
from collections import defaultdict
from config import STOCK_UNIVERSE

logger = logging.getLogger(__name__)

HEADERS = {"User-Agent": "trading-bot/1.0"}
SUBREDDITS = ["wallstreetbets", "stocks", "investing"]
TOP_POSTS  = 25   # scan top N hot posts per subreddit
MIN_MENTIONS = 2  # ignore tickers mentioned only once


def _fetch_hot(subreddit: str) -> list[dict]:
    try:
        url  = f"https://www.reddit.com/r/{subreddit}/hot.json?limit={TOP_POSTS}"
        resp = requests.get(url, headers=HEADERS, timeout=10)
        posts = resp.json()["data"]["children"]
        return [p["data"] for p in posts]
    except Exception as e:
        logger.warning(f"[reddit] {subreddit} fetch failed: {e}")
        return []


def _extract_tickers(text: str) -> list[str]:
    """Extract uppercase ticker-like words (2-5 chars) from text."""
    return re.findall(r'\b[A-Z]{2,5}\b', text or "")


# Words that look like tickers but aren't
STOPWORDS = {
    "I", "A", "THE", "AND", "OR", "FOR", "TO", "IN", "IS", "IT",
    "BE", "DO", "IF", "NO", "SO", "UP", "AT", "BY", "MY", "WE",
    "ON", "AS", "AN", "OF", "ARE", "BUT", "NOT", "YOU", "ALL",
    "CAN", "HAS", "HAD", "HIM", "HIS", "HOW", "ITS", "MAY", "NEW",
    "NOW", "OLD", "OUR", "OUT", "OWN", "SAY", "SHE", "TOO", "USE",
    "WAS", "WAY", "WHO", "WHY", "WILL", "WITH", "THIS", "THAT",
    "FROM", "THEY", "BEEN", "HAVE", "MORE", "ALSO", "WHEN", "WHAT",
    "YOLO", "HOLD", "PUTS", "CALL", "CALLS", "GAIN", "LOSS", "BEAR",
    "BULL", "MOON", "CEO", "IPO", "ETF", "NYSE", "SEC", "FED", "GDP",
    "USD", "EUR", "IMO", "TBH", "DD", "EOD", "ATH", "ATL", "FOMO",
    "WSB", "RH", "EPS", "PE", "AI", "EV", "US",
}


def scan_reddit(tickers: list = None) -> dict:
    """
    Scan WSB + stocks subreddits for ticker mentions and sentiment.

    Returns:
      {
        ticker: {
          "mentions":   int,
          "sentiment":  "bullish" | "bearish" | "neutral",
          "score":      float (-1 to 1),
          "posts":      [list of matching post titles],
        }
      }
    """
    mention_count  = defaultdict(int)
    mention_posts  = defaultdict(list)
    bullish_words  = {"bull", "bullish", "buy", "calls", "moon", "rocket",
                      "squeeze", "long", "upside", "breakout", "surge"}
    bearish_words  = {"bear", "bearish", "sell", "puts", "crash", "short",
                      "dump", "downside", "bubble", "overvalued", "tank"}

    sentiment_score = defaultdict(float)

    for sub in SUBREDDITS:
        posts = _fetch_hot(sub)
        for post in posts:
            title = post.get("title", "")
            body  = post.get("selftext", "")
            full  = (title + " " + body).upper()
            found = set(_extract_tickers(full)) - STOPWORDS

            # Score sentiment of this post
            words  = set(full.lower().split())
            bull_s = len(words & bullish_words)
            bear_s = len(words & bearish_words)
            post_score = (bull_s - bear_s) / (bull_s + bear_s + 1e-9)

            for t in found:
                mention_count[t]  += 1
                sentiment_score[t] += post_score
                if title and len(mention_posts[t]) < 3:
                    mention_posts[t].append(title[:80])

    # Filter to tickers with enough mentions
    watch = tickers or STOCK_UNIVERSE
    results = {}

    # Include universe tickers regardless of mention count
    all_interesting = set(watch) | {
        t for t, c in mention_count.items()
        if c >= MIN_MENTIONS and t not in STOPWORDS
    }

    for ticker in all_interesting:
        count = mention_count.get(ticker, 0)
        if count == 0 and ticker not in watch:
            continue

        avg_score = sentiment_score[ticker] / (count + 1e-9)
        if avg_score > 0.1:
            sentiment = "bullish"
        elif avg_score < -0.1:
            sentiment = "bearish"
        else:
            sentiment = "neutral"

        results[ticker] = {
            "mentions":  count,
            "sentiment": sentiment,
            "score":     round(avg_score, 3),
            "posts":     mention_posts.get(ticker, []),
        }

    logger.info(f"[reddit] Scanned — top mentions: "
                f"{sorted([(t,v['mentions']) for t,v in results.items() if v['mentions']>0], key=lambda x: -x[1])[:5]}")
    return results


def format_for_telegram(context: dict) -> str:
    lines = ["*Reddit Sentiment (WSB):*"]
    hot = [(t, v) for t, v in context.items()
           if v["mentions"] >= MIN_MENTIONS and v["sentiment"] != "neutral"]
    hot.sort(key=lambda x: -x[1]["mentions"])

    if not hot:
        lines.append("  No unusual Reddit activity detected")
    else:
        for ticker, info in hot[:5]:
            icon = "🚀" if info["sentiment"] == "bullish" else "🔻"
            lines.append(f"  {icon} *{ticker}*: {info['mentions']} mentions ({info['sentiment']})")
            if info["posts"]:
                lines.append(f"    _{info['posts'][0]}_")
    return "\n".join(lines)


if __name__ == "__main__":
    results = scan_reddit()
    for t, v in sorted(results.items(), key=lambda x: -x[1]["mentions"]):
        if v["mentions"] > 0:
            print(f"{t}: {v['mentions']} mentions | {v['sentiment']} ({v['score']:.2f})")
