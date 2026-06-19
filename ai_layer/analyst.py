"""
Claude-powered market analyst.

Takes Finnhub news + price context and returns structured signals:
  - which stocks to focus on today
  - sentiment per stock
  - market regime
  - confidence level
  - reasoning (for your Telegram alerts and dashboard)
"""

import json
import logging
from anthropic import Anthropic
from config import ANTHROPIC_API_KEY, STOCK_UNIVERSE

logger = logging.getLogger(__name__)

client = Anthropic(api_key=ANTHROPIC_API_KEY)

SYSTEM_PROMPT = """You are a professional quantitative analyst assistant for an algorithmic trading system.

Your job is to analyze financial news headlines and market context, then output structured trading signals.

Rules:
- Be objective and data-driven. Do not hype or catastrophize.
- Only flag HIGH confidence when there is a clear, specific catalyst (earnings beat, major contract, FDA approval, etc.)
- When news is vague or mixed, use MEDIUM or LOW confidence.
- Never recommend more than 3 stocks in the watchlist at once.
- You CAN suggest stocks outside the core universe if there is a major catalyst (FDA approval, blowout earnings, viral news, massive contract win). These go in dynamic_tickers.
- Only suggest dynamic tickers with HIGH confidence and a very specific catalyst.
- Always output valid JSON — no markdown, no explanation outside the JSON.
"""

ANALYSIS_PROMPT = """\
You are analyzing multiple data sources to decide which stocks to trade today.
Synthesize ALL sources below — news, Reddit sentiment, options flow, and pre-market gaps.
A strong trade idea is one where MULTIPLE sources agree (e.g. bullish news + Reddit buzz + call volume surge).
Return a JSON object with this exact structure (no markdown, no explanation, just JSON):

FIELDS:
- market_regime: one of trending_up, trending_down, ranging, volatile
- regime_reason: one sentence
- watchlist: list of up to 3 stocks from the CORE UNIVERSE to trade today, each containing:
    ticker, action_bias (bullish/bearish/neutral), confidence (high/medium/low),
    catalyst (brief string explaining ALL contributing signals),
    sentiment_score (float -1.0 to 1.0),
    time_horizon (intraday/swing/avoid),
    signal_sources (list of which sources agree: news/reddit/options/premarket)
- dynamic_tickers: list of up to 2 stocks NOT in the core universe surfaced by Reddit or options flow.
    Each entry: ticker, action_bias, confidence (must be high), catalyst, sentiment_score, signal_sources.
    Leave empty [] if no strong outside opportunities exist.
- avoid_tickers: list of ticker strings to skip today (include tickers with conflicting signals)
- macro_risk: one of low, medium, high
- macro_note: one sentence

--- CORE UNIVERSE ---
UNIVERSE_PLACEHOLDER

--- MARKET NEWS ---
MARKET_NEWS_PLACEHOLDER

--- STOCK-SPECIFIC NEWS ---
STOCK_NEWS_PLACEHOLDER

--- CURRENT PRICES ---
PRICE_PLACEHOLDER

--- REDDIT SENTIMENT (r/wallstreetbets + r/stocks) ---
REDDIT_PLACEHOLDER

--- OPTIONS FLOW (put/call ratios) ---
OPTIONS_PLACEHOLDER

--- PRE-MARKET GAPS ---
PREMARKET_PLACEHOLDER

--- SECTOR MOMENTUM (ETF daily % change) ---
SECTOR_PLACEHOLDER
Use sector momentum to tilt conviction: if a stock's sector ETF is down, require stronger stock-specific catalysts before rating it bullish. If the sector is up, it provides tailwind — note this in the catalyst field.
"""


def build_prompt(news_data: dict, prices: dict,
                 reddit: dict = None, options_flow: dict = None,
                 premarket: dict = None, sectors: dict = None) -> str:
    """Format all signal sources into a unified prompt for Claude."""

    universe_str = ", ".join(STOCK_UNIVERSE)

    # Market-level news
    market_headlines = news_data.get("_market", {}).get("headlines", [])
    market_news_str = "\n".join(
        f"- [{n['source']}] {n['headline']}" for n in market_headlines[:10]
    ) or "No market news available."

    # Per-stock news
    all_tickers = list(dict.fromkeys(list(STOCK_UNIVERSE) + [
        t for t in news_data.keys() if t != "_market" and t not in STOCK_UNIVERSE
    ]))
    stock_lines = []
    for ticker in all_tickers:
        entry = news_data.get(ticker, {})
        headlines = entry.get("headlines", [])
        stock_lines.append(f"\n{ticker}:")
        if headlines:
            for h in headlines[:4]:
                stock_lines.append(f"  - [{h['source']}] {h['headline']}")
        else:
            stock_lines.append("  - No recent news")
    stock_news_str = "\n".join(stock_lines)

    # Price context
    price_lines = [f"{t}: ${p:.2f}" for t, p in prices.items()]
    price_str = "\n".join(price_lines) or "No price data available."

    # Reddit sentiment
    reddit_lines = []
    if reddit:
        for ticker, info in sorted(reddit.items(), key=lambda x: -x[1].get("mentions", 0)):
            if info.get("mentions", 0) > 0:
                reddit_lines.append(
                    f"{ticker}: {info['mentions']} mentions, sentiment={info['sentiment']} "
                    f"(score={info['score']:.2f})"
                )
        if reddit_lines and len(reddit_lines) > 10:
            reddit_lines = reddit_lines[:10]
    reddit_str = "\n".join(reddit_lines) or "No Reddit data available."

    # Options flow
    options_lines = []
    if options_flow:
        for ticker, info in options_flow.items():
            if info.get("signal") != "unavailable":
                options_lines.append(
                    f"{ticker}: {info.get('signal','neutral')} | "
                    f"P/C ratio={info.get('pc_ratio','N/A')} | "
                    f"calls={info.get('call_volume',0):,} puts={info.get('put_volume',0):,}"
                    + (" [UNUSUAL ACTIVITY]" if info.get("unusual") else "")
                )
    options_str = "\n".join(options_lines) or "No options flow data available."

    # Pre-market gaps
    premarket_lines = []
    if premarket:
        for ticker, info in premarket.items():
            if info.get("signal") != "neutral":
                premarket_lines.append(f"{ticker}: {info.get('reason','')}")
    premarket_str = "\n".join(premarket_lines) or "No significant pre-market gaps."

    # Sector momentum
    sector_lines = []
    if sectors:
        for etf, info in sectors.items():
            arrow = "▲" if info["signal"] == "bullish" else ("▼" if info["signal"] == "bearish" else "→")
            sector_lines.append(
                f"{etf} ({info['name']}): {arrow} {info['chg_pct']:+.2f}% today"
                f"  [covers: {', '.join(info['tickers'])}]"
            )
    sector_str = "\n".join(sector_lines) or "No sector data available."

    return (
        ANALYSIS_PROMPT
        .replace("UNIVERSE_PLACEHOLDER",  universe_str)
        .replace("MARKET_NEWS_PLACEHOLDER", market_news_str)
        .replace("STOCK_NEWS_PLACEHOLDER", stock_news_str)
        .replace("PRICE_PLACEHOLDER",     price_str)
        .replace("REDDIT_PLACEHOLDER",    reddit_str)
        .replace("OPTIONS_PLACEHOLDER",   options_str)
        .replace("PREMARKET_PLACEHOLDER", premarket_str)
        .replace("SECTOR_PLACEHOLDER",    sector_str)
    )


def analyze(news_data: dict, prices: dict,
            reddit: dict = None, options_flow: dict = None,
            premarket: dict = None, sectors: dict = None) -> dict:
    """
    Main entry point. Accepts all signal sources and synthesizes via Claude.
    Falls back to neutral signal on any error.
    """
    prompt = build_prompt(news_data, prices, reddit, options_flow, premarket, sectors)

    try:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.content[0].text.strip()

        # Strip markdown code fences if Claude wraps in them
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        signal = json.loads(raw)
        signal.setdefault("dynamic_tickers", [])
        dynamic = [w["ticker"] for w in signal.get("dynamic_tickers", [])]
        logger.info(f"[analyst] Regime: {signal.get('market_regime')} | "
                    f"Watchlist: {[w['ticker'] for w in signal.get('watchlist', [])]} | "
                    f"Dynamic: {dynamic}")
        return signal

    except json.JSONDecodeError as e:
        logger.error(f"[analyst] Claude returned invalid JSON: {e}")
        return _neutral_signal()
    except Exception as e:
        logger.error(f"[analyst] Claude API error: {e}")
        return _neutral_signal()


def _neutral_signal() -> dict:
    """Safe fallback — no action taken when analysis fails."""
    return {
        "market_regime": "ranging",
        "regime_reason": "Analysis unavailable — defaulting to neutral.",
        "watchlist": [],
        "dynamic_tickers": [],
        "avoid_tickers": [],
        "macro_risk": "medium",
        "macro_note": "No macro data available.",
    }


def format_signal_for_telegram(signal: dict) -> str:
    """Format Claude's signal into a readable Telegram message."""
    regime = signal.get("market_regime", "unknown").replace("_", " ").title()
    macro_risk = signal.get("macro_risk", "unknown").upper()
    macro_note = signal.get("macro_note", "")

    lines = [
        f"*Market Analysis*",
        f"Regime: `{regime}`",
        f"Macro Risk: `{macro_risk}`",
        f"_{macro_note}_",
        "",
        "*Watchlist Today:*",
    ]

    for w in signal.get("watchlist", []):
        bias = w["action_bias"].upper()
        conf = w["confidence"].upper()
        lines.append(
            f"  *{w['ticker']}* — {bias} ({conf} confidence)\n"
            f"  _{w['catalyst']}_"
        )

    dynamic = signal.get("dynamic_tickers", [])
    if dynamic:
        lines.append("\n*Dynamic Picks (outside universe):*")
        for w in dynamic:
            bias = w["action_bias"].upper()
            lines.append(
                f"  *{w['ticker']}* — {bias} (HIGH confidence)\n"
                f"  _{w['catalyst']}_"
            )

    if signal.get("avoid_tickers"):
        lines.append(f"\nAvoid: `{', '.join(signal['avoid_tickers'])}`")

    return "\n".join(lines)


if __name__ == "__main__":
    # Quick test with dummy data
    from ai_layer.news import fetch_all_universe_news
    from broker.broker import AlpacaBroker

    print("[test] Fetching news...")
    news_data = fetch_all_universe_news()

    print("[test] Fetching prices...")
    broker = AlpacaBroker()
    prices = {t: broker.get_latest_price(t) for t in STOCK_UNIVERSE}

    print("[test] Running Claude analysis...")
    signal = analyze(news_data, prices)

    print("\n── Claude Signal ──")
    print(json.dumps(signal, indent=2))

    print("\n── Telegram Format ──")
    print(format_signal_for_telegram(signal))
