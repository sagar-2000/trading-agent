"""
Live trading loop.

Architecture per cycle (every 5 minutes during market hours):
  1. Claude AI  → analyzes news, picks watchlist (bullish/bearish/avoid)
  2. RL Agent   → given recent price data, outputs action (buy/hold/sell) per ticker
  3. Risk Gate  → position limits, daily loss kill switch
  4. Broker     → executes via Alpaca paper trading
  5. Telegram   → alerts on every trade, daily summary at close

Usage:
  python -m live.trader --model models/multi_price_only_best/best_model
"""

import argparse
import logging
import sys
import time
import threading
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

sys.path.insert(0, ".")

from config import STOCK_UNIVERSE, WINDOW_SIZE, COMMISSION
from broker.broker import AlpacaBroker
from ai_layer.news import fetch_all_universe_news
from ai_layer.analyst import analyze, format_signal_for_telegram
from ai_layer.earnings import earnings_context, format_for_telegram as earnings_telegram
from ai_layer.options_flow import flow_context, format_for_telegram as flow_telegram
from ai_layer.reddit import scan_reddit, format_for_telegram as reddit_telegram
from ai_layer.premarket import premarket_context, format_for_telegram as premarket_telegram
from ai_layer.market_regime import (get_market_momentum, get_sector_momentum,
                                    is_ok_to_buy, format_for_telegram as regime_telegram,
                                    format_sector_for_telegram)
from risk.manager import RiskManager
from utils.alerts import (
    bot_state, run_bot,
    send_alert, trade_alert, risk_alert, kill_switch_alert, daily_summary,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/live_trading.log"),
    ],
)
logger = logging.getLogger("live.trader")

CYCLE_SECONDS   = 300        # re-evaluate every 5 minutes
NEWS_REFRESH    = 1800       # re-run Claude analysis every 30 minutes
CONFIDENCE_RANK = {"high": 3, "medium": 2, "low": 1}
ATR_STOP_MULT   = 2.5        # live stop loss = entry - 2.5 × ATR
ATR_TARGET_MULT = 4.0        # live take profit = entry + 4 × ATR

# Regime-adaptive thresholds: tighter in uncertain markets
# (min_confidence, min_signal_score)
REGIME_THRESHOLDS: dict[str, tuple[str, int]] = {
    "trending_up":   ("medium", 2),
    "normal":        ("medium", 2),
    "ranging":       ("high",   4),
    "volatile":      ("high",   5),
    "tech_weak":     ("high",   4),
    "market_weak":   ("high",   5),
    "risk_off":      ("high",   99),  # effectively no buys
    "unknown":       ("high",   4),
}


# ─────────────────────────────────────────────────────────────────────────────
#  Market hours check
# ─────────────────────────────────────────────────────────────────────────────

def is_market_open(broker: AlpacaBroker) -> bool:
    try:
        clock = broker.trading.get_clock()
        return clock.is_open
    except Exception as e:
        logger.warning(f"[clock] Could not check market hours: {e}")
        return False


def seconds_until_open(broker: AlpacaBroker) -> int:
    try:
        clock = broker.trading.get_clock()
        now  = clock.timestamp
        next_open = clock.next_open
        delta = (next_open - now).total_seconds()
        return max(0, int(delta))
    except Exception:
        return 3600  # default: wait 1 hour


# ─────────────────────────────────────────────────────────────────────────────
#  Price + observation builder
# ─────────────────────────────────────────────────────────────────────────────

def fetch_recent_ohlcv(ticker: str, broker: "AlpacaBroker", days: int = 90) -> pd.DataFrame | None:
    """Pull recent daily OHLCV from Alpaca (no rate limit issues) and add indicators."""
    import math
    import ta as ta_lib
    from datetime import timedelta, date
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    try:
        end_date   = date.today()
        start_date = end_date - timedelta(days=days + 10)

        req = StockBarsRequest(
            symbol_or_symbols=ticker,
            timeframe=TimeFrame.Day,
            start=start_date.isoformat(),
            end=end_date.isoformat(),
        )
        bars = broker.data.get_stock_bars(req)
        bar_list = bars[ticker]

        if not bar_list:
            logger.warning(f"[data] {ticker}: no bars returned from Alpaca")
            return None

        df = pd.DataFrame([{
            "close":  b.close,
            "open":   b.open,
            "high":   b.high,
            "low":    b.low,
            "volume": b.volume,
        } for b in bar_list])

        if len(df) < WINDOW_SIZE + 30:
            logger.warning(f"[data] {ticker}: only {len(df)} rows — skipping")
            return None

        close  = df["close"]
        high   = df["high"]
        low    = df["low"]
        volume = df["volume"]

        df["ema_9"]  = ta_lib.trend.EMAIndicator(close, 9).ema_indicator()
        df["ema_21"] = ta_lib.trend.EMAIndicator(close, 21).ema_indicator()
        df["rsi"]    = ta_lib.momentum.RSIIndicator(close, 14).rsi()
        macd         = ta_lib.trend.MACD(close)
        df["macd"]        = macd.macd()
        df["macd_signal"] = macd.macd_signal()
        bb = ta_lib.volatility.BollingerBands(close, 20, 2)
        df["bb_upper"] = bb.bollinger_hband()
        df["bb_lower"] = bb.bollinger_lband()
        df["bb_mid"]   = bb.bollinger_mavg()
        df["atr"]      = ta_lib.volatility.AverageTrueRange(high, low, close, 14).average_true_range()
        df["obv"]      = ta_lib.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()
        df["returns"]  = close.pct_change()
        df["log_returns"] = df["returns"].apply(lambda x: math.log(1 + x) if x == x and x > -1 else 0)
        df["volatility_20"] = df["returns"].rolling(20).std()

        df.dropna(inplace=True)
        return df.reset_index(drop=True)

    except Exception as e:
        logger.error(f"[data] {ticker} Alpaca fetch failed: {e}")
        return None


def build_observation(df: pd.DataFrame) -> np.ndarray:
    """Build the same 8-feature observation the RL model was trained on."""
    obs = np.zeros((WINDOW_SIZE, 8), dtype=np.float32)
    end = len(df)

    for i, idx in enumerate(range(end - WINDOW_SIZE, end)):
        row   = df.iloc[idx]
        close = float(row["close"]) + 1e-9

        ret_1d    = float(row.get("returns", 0))
        ret_5d    = float(df.iloc[max(0, idx-4):idx+1]["close"].pct_change().sum())
        rsi       = float(row.get("rsi", 50)) / 100.0
        macd      = float(row.get("macd", 0)) / close
        bb_up     = float(row.get("bb_upper", close))
        bb_lo     = float(row.get("bb_lower", close))
        bb_pos    = (close - bb_lo) / (bb_up - bb_lo + 1e-9)
        atr       = float(row.get("atr", 0)) / close
        vol       = float(row.get("volume", 1))
        vol_avg   = float(df.iloc[max(0, idx-19):idx+1]["volume"].mean()) + 1e-9
        vol_ratio = vol / vol_avg

        obs[i] = [
            np.clip(ret_1d,    -0.2, 0.2),
            np.clip(ret_5d,    -0.5, 0.5),
            np.clip(rsi,        0.0, 1.0),
            np.clip(macd,      -0.1, 0.1),
            np.clip(bb_pos,     0.0, 1.0),
            np.clip(vol_ratio,  0.0, 5.0),
            np.clip(atr,        0.0, 0.1),
            0.0,   # position_flag — filled in caller
        ]

    return obs


# ─────────────────────────────────────────────────────────────────────────────
#  Signal scoring → position size
# ─────────────────────────────────────────────────────────────────────────────

def score_signals(ticker: str, claude_bias: dict,
                  options_flow: dict, premarket: dict,
                  reddit: dict, earnings: dict) -> tuple[int, float]:
    """
    Score a ticker across all signal sources.
    Returns (score, position_fraction) where position_fraction is the
    fraction of portfolio_value to deploy (10 / 15 / 20 / 25%).

    Scoring:
      Options P/C < 0.40 + unusual activity  → +3
      Options P/C 0.40–0.60 bullish          → +1
      Pre-market gap > +3%                   → +2
      Pre-market gap +2–3%                   → +1
      Reddit top-5 mention + bullish          → +1
      News catalyst (Claude = high conf)      → +1
      Claude signal_sources ≥ 3              → +1
      Earnings safe (no avoid flag)          → +1
    """
    score = 0

    # Options flow — strongest individual signal
    opt = options_flow.get(ticker, {})
    pc  = opt.get("pc_ratio", 1.0)
    if isinstance(pc, str):
        try:
            pc = float(pc)
        except Exception:
            pc = 1.0
    if opt.get("signal") == "bullish":
        if pc < 0.40 and opt.get("unusual"):
            score += 3
        elif pc < 0.60:
            score += 1

    # Pre-market gap
    pm = premarket.get(ticker, {})
    gap = pm.get("gap_pct", 0.0)
    if gap >= 3.0:
        score += 2
    elif gap >= 2.0:
        score += 1

    # Reddit
    rd = reddit.get(ticker, {})
    if rd.get("mentions", 0) >= 2 and rd.get("sentiment") == "bullish":
        score += 1

    # Claude confidence
    if claude_bias:
        if claude_bias.get("confidence") == "high":
            score += 1
        if len(claude_bias.get("signal_sources", [])) >= 3:
            score += 1

    # Earnings safety bonus
    if not earnings.get(ticker, {}).get("avoid"):
        score += 1

    # Map score to position size fraction
    if score >= 6:
        fraction = 0.25
    elif score >= 4:
        fraction = 0.20
    elif score >= 2:
        fraction = 0.15
    else:
        fraction = 0.10

    return score, fraction


def _is_open_window() -> bool:
    """Block buys in first 30 minutes after market open (9:30–10:00 AM ET)."""
    try:
        from zoneinfo import ZoneInfo
        et = datetime.now(ZoneInfo("America/New_York"))
        if et.hour == 9 and et.minute < 30:
            return False
    except Exception:
        pass
    return True


# ─────────────────────────────────────────────────────────────────────────────
#  ATR-based stop/target tracker per live position
# ─────────────────────────────────────────────────────────────────────────────

class LivePosition:
    def __init__(self, ticker: str, entry_price: float, atr: float, shares: float):
        self.ticker      = ticker
        self.entry_price = entry_price
        self.shares      = shares
        self.stop_loss   = entry_price - ATR_STOP_MULT * atr
        self.take_profit = entry_price + ATR_TARGET_MULT * atr
        self.atr         = atr
        self.peak_price  = entry_price  # tracks highest price seen for trailing stop

    def trail(self, price: float):
        """Ratchet stop up if price makes a new high — never move it down."""
        if price > self.peak_price:
            self.peak_price = price
            new_stop = price - ATR_STOP_MULT * self.atr
            if new_stop > self.stop_loss:
                self.stop_loss = new_stop

    def should_stop(self, price: float) -> bool:
        return price <= self.stop_loss

    def should_take_profit(self, price: float) -> bool:
        return price >= self.take_profit

    def unrealized_pnl(self, price: float) -> float:
        return (price - self.entry_price) * self.shares


# ─────────────────────────────────────────────────────────────────────────────
#  Main trading loop
# ─────────────────────────────────────────────────────────────────────────────

class LiveTrader:
    def __init__(self, model_path: str):
        logger.info("[trader] Initializing...")
        self.broker   = AlpacaBroker()
        self.model    = PPO.load(model_path, device="cpu")
        self.positions: dict[str, LivePosition] = {}  # ticker → LivePosition
        self.claude_signal: dict  = {}
        self.earnings: dict       = {}
        self.options_flow: dict   = {}
        self.reddit: dict         = {}
        self.premarket: dict      = {}
        self.market_momentum: dict = {}
        self.sectors: dict        = {}
        self.last_news_ts: float  = 0.0
        self.daily_trades: list   = []

        # Seed risk manager with actual account balance
        actual_balance = self.broker.get_portfolio_value()
        self.risk = RiskManager(initial_balance=actual_balance)
        logger.info(f"[trader] Account balance: ${actual_balance:,.2f}")

        # Sync open positions from Alpaca so restarts don't double-buy
        self._sync_positions()

        logger.info(f"[trader] Model loaded from {model_path}")
        existing = list(self.positions.keys())
        msg = "*Trading Bot Started*\nPaper trading mode active."
        if existing:
            msg += f"\nExisting positions: `{', '.join(existing)}`"
        send_alert(msg)

    # ── Sync positions from Alpaca on startup ─────────────────────────────────

    def _sync_positions(self):
        """Read open positions from Alpaca and populate self.positions so
        restarts don't cause double-buys."""
        try:
            alpaca_positions = self.broker.get_positions()
            for p in alpaca_positions:
                ticker = p["ticker"]
                entry  = p["avg_entry_price"]
                shares = p["shares"]
                price  = p["current_price"]
                atr    = price * 0.02  # fallback ATR estimate (2% of price)
                self.positions[ticker] = LivePosition(ticker, entry, atr, shares)
                self.risk.register_buy(ticker, shares, entry)
                logger.info(f"[sync] Restored position: {ticker} | {shares:.4f} shares @ ${entry:.2f}")
            if not alpaca_positions:
                logger.info("[sync] No existing positions found")
        except Exception as e:
            logger.error(f"[sync] Failed to sync positions: {e}")

    # ── News + Claude ──────────────────────────────────────────────────────────

    def refresh_claude_signal(self):
        """Re-run Claude analysis every NEWS_REFRESH seconds."""
        now = time.time()
        if now - self.last_news_ts < NEWS_REFRESH:
            return

        logger.info("[analyst] Fetching news + running Claude analysis...")
        try:
            news  = fetch_all_universe_news()
            prices = {}
            for t in STOCK_UNIVERSE:
                try:
                    prices[t] = self.broker.get_latest_price(t)
                except Exception:
                    prices[t] = 0.0

            # Collect all signals before calling Claude
            self.market_momentum = get_market_momentum(self.broker)
            self.sectors         = get_sector_momentum(self.broker)
            self.reddit          = scan_reddit()
            self.options_flow    = flow_context(STOCK_UNIVERSE)
            self.premarket       = premarket_context(STOCK_UNIVERSE, self.broker)
            self.earnings        = earnings_context(STOCK_UNIVERSE)

            # Claude synthesizes everything together
            self.claude_signal = analyze(
                news, prices,
                reddit=self.reddit,
                options_flow=self.options_flow,
                premarket=self.premarket,
                sectors=self.sectors,
            )
            self.last_news_ts = now

            summary  = format_signal_for_telegram(self.claude_signal)
            summary += "\n\n" + regime_telegram(self.market_momentum)
            summary += "\n\n" + format_sector_for_telegram(self.sectors)
            summary += "\n\n" + premarket_telegram(self.premarket)
            summary += "\n\n" + earnings_telegram(self.earnings)
            summary += "\n\n" + flow_telegram(self.options_flow)
            summary += "\n\n" + reddit_telegram(self.reddit)
            send_alert(summary)
            logger.info(f"[analyst] Regime={self.claude_signal.get('market_regime')} | "
                        f"Watchlist={[w['ticker'] for w in self.claude_signal.get('watchlist', [])]}")
        except Exception as e:
            logger.error(f"[analyst] Failed: {e}")

    def get_claude_bias(self, ticker: str) -> dict | None:
        """Return Claude's view on a ticker from watchlist or dynamic_tickers."""
        for entry in self.claude_signal.get("watchlist", []):
            if entry["ticker"] == ticker:
                return entry
        for entry in self.claude_signal.get("dynamic_tickers", []):
            if entry["ticker"] == ticker:
                return entry
        return None

    def get_dynamic_tickers(self) -> list[str]:
        """Return tickers Claude suggested outside the core universe."""
        return [e["ticker"] for e in self.claude_signal.get("dynamic_tickers", [])]

    def is_avoided(self, ticker: str) -> bool:
        return ticker in self.claude_signal.get("avoid_tickers", [])

    # ── Position management ────────────────────────────────────────────────────

    def _execute_buy(self, ticker: str, price: float, atr: float,
                     signal_score: int = 0, position_fraction: float = 0.10):
        account = self.broker.get_account()
        portfolio_value = account["portfolio_value"]
        cash = account["cash"]

        risk_check = self.risk.approve_buy(ticker, price, portfolio_value)
        if not risk_check["approved"]:
            logger.info(f"[risk] {ticker} buy blocked: {risk_check['reason']}")
            return

        from config import MIN_CASH_RESERVE
        max_deploy = portfolio_value * (1 - MIN_CASH_RESERVE)
        already_deployed = portfolio_value - cash
        available_to_deploy = max(0, max_deploy - already_deployed)
        notional = min(portfolio_value * position_fraction, available_to_deploy, cash * 0.95)
        if notional < 10:
            logger.info(f"[risk] {ticker}: insufficient cash (${cash:.2f})")
            return

        shares = notional / price
        try:
            self.broker.buy_market(ticker, notional=notional)
            pos = LivePosition(ticker, price, atr, shares)
            self.positions[ticker] = pos
            self.risk.register_buy(ticker, shares, price)

            msg = (f"*BUY {ticker}* (score={signal_score} → {position_fraction*100:.0f}% size)\n"
                   f"Price: `${price:.2f}` | Shares: `{shares:.4f}`\n"
                   f"Stop: `${pos.stop_loss:.2f}` | Target: `${pos.take_profit:.2f}`\n"
                   f"Notional: `${notional:.2f}`")
            send_alert(msg)
            self.daily_trades.append({"action": "BUY", "ticker": ticker, "price": price, "notional": notional})
            logger.info(f"[trade] BUY {ticker} @ ${price:.2f} | score={signal_score} | "
                        f"size={position_fraction*100:.0f}% | notional=${notional:.2f} | sl=${pos.stop_loss:.2f}")
        except Exception as e:
            logger.error(f"[trade] BUY {ticker} failed: {e}")

    def _execute_sell(self, ticker: str, price: float, reason: str):
        pos = self.positions.get(ticker)
        if pos is None:
            return

        pnl = pos.unrealized_pnl(price)
        try:
            self.broker.sell_market(ticker, liquidate=True)
            del self.positions[ticker]
            self.risk.register_sell(ticker)

            sign = "+" if pnl >= 0 else ""
            msg = (f"*SELL {ticker}* ({reason})\n"
                   f"Price: `${price:.2f}` | P&L: `{sign}${pnl:.2f}`")
            send_alert(msg)
            self.daily_trades.append({"action": "SELL", "ticker": ticker, "price": price, "pnl": pnl, "reason": reason})
            logger.info(f"[trade] SELL {ticker} @ ${price:.2f} | pnl=${pnl:.2f} | reason={reason}")
        except Exception as e:
            logger.error(f"[trade] SELL {ticker} failed: {e}")

    # ── Per-ticker decision ────────────────────────────────────────────────────

    def evaluate_ticker(self, ticker: str):
        df = fetch_recent_ohlcv(ticker, self.broker)
        if df is None:
            return

        price = float(df.iloc[-1]["close"])
        atr   = float(df.iloc[-1].get("atr", price * 0.01))

        holding = ticker in self.positions

        # ── Trailing stop update + exit check ─────────────────────────────
        if holding:
            pos = self.positions[ticker]
            pos.trail(price)  # ratchet stop up if price made new high
            if pos.should_stop(price):
                self._execute_sell(ticker, price, "STOP_LOSS")
                return
            if pos.should_take_profit(price):
                self._execute_sell(ticker, price, "TAKE_PROFIT")
                return

        # ── RL observation ─────────────────────────────────────────────────
        obs = build_observation(df)
        obs[-1, 7] = 1.0 if holding else 0.0  # position_flag

        action, _ = self.model.predict(obs, deterministic=True)
        action = int(action)
        # 0=Hold, 1=Buy, 2=Sell  (RL only used for sell signal now)

        # ── Claude filter ─────────────────────────────────────────────────
        if self.is_avoided(ticker):
            logger.info(f"[filter] {ticker} on Claude avoid list — skipping")
            return

        claude_bias = self.get_claude_bias(ticker)
        claude_conf = CONFIDENCE_RANK.get(claude_bias["confidence"], 0) if claude_bias else 0

        # Regime-adaptive thresholds
        regime = self.market_momentum.get("regime", "unknown")
        min_confidence_str, min_score_threshold = REGIME_THRESHOLDS.get(
            regime, REGIME_THRESHOLDS["unknown"]
        )
        min_conf = CONFIDENCE_RANK.get(min_confidence_str, 2)

        # ── Execute decision ──────────────────────────────────────────────
        if not holding:
            # Double-buy guard: verify against live Alpaca state in case self.positions desynced
            if self.broker.get_position(ticker) is not None:
                logger.info(f"[filter] {ticker}: already held in Alpaca (positions desynced) — skipping")
                return

            # ── No-buy in first 30 min after open (9:30–10:00 AM ET) ─────
            if not _is_open_window():
                logger.info(f"[filter] {ticker}: within opening 30-min window — skipping")
                return

            # ── Hard protective filters (objective rules, not judgment) ───
            ok, regime_reason = is_ok_to_buy(ticker, self.market_momentum)
            if not ok:
                logger.info(f"[filter] {ticker}: {regime_reason} — skipping")
                return

            e_risk = self.earnings.get(ticker, {})
            if e_risk.get("avoid"):
                logger.info(f"[filter] {ticker}: earnings risk — {e_risk.get('reason')} — skipping")
                return

            # ── Claude judgment (synthesizes news + Reddit + options + premarket) ──
            if claude_bias and claude_bias["action_bias"] == "bearish":
                logger.info(f"[filter] {ticker}: Claude=BEARISH — skipping")
                return
            if not claude_bias or claude_conf < min_conf:
                logger.info(f"[filter] {ticker}: Claude not confident enough — skipping")
                return

            # ── Weighted signal score → graduated position sizing ─────────
            sig_score, pos_fraction = score_signals(
                ticker, claude_bias,
                self.options_flow, self.premarket,
                self.reddit, self.earnings,
            )
            logger.info(f"[score] {ticker}: regime={regime} | signal_score={sig_score} "
                        f"(need≥{min_score_threshold}) → {pos_fraction*100:.0f}% position")

            if sig_score < min_score_threshold:
                logger.info(f"[filter] {ticker}: score {sig_score} below regime threshold "
                            f"{min_score_threshold} ({regime}) — skipping")
                return

            self._execute_buy(ticker, price, atr,
                              signal_score=sig_score, position_fraction=pos_fraction)

        elif action == 2 and holding:
            self._execute_sell(ticker, price, "AGENT_SELL")

        else:
            logger.debug(f"[hold] {ticker} | action={action} | price=${price:.2f} | holding={holding}")

    # ── Daily close tasks ──────────────────────────────────────────────────────

    def end_of_day(self):
        """Send daily summary and reset session tracking."""
        account  = self.broker.get_account()
        pv       = account["portfolio_value"]
        start_pv = self.risk.session_start_value

        day_pnl  = pv - start_pv
        wins     = sum(1 for t in self.daily_trades if t.get("action") == "SELL" and t.get("pnl", 0) > 0)
        sells    = sum(1 for t in self.daily_trades if t.get("action") == "SELL")
        win_rate = (wins / sells * 100) if sells > 0 else 0.0

        daily_summary(pv, day_pnl, len(self.daily_trades), win_rate)
        self.daily_trades.clear()
        self.risk.reset_session(pv)
        logger.info(f"[eod] Day closed | Portfolio=${pv:.2f} | P&L=${day_pnl:.2f}")

    # ── Main loop ──────────────────────────────────────────────────────────────

    def run(self):
        logger.info("[trader] Starting live loop...")
        eod_sent = False

        while True:
            if bot_state["killed"]:
                kill_switch_alert("Manual kill switch activated via Telegram.")
                logger.info("[trader] Kill switch — exiting.")
                break

            if not is_market_open(self.broker):
                wait = seconds_until_open(self.broker)
                now  = datetime.now()

                # End-of-day cleanup (once after market close)
                if not eod_sent and now.hour >= 16:
                    self.end_of_day()
                    eod_sent = True

                logger.info(f"[trader] Market closed — sleeping {wait//60}m {wait%60}s")
                time.sleep(min(wait, 900))  # check again in max 15 min
                continue

            eod_sent = False  # reset flag at market open

            if bot_state["paused"]:
                logger.info("[trader] Paused — waiting...")
                time.sleep(60)
                continue

            # ── Kill switch: daily loss ──────────────────────────────────────
            try:
                pv = self.broker.get_portfolio_value()
                if self.risk.check_daily_loss(pv):
                    kill_switch_alert(f"Daily loss limit hit. Portfolio: ${pv:,.2f}")
                    logger.warning(f"[risk] Daily loss limit — stopping trades for today")
                    time.sleep(3600)  # wait until next session
                    continue
            except Exception as e:
                logger.error(f"[risk] Portfolio check failed: {e}")

            # ── Refresh Claude signal (every 30 min) ────────────────────────
            self.refresh_claude_signal()

            # ── Evaluate core universe + Claude's dynamic picks ──────────────
            dynamic = self.get_dynamic_tickers()
            all_tickers = list(dict.fromkeys(STOCK_UNIVERSE + dynamic))
            if dynamic:
                logger.info(f"[cycle] Dynamic tickers from Claude: {dynamic}")
            logger.info(f"[cycle] Evaluating {len(all_tickers)} tickers...")
            for ticker in all_tickers:
                try:
                    self.evaluate_ticker(ticker)
                except Exception as e:
                    logger.error(f"[cycle] {ticker} error: {e}")
                time.sleep(2)

            logger.info(f"[cycle] Done. Sleeping {CYCLE_SECONDS}s...")
            time.sleep(CYCLE_SECONDS)


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/multi_price_only_best/best_model",
                        help="Path to trained PPO model")
    args = parser.parse_args()

    # Telegram command listener in background thread
    bot_thread = threading.Thread(target=run_bot, daemon=True)
    bot_thread.start()

    trader = LiveTrader(model_path=args.model)
    trader.run()


if __name__ == "__main__":
    main()
