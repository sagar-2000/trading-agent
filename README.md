# Trading Agent

An autonomous paper trading bot that combines **Claude AI** for news and signal synthesis with a **PPO reinforcement learning** agent for trade execution. Runs 24/7 on a cloud VM and reports every trade and daily summary to Telegram.

> ⚠️ **Disclaimer:** This project is for educational and paper trading purposes only. It does not constitute financial advice. Never run this with real money without fully understanding the risks.

---

## How it works

Each cycle (every 5 minutes during market hours):

1. **Signal collection** — fetches news (Finnhub), options flow (put/call ratios via yfinance), Reddit sentiment (r/wallstreetbets, r/stocks), pre-market gaps, sector ETF momentum, and earnings calendar
2. **Claude synthesis** — all signals are fed into Claude (claude-sonnet-4-6) which outputs a structured watchlist: which stocks to buy/avoid, confidence level, and which signals agree
3. **Signal scoring** — each ticker is scored across all sources (options flow, pre-market gap, Reddit, earnings safety). Score maps to position size: 10 / 15 / 20 / 25% of portfolio
4. **Regime filter** — SPY/QQQ momentum gates new buys. Volatile or weak markets require higher signal scores before entering
5. **Risk gate** — enforces max position size, minimum cash reserve (30%), and a daily loss kill switch
6. **Execution** — buys/sells via Alpaca paper trading API
7. **Exits** — trailing ATR-based stop loss + fixed take profit. RL agent (PPO) triggers additional sell signals based on technical indicators
8. **Telegram alerts** — every trade, morning analysis, and daily P&L summary sent to your phone

### Architecture

```
Finnhub News ──┐
Options Flow ──┤
Reddit ────────┼──► Claude (claude-sonnet-4-6) ──► Watchlist + Signal Sources
Pre-market ────┤
Sector ETFs ───┘
Earnings ──────────────────────────────────────────► Hard Filter (avoid)
Market Regime (SPY/QQQ) ──────────────────────────► Hard Filter (no buys)

Watchlist + Score ──► Position Sizing ──► Alpaca Paper Trading
                                               │
                                    PPO RL Agent (sell signals)
                                    Trailing ATR Stop Loss
```

---

## Stack

| Component | Technology |
|-----------|-----------|
| AI synthesis | Claude claude-sonnet-4-6 (Anthropic) |
| RL agent | PPO (stable-baselines3) |
| Broker | Alpaca Paper Trading |
| News | Finnhub API |
| Options flow | yfinance (free) |
| Reddit | Public Reddit JSON API (no key needed) |
| Alerts | Telegram Bot |
| Cloud | Oracle Cloud Free Tier (VM.Standard.E5.Flex) |
| OS | Ubuntu 22.04, systemd service |

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/sagar-2000/trading-agent.git
cd trading-agent
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp .env.example .env
```

Edit `.env` with your keys:

| Key | Where to get it |
|-----|----------------|
| `ANTHROPIC_API_KEY` | [console.anthropic.com](https://console.anthropic.com) |
| `ALPACA_API_KEY` + `ALPACA_SECRET_KEY` | [alpaca.markets](https://alpaca.markets) → Paper account |
| `FINNHUB_API_KEY` | [finnhub.io](https://finnhub.io) — free tier works |
| `TELEGRAM_BOT_TOKEN` | Message [@BotFather](https://t.me/BotFather) on Telegram |
| `TELEGRAM_CHAT_ID` | Message your bot, then call `https://api.telegram.org/bot<TOKEN>/getUpdates` |

### 3. Train the RL model

```bash
python main.py --mode train
```

This downloads historical data and trains the PPO agent. Saves the model to `models/`.

### 4. Run paper trading

```bash
python main.py --mode paper --model models/multi_price_only_best/best_model
```

The bot will sleep until US market hours (9:30 AM – 4:00 PM ET) and start trading automatically.

---

## Running on a cloud server (recommended)

The bot is designed to run 24/7 on a free Oracle Cloud VM. See the systemd service setup:

```ini
# /etc/systemd/system/trading-bot.service
[Unit]
Description=Trading Bot
After=network.target

[Service]
WorkingDirectory=/home/ubuntu/trading-agent
ExecStart=/home/ubuntu/trading-agent/venv/bin/python main.py --mode paper --model models/multi_price_only_best/best_model
Restart=always
RestartSec=30
EnvironmentFile=/home/ubuntu/trading-agent/.env

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable trading-bot
sudo systemctl start trading-bot
sudo journalctl -u trading-bot -f  # view logs
```

---

## Project structure

```
trading-agent/
├── main.py                  # Entry point (--mode train / paper)
├── config.py                # Stock universe, position limits
├── ai_layer/
│   ├── analyst.py           # Claude synthesis — all signals → structured watchlist
│   ├── news.py              # Finnhub news fetcher
│   ├── options_flow.py      # Put/call ratios via yfinance
│   ├── reddit.py            # WSB/stocks/investing sentiment scraper
│   ├── premarket.py         # Pre-market gap detection
│   ├── market_regime.py     # SPY/QQQ momentum + sector ETF tracking
│   └── earnings.py          # Earnings calendar risk (Finnhub)
├── live/
│   └── trader.py            # Main live trading loop
├── agent/
│   ├── trainer.py           # PPO training
│   └── backtester.py        # Backtesting
├── env/
│   └── trading_env.py       # Gymnasium environment for RL training
├── broker/
│   └── broker.py            # Alpaca API wrapper
├── risk/
│   └── manager.py           # Position limits, daily loss kill switch
├── data/
│   └── fetcher.py           # Historical OHLCV data
├── utils/
│   └── alerts.py            # Telegram bot
└── dashboard/
    └── app.py               # Streamlit dashboard
```

---

## Signal scoring

Every potential buy is scored before sizing:

| Signal | Points |
|--------|--------|
| Options P/C < 0.40 + unusual activity | +3 |
| Options P/C 0.40–0.60 bullish | +1 |
| Pre-market gap > +3% | +2 |
| Pre-market gap +2–3% | +1 |
| Reddit top mentions + bullish | +1 |
| Claude confidence = high | +1 |
| Claude signal_sources ≥ 3 | +1 |
| Earnings safe (>7 days away) | +1 |

Score → position size: `<2 = 10%`, `2-3 = 15%`, `4-5 = 20%`, `6+ = 25%`

---

## Telegram commands

| Command | Action |
|---------|--------|
| `/status` | Portfolio value, current positions, regime |
| `/positions` | Open positions with entry price and P&L |
| `/pause` | Pause trading (no new buys) |
| `/resume` | Resume trading |
| `/kill` | Emergency stop — halt all trading |

---

## Core universe

`AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA`

Claude can also suggest stocks outside this universe (`dynamic_tickers`) when there is a major catalyst — earnings beat, FDA approval, large contract win, etc.

---

## License

MIT
