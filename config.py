import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
ALPACA_API_KEY = os.getenv("ALPACA_API_KEY")
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")
ALPACA_BASE_URL = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")

# Trading Universe — Stage 1 fixed universe
STOCK_UNIVERSE = ["AAPL", "NVDA", "TSLA", "MSFT", "AMZN", "META", "GOOGL"]

# RL Training
WINDOW_SIZE = 30           # candles the agent looks back
INITIAL_BALANCE = 10_000   # paper trading starting capital
COMMISSION = 0.001         # 0.1% per trade

# Risk Management
MAX_RISK_PER_TRADE = 0.10      # 10% of portfolio per trade (bigger signal for RL)
MAX_DAILY_LOSS = 0.05          # 5% daily loss triggers kill switch
MAX_OPEN_POSITIONS = 3
MAX_POSITION_SIZE = 0.20       # no single position > 20% of portfolio (keeps 40% cash reserve)
MIN_CASH_RESERVE = 0.30        # never invest more than 70% of portfolio

# Training
TRAIN_START = "2020-01-01"
TRAIN_END = "2023-12-31"
VAL_START = "2024-01-01"
VAL_END = "2025-06-01"
INTERVAL = "1d"               # daily candles to start

# RL Hyperparameters
TOTAL_TIMESTEPS = 500_000
LEARNING_RATE = 3e-4
N_STEPS = 2048
BATCH_SIZE = 64
