"""
Entry point.
  python main.py --mode train --ticker NVDA              # single stock
  python main.py --mode train --multi                    # all 7 stocks
  python main.py --mode backtest --ticker NVDA --model models/multi_price_only_best/best_model
  python main.py --mode paper
"""
import argparse
from config import STOCK_UNIVERSE


def main():
    parser = argparse.ArgumentParser(description="Trading Agent")
    parser.add_argument("--mode", choices=["train", "backtest", "paper"], required=True)
    parser.add_argument("--ticker", default="NVDA")
    parser.add_argument("--model", default=None)
    parser.add_argument("--no-signals", action="store_true")
    parser.add_argument("--multi", action="store_true", help="Train on all stocks in universe")
    args = parser.parse_args()

    use_signals = not args.no_signals

    if args.mode == "train":
        if args.multi:
            from agent.trainer import train_multi
            train_multi(tickers=STOCK_UNIVERSE, use_signals=use_signals)
        else:
            from agent.trainer import train
            train(args.ticker, use_signals=use_signals)

    elif args.mode == "backtest":
        from agent.backtester import backtest
        if args.multi:
            # backtest multi model against each ticker separately
            model_path = args.model or "models/multi_price_only_best/best_model"
            for ticker in STOCK_UNIVERSE:
                print(f"\n{'='*50}")
                backtest(ticker, model_path, use_signals=use_signals)
        else:
            model_path = args.model or f"models/{args.ticker}_price_only_best/best_model"
            backtest(args.ticker, model_path, use_signals=use_signals)

    elif args.mode == "paper":
        import threading
        from utils.alerts import run_bot
        from live.trader import LiveTrader
        bot_thread = threading.Thread(target=run_bot, daemon=True)
        bot_thread.start()
        model_path = args.model or "models/multi_price_only_best/best_model"
        trader = LiveTrader(model_path=model_path)
        trader.run()


if __name__ == "__main__":
    main()
