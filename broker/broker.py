"""
Alpaca broker integration — paper trading by default.
Handles account info, order placement, position tracking, and portfolio value.
"""

import logging
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestQuoteRequest
from config import ALPACA_API_KEY, ALPACA_SECRET_KEY, ALPACA_BASE_URL

logger = logging.getLogger(__name__)

PAPER = "paper-api" in ALPACA_BASE_URL


class AlpacaBroker:
    def __init__(self):
        self.trading = TradingClient(
            api_key=ALPACA_API_KEY,
            secret_key=ALPACA_SECRET_KEY,
            paper=PAPER,
        )
        self.data = StockHistoricalDataClient(
            api_key=ALPACA_API_KEY,
            secret_key=ALPACA_SECRET_KEY,
        )
        mode = "PAPER" if PAPER else "LIVE"
        logger.info(f"[alpaca] Connected in {mode} mode")

    # ── Account ───────────────────────────────────────────────────────────────

    def get_account(self) -> dict:
        acc = self.trading.get_account()
        return {
            "portfolio_value": float(acc.portfolio_value),
            "cash": float(acc.cash),
            "buying_power": float(acc.buying_power),
            "equity": float(acc.equity),
            "day_trade_count": acc.daytrade_count,
            "pattern_day_trader": acc.pattern_day_trader,
            "trading_blocked": acc.trading_blocked,
            "account_blocked": acc.account_blocked,
        }

    def get_portfolio_value(self) -> float:
        return float(self.trading.get_account().portfolio_value)

    def get_cash(self) -> float:
        return float(self.trading.get_account().cash)

    # ── Market data ───────────────────────────────────────────────────────────

    def get_latest_price(self, ticker: str) -> float:
        req = StockLatestQuoteRequest(symbol_or_symbols=ticker)
        quote = self.data.get_stock_latest_quote(req)
        mid = (quote[ticker].ask_price + quote[ticker].bid_price) / 2
        return float(mid)

    # ── Orders ────────────────────────────────────────────────────────────────

    def buy_market(self, ticker: str, notional: float = None, shares: float = None) -> dict:
        """
        Buy by dollar amount (notional) or by shares.
        Prefer notional for fractional shares.
        """
        if notional is None and shares is None:
            raise ValueError("Provide either notional or shares")

        req = MarketOrderRequest(
            symbol=ticker,
            notional=round(notional, 2) if notional else None,
            qty=shares if shares else None,
            side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY,
        )
        order = self.trading.submit_order(req)
        logger.info(f"[alpaca] BUY {ticker} | notional=${notional} | id={order.id}")
        return self._order_to_dict(order)

    def sell_market(self, ticker: str, shares: float = None, liquidate: bool = False) -> dict:
        """
        Sell by shares, or liquidate entire position with liquidate=True.
        """
        if liquidate:
            order = self.trading.close_position(ticker)
        else:
            req = MarketOrderRequest(
                symbol=ticker,
                qty=shares,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.DAY,
            )
            order = self.trading.submit_order(req)
        logger.info(f"[alpaca] SELL {ticker} | shares={shares} | id={order.id}")
        return self._order_to_dict(order)

    def cancel_order(self, order_id: str):
        self.trading.cancel_order_by_id(order_id)
        logger.info(f"[alpaca] Cancelled order {order_id}")

    def cancel_all_orders(self):
        self.trading.cancel_orders()
        logger.info("[alpaca] All open orders cancelled")

    # ── Positions ─────────────────────────────────────────────────────────────

    def get_positions(self) -> list[dict]:
        positions = self.trading.get_all_positions()
        return [
            {
                "ticker": p.symbol,
                "shares": float(p.qty),
                "market_value": float(p.market_value),
                "avg_entry_price": float(p.avg_entry_price),
                "unrealized_pnl": float(p.unrealized_pl),
                "unrealized_pnl_pct": float(p.unrealized_plpc) * 100,
                "current_price": float(p.current_price),
            }
            for p in positions
        ]

    def get_position(self, ticker: str) -> dict | None:
        try:
            p = self.trading.get_open_position(ticker)
            return {
                "ticker": p.symbol,
                "shares": float(p.qty),
                "market_value": float(p.market_value),
                "avg_entry_price": float(p.avg_entry_price),
                "unrealized_pnl": float(p.unrealized_pl),
                "unrealized_pnl_pct": float(p.unrealized_plpc) * 100,
                "current_price": float(p.current_price),
            }
        except Exception:
            return None

    def close_all_positions(self):
        self.trading.close_all_positions(cancel_orders=True)
        logger.info("[alpaca] All positions closed")

    # ── Orders history ────────────────────────────────────────────────────────

    def get_recent_orders(self, limit: int = 20) -> list[dict]:
        from alpaca.trading.requests import GetOrdersRequest
        req = GetOrdersRequest(limit=limit, status=OrderStatus.ALL)
        orders = self.trading.get_orders(req)
        return [self._order_to_dict(o) for o in orders]

    # ── Internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _order_to_dict(order) -> dict:
        return {
            "id": str(order.id),
            "ticker": order.symbol,
            "side": order.side.value,
            "qty": float(order.qty) if order.qty else None,
            "notional": float(order.notional) if order.notional else None,
            "status": order.status.value,
            "filled_avg_price": float(order.filled_avg_price) if order.filled_avg_price else None,
            "filled_qty": float(order.filled_qty) if order.filled_qty else None,
            "submitted_at": str(order.submitted_at),
        }


# ── Quick sanity check ────────────────────────────────────────────────────────

if __name__ == "__main__":
    broker = AlpacaBroker()

    print("\n── Account ──")
    acc = broker.get_account()
    for k, v in acc.items():
        print(f"  {k}: {v}")

    print("\n── Positions ──")
    positions = broker.get_positions()
    if positions:
        for p in positions:
            print(f"  {p['ticker']}: {p['shares']} shares @ ${p['avg_entry_price']:.2f} | P&L: ${p['unrealized_pnl']:.2f}")
    else:
        print("  No open positions")

    print("\n── Latest price (NVDA) ──")
    price = broker.get_latest_price("NVDA")
    print(f"  NVDA: ${price:.2f}")
