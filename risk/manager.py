from config import MAX_DAILY_LOSS, MAX_OPEN_POSITIONS, MAX_POSITION_SIZE, INITIAL_BALANCE


class RiskManager:
    def __init__(self, initial_balance: float = INITIAL_BALANCE):
        self.initial_balance = initial_balance
        self.session_start_value = initial_balance
        self.daily_loss_triggered = False
        self.open_positions: dict = {}  # {ticker: {"shares": x, "entry": x}}

    def reset_session(self, portfolio_value: float):
        self.session_start_value = portfolio_value
        self.daily_loss_triggered = False

    def check_daily_loss(self, portfolio_value: float) -> bool:
        """Returns True if kill switch should trigger."""
        loss_pct = (self.session_start_value - portfolio_value) / self.session_start_value
        if loss_pct >= MAX_DAILY_LOSS:
            self.daily_loss_triggered = True
        return self.daily_loss_triggered

    def approve_buy(self, ticker: str, price: float, portfolio_value: float) -> dict:
        """
        Returns {"approved": bool, "shares": float, "reason": str}
        """
        if self.daily_loss_triggered:
            return {"approved": False, "shares": 0, "reason": "Daily loss limit hit"}

        if len(self.open_positions) >= MAX_OPEN_POSITIONS:
            return {"approved": False, "shares": 0, "reason": f"Max {MAX_OPEN_POSITIONS} positions open"}

        if ticker in self.open_positions:
            return {"approved": False, "shares": 0, "reason": "Already holding this ticker"}

        max_position_value = portfolio_value * MAX_POSITION_SIZE
        shares = max_position_value / price

        return {"approved": True, "shares": shares, "reason": "Approved"}

    def register_buy(self, ticker: str, shares: float, price: float):
        self.open_positions[ticker] = {"shares": shares, "entry": price}

    def register_sell(self, ticker: str):
        self.open_positions.pop(ticker, None)

    def position_count(self) -> int:
        return len(self.open_positions)

    def status(self, portfolio_value: float) -> dict:
        daily_loss_pct = (self.session_start_value - portfolio_value) / self.session_start_value * 100
        return {
            "portfolio_value": portfolio_value,
            "daily_loss_pct": round(daily_loss_pct, 2),
            "kill_switch": self.daily_loss_triggered,
            "open_positions": self.open_positions,
            "position_count": self.position_count(),
        }
