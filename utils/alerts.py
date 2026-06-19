"""
Telegram alert system with interactive inline buttons.

Two modes:
  1. Fire-and-forget alerts  → send_alert(), trade_alert(), risk_alert()
  2. Approval requests       → request_approval() — blocks until you tap Approve/Reject
  3. Command listener        → run_bot() — listens for /status /pause /resume /kill
"""

import asyncio
import logging
from telegram import Bot, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, ContextTypes
from config import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID

logger = logging.getLogger(__name__)

# ── Shared approval state ─────────────────────────────────────────────────────
_pending_approvals: dict[str, asyncio.Future] = {}

# ── Bot state flags (set by Telegram commands) ────────────────────────────────
bot_state = {
    "paused": False,
    "killed": False,
}


# ─────────────────────────────────────────────────────────────────────────────
#  Low-level send
# ─────────────────────────────────────────────────────────────────────────────

async def _send(message: str, reply_markup=None) -> int | None:
    """Send a message and return message_id."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"[alert] {message}")
        return None
    try:
        bot = Bot(token=TELEGRAM_BOT_TOKEN)
        async with bot:
            msg = await bot.send_message(
                chat_id=TELEGRAM_CHAT_ID,
                text=message,
                parse_mode="Markdown",
                reply_markup=reply_markup,
            )
        return msg.message_id
    except Exception as e:
        print(f"[alert] Telegram send failed: {e}\n[alert] Message: {message}")
        return None


def send_alert(message: str):
    asyncio.run(_send(message))


# ─────────────────────────────────────────────────────────────────────────────
#  Trade & risk alerts
# ─────────────────────────────────────────────────────────────────────────────

def trade_alert(action: str, ticker: str, price: float, shares: float, pnl: float = None):
    icon = "GREEN CIRCLE" if action == "BUY" else "RED CIRCLE"
    msg = f"*{action} {ticker}*\nPrice: `${price:.2f}`\nShares: `{shares:.4f}`"
    if pnl is not None:
        sign = "+" if pnl >= 0 else ""
        msg += f"\nP&L: `{sign}${pnl:.2f}`"
    send_alert(msg)


def risk_alert(reason: str):
    send_alert(f"*RISK ALERT*\n{reason}")


def kill_switch_alert(reason: str):
    send_alert(f"*BOT STOPPED*\nReason: {reason}\nRestart manually when ready.")


def daily_summary(portfolio_value: float, daily_pnl: float, trades: int, win_rate: float):
    sign = "+" if daily_pnl >= 0 else ""
    send_alert(
        f"*Daily Summary*\n"
        f"Portfolio : `${portfolio_value:,.2f}`\n"
        f"Day P&L   : `{sign}${daily_pnl:,.2f}`\n"
        f"Trades    : `{trades}`\n"
        f"Win Rate  : `{win_rate:.1f}%`"
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Approval requests (blocks until you tap a button)
# ─────────────────────────────────────────────────────────────────────────────

async def _request_approval_async(trade_id: str, message: str, timeout: int = 60) -> bool:
    """
    Sends a message with Approve / Reject buttons.
    Returns True if approved, False if rejected or timed out.
    """
    loop = asyncio.get_event_loop()
    future: asyncio.Future = loop.create_future()
    _pending_approvals[trade_id] = future

    keyboard = InlineKeyboardMarkup([
        [
            InlineKeyboardButton("APPROVE", callback_data=f"approve:{trade_id}"),
            InlineKeyboardButton("REJECT",  callback_data=f"reject:{trade_id}"),
        ]
    ])

    await _send(message, reply_markup=keyboard)

    try:
        result = await asyncio.wait_for(future, timeout=timeout)
    except asyncio.TimeoutError:
        result = False  # auto-reject on timeout
        send_alert(f"Trade `{trade_id}` auto-rejected (no response in {timeout}s)")
    finally:
        _pending_approvals.pop(trade_id, None)

    return result


def request_approval(trade_id: str, ticker: str, action: str, price: float,
                     shares: float, reason: str, timeout: int = 60) -> bool:
    """
    Blocking call. Sends approval request to Telegram and waits for your tap.
    Use this for unusual trades the bot flags for human review.
    """
    msg = (
        f"*Approval Required*\n"
        f"Trade ID : `{trade_id}`\n"
        f"Action   : *{action} {ticker}*\n"
        f"Price    : `${price:.2f}`\n"
        f"Shares   : `{shares:.4f}`\n"
        f"Reason   : {reason}\n\n"
        f"Respond within {timeout}s or trade is auto-rejected."
    )
    return asyncio.run(_request_approval_async(trade_id, msg, timeout))


# ─────────────────────────────────────────────────────────────────────────────
#  Command listener — run this in a background thread
# ─────────────────────────────────────────────────────────────────────────────

async def _handle_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    status = "PAUSED" if bot_state["paused"] else "KILLED" if bot_state["killed"] else "RUNNING"
    await update.message.reply_text(f"Bot status: *{status}*", parse_mode="Markdown")


async def _handle_pause(update: Update, context: ContextTypes.DEFAULT_TYPE):
    bot_state["paused"] = True
    await update.message.reply_text("Bot *paused*. Send /resume to continue.", parse_mode="Markdown")


async def _handle_resume(update: Update, context: ContextTypes.DEFAULT_TYPE):
    bot_state["paused"] = False
    bot_state["killed"] = False
    await update.message.reply_text("Bot *resumed*.", parse_mode="Markdown")


async def _handle_kill(update: Update, context: ContextTypes.DEFAULT_TYPE):
    bot_state["killed"] = True
    await update.message.reply_text("*KILL SWITCH ACTIVATED.* Bot stopped.", parse_mode="Markdown")


async def _handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    data = query.data  # "approve:trade_id" or "reject:trade_id"
    verdict, trade_id = data.split(":", 1)
    future = _pending_approvals.get(trade_id)
    if future and not future.done():
        future.set_result(verdict == "approve")
    result_text = "Approved" if verdict == "approve" else "Rejected"
    await query.edit_message_text(f"{query.message.text}\n\n*{result_text}*", parse_mode="Markdown")


def run_bot():
    """
    Start the Telegram command listener in a background thread.
    Uses its own event loop so it doesn't conflict with the main thread.

    Commands you can send from Telegram:
      /status  — check if bot is running
      /pause   — pause trading (no new trades)
      /resume  — resume trading
      /kill    — emergency stop all trading
    """
    if not TELEGRAM_BOT_TOKEN:
        print("[alerts] No Telegram token — skipping bot listener")
        return

    import asyncio

    async def _run():
        app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
        app.add_handler(CommandHandler("status", _handle_status))
        app.add_handler(CommandHandler("pause",  _handle_pause))
        app.add_handler(CommandHandler("resume", _handle_resume))
        app.add_handler(CommandHandler("kill",   _handle_kill))
        app.add_handler(CallbackQueryHandler(_handle_callback))

        print("[alerts] Telegram bot listening for commands...")
        async with app:
            await app.start()
            await app.updater.start_polling()
            # Keep running until killed
            while not bot_state["killed"]:
                await asyncio.sleep(1)
            await app.updater.stop()
            await app.stop()

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(_run())
    except Exception as e:
        print(f"[alerts] Telegram bot error: {e}")
    finally:
        loop.close()
