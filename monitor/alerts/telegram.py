"""
Telegram Alert System.

Sends real-time alerts for:
  - Trade fills (entry/exit with P&L)
  - Risk breaches (drawdown, daily loss, halt)
  - Regime changes
  - Daily performance report
  - System errors

Rate limiting: max 20 messages/minute (Telegram API limit).
Batches rapid alerts into a single message.
Falls back to log-only if no token configured.

Usage:
    from monitor.alerts.telegram import TelegramAlerter
    alerts = TelegramAlerter(token, chat_id)
    await alerts.send_trade(symbol, side, pnl)
"""
import asyncio
import time
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import json

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False

from infrastructure.logging.logger import get_logger

log = get_logger("telegram_alerts")


@dataclass
class AlertMessage:
    text: str
    level: str          # INFO | WARN | CRITICAL | TRADE | DAILY
    timestamp: str
    sent: bool = False
    retry_count: int = 0


# ── Emoji map by level ───────────────────────────────────
LEVEL_EMOJI = {
    "INFO":     "ℹ️",
    "WARN":     "⚠️",
    "CRITICAL": "🚨",
    "TRADE":    "💰",
    "DAILY":    "📊",
    "SIGNAL":   "🎯",
    "REGIME":   "🌡",
    "SYSTEM":   "⚙️",
    "HALT":     "🛑",
}


class TelegramAlerter:
    """
    Async Telegram bot for trading alerts.
    Gracefully degrades to log-only when no token provided.
    """

    MAX_MSG_PER_MINUTE = 20
    MAX_MSG_LENGTH     = 4096
    RETRY_DELAY_S      = 5
    MAX_RETRIES        = 3

    def __init__(self, token: str = "", chat_id: str = "",
                 paper_mode: bool = True):
        self.token    = token
        self.chat_id  = chat_id
        self.paper    = paper_mode
        self.enabled  = bool(token and chat_id and HTTPX_AVAILABLE)
        self.queue: deque[AlertMessage] = deque(maxlen=100)
        self._send_times: deque[float]  = deque(maxlen=self.MAX_MSG_PER_MINUTE)
        self._base_url = f"https://api.telegram.org/bot{token}/sendMessage"

        if not self.enabled:
            log.warning(
                "Telegram not configured (token/chat_id missing or httpx not installed). "
                "Alerts will be logged only."
            )
        else:
            log.info("Telegram alerter ready | chat_id={} | paper={}", chat_id, paper_mode)

    # ─────────────────────────────────────────────
    # PUBLIC SEND METHODS
    # ─────────────────────────────────────────────

    async def send_trade(
        self,
        strategy: str,
        symbol: str,
        side: str,
        action: str,        # ENTRY | EXIT
        price: float,
        quantity: float,
        pnl: Optional[float] = None,
        notes: str = "",
    ):
        """Alert on trade fill."""
        mode_tag = "[PAPER] " if self.paper else "[LIVE] "
        pnl_str  = f"\nP&L: `{pnl:+,.2f}`" if pnl is not None else ""
        direction_arrow = "🔼" if side == "BUY" else "🔽"

        text = (
            f"💰 *{mode_tag}{action}*\n"
            f"Strategy: `{strategy}`\n"
            f"Symbol: `{symbol}` {direction_arrow} {side}\n"
            f"Price: `{price:,.4f}`\n"
            f"Qty: `{quantity:.4f}`"
            f"{pnl_str}"
            + (f"\n_{notes}_" if notes else "")
        )
        await self._enqueue(text, "TRADE")

    async def send_risk_alert(
        self,
        alert_type: str,    # DRAWDOWN | DAILY_LOSS | HALT | HEAT
        value: float,
        threshold: float,
        details: str = "",
    ):
        """Alert on risk limit breach."""
        level = "CRITICAL" if alert_type == "HALT" else "WARN"
        emoji = LEVEL_EMOJI.get(level, "⚠️")

        text = (
            f"{emoji} *RISK ALERT: {alert_type}*\n"
            f"Value: `{value:.2%}`\n"
            f"Threshold: `{threshold:.2%}`"
            + (f"\n{details}" if details else "")
        )
        await self._enqueue(text, level)

    async def send_regime_change(
        self,
        previous: str,
        new_regime: str,
        confidence: float,
        allocation_changes: Dict[str, float],
    ):
        """Alert on regime transition."""
        alloc_lines = "\n".join(
            f"  `{k}`: {v:.0%}"
            for k, v in sorted(allocation_changes.items(), key=lambda x: x[1], reverse=True)
            if k != "note" and isinstance(v, float)
        )
        text = (
            f"🌡 *REGIME CHANGE*\n"
            f"`{previous}` → `{new_regime}`\n"
            f"Confidence: `{confidence:.0%}`\n"
            f"\n*New allocation:*\n{alloc_lines}"
        )
        await self._enqueue(text, "REGIME")

    async def send_signal(
        self,
        model: str,
        symbol: str,
        direction: int,
        probability: float,
        confidence: float,
        regime: str,
    ):
        """Alert on ML signal generation."""
        dir_str = "LONG 🔼" if direction == 1 else "SHORT 🔽"
        text = (
            f"🎯 *ML SIGNAL*\n"
            f"Model: `{model}`\n"
            f"Symbol: `{symbol}` — {dir_str}\n"
            f"Prob: `{probability:.1%}` | Conf: `{confidence:.1%}`\n"
            f"Regime: `{regime}`"
        )
        await self._enqueue(text, "SIGNAL")

    async def send_daily_report(self, report: Dict[str, Any]):
        """Send daily performance summary."""
        cap     = report.get("capital", {})
        perf    = report.get("performance", {})
        risk    = report.get("risk", {})
        strats  = report.get("strategy_breakdown", {})

        strat_lines = ""
        for s, pnl in strats.items():
            if isinstance(pnl, (int, float)):
                arrow = "▲" if pnl >= 0 else "▼"
                strat_lines += f"\n  {arrow} `{s}`: `{pnl:+,.0f}`"

        mode_tag = "[PAPER]" if self.paper else "[LIVE]"
        text = (
            f"📊 *DAILY REPORT {mode_tag}*\n"
            f"_{datetime.now().strftime('%Y-%m-%d')}_\n\n"
            f"*Portfolio*\n"
            f"  Equity: `{cap.get('current_equity', 0):,.0f}`\n"
            f"  Daily P&L: `{cap.get('daily_pnl', 0):+,.0f}` "
            f"(`{cap.get('daily_pct', 0):.2%}`)\n"
            f"  Total: `{cap.get('total_return', 0):.2%}`\n\n"
            f"*Performance*\n"
            f"  Sharpe: `{perf.get('sharpe', '—')}`\n"
            f"  Win Rate: `{perf.get('win_rate', '—')}`\n"
            f"  Trades: `{perf.get('total_trades', 0)}`\n\n"
            f"*Risk*\n"
            f"  Drawdown: `{risk.get('drawdown', '—')}`\n"
            f"  State: `{risk.get('state', 'UNKNOWN')}`\n"
            f"  Regime: `{risk.get('regime', 'UNKNOWN')}`"
            + (f"\n\n*Benchmark*\n  BTC today: `{report.get('benchmark', {}).get('btc_return_today', '—')}`" if report.get("benchmark") else "")
            + (f"\n\n*By Strategy*{strat_lines}" if strat_lines else "")
        )
        await self._enqueue(text, "DAILY")

    async def send_system_message(self, message: str, level: str = "INFO"):
        """General system message."""
        emoji = LEVEL_EMOJI.get(level, "ℹ️")
        await self._enqueue(f"{emoji} {message}", level)

    async def send_startup(self, config_summary: Dict):
        """Send startup notification."""
        strats = ", ".join(f"`{s}`" for s in config_summary.get("strategies", []))
        mode   = config_summary.get("mode", "paper").upper()
        capital = config_summary.get("capital", 0)

        text = (
            f"⚙️ *QUANTBOT STARTED*\n"
            f"Mode: `{mode}`\n"
            f"Capital: `₹{capital:,.0f}`\n"
            f"Strategies: {strats}\n"
            f"Time: `{datetime.now().strftime('%Y-%m-%d %H:%M IST')}`"
        )
        await self._enqueue(text, "SYSTEM")

    async def send_shutdown(self, final_pnl: float, reason: str = ""):
        """Send shutdown notification."""
        arrow = "▲" if final_pnl >= 0 else "▼"
        text = (
            f"⚙️ *QUANTBOT STOPPED*\n"
            f"Session P&L: `{final_pnl:+,.0f}` {arrow}\n"
            + (f"Reason: {reason}" if reason else "")
        )
        await self._enqueue(text, "SYSTEM")

    # ─────────────────────────────────────────────
    # INTERNAL
    # ─────────────────────────────────────────────

    async def _enqueue(self, text: str, level: str):
        """Enqueue a message for sending."""
        msg = AlertMessage(
            text=text,
            level=level,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        self.queue.append(msg)
        log.info("[ALERT {}] {}", level, text.replace("\n", " ")[:120])
        await self._flush_queue()

    async def _flush_queue(self):
        """Send queued messages respecting rate limits."""
        if not self.enabled:
            return

        now = time.monotonic()
        # Remove sends older than 60 seconds
        while self._send_times and now - self._send_times[0] > 60:
            self._send_times.popleft()

        while self.queue:
            if len(self._send_times) >= self.MAX_MSG_PER_MINUTE:
                log.debug("Telegram rate limit: {} msgs/min. Queuing.", len(self._send_times))
                break

            msg = self.queue.popleft()
            if msg.sent:
                continue

            success = await self._send_raw(msg.text)
            if success:
                msg.sent = True
                self._send_times.append(time.monotonic())
            else:
                msg.retry_count += 1
                if msg.retry_count < self.MAX_RETRIES:
                    self.queue.appendleft(msg)
                    await asyncio.sleep(self.RETRY_DELAY_S)
                else:
                    log.error("Failed to send Telegram message after {} retries", self.MAX_RETRIES)

    async def _send_raw(self, text: str) -> bool:
        """Send a single message to Telegram API."""
        if not self.enabled:
            return True

        # Truncate if too long
        if len(text) > self.MAX_MSG_LENGTH:
            text = text[:self.MAX_MSG_LENGTH - 3] + "..."

        try:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.post(self._base_url, json={
                    "chat_id": self.chat_id,
                    "text": text,
                    "parse_mode": "Markdown",
                    "disable_web_page_preview": True,
                })
                if resp.status_code == 200:
                    return True
                else:
                    log.warning("Telegram API error: {} {}", resp.status_code, resp.text[:200])
                    return False
        except Exception as e:
            log.warning("Telegram send failed: {}", e)
            return False


# ─────────────────────────────────────────────
# DAILY REPORT BUILDER
# ─────────────────────────────────────────────

class DailyReportBuilder:
    """
    Assembles the daily performance report from all system components.
    Saved to JSON and sent via Telegram.
    """

    REPORT_DIR = Path("./logs/reports")

    def __init__(self):
        self.REPORT_DIR.mkdir(parents=True, exist_ok=True)

    def build(
        self,
        paper_trader,
        portfolio_allocator,
        regime_state,
        strategy_pnl_today: Dict[str, float],
    ) -> Dict:
        """Build complete daily report dict."""
        pt_report = paper_trader.get_report()
        port_state = portfolio_allocator.get_strategy_stats()

        cap = pt_report.get("capital", {})
        daily_pnl  = cap.get("realised_pnl", 0)
        total_eq   = cap.get("current_equity", 0)
        initial    = cap.get("initial", 1)
        total_ret  = (total_eq - initial) / initial if initial > 0 else 0

        # Per-strategy P&L today
        strat_breakdown = strategy_pnl_today

        # Performance metrics
        perf = pt_report.get("performance", {})
        risk = pt_report.get("risk", {})

        report = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "mode": "PAPER" if paper_trader.risk.trading_state.value else "LIVE",
            "capital": {
                "initial":        initial,
                "current_equity": total_eq,
                "daily_pnl":      daily_pnl,
                "daily_pct":      daily_pnl / initial if initial > 0 else 0,
                "total_return":   total_ret,
            },
            "performance": {
                "total_trades":   perf.get("total_trades", 0),
                "win_rate":       perf.get("win_rate", "—"),
                "profit_factor":  perf.get("profit_factor", 0),
                "sharpe":         "—",  # Computed over longer window
            },
            "risk": {
                "drawdown":       risk.get("current_drawdown", "0%"),
                "state":          risk.get("trading_state", "UNKNOWN"),
                "regime":         regime_state.regime.value if regime_state else "UNKNOWN",
                "portfolio_heat": risk.get("portfolio_heat", "0%"),
            },
            "strategy_breakdown": strat_breakdown,
            "open_positions":     pt_report.get("open_positions", []),
            "costs": {
                "total_commission": pt_report.get("costs", {}).get("total_commission", 0),
                "total_slippage":   pt_report.get("costs", {}).get("total_slippage", 0),
            },
            "strategy_stats": {
                name: {
                    "sharpe":       round(st.sharpe, 3),
                    "ann_return":   round(st.annualised_return, 4),
                    "max_dd":       round(st.max_drawdown, 4),
                    "win_rate":     round(st.win_rate, 4),
                    "allocation":   round(st.final_allocation, 4),
                }
                for name, st in port_state.items()
            },
        }

        # Save to disk
        filename = self.REPORT_DIR / f"report_{report['date']}.json"
        with open(filename, "w") as f:
            json.dump(report, f, indent=2, default=str)

        log.info("Daily report saved: {}", filename)
        return report
