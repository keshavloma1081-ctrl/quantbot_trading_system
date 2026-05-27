"""
Paper Trading Engine.
Simulates live trading on real market data, without real money.

Minimum paper trading period before going live: 3 months.
If paper P&L is not positive after 3 months, the strategy doesn't work.
No exceptions. No "but the market was weird."

Architecture:
  - Consumes live market data (real prices, real spreads)
  - Simulates order fills with realistic latency and slippage
  - Tracks P&L, positions, drawdown in real-time
  - Generates same alerts and reports as live system
  - Switch to live by changing paper_mode=False in config
"""
import asyncio
import uuid
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass, field
from infrastructure.logging.logger import get_logger, audit, trade_log
from infrastructure.persistence.state_db import StateDB
from risk.engine import RiskEngine, TradingState

log = get_logger("paper_trader")


@dataclass
class PaperOrder:
    order_id: str
    strategy: str
    symbol: str
    side: str           # BUY | SELL
    order_type: str     # MARKET | LIMIT | STOP
    quantity: float
    price: float        # 0 for market orders
    stop_loss: float
    take_profit: float
    status: str = "PENDING"     # PENDING | FILLED | CANCELLED | REJECTED
    fill_price: float = 0.0
    fill_time: Optional[str] = None
    commission: float = 0.0
    slippage: float = 0.0
    notes: str = ""


@dataclass
class PaperPosition:
    position_id: str
    order_id: str
    strategy: str
    symbol: str
    side: str
    quantity: float
    entry_price: float
    entry_time: str
    stop_loss: float
    take_profit: float
    current_price: float = 0.0
    unrealised_pnl: float = 0.0
    unrealised_pnl_pct: float = 0.0


@dataclass
class PaperTrade:
    trade_id: str
    strategy: str
    symbol: str
    side: str
    entry_price: float
    exit_price: float
    quantity: float
    entry_time: str
    exit_time: str
    gross_pnl: float
    commission: float
    net_pnl: float
    exit_reason: str
    hold_seconds: float

    @property
    def win(self) -> bool:
        return self.net_pnl > 0


class PaperTrader:
    """
    Paper trading engine with real market data.

    Usage:
        trader = PaperTrader(risk_engine, feed, commission=0.001)
        order = trader.submit_order(...)
        trader.update_prices({"BTC/USDT": 45000})  # Call on each tick
        report = trader.get_report()
    """

    FILL_LATENCY_MS = 200       # Simulated order processing time
    SLIPPAGE_BPS = 5            # Realistic slippage

    def __init__(
        self,
        risk_engine: RiskEngine,
        commission: float = 0.001,
        slippage_bps: float = 5,
        db: Optional["StateDB"] = None,
    ):
        self.risk = risk_engine
        self.commission = commission
        self.slippage_bps = slippage_bps / 10000
        self.db = db or StateDB()

        # State — populated from DB on init (crash recovery)
        self.orders: Dict[str, PaperOrder] = {}
        self.positions: Dict[str, PaperPosition] = {}
        self.closed_trades: List[PaperTrade] = []
        self.cash = risk_engine.current_capital
        self.equity_snapshots: List[Dict] = []

        # P&L tracking
        self.total_commission_paid = 0.0
        self.total_slippage_cost = 0.0
        self.realised_pnl = 0.0

        # Restore open positions from DB
        self._restore_from_db()

        log.info(
            "PaperTrader started | capital={:,.2f} | commission={:.2%} | slippage={}bps | open_positions={}",
            self.cash, commission, slippage_bps, len(self.positions),
        )

    def _restore_from_db(self):
        """Reload open positions from DB on startup. Crash recovery."""
        try:
            open_positions = self.db.get_open_positions()
            for p in open_positions:
                pos_id = p["position_id"]
                self.positions[pos_id] = PaperPosition(
                    position_id=pos_id,
                    order_id=p.get("exchange_order_id", pos_id),
                    strategy=p["strategy"],
                    symbol=p["symbol"],
                    side=p["side"],
                    quantity=p["quantity"],
                    entry_price=p["entry_price"],
                    entry_time=p["opened_at"],
                    stop_loss=p.get("stop_loss", 0),
                    take_profit=p.get("take_profit", 0),
                    current_price=p["entry_price"],
                )
                # Deduct position value from cash
                self.cash -= p["quantity"] * p["entry_price"] * (1 + self.commission)
                self.cash = max(0, self.cash)

            if open_positions:
                log.info("Restored {} open positions from DB", len(open_positions))
        except Exception as e:
            log.warning("Could not restore positions from DB: {}", e)

    # ─────────────────────────────────────────────
    # ORDER SUBMISSION
    # ─────────────────────────────────────────────

    def submit_order(
        self,
        strategy: str,
        symbol: str,
        side: str,
        quantity: float,
        order_type: str = "MARKET",
        price: float = 0,
        stop_loss: float = 0,
        take_profit: float = 0,
        notes: str = "",
    ) -> PaperOrder:
        """
        Submit an order to the paper trading engine.
        Market orders fill immediately at current price + slippage.
        """
        # Validate
        if quantity <= 0:
            log.warning("Order rejected: zero/negative quantity")
            return self._reject_order(strategy, symbol, side, quantity, price, "Invalid quantity")

        if self.risk.trading_state in (TradingState.HALTED, TradingState.DAILY_LOSS):
            return self._reject_order(
                strategy, symbol, side, quantity, price,
                f"Trading halted: {self.risk.trading_state.value}"
            )

        order_id = f"PAPER_{str(uuid.uuid4())[:8].upper()}"
        order = PaperOrder(
            order_id=order_id,
            strategy=strategy,
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=quantity,
            price=price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            notes=notes,
        )

        self.orders[order_id] = order
        log.info(
            "[PAPER] Order submitted: {} {} {} qty={:.4f} @ {}",
            strategy, side, symbol, quantity,
            f"{price:.4f}" if price > 0 else "MARKET",
        )

        # Persist to DB (idempotent — safe on replay)
        self.db.submit_order({
            "order_id":        order_id,
            "idempotency_key": order_id,
            "strategy":        strategy,
            "symbol":          symbol,
            "side":            side,
            "order_type":      order_type,
            "quantity":        quantity,
            "price":           price,
            "stop_loss":       stop_loss,
            "take_profit":     take_profit,
        })

        audit("ORDER_SUBMITTED", {
            "order_id": order_id,
            "strategy": strategy,
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "order_type": order_type,
            "price": price,
        }, strategy=strategy)

        return order

    def fill_market_order(self, order_id: str, current_price: float) -> Optional[PaperPosition]:
        """
        Fill a market order at current_price + slippage.
        Call this when you have a live price tick.
        """
        if order_id not in self.orders:
            return None

        order = self.orders[order_id]
        if order.status != "PENDING":
            return None

        # Apply slippage
        if order.side == "BUY":
            fill_price = current_price * (1 + self.slippage_bps)
        else:
            fill_price = current_price * (1 - self.slippage_bps)

        commission = order.quantity * fill_price * self.commission
        slippage_cost = order.quantity * abs(fill_price - current_price)

        # Check capital
        if order.side == "BUY":
            cost = order.quantity * fill_price + commission
            if cost > self.cash:
                log.warning(
                    "[PAPER] Insufficient capital: need {:.2f}, have {:.2f}",
                    cost, self.cash,
                )
                order.status = "REJECTED"
                return None
            self.cash -= cost

        order.status = "FILLED"
        order.fill_price = fill_price
        order.fill_time = datetime.now(timezone.utc).isoformat()
        order.commission = commission
        order.slippage = slippage_cost

        self.total_commission_paid += commission
        self.total_slippage_cost += slippage_cost

        # Open position
        if order.side == "BUY":
            pos_id = f"POS_{order_id}"
            position = PaperPosition(
                position_id=pos_id,
                order_id=order_id,
                strategy=order.strategy,
                symbol=order.symbol,
                side=order.side,
                quantity=order.quantity,
                entry_price=fill_price,
                entry_time=order.fill_time,
                stop_loss=order.stop_loss,
                take_profit=order.take_profit,
                current_price=fill_price,
            )
            self.positions[pos_id] = position

            # Persist to DB
            self.db.upsert_position({
                "position_id":  pos_id,
                "strategy":     order.strategy,
                "symbol":       order.symbol,
                "side":         order.side,
                "quantity":     order.quantity,
                "entry_price":  fill_price,
                "stop_loss":    order.stop_loss,
                "take_profit":  order.take_profit,
                "opened_at":    order.fill_time,
                "exchange_order_id": order_id,
            })
            self.db.update_order_status(order_id, "FILLED",
                                        fill_price=fill_price,
                                        fill_qty=order.quantity)

            trade_log(
                f"[PAPER FILL] BUY {order.symbol}",
                strategy=order.strategy,
                fill_price=fill_price,
                quantity=order.quantity,
                commission=commission,
                slippage=slippage_cost,
            )

            return position

        elif order.side == "SELL":
            # Find matching long position
            matching = [
                (pid, pos) for pid, pos in self.positions.items()
                if pos.symbol == order.symbol and pos.side == "BUY"
            ]
            if not matching:
                log.warning("[PAPER] No position to close for SELL {}", order.symbol)
                order.status = "REJECTED"
                return None

            pos_id, pos = matching[0]
            proceeds = order.quantity * fill_price - commission
            self.cash += proceeds

            gross_pnl = (fill_price - pos.entry_price) * min(order.quantity, pos.quantity)
            net_pnl = gross_pnl - commission * 2 - slippage_cost

            self.realised_pnl += net_pnl

            entry_time = datetime.fromisoformat(pos.entry_time.replace("Z", "+00:00"))
            hold_seconds = (datetime.now(timezone.utc) - entry_time).total_seconds()

            trade = PaperTrade(
                trade_id=f"TRADE_{order_id}",
                strategy=order.strategy,
                symbol=order.symbol,
                side="LONG",
                entry_price=pos.entry_price,
                exit_price=fill_price,
                quantity=order.quantity,
                entry_time=pos.entry_time,
                exit_time=order.fill_time,
                gross_pnl=gross_pnl,
                commission=commission * 2,
                net_pnl=net_pnl,
                exit_reason="MANUAL",
                hold_seconds=hold_seconds,
            )
            self.closed_trades.append(trade)

            # Persist close to DB
            self.db.close_position(pos_id, fill_price, net_pnl, "PAPER_SELL")
            self.db.update_order_status(order_id, "FILLED",
                                        fill_price=fill_price,
                                        fill_qty=order.quantity)
            # Record daily P&L
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            self.db.record_daily_pnl(today, order.strategy, net_pnl, 0)

            # Update risk engine
            self.risk.close_position(pos_id, fill_price, "PAPER_SELL")

            del self.positions[pos_id]

            trade_log(
                f"[PAPER FILL] SELL {order.symbol}",
                strategy=order.strategy,
                fill_price=fill_price,
                gross_pnl=gross_pnl,
                net_pnl=net_pnl,
                hold_seconds=hold_seconds,
            )

        return None

    # ─────────────────────────────────────────────
    # PRICE UPDATES
    # ─────────────────────────────────────────────

    def update_prices(self, prices: Dict[str, float]):
        """
        Update current prices for all open positions.
        Call on every tick / bar close.
        Checks stop losses and take profits.
        """
        total_unrealised = 0.0

        for pos_id, pos in list(self.positions.items()):
            price = prices.get(pos.symbol)
            if price is None:
                continue

            pos.current_price = price
            pos.unrealised_pnl = (price - pos.entry_price) * pos.quantity
            pos.unrealised_pnl_pct = (price - pos.entry_price) / pos.entry_price

            total_unrealised += pos.unrealised_pnl

            # Check stop loss
            if pos.stop_loss > 0 and price <= pos.stop_loss:
                log.warning("[PAPER] Stop loss triggered: {} @ {:.4f} (stop={:.4f})",
                            pos.symbol, price, pos.stop_loss)
                order = self.submit_order(
                    pos.strategy, pos.symbol, "SELL", pos.quantity,
                    notes="STOP_LOSS_TRIGGERED"
                )
                self.fill_market_order(order.order_id, pos.stop_loss)

            # Check take profit
            elif pos.take_profit > 0 and price >= pos.take_profit:
                log.info("[PAPER] Take profit hit: {} @ {:.4f} (target={:.4f})",
                         pos.symbol, price, pos.take_profit)
                order = self.submit_order(
                    pos.strategy, pos.symbol, "SELL", pos.quantity,
                    notes="TAKE_PROFIT_HIT"
                )
                self.fill_market_order(order.order_id, pos.take_profit)

        # Update risk engine
        total_equity = self.cash + total_unrealised
        self.risk.update_capital(total_equity)

        # Snapshot equity (in-memory + DB every 10 updates)
        snap = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cash": self.cash,
            "unrealised_pnl": total_unrealised,
            "equity": total_equity,
            "positions": len(self.positions),
        }
        self.equity_snapshots.append(snap)
        # Cap in-memory list — prevent unbounded growth (memory leak).
        # Full history lives in DB; we only need recent for quick lookups.
        if len(self.equity_snapshots) > 500:
            self.equity_snapshots = self.equity_snapshots[-100:]

        # Persist to DB every 10th snapshot (avoid write storm)
        if len(self.equity_snapshots) % 10 == 0:
            portfolio_state = self.risk.get_portfolio_state()
            self.db.snapshot_equity(
                equity=total_equity,
                cash=self.cash,
                deployed=portfolio_state.deployed_capital,
                drawdown=portfolio_state.current_drawdown,
            )

    # ─────────────────────────────────────────────
    # REPORTING
    # ─────────────────────────────────────────────

    def get_report(self) -> Dict:
        """Full paper trading performance report."""
        trades = self.closed_trades
        current_equity = self.cash + sum(
            p.unrealised_pnl for p in self.positions.values()
        )

        if trades:
            wins = [t for t in trades if t.win]
            losses = [t for t in trades if not t.win]
            win_rate = len(wins) / len(trades)
            avg_win = sum(t.net_pnl for t in wins) / len(wins) if wins else 0
            avg_loss = sum(t.net_pnl for t in losses) / len(losses) if losses else 0
            gross_wins = sum(t.net_pnl for t in wins)
            gross_losses = abs(sum(t.net_pnl for t in losses))
            profit_factor = gross_wins / gross_losses if gross_losses > 0 else float("inf")
            expectancy = sum(t.net_pnl for t in trades) / len(trades)
        else:
            win_rate = avg_win = avg_loss = profit_factor = expectancy = 0

        open_pos_summary = [
            {
                "symbol": p.symbol,
                "strategy": p.strategy,
                "quantity": p.quantity,
                "entry": p.entry_price,
                "current": p.current_price,
                "unrealised_pnl": p.unrealised_pnl,
                "unrealised_pct": f"{p.unrealised_pnl_pct:.2%}",
            }
            for p in self.positions.values()
        ]

        total_return = (current_equity - self.risk.total_capital) / self.risk.total_capital

        return {
            "mode": "PAPER",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "capital": {
                "initial": self.risk.total_capital,
                "current_equity": current_equity,
                "cash": self.cash,
                "total_return": f"{total_return:.2%}",
                "realised_pnl": self.realised_pnl,
                "unrealised_pnl": sum(p.unrealised_pnl for p in self.positions.values()),
            },
            "costs": {
                "total_commission": self.total_commission_paid,
                "total_slippage": self.total_slippage_cost,
                "total_costs": self.total_commission_paid + self.total_slippage_cost,
            },
            "performance": {
                "total_trades": len(trades),
                "open_positions": len(self.positions),
                "win_rate": f"{win_rate:.2%}",
                "avg_win": avg_win,
                "avg_loss": avg_loss,
                "profit_factor": round(profit_factor, 2),
                "expectancy": round(expectancy, 2),
            },
            "risk": {
                "trading_state": self.risk.trading_state.value,
                "current_drawdown": f"{self.risk.get_portfolio_state().current_drawdown:.2%}",
                "portfolio_heat": f"{self.risk.get_portfolio_heat()['portfolio_heat']:.2%}",
            },
            "open_positions": open_pos_summary,
        }

    def _reject_order(self, strategy, symbol, side, qty, price, reason) -> PaperOrder:
        order_id = f"PAPER_REJ_{str(uuid.uuid4())[:6].upper()}"
        order = PaperOrder(
            order_id=order_id, strategy=strategy, symbol=symbol,
            side=side, order_type="MARKET", quantity=qty, price=price,
            stop_loss=0, take_profit=0, status="REJECTED", notes=reason,
        )
        log.warning("[PAPER] Order rejected: {}", reason)
        return order

    def print_status(self):
        report = self.get_report()
        print("\n" + "=" * 60)
        print(f"  PAPER TRADING STATUS  [{report['timestamp'][:19]}]")
        print("=" * 60)
        cap = report["capital"]
        print(f"  Equity:    {cap['current_equity']:>12,.2f}  ({cap['total_return']})")
        print(f"  Realised:  {cap['realised_pnl']:>+12,.2f}")
        print(f"  Costs:     {report['costs']['total_costs']:>12,.2f}")
        perf = report["performance"]
        print(f"  Trades:    {perf['total_trades']:>4}   Win Rate: {perf['win_rate']}")
        print(f"  PF:        {perf['profit_factor']:>6.2f}  Expectancy: {perf['expectancy']:.2f}")
        risk = report["risk"]
        print(f"  State:     {risk['trading_state']}   DD: {risk['current_drawdown']}")
        if report["open_positions"]:
            print(f"\n  Open Positions ({len(report['open_positions'])}):")
            for p in report["open_positions"]:
                print(f"    {p['symbol']:20} {p['unrealised_pnl']:>+10,.2f}  ({p['unrealised_pct']})")
        print("=" * 60)
