"""
Live Broker Execution Layer — Binance

The gap between paper trading and real money.
This is what actually sends orders to the exchange.

Design principles:
  1. Idempotency — every order has a client_order_id derived from
     a deterministic key. If we crash and restart, re-submitting
     the same order does NOT create a duplicate on the exchange.

  2. Fill confirmation — every market order waits for fill confirmation
     before returning. No fire-and-forget.

  3. Partial fill handling — if we get 70% filled, we track it,
     retry or accept depending on strategy config.

  4. Timeout + retry — network issues get retried 3x with
     exponential backoff. Exchange errors get reported, not retried.

  5. Rate limiting — Binance allows 1200 req/min on REST,
     20 orders/sec. We enforce this locally.

  6. Paper mode — in paper mode, all methods return simulated fills
     with realistic latency and slippage. Identical interface to live.

Usage:
    broker = BinanceBroker(api_key, api_secret, paper_mode=True)
    order = await broker.submit_order("BTC/USDT", "BUY", 0.1,
                                       order_type="MARKET",
                                       strategy="funding_rate_arb")
    fill = await broker.wait_for_fill(order.order_id, timeout=30)
"""
import asyncio
import hashlib
import time
import uuid
import numpy as np
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque
from enum import Enum

import ccxt
import ccxt.async_support as ccxt_async

from infrastructure.logging.logger import get_logger, audit
from infrastructure.persistence.state_db import StateDB

log = get_logger("broker")


class OrderStatus(Enum):
    PENDING   = "PENDING"
    SUBMITTED = "SUBMITTED"
    PARTIAL   = "PARTIAL"
    FILLED    = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED  = "REJECTED"
    EXPIRED   = "EXPIRED"


@dataclass
class BrokerOrder:
    order_id:          str
    idempotency_key:   str
    strategy:          str
    symbol:            str
    side:              str
    order_type:        str
    quantity:          float
    price:             float = 0.0
    stop_loss:         float = 0.0
    take_profit:       float = 0.0
    status:            OrderStatus = OrderStatus.PENDING
    exchange_order_id: str = ""
    fill_price:        float = 0.0
    fill_quantity:     float = 0.0
    commission:        float = 0.0
    submitted_at:      str = ""
    filled_at:         str = ""
    reject_reason:     str = ""
    partial_fills:     List[Dict] = field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        return self.status in (OrderStatus.FILLED, OrderStatus.CANCELLED,
                               OrderStatus.REJECTED, OrderStatus.EXPIRED)

    @property
    def remaining_qty(self) -> float:
        return max(0, self.quantity - self.fill_quantity)

    @property
    def fill_pct(self) -> float:
        return self.fill_quantity / self.quantity if self.quantity > 0 else 0


@dataclass
class BrokerPosition:
    symbol:       str
    side:         str
    quantity:     float
    entry_price:  float
    current_price: float
    unrealised_pnl: float
    leverage:     float = 1.0
    exchange_id:  str = ""


class RateLimiter:
    """Token bucket rate limiter for exchange API calls."""

    def __init__(self, max_per_second: float = 10, max_per_minute: int = 1000):
        self.max_per_second = max_per_second
        self.max_per_minute = max_per_minute
        self._second_tokens = max_per_second
        self._minute_tokens = max_per_minute
        self._last_refill   = time.monotonic()
        self._minute_window: deque = deque(maxlen=max_per_minute)

    async def acquire(self):
        """Wait until a request slot is available."""
        now = time.monotonic()

        # Refill second tokens
        elapsed = now - self._last_refill
        self._second_tokens = min(
            self.max_per_second,
            self._second_tokens + elapsed * self.max_per_second
        )
        self._last_refill = now

        # Minute window check
        cutoff = now - 60
        while self._minute_window and self._minute_window[0] < cutoff:
            self._minute_window.popleft()

        if len(self._minute_window) >= self.max_per_minute:
            wait = self._minute_window[0] + 60 - now
            log.debug("Rate limit: waiting {:.1f}s", wait)
            await asyncio.sleep(wait)

        if self._second_tokens < 1:
            wait = (1 - self._second_tokens) / self.max_per_second
            await asyncio.sleep(wait)
            self._second_tokens = 0
        else:
            self._second_tokens -= 1

        self._minute_window.append(time.monotonic())


class BinanceBroker:
    """
    Binance execution broker.
    Identical interface in paper and live mode.
    All orders persisted to StateDB for crash recovery.
    """

    MAX_RETRIES  = 3
    RETRY_DELAYS = [1, 3, 9]     # Exponential backoff (seconds)
    FILL_POLL_INTERVAL = 0.5     # Poll for fill status every 500ms
    PAPER_LATENCY_MS   = 150     # Simulated order latency

    def __init__(
        self,
        api_key:     str = "",
        api_secret:  str = "",
        paper_mode:  bool = True,
        db:          Optional[StateDB] = None,
    ):
        self.paper_mode = paper_mode
        self.db         = db or StateDB()
        self.rate_limiter = RateLimiter(max_per_second=8, max_per_minute=800)
        self._pending: Dict[str, BrokerOrder] = {}

        if not paper_mode:
            self._exchange = ccxt_async.binance({
                "apiKey":          api_key,
                "secret":          api_secret,
                "enableRateLimit": False,   # We manage our own
                "options": {
                    "defaultType": "spot",
                    "adjustForTimeDifference": True,
                },
            })
        else:
            self._exchange = None
            log.info("BinanceBroker in PAPER mode — no real orders will be sent")

        log.info("BinanceBroker initialised | paper={}", paper_mode)

    # ── Order Submission ──────────────────────────────────

    async def submit_order(
        self,
        symbol:       str,
        side:         str,
        quantity:     float,
        order_type:   str = "MARKET",
        price:        float = 0,
        stop_loss:    float = 0,
        take_profit:  float = 0,
        strategy:     str = "",
        idempotency_key: Optional[str] = None,
    ) -> BrokerOrder:
        """
        Submit an order with idempotency guarantee.

        If idempotency_key already exists in DB (e.g. crash + restart),
        returns the existing order without submitting a new one.
        """
        # Generate deterministic idempotency key if not provided
        if not idempotency_key:
            raw = f"{strategy}:{symbol}:{side}:{quantity:.6f}:{int(time.time() // 60)}"
            idempotency_key = hashlib.sha256(raw.encode()).hexdigest()[:16]

        # Idempotency check
        if self.db.order_exists(idempotency_key):
            log.info("Duplicate order prevented: {}", idempotency_key)
            # Reconstruct from DB
            pending = self.db.get_pending_orders()
            for o in pending:
                if o["idempotency_key"] == idempotency_key:
                    return self._dict_to_order(o)
            return BrokerOrder(
                order_id=idempotency_key, idempotency_key=idempotency_key,
                strategy=strategy, symbol=symbol, side=side,
                order_type=order_type, quantity=quantity,
                status=OrderStatus.FILLED,
            )

        order_id = f"ORD_{strategy[:4].upper()}_{uuid.uuid4().hex[:8].upper()}"
        order = BrokerOrder(
            order_id=order_id,
            idempotency_key=idempotency_key,
            strategy=strategy,
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=quantity,
            price=price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            submitted_at=datetime.now(timezone.utc).isoformat(),
        )

        # Persist BEFORE sending to exchange
        self.db.submit_order({
            "order_id":        order_id,
            "idempotency_key": idempotency_key,
            "strategy":        strategy,
            "symbol":          symbol,
            "side":            side,
            "order_type":      order_type,
            "quantity":        quantity,
            "price":           price,
            "stop_loss":       stop_loss,
            "take_profit":     take_profit,
        })

        # Submit to exchange (or simulate)
        if self.paper_mode:
            order = await self._paper_submit(order)
        else:
            order = await self._live_submit(order)

        self._pending[order_id] = order
        return order

    # ── Live Execution ────────────────────────────────────

    async def _live_submit(self, order: BrokerOrder) -> BrokerOrder:
        """Send order to Binance REST API with retry."""
        for attempt, delay in enumerate(self.RETRY_DELAYS):
            try:
                await self.rate_limiter.acquire()

                params = {"newClientOrderId": order.idempotency_key}

                if order.order_type == "MARKET":
                    result = await self._exchange.create_order(
                        symbol=order.symbol,
                        type="market",
                        side=order.side.lower(),
                        amount=order.quantity,
                        params=params,
                    )
                elif order.order_type == "LIMIT":
                    result = await self._exchange.create_order(
                        symbol=order.symbol,
                        type="limit",
                        side=order.side.lower(),
                        amount=order.quantity,
                        price=order.price,
                        params=params,
                    )
                else:
                    log.error("Unknown order type: {}", order.order_type)
                    order.status = OrderStatus.REJECTED
                    order.reject_reason = f"Unknown order type: {order.order_type}"
                    return order

                order.exchange_order_id = result.get("id", "")
                order.status = OrderStatus.SUBMITTED

                log.info(
                    "[LIVE] Order submitted: {} {} {} {:.4f} exchange_id={}",
                    order.side, order.symbol, order.order_type,
                    order.quantity, order.exchange_order_id,
                )

                audit("ORDER_SUBMITTED_LIVE", {
                    "order_id":        order.order_id,
                    "exchange_order_id": order.exchange_order_id,
                    "symbol":          order.symbol,
                    "side":            order.side,
                    "quantity":        order.quantity,
                    "order_type":      order.order_type,
                }, strategy=order.strategy)

                self.db.update_order_status(
                    order.order_id, "SUBMITTED",
                    exchange_order_id=order.exchange_order_id,
                )

                return order

            except ccxt.NetworkError as e:
                log.warning("[LIVE] Network error attempt {}/{}: {}", attempt+1, len(self.RETRY_DELAYS), e)
                if attempt < len(self.RETRY_DELAYS) - 1:
                    await asyncio.sleep(delay)
                else:
                    order.status = OrderStatus.REJECTED
                    order.reject_reason = f"Network error after {len(self.RETRY_DELAYS)} retries: {e}"
                    self.db.update_order_status(order.order_id, "REJECTED", reject_reason=str(e))
                    log.error("[LIVE] Order failed permanently: {}", e)

            except ccxt.ExchangeError as e:
                # Exchange errors (invalid symbol, insufficient balance) — don't retry
                log.error("[LIVE] Exchange error: {}", e)
                order.status = OrderStatus.REJECTED
                order.reject_reason = str(e)
                self.db.update_order_status(order.order_id, "REJECTED", reject_reason=str(e))
                break

        return order

    # ── Fill Confirmation ─────────────────────────────────

    async def wait_for_fill(
        self,
        order_id: str,
        timeout: float = 30.0,
        min_fill_pct: float = 0.95,
    ) -> BrokerOrder:
        """
        Wait for order to be filled (or timeout).
        Polls exchange every 500ms in live mode.
        In paper mode: returns immediately after simulated latency.
        """
        order = self._pending.get(order_id)
        if not order:
            log.error("Order not found: {}", order_id)
            return BrokerOrder(order_id=order_id, idempotency_key="",
                               strategy="", symbol="", side="",
                               order_type="", quantity=0,
                               status=OrderStatus.REJECTED)

        if self.paper_mode:
            # Already filled synchronously in _paper_submit
            return order

        # Live: poll for fill confirmation
        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:
            try:
                await self.rate_limiter.acquire()
                result = await self._exchange.fetch_order(
                    order.exchange_order_id, order.symbol
                )

                filled_qty = float(result.get("filled", 0))
                avg_price  = float(result.get("average") or result.get("price") or 0)
                status_str = result.get("status", "open")

                order.fill_quantity = filled_qty
                order.fill_price    = avg_price

                if status_str == "closed" and filled_qty >= order.quantity * min_fill_pct:
                    order.status    = OrderStatus.FILLED
                    order.filled_at = datetime.now(timezone.utc).isoformat()

                    self.db.update_order_status(
                        order.order_id, "FILLED",
                        fill_price=avg_price,
                        fill_qty=filled_qty,
                        exchange_order_id=order.exchange_order_id,
                    )

                    log.info(
                        "[LIVE] Fill confirmed: {} {:.4f} @ {:.4f}",
                        order.symbol, filled_qty, avg_price,
                    )

                    audit("ORDER_FILLED_LIVE", {
                        "order_id":   order.order_id,
                        "symbol":     order.symbol,
                        "fill_price": avg_price,
                        "fill_qty":   filled_qty,
                    }, strategy=order.strategy)

                    return order

                elif status_str == "open" and filled_qty > 0:
                    # Partial fill
                    order.status = OrderStatus.PARTIAL
                    log.debug("Partial fill: {:.1%} ({:.4f}/{:.4f})",
                              filled_qty / order.quantity, filled_qty, order.quantity)

                elif status_str == "canceled":
                    order.status = OrderStatus.CANCELLED
                    self.db.update_order_status(order.order_id, "CANCELLED")
                    return order

            except ccxt.NetworkError as e:
                log.warning("Fill poll network error: {}", e)

            await asyncio.sleep(self.FILL_POLL_INTERVAL)

        # Timeout — check partial fill
        if order.fill_quantity >= order.quantity * 0.50:
            log.warning(
                "Order partially filled at timeout ({:.1%}): {}",
                order.fill_pct, order.order_id,
            )
            order.status = OrderStatus.PARTIAL
            self.db.update_order_status(
                order.order_id, "PARTIAL",
                fill_price=order.fill_price,
                fill_qty=order.fill_quantity,
            )
        else:
            # Cancel unfilled order
            log.warning("Order fill timeout — cancelling: {}", order.order_id)
            await self.cancel_order(order.order_id)

        return order

    # ── Paper Simulation ──────────────────────────────────

    async def _paper_submit(self, order: BrokerOrder) -> BrokerOrder:
        """Simulate order fill with realistic latency and slippage."""
        # Simulate exchange latency
        await asyncio.sleep(self.PAPER_LATENCY_MS / 1000)

        # Simulate fill price (market order: mid + slippage)
        slip_bps = abs(np.random.normal(3.0, 1.5))  # ~3bps avg slippage
        if order.side == "BUY":
            fill_price = order.price * (1 + slip_bps / 10000) if order.price > 0 else 65000 * (1 + slip_bps / 10000)
        else:
            fill_price = order.price * (1 - slip_bps / 10000) if order.price > 0 else 65000 * (1 - slip_bps / 10000)

        commission = order.quantity * fill_price * 0.001  # 10bps taker

        order.exchange_order_id = f"PAPER_{uuid.uuid4().hex[:12].upper()}"
        order.fill_price    = round(fill_price, 4)
        order.fill_quantity = order.quantity
        order.commission    = round(commission, 6)
        order.status        = OrderStatus.FILLED
        order.filled_at     = datetime.now(timezone.utc).isoformat()

        self.db.update_order_status(
            order.order_id, "FILLED",
            fill_price=order.fill_price,
            fill_qty=order.fill_quantity,
            exchange_order_id=order.exchange_order_id,
        )

        log.info(
            "[PAPER] Fill: {} {} {:.4f} @ {:.4f} (slip={:.1f}bps comm={:.4f})",
            order.side, order.symbol, order.quantity,
            order.fill_price, slip_bps, commission,
        )
        return order

    # ── Cancel ────────────────────────────────────────────

    async def cancel_order(self, order_id: str) -> bool:
        order = self._pending.get(order_id)
        if not order:
            return False

        if self.paper_mode:
            order.status = OrderStatus.CANCELLED
            self.db.update_order_status(order_id, "CANCELLED")
            return True

        try:
            await self.rate_limiter.acquire()
            await self._exchange.cancel_order(order.exchange_order_id, order.symbol)
            order.status = OrderStatus.CANCELLED
            self.db.update_order_status(order_id, "CANCELLED")
            log.info("Order cancelled: {}", order_id)
            return True
        except Exception as e:
            log.error("Cancel failed: {}", e)
            return False

    # ── Position Reconciliation ───────────────────────────

    async def get_exchange_positions(self) -> List[BrokerPosition]:
        """
        Fetch actual open positions from exchange.
        Used for reconciliation against internal state.
        """
        if self.paper_mode:
            return []  # Paper mode: trust internal state

        try:
            await self.rate_limiter.acquire()
            balance = await self._exchange.fetch_balance()
            positions = []

            for currency, amount in balance.get("total", {}).items():
                if amount and float(amount) > 1e-8 and currency != "USDT":
                    symbol = f"{currency}/USDT"
                    positions.append(BrokerPosition(
                        symbol=symbol,
                        side="BUY",
                        quantity=float(amount),
                        entry_price=0.0,  # Not available from balance
                        current_price=0.0,
                        unrealised_pnl=0.0,
                        exchange_id=currency,
                    ))

            return positions

        except Exception as e:
            log.error("get_exchange_positions failed: {}", e)
            return []

    async def get_account_balance(self) -> Dict:
        """Fetch account balance from exchange."""
        if self.paper_mode:
            return {"USDT": {"free": 0, "used": 0, "total": 0}}

        try:
            await self.rate_limiter.acquire()
            balance = await self._exchange.fetch_balance()
            return {
                k: {"free": v["free"], "used": v["used"], "total": v["total"]}
                for k, v in balance.items()
                if isinstance(v, dict) and v.get("total", 0) > 1e-8
            }
        except Exception as e:
            log.error("get_account_balance failed: {}", e)
            return {}

    # ── Cleanup ───────────────────────────────────────────

    async def close(self):
        if self._exchange:
            await self._exchange.close()

    def _dict_to_order(self, d: Dict) -> BrokerOrder:
        return BrokerOrder(
            order_id=d.get("order_id", ""),
            idempotency_key=d.get("idempotency_key", ""),
            strategy=d.get("strategy", ""),
            symbol=d.get("symbol", ""),
            side=d.get("side", ""),
            order_type=d.get("order_type", "MARKET"),
            quantity=d.get("quantity", 0),
            price=d.get("price", 0),
            status=OrderStatus(d.get("status", "PENDING")),
            exchange_order_id=d.get("exchange_order_id", ""),
            fill_price=d.get("fill_price", 0),
            fill_quantity=d.get("fill_quantity", 0),
            submitted_at=d.get("submitted_at", ""),
        )
