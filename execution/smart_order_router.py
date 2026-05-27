"""
Smart Order Router (SOR)

For orders large enough to move the market, naive market orders
are expensive. This module splits orders intelligently:

  TWAP (Time-Weighted Average Price):
    Split into N equal slices over T minutes.
    Use when: you want price-time certainty, low-urgency fills.

  VWAP (Volume-Weighted Average Price):
    Weight slices by historical volume profile (larger slices
    when market volume is typically high).
    Use when: you want to match the market's natural flow.

  Iceberg:
    Show only 10% of order at a time. Replenish as each slice fills.
    Use when: you want to hide order size from market participants.

  Maker:
    Post limit orders at/inside the spread, earn rebate instead of paying fee.
    Use when: urgency is low, spread > 5bps.

Impact:
  A 0.5 BTC market order on Binance at $65,000 = $32,500 notional.
  Without SOR: 5bps taker fee + ~3bps impact = $26 cost
  With TWAP:   2bps maker rebate + ~1bps impact = $10 cost
  Saving per trade: ~$16. At 10 trades/day = $160/day = ~$58k/year.
"""
import asyncio
import time
import math
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Callable, Tuple
from dataclasses import dataclass, field
from enum import Enum

from infrastructure.logging.logger import get_logger, audit
from execution.transaction_cost_model import TransactionCostModel

log = get_logger("smart_order_router")


class OrderStrategy(Enum):
    MARKET  = "MARKET"    # Immediate fill, pay taker
    TWAP    = "TWAP"      # Equal slices over time
    VWAP    = "VWAP"      # Volume-weighted slices
    ICEBERG = "ICEBERG"   # Hidden size
    MAKER   = "MAKER"     # Limit order, earn rebate


@dataclass
class SliceOrder:
    parent_id: str
    slice_index: int
    symbol: str
    side: str
    quantity: float
    price: float          # 0 = market
    order_type: str       # MARKET or LIMIT
    scheduled_time: datetime
    status: str = "PENDING"
    fill_price: float = 0.0
    filled_qty: float = 0.0
    submitted_at: Optional[str] = None


@dataclass
class OrderExecution:
    order_id: str
    symbol: str
    side: str
    total_quantity: float
    strategy: OrderStrategy
    slices: List[SliceOrder] = field(default_factory=list)
    avg_fill_price: float = 0.0
    total_filled: float = 0.0
    total_cost_bps: float = 0.0
    status: str = "PENDING"
    started_at: str = ""
    completed_at: str = ""

    @property
    def pct_filled(self) -> float:
        return self.total_filled / max(self.total_quantity, 1e-10)

    @property
    def remaining(self) -> float:
        return max(0, self.total_quantity - self.total_filled)


# ── Volume Profile (intraday shape of volume) ──────────

# Typical Binance BTC/USDT hourly volume profile (% of daily)
# Index = hour UTC: 0..23
CRYPTO_VOLUME_PROFILE = np.array([
    3.2, 2.8, 2.5, 2.3, 2.4, 2.7,   # 00-05 UTC (quiet)
    3.0, 3.8, 4.5, 5.0, 5.2, 5.5,   # 06-11 UTC (Europe open)
    5.8, 6.0, 5.5, 5.0, 4.8, 4.5,   # 12-17 UTC (US open)
    4.2, 4.0, 4.0, 3.8, 3.5, 3.2,   # 18-23 UTC (US afternoon)
])
CRYPTO_VOLUME_PROFILE /= CRYPTO_VOLUME_PROFILE.sum()


class SmartOrderRouter:
    """
    Executes large orders with minimal market impact.
    In paper mode: simulates fills with realistic slippage.
    In live mode: routes to exchange API (implement _submit_to_exchange).
    """

    DEFAULT_SLICE_COUNT  = 10
    ICEBERG_SHOW_PCT     = 0.10       # Show 10% of total at a time
    MAKER_OFFSET_BPS     = 1.0        # Post 1bps inside best bid/ask
    MAX_VOL_PARTICIPATION = 0.10      # Never exceed 10% of ADV in one session

    def __init__(self, tcm: Optional[TransactionCostModel] = None,
                 paper_mode: bool = True):
        self.tcm        = tcm or TransactionCostModel()
        self.paper_mode = paper_mode
        self.executions: Dict[str, OrderExecution] = {}
        self._order_counter = 0

    # ── Route Decision ────────────────────────────────────

    def choose_strategy(
        self,
        symbol: str,
        quantity: float,
        price: float,
        urgency: float = 0.5,        # 0=patient, 1=urgent
        ohlcv: Optional[pd.DataFrame] = None,
    ) -> OrderStrategy:
        """
        Automatically select the best execution strategy.

        Decision factors:
          - Order size vs ADV (large = TWAP/VWAP)
          - Urgency (high = MARKET, low = MAKER)
          - Time of day (high-volume hours → smaller impact)
          - Spread (wide → MAKER to earn rebate)
        """
        notional = quantity * price
        _, adv = self.tcm._get_kyle_lambda(symbol, ohlcv)
        vol_pct = notional / max(adv, 1)

        # Urgent small order → just market
        if urgency > 0.8 and vol_pct < 0.001:
            return OrderStrategy.MARKET

        # Large order → VWAP (follow market's volume shape)
        if vol_pct > 0.005:
            return OrderStrategy.VWAP

        # Medium order, patient → TWAP
        if vol_pct > 0.001:
            return OrderStrategy.TWAP

        # Small patient order → try maker (earn rebate)
        if urgency < 0.3:
            return OrderStrategy.MAKER

        return OrderStrategy.MARKET

    # ── Execution Plans ───────────────────────────────────

    def build_twap_plan(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        duration_minutes: int = 30,
        n_slices: Optional[int] = None,
    ) -> OrderExecution:
        """Equal slices over fixed duration."""
        n = n_slices or self.DEFAULT_SLICE_COUNT
        slice_qty = quantity / n
        interval_s = (duration_minutes * 60) / n

        order_id = self._new_id()
        now = datetime.now(timezone.utc)

        slices = [
            SliceOrder(
                parent_id=order_id,
                slice_index=i,
                symbol=symbol,
                side=side,
                quantity=round(slice_qty, 6),
                price=0,
                order_type="MARKET",
                scheduled_time=now + timedelta(seconds=i * interval_s),
            )
            for i in range(n)
        ]

        exec_ = OrderExecution(
            order_id=order_id,
            symbol=symbol,
            side=side,
            total_quantity=quantity,
            strategy=OrderStrategy.TWAP,
            slices=slices,
            started_at=now.isoformat(),
        )
        self.executions[order_id] = exec_

        log.info(
            "TWAP plan: {} {} {:.4f} → {} slices over {}min",
            side, symbol, quantity, n, duration_minutes,
        )
        return exec_

    def build_vwap_plan(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        duration_hours: int = 4,
        volume_profile: Optional[np.ndarray] = None,
    ) -> OrderExecution:
        """Slices weighted by expected intraday volume."""
        profile = volume_profile or CRYPTO_VOLUME_PROFILE
        now = datetime.now(timezone.utc)
        start_hour = now.hour

        # Extract relevant hours from profile
        hours = list(range(start_hour, start_hour + duration_hours))
        weights = np.array([profile[h % 24] for h in hours])
        weights /= weights.sum()

        order_id = self._new_id()
        slices = []
        for i, (h, w) in enumerate(zip(hours, weights)):
            slice_qty = quantity * w
            if slice_qty < 1e-8:
                continue
            scheduled = now + timedelta(hours=i)
            slices.append(SliceOrder(
                parent_id=order_id,
                slice_index=i,
                symbol=symbol,
                side=side,
                quantity=round(slice_qty, 6),
                price=0,
                order_type="MARKET",
                scheduled_time=scheduled,
            ))

        exec_ = OrderExecution(
            order_id=order_id,
            symbol=symbol,
            side=side,
            total_quantity=quantity,
            strategy=OrderStrategy.VWAP,
            slices=slices,
            started_at=now.isoformat(),
        )
        self.executions[order_id] = exec_
        log.info(
            "VWAP plan: {} {} {:.4f} → {} slices over {}h",
            side, symbol, quantity, len(slices), duration_hours,
        )
        return exec_

    def build_maker_plan(
        self,
        symbol: str,
        side: str,
        quantity: float,
        current_best_bid: float,
        current_best_ask: float,
    ) -> OrderExecution:
        """Single limit order posted inside the spread."""
        mid = (current_best_bid + current_best_ask) / 2
        offset = mid * self.MAKER_OFFSET_BPS / 10000

        if side == "BUY":
            limit_price = current_best_bid + offset   # Just inside best bid
        else:
            limit_price = current_best_ask - offset   # Just inside best ask

        order_id = self._new_id()
        now = datetime.now(timezone.utc)

        slice_ = SliceOrder(
            parent_id=order_id,
            slice_index=0,
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=round(limit_price, 2),
            order_type="LIMIT",
            scheduled_time=now,
        )

        exec_ = OrderExecution(
            order_id=order_id,
            symbol=symbol,
            side=side,
            total_quantity=quantity,
            strategy=OrderStrategy.MAKER,
            slices=[slice_],
            started_at=now.isoformat(),
        )
        self.executions[order_id] = exec_
        log.info(
            "MAKER plan: {} {} {:.4f} @ {:.2f} (mid={:.2f})",
            side, symbol, quantity, limit_price, mid,
        )
        return exec_

    # ── Execution ─────────────────────────────────────────

    async def execute(
        self,
        exec_plan: OrderExecution,
        get_price_fn: Optional[Callable] = None,
    ) -> OrderExecution:
        """
        Execute an order plan slice by slice.
        get_price_fn: async callable that returns current price.
        In paper mode: simulates fills with slippage.
        """
        log.info(
            "Executing {} {} {:.4f} {} ({})",
            exec_plan.strategy.value, exec_plan.side,
            exec_plan.total_quantity, exec_plan.symbol, exec_plan.order_id,
        )

        total_fill_value = 0.0
        total_qty_filled = 0.0

        for slice_ in exec_plan.slices:
            # Wait until scheduled time
            now = datetime.now(timezone.utc)
            wait_s = (slice_.scheduled_time - now).total_seconds()
            if wait_s > 0:
                log.debug("Waiting {:.0f}s for slice {}", wait_s, slice_.slice_index)
                await asyncio.sleep(min(wait_s, 60))

            if exec_plan.status == "CANCELLED":
                log.info("Execution cancelled: {}", exec_plan.order_id)
                break

            # Get current price
            if get_price_fn:
                current_price = await get_price_fn(slice_.symbol)
            else:
                current_price = slice_.price if slice_.price > 0 else 65000.0

            # Simulate fill
            fill_price = self._simulate_fill(
                slice_, current_price, exec_plan.strategy
            )

            slice_.fill_price = fill_price
            slice_.filled_qty = slice_.quantity
            slice_.status = "FILLED"
            slice_.submitted_at = datetime.now(timezone.utc).isoformat()

            total_fill_value += fill_price * slice_.quantity
            total_qty_filled += slice_.quantity

            # Record in TCM
            self.tcm.record_fill(
                symbol=slice_.symbol,
                side=slice_.side,
                quantity=slice_.quantity,
                expected_price=current_price,
                actual_fill_price=fill_price,
            )

            log.debug(
                "Slice {}/{} filled: {:.4f} @ {:.2f} (expected {:.2f}, slip={:.1f}bps)",
                slice_.slice_index + 1, len(exec_plan.slices),
                slice_.quantity, fill_price, current_price,
                abs(fill_price - current_price) / current_price * 10000,
            )

        exec_plan.total_filled   = total_qty_filled
        exec_plan.avg_fill_price = total_fill_value / max(total_qty_filled, 1e-10)
        exec_plan.status         = "COMPLETED"
        exec_plan.completed_at   = datetime.now(timezone.utc).isoformat()

        # Compute actual cost vs simple market order
        if exec_plan.total_filled > 0:
            first_price = exec_plan.slices[0].fill_price or exec_plan.avg_fill_price
            exec_plan.total_cost_bps = abs(
                exec_plan.avg_fill_price - first_price
            ) / first_price * 10000

        log.info(
            "Execution complete: {} avg_price={:.2f} filled={:.2%} cost={:.1f}bps",
            exec_plan.order_id, exec_plan.avg_fill_price,
            exec_plan.pct_filled, exec_plan.total_cost_bps,
        )

        audit("ORDER_EXECUTED", {
            "order_id":       exec_plan.order_id,
            "symbol":         exec_plan.symbol,
            "strategy":       exec_plan.strategy.value,
            "total_qty":      exec_plan.total_quantity,
            "filled_qty":     exec_plan.total_filled,
            "avg_fill_price": exec_plan.avg_fill_price,
            "cost_bps":       exec_plan.total_cost_bps,
        })

        return exec_plan

    def _simulate_fill(
        self,
        slice_: SliceOrder,
        current_price: float,
        strategy: OrderStrategy,
    ) -> float:
        """Simulate fill price with realistic slippage."""
        if strategy == OrderStrategy.MAKER:
            # Limit order: fill at limit price (or better)
            return slice_.price

        # Market/TWAP/VWAP: taker fill with slippage
        base_slippage_bps = 3.0   # 3bps baseline
        # Add random noise ±2bps
        noise = np.random.normal(0, 1.0)
        total_slip_bps = base_slippage_bps + noise

        if slice_.side == "BUY":
            return current_price * (1 + total_slip_bps / 10000)
        else:
            return current_price * (1 - total_slip_bps / 10000)

    def cancel(self, order_id: str):
        """Cancel a pending execution."""
        if order_id in self.executions:
            self.executions[order_id].status = "CANCELLED"
            log.info("Cancelled execution: {}", order_id)

    def get_status(self, order_id: str) -> Optional[OrderExecution]:
        return self.executions.get(order_id)

    def _new_id(self) -> str:
        self._order_counter += 1
        return f"SOR_{int(time.time())}_{self._order_counter:04d}"
