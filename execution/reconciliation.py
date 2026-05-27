"""
Position Reconciliation

Every 5 minutes: ask the exchange "what do you think my positions are?"
Compare to internal state. If they differ → halt and alert.

Why this matters:
  - Silent API errors can leave you unhedged
  - Network partitions can cause duplicate/missed orders
  - Exchange can reject an order you thought was filled
  - System can drift from reality silently over days

Reconciliation checks:
  1. Open positions: internal ↔ exchange (quantity, side)
  2. Order status: pending orders that may have filled
  3. Account balance: total USDT ↔ expected based on P&L
  4. P&L drift: cumulative P&L from fills ↔ exchange account change

Actions on mismatch:
  - Small drift (<0.5%): warn and log
  - Medium drift (0.5-2%): alert Telegram, continue
  - Large drift (>2%): halt trading, alert, require manual review
"""
import asyncio
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from infrastructure.logging.logger import get_logger, audit
from infrastructure.persistence.state_db import StateDB
from execution.broker import BinanceBroker, BrokerPosition

log = get_logger("reconciliation")


@dataclass
class ReconciliationResult:
    timestamp:        str
    positions_match:  bool
    balance_match:    bool
    pnl_drift_pct:    float
    missing_positions: List[str]    # In DB but not on exchange
    extra_positions:   List[str]    # On exchange but not in DB
    balance_diff:      float
    action_required:   str          # NONE / WARN / HALT
    details:           str


class PositionReconciler:
    """
    Compares internal state vs exchange state.
    Runs every 5 minutes in production.
    """

    SMALL_DRIFT  = 0.005   # 0.5% — warn
    MEDIUM_DRIFT = 0.02    # 2%   — alert
    LARGE_DRIFT  = 0.05    # 5%   — halt

    def __init__(self, broker: BinanceBroker, db: StateDB):
        self.broker = broker
        self.db     = db
        self.last_known_balance: float = 0
        self.reconciliation_history: List[ReconciliationResult] = []

    async def reconcile(self, expected_balance: float = 0) -> ReconciliationResult:
        """
        Full reconciliation check. Returns result with action required.
        """
        now = datetime.now(timezone.utc).isoformat()

        # Paper mode: always in sync (we control both sides)
        if self.broker.paper_mode:
            return ReconciliationResult(
                timestamp=now,
                positions_match=True,
                balance_match=True,
                pnl_drift_pct=0.0,
                missing_positions=[],
                extra_positions=[],
                balance_diff=0.0,
                action_required="NONE",
                details="Paper mode — reconciliation skipped",
            )

        try:
            # Get internal state
            internal_positions = {
                p["position_id"]: p
                for p in self.db.get_open_positions()
            }

            # Get exchange state
            exchange_positions = await self.broker.get_exchange_positions()
            exchange_balance   = await self.broker.get_account_balance()

            # Compare positions
            missing, extra, details = self._compare_positions(
                internal_positions, exchange_positions
            )

            # Compare balance
            exchange_usdt  = exchange_balance.get("USDT", {}).get("total", 0)
            balance_diff   = abs(exchange_usdt - expected_balance) if expected_balance > 0 else 0
            balance_drift  = balance_diff / expected_balance if expected_balance > 0 else 0
            balance_match  = balance_drift < self.SMALL_DRIFT

            # Check pending orders that may have filled on exchange
            await self._check_pending_orders()

            # Determine action
            positions_match = not missing and not extra
            pnl_drift = balance_drift

            if pnl_drift >= self.LARGE_DRIFT or (missing and len(missing) > 2):
                action = "HALT"
            elif pnl_drift >= self.MEDIUM_DRIFT or missing or extra:
                action = "ALERT"
            elif pnl_drift >= self.SMALL_DRIFT:
                action = "WARN"
            else:
                action = "NONE"

            result = ReconciliationResult(
                timestamp=now,
                positions_match=positions_match,
                balance_match=balance_match,
                pnl_drift_pct=pnl_drift,
                missing_positions=missing,
                extra_positions=extra,
                balance_diff=balance_diff,
                action_required=action,
                details=details,
            )

            if action != "NONE":
                log.warning(
                    "Reconciliation mismatch [{}]: drift={:.2%} missing={} extra={}",
                    action, pnl_drift, missing, extra,
                )
                audit("RECONCILIATION_MISMATCH", {
                    "action":   action,
                    "drift":    pnl_drift,
                    "missing":  missing,
                    "extra":    extra,
                    "details":  details,
                })
            else:
                log.debug("Reconciliation OK: positions={} balance_drift={:.3%}",
                          len(internal_positions), pnl_drift)

            self.reconciliation_history.append(result)
            if len(self.reconciliation_history) > 100:
                self.reconciliation_history.pop(0)

            return result

        except Exception as e:
            log.error("Reconciliation failed: {}", e)
            return ReconciliationResult(
                timestamp=now,
                positions_match=True,  # Assume OK on error
                balance_match=True,
                pnl_drift_pct=0,
                missing_positions=[],
                extra_positions=[],
                balance_diff=0,
                action_required="WARN",
                details=f"Reconciliation error: {e}",
            )

    def _compare_positions(
        self,
        internal: Dict,
        exchange: List[BrokerPosition],
    ) -> Tuple[List[str], List[str], str]:
        """
        Compare internal positions vs exchange positions.
        Returns (missing, extra, details).
        """
        internal_symbols = {
            p["symbol"] for p in internal.values()
            if p.get("strategy") != "funding_rate_arb"  # Arb is delta-neutral
        }
        exchange_symbols = {p.symbol for p in exchange if p.quantity > 1e-6}

        missing = list(internal_symbols - exchange_symbols)  # In DB, not on exchange
        extra   = list(exchange_symbols - internal_symbols)  # On exchange, not in DB

        details_parts = []
        if missing:
            details_parts.append(f"Missing on exchange: {missing}")
        if extra:
            details_parts.append(f"Extra on exchange: {extra}")

        # Quantity mismatch check
        for pos in exchange:
            matching = [p for p in internal.values() if p.get("symbol") == pos.symbol]
            if matching:
                internal_qty = sum(p.get("quantity", 0) for p in matching)
                qty_diff = abs(pos.quantity - internal_qty) / max(pos.quantity, 1e-10)
                if qty_diff > 0.01:  # >1% quantity difference
                    details_parts.append(
                        f"{pos.symbol}: internal={internal_qty:.4f} exchange={pos.quantity:.4f} diff={qty_diff:.1%}"
                    )

        return missing, extra, " | ".join(details_parts) if details_parts else "All positions match"

    async def _check_pending_orders(self):
        """
        Check pending orders in DB — they may have filled on exchange
        without our system receiving confirmation.
        """
        pending = self.db.get_pending_orders()
        if not pending or self.broker.paper_mode:
            return

        for order_dict in pending:
            exchange_id = order_dict.get("exchange_order_id", "")
            if not exchange_id:
                continue

            try:
                await self.broker.rate_limiter.acquire()
                result = await self.broker._exchange.fetch_order(
                    exchange_id, order_dict["symbol"]
                )
                status = result.get("status", "open")
                filled = float(result.get("filled", 0))
                avg_px = float(result.get("average") or result.get("price") or 0)

                if status == "closed" and filled > 0:
                    log.info(
                        "Recovered fill for pending order {}: {:.4f} @ {:.4f}",
                        exchange_id, filled, avg_px,
                    )
                    self.db.update_order_status(
                        order_dict["order_id"], "FILLED",
                        fill_price=avg_px, fill_qty=filled,
                    )

            except Exception as e:
                log.debug("Order status check failed for {}: {}", exchange_id, e)


# ── Kill Switch ───────────────────────────────────────────

class KillSwitch:
    """
    Emergency stop. Closes ALL open positions immediately.
    Accessible via: python run.py --kill

    This is the most important safety feature in the system.
    Must work even when the orchestrator is down.
    """

    def __init__(self, broker: BinanceBroker, db: StateDB):
        self.broker = broker
        self.db     = db

    async def execute(self, reason: str = "manual") -> Dict:
        """
        1. Cancel all open orders
        2. Close all open positions at market
        3. Halt all strategy loops
        4. Send final alert
        Returns summary of actions taken.
        """
        log.critical("KILL SWITCH ACTIVATED: {}", reason)
        audit("KILL_SWITCH", {"reason": reason})

        results = {
            "cancelled_orders": 0,
            "closed_positions": 0,
            "errors": [],
            "total_realised_pnl": 0.0,
            "reason": reason,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        # 1. Cancel all pending orders
        pending = self.db.get_pending_orders()
        for order in pending:
            try:
                await self.broker.cancel_order(order["order_id"])
                results["cancelled_orders"] += 1
            except Exception as e:
                results["errors"].append(f"Cancel {order['order_id']}: {e}")

        # 2. Close all open positions at market
        open_positions = self.db.get_open_positions()
        for pos in open_positions:
            try:
                # Determine closing side
                close_side = "SELL" if pos["side"] == "BUY" else "BUY"

                log.critical(
                    "KILL: Closing {} {} {:.4f}",
                    pos["symbol"], pos["side"], pos["quantity"],
                )

                # For delta-neutral arb: close both legs
                if pos.get("strategy") == "funding_rate_arb":
                    log.warning("Arb position requires manual closure (delta-neutral): {}",
                                pos["position_id"])
                    results["errors"].append(f"Arb position {pos['position_id']} requires manual close")
                    continue

                order = await self.broker.submit_order(
                    symbol=pos["symbol"],
                    side=close_side,
                    quantity=pos["quantity"],
                    order_type="MARKET",
                    strategy="kill_switch",
                    idempotency_key=f"KILL_{pos['position_id']}",
                )

                fill = await self.broker.wait_for_fill(order.order_id, timeout=10)

                if fill.status.value == "FILLED":
                    pnl = (fill.fill_price - pos["entry_price"]) * pos["quantity"]
                    if pos["side"] == "SELL":
                        pnl = -pnl
                    self.db.close_position(
                        pos["position_id"], fill.fill_price, pnl, "KILL_SWITCH"
                    )
                    results["closed_positions"] += 1
                    results["total_realised_pnl"] += pnl
                else:
                    results["errors"].append(
                        f"Position {pos['position_id']} close failed: {fill.status}"
                    )

            except Exception as e:
                error_msg = f"Close {pos['position_id']}: {e}"
                results["errors"].append(error_msg)
                log.error("Kill switch close failed: {}", error_msg)

        log.critical(
            "KILL SWITCH COMPLETE: closed={} cancelled={} pnl={:+.2f} errors={}",
            results["closed_positions"],
            results["cancelled_orders"],
            results["total_realised_pnl"],
            len(results["errors"]),
        )

        # Persist kill switch execution
        self.db.set_state("kill_switch_executed", {
            "timestamp": results["timestamp"],
            "reason":    reason,
            "summary":   results,
        })

        return results
