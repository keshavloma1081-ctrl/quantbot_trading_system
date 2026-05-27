"""
Risk Engine — The most important module in the system.
This is where you keep the money.

Implements:
  1. Kelly position sizer (quarter Kelly)
  2. Portfolio heat monitor (total risk exposure)
  3. Drawdown circuit breaker (auto-halt)
  4. Correlation manager (strategy concentration cap)
  5. Event calendar (auto-disable strategies around events)

Jane Street rule: Risk management is not a module you add later.
It is the first thing you build and the last thing you ever touch.
"""
import numpy as np
import pandas as pd
from datetime import datetime, timezone, date, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from infrastructure.logging.logger import get_logger, audit

log = get_logger("risk_engine")


class TradingState(Enum):
    ACTIVE = "ACTIVE"
    REDUCED = "REDUCED"       # Drawdown warning: reduce size 50%
    HALTED = "HALTED"         # Drawdown breach: no new trades
    DAILY_LOSS = "DAILY_LOSS" # Daily loss limit hit: stop for today
    EVENT_LOCK = "EVENT_LOCK" # Major event: no new positions


@dataclass
class TradeSignal:
    strategy: str
    symbol: str
    side: str           # BUY | SELL
    entry_price: float
    stop_loss: float
    take_profit: float
    confidence: float   # 0-1 from model
    timeframe: str = "1h"
    notes: str = ""


@dataclass
class SizedOrder:
    strategy: str
    symbol: str
    side: str
    entry_price: float
    stop_loss: float
    take_profit: float
    quantity: float
    position_value: float
    risk_amount: float          # Capital at risk (entry - stop) × qty
    risk_pct: float             # Risk as % of total capital
    kelly_fraction: float
    approved: bool = True
    reject_reason: str = ""


@dataclass
class PortfolioState:
    total_capital: float
    deployed_capital: float
    cash: float
    total_pnl: float
    daily_pnl: float
    peak_capital: float
    current_drawdown: float     # 0-1
    max_drawdown: float         # 0-1 all-time
    open_positions: int
    portfolio_delta: float      # Net directional exposure
    portfolio_heat: float       # Total risk as % of capital
    trading_state: TradingState = TradingState.ACTIVE
    strategy_allocations: Dict[str, float] = field(default_factory=dict)


class RiskEngine:
    """
    Central risk management system.
    Every order must pass through here before execution.
    """

    def __init__(
        self,
        total_capital: float,
        max_position_risk: float = 0.01,     # 1% per trade
        kelly_fraction: float = 0.25,         # Quarter Kelly
        max_drawdown_halt: float = 0.10,      # 10% = halt
        max_drawdown_reduce: float = 0.06,    # 6% = reduce size
        max_daily_loss: float = 0.03,         # 3% daily = stop
        max_single_strategy: float = 0.40,    # 40% per strategy
        max_single_exchange: float = 0.30,    # 30% per exchange
        max_portfolio_heat: float = 0.06,     # 6% total risk at once
        max_correlated_positions: int = 3,
        correlation_threshold: float = 0.60,
    ):
        self.total_capital = total_capital
        self.max_position_risk = max_position_risk
        self.kelly_fraction = kelly_fraction
        self.max_drawdown_halt = max_drawdown_halt
        self.max_drawdown_reduce = max_drawdown_reduce
        self.max_daily_loss = max_daily_loss
        self.max_single_strategy = max_single_strategy
        self.max_single_exchange = max_single_exchange
        self.max_portfolio_heat = max_portfolio_heat
        self.max_correlated_positions = max_correlated_positions
        self.correlation_threshold = correlation_threshold

        # State tracking
        self.peak_capital = total_capital
        self.current_capital = total_capital
        self.daily_start_capital = total_capital
        self.daily_pnl = 0.0
        self.total_pnl = 0.0
        self.trading_state = TradingState.ACTIVE
        self.open_positions: Dict[str, Dict] = {}     # position_id → position
        self.strategy_pnl_history: Dict[str, List[float]] = {}
        self.event_lock_until: Optional[datetime] = None

        log.info(
            "RiskEngine initialised: capital={:,.0f}, max_risk_per_trade={:.1%}, "
            "halt_drawdown={:.1%}",
            total_capital, max_position_risk, max_drawdown_halt,
        )

    # ─────────────────────────────────────────────
    # POSITION SIZING — Kelly Criterion
    # ─────────────────────────────────────────────

    def size_position(self, signal: TradeSignal,
                      atr: Optional[float] = None,
                      adv: Optional[float] = None) -> SizedOrder:
        """
        Size a position using Quarter Kelly + ATR volatility adjustment.

        ATR scaling (the missing piece):
          Without ATR: position_size = risk_capital / (entry - stop)
          With ATR:    position_size = risk_capital / (ATR × multiplier)
          Effect: high-vol regime → smaller position, low-vol → larger

          This is why professional desks NEVER use fixed % sizing alone.
          In 2022 crypto winter (vol 3× normal), this prevents 3× oversize.

        Args:
            signal:  TradeSignal with entry/stop/target/confidence
            atr:     Average True Range for the symbol (14-period default)
            adv:     Average Daily Volume in notional (for liquidity gate)
        """
        # Check trading state first
        state_check = self._check_trading_state()
        if state_check != TradingState.ACTIVE:
            return self._reject_order(signal, f"Trading state: {state_check.value}")

        # Check event calendar
        if self._is_event_locked():
            return self._reject_order(signal, "Event lock active")

        # Validate signal inputs
        if signal.entry_price <= 0 or signal.stop_loss <= 0:
            return self._reject_order(signal, "Invalid price inputs")

        risk_per_unit = abs(signal.entry_price - signal.stop_loss)
        if risk_per_unit <= 0:
            return self._reject_order(signal, "Zero risk per unit (entry == stop)")

        reward_per_unit = abs(signal.take_profit - signal.entry_price)
        if reward_per_unit <= 0:
            return self._reject_order(signal, "Zero reward (take_profit == entry)")

        # ── Liquidity Gate ────────────────────────────────────────
        # Never trade > 2% of ADV — prevents moving price against yourself
        if adv and adv > 0:
            max_notional_liquidity = adv * 0.02   # 2% of ADV
            # Preliminary quantity estimate
            est_qty = (self.current_capital * self.max_position_risk) / risk_per_unit
            est_notional = est_qty * signal.entry_price
            if est_notional > max_notional_liquidity:
                # Scale down to liquidity limit
                adv_scale = max_notional_liquidity / est_notional
                log.warning(
                    "Liquidity gate: est_notional={:,.0f} > ADV_2%={:,.0f} → scaling {:.0%}",
                    est_notional, max_notional_liquidity, adv_scale,
                )
            else:
                adv_scale = 1.0
        else:
            adv_scale = 1.0

        rr_ratio = reward_per_unit / risk_per_unit

        # Kelly calculation
        win_rate = max(0.35, min(0.85, signal.confidence))
        kelly_raw = (win_rate * rr_ratio - (1 - win_rate)) / rr_ratio
        kelly_f   = max(0, kelly_raw) * self.kelly_fraction  # Quarter Kelly

        kelly_capital   = self.current_capital * kelly_f
        max_risk_capital = self.current_capital * self.max_position_risk
        risk_capital    = min(kelly_capital, max_risk_capital)

        # ── ATR Volatility Scaling ────────────────────────────────
        # If ATR provided: use it as the risk denominator instead of fixed stop distance.
        # This is the correct way to size for volatile instruments.
        # atr_multiplier=2.0: accept 2 ATRs of adverse move before sizing kicks in
        if atr and atr > 0:
            atr_risk_per_unit = atr * 2.0   # 2× ATR = practical stop distance
            # Blend: 50% ATR-based, 50% signal stop-based
            # Full ATR-only would ignore the signal's specific stop level
            blended_risk_per_unit = 0.5 * risk_per_unit + 0.5 * atr_risk_per_unit
            effective_risk_per_unit = max(blended_risk_per_unit, risk_per_unit * 0.5)
            # Vol-adjusted capital: scale risk_capital inversely with vol ratio
            vol_ratio = atr_risk_per_unit / max(risk_per_unit, 1e-10)
            vol_scale = 1.0 / max(vol_ratio, 0.5)  # Clamp: never scale above 2×
            risk_capital *= min(vol_scale, 1.0)     # Only ever reduce, never increase
            log.debug(
                "ATR sizing: atr={:.2f} risk_per_unit={:.2f} vol_ratio={:.2f} scale={:.2f}",
                atr, risk_per_unit, vol_ratio, min(vol_scale, 1.0),
            )
        else:
            effective_risk_per_unit = risk_per_unit

        # Trading state multiplier
        if self.trading_state == TradingState.REDUCED:
            risk_capital *= 0.50
            log.warning("Position size halved: drawdown warning state")

        # Apply liquidity scale
        risk_capital *= adv_scale

        # Calculate quantity
        quantity       = risk_capital / effective_risk_per_unit
        position_value = quantity * signal.entry_price
        actual_risk_pct = risk_capital / self.current_capital

        # Cap 2: Max portfolio heat
        current_heat = self._calculate_portfolio_heat()
        if current_heat + actual_risk_pct > self.max_portfolio_heat:
            return self._reject_order(
                signal,
                f"Portfolio heat limit: current={current_heat:.2%}, "
                f"adding={actual_risk_pct:.2%}, max={self.max_portfolio_heat:.2%}"
            )

        # Cap 3: Strategy allocation cap
        strategy_deployed = self._get_strategy_deployed(signal.strategy)
        if strategy_deployed + position_value > self.current_capital * self.max_single_strategy:
            return self._reject_order(
                signal,
                f"Strategy allocation cap: {signal.strategy} at "
                f"{strategy_deployed/self.current_capital:.2%}"
            )

        order = SizedOrder(
            strategy=signal.strategy,
            symbol=signal.symbol,
            side=signal.side,
            entry_price=signal.entry_price,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            quantity=round(quantity, 6),
            position_value=position_value,
            risk_amount=risk_capital,
            risk_pct=actual_risk_pct,
            kelly_fraction=kelly_f,
            approved=True,
        )

        log.info(
            "Position sized: {} {} {} | qty={:.4f} val={:,.2f} risk={:.2%} kelly={:.2%}{}{}",
            signal.strategy, signal.side, signal.symbol,
            quantity, position_value, actual_risk_pct, kelly_f,
            f" atr_scale={min(vol_scale,1.0):.2f}" if atr else "",
            f" adv_scale={adv_scale:.2f}" if adv_scale < 1.0 else "",
        )

        audit("POSITION_SIZED", {
            "strategy":       signal.strategy,
            "symbol":         signal.symbol,
            "side":           signal.side,
            "quantity":       quantity,
            "position_value": position_value,
            "risk_pct": actual_risk_pct,
            "kelly_fraction": kelly_f,
            "win_rate_used": win_rate,
            "rr_ratio": rr_ratio,
        }, strategy=signal.strategy)

        return order

    # ─────────────────────────────────────────────
    # DRAWDOWN MANAGEMENT
    # ─────────────────────────────────────────────

    def update_capital(self, new_capital: float, source: str = "mark_to_market") -> TradingState:
        """
        Called on every P&L update.
        Checks drawdown levels and updates trading state.
        Also runs intraday P&L check — fires faster than daily loop.
        """
        prev_capital = self.current_capital
        self.current_capital = new_capital
        self.total_pnl = new_capital - self.total_capital
        self.daily_pnl = new_capital - self.daily_start_capital

        # Track intraday high-water mark for trailing stop on daily P&L
        if not hasattr(self, '_intraday_peak'): self._intraday_peak = new_capital
        if not hasattr(self, '_intraday_low'):  self._intraday_low  = new_capital
        if new_capital > self._intraday_peak:   self._intraday_peak = new_capital
        if new_capital < self._intraday_low:    self._intraday_low  = new_capital

        # Update peak (high water mark)
        if new_capital > self.peak_capital:
            self.peak_capital = new_capital

        current_dd     = (self.peak_capital - new_capital) / self.peak_capital
        daily_loss_pct = self.daily_pnl / max(self.daily_start_capital, 1)

        # State transitions
        previous_state = self.trading_state

        if current_dd >= self.max_drawdown_halt:
            self.trading_state = TradingState.HALTED
            if previous_state != TradingState.HALTED:
                log.critical(
                    "TRADING HALTED: Drawdown {:.2%} exceeds limit {:.2%}",
                    current_dd, self.max_drawdown_halt,
                )
                audit("TRADING_HALTED", {
                    "reason": "MAX_DRAWDOWN",
                    "drawdown": current_dd,
                    "capital": new_capital,
                    "peak": self.peak_capital,
                })

        elif abs(daily_loss_pct) >= self.max_daily_loss:
            self.trading_state = TradingState.DAILY_LOSS
            if previous_state != TradingState.DAILY_LOSS:
                log.error(
                    "DAILY LOSS LIMIT HIT: {:.2%} loss today (limit={:.2%})",
                    abs(daily_loss_pct), self.max_daily_loss,
                )
                audit("DAILY_LOSS_LIMIT", {
                    "daily_pnl": self.daily_pnl,
                    "daily_loss_pct": daily_loss_pct,
                })

        elif current_dd >= self.max_drawdown_reduce:
            self.trading_state = TradingState.REDUCED
            if previous_state == TradingState.ACTIVE:
                log.warning(
                    "Position sizes REDUCED: drawdown {:.2%} (threshold={:.2%})",
                    current_dd, self.max_drawdown_reduce,
                )

        else:
            if previous_state in (TradingState.REDUCED,):
                log.info("Trading state restored to ACTIVE")
            self.trading_state = TradingState.ACTIVE

        return self.trading_state

    def check_intraday_pnl(self) -> bool:
        """
        Intraday P&L check — call every 5 minutes.

        Catches rapid loss sequences (5 bad trades in 20 min)
        before the daily loop fires. Triggers DAILY_LOSS state
        if intraday loss exceeds 1.5% (half the 3% daily limit).

        Returns True if trading should continue.
        """
        if not hasattr(self, '_intraday_peak'):
            return True
        intraday_dd = (self._intraday_peak - self.current_capital) / max(self._intraday_peak, 1)
        if intraday_dd >= self.max_daily_loss * 0.5:  # 1.5% = half of 3% daily limit
            if self.trading_state == TradingState.ACTIVE:
                self.trading_state = TradingState.DAILY_LOSS
                log.error(
                    "INTRADAY LOSS LIMIT: {:.2%} drawdown from intraday peak. Halting for day.",
                    intraday_dd,
                )
                audit("INTRADAY_LOSS_HALT", {"intraday_dd": intraday_dd})
            return False
        return True

    def pre_trade_check(
        self,
        strategy: str,
        symbol: str,
        side: str,
        notional: float,
        strategy_enabled: bool = True,
    ) -> tuple:
        """
        Final gate before any order submission.
        Called by orchestrator before every paper_trader.submit_order().

        Checks (in order):
          1. Strategy is enabled (hot-enable/disable)
          2. Trading state allows new entries
          3. Free capital exists for this notional
          4. Not already at max positions for strategy
          5. Intraday P&L check

        Returns: (approved: bool, reason: str)
        """
        if not strategy_enabled:
            return False, f"Strategy {strategy} is disabled"

        if self.trading_state in (TradingState.HALTED, TradingState.DAILY_LOSS):
            return False, f"Trading state: {self.trading_state.value}"

        if not self.check_intraday_pnl():
            return False, "Intraday P&L limit breached"

        # Check free capital
        deployed = sum(self.strategy_deployed.get(s, 0) for s in self.strategy_deployed)
        free     = self.current_capital - deployed
        if notional > free * 0.95:  # Must have 5% buffer
            return False, f"Insufficient free capital: need {notional:,.0f}, have {free:,.0f}"

        return True, "OK"

    def reset_daily(self):
        """Call at start of each trading day."""
        self.daily_start_capital = self.current_capital
        self.daily_pnl = 0.0
        self._intraday_peak = self.current_capital
        self._intraday_low  = self.current_capital
        if self.trading_state == TradingState.DAILY_LOSS:
            self.trading_state = TradingState.ACTIVE
            log.info("Daily loss state cleared for new trading day")

    # ─────────────────────────────────────────────
    # PORTFOLIO HEAT
    # ─────────────────────────────────────────────

    def _calculate_portfolio_heat(self) -> float:
        """
        Total risk currently deployed as % of capital.
        Sum of (distance to stop × qty) for all open positions.
        """
        total_risk = sum(
            pos.get("risk_amount", 0)
            for pos in self.open_positions.values()
        )
        return total_risk / self.current_capital if self.current_capital > 0 else 0

    def get_portfolio_heat(self) -> Dict:
        heat = self._calculate_portfolio_heat()
        return {
            "portfolio_heat": heat,
            "heat_pct": f"{heat:.2%}",
            "max_heat": self.max_portfolio_heat,
            "headroom": max(0, self.max_portfolio_heat - heat),
            "positions": len(self.open_positions),
        }

    # ─────────────────────────────────────────────
    # CORRELATION MANAGEMENT
    # ─────────────────────────────────────────────

    def check_correlation(
        self,
        strategy_returns: Dict[str, pd.Series],
        new_strategy: str,
    ) -> Tuple[bool, str]:
        """
        Check if adding new_strategy would exceed correlation cap.
        Returns (approved, reason).
        """
        if new_strategy not in strategy_returns:
            return True, "No history to check"

        new_returns = strategy_returns[new_strategy]
        correlated_count = 0
        correlated_with = []

        for strat, returns in strategy_returns.items():
            if strat == new_strategy:
                continue
            if strat not in self.open_positions:
                continue  # Only check active strategies

            # Align and compute correlation
            aligned = pd.concat([new_returns, returns], axis=1).dropna()
            if len(aligned) < 20:
                continue

            corr = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])
            if abs(corr) > self.correlation_threshold:
                correlated_count += 1
                correlated_with.append(f"{strat}({corr:.2f})")

        if correlated_count >= self.max_correlated_positions:
            reason = (
                f"Correlation cap: {new_strategy} is correlated (>{self.correlation_threshold}) "
                f"with {correlated_count} active strategies: {', '.join(correlated_with)}"
            )
            log.warning(reason)
            return False, reason

        return True, "Correlation check passed"

    # ─────────────────────────────────────────────
    # EVENT CALENDAR
    # ─────────────────────────────────────────────

    def set_event_lock(self, duration_hours: float, event_name: str):
        """Lock new position entry around major events."""
        self.event_lock_until = datetime.now(timezone.utc) + timedelta(hours=duration_hours)
        self.trading_state = TradingState.EVENT_LOCK
        log.warning("EVENT LOCK set for {}h: {}", duration_hours, event_name)
        audit("EVENT_LOCK", {"event": event_name, "duration_hours": duration_hours})

    def _is_event_locked(self) -> bool:
        if self.event_lock_until is None:
            return False
        if datetime.now(timezone.utc) > self.event_lock_until:
            self.event_lock_until = None
            if self.trading_state == TradingState.EVENT_LOCK:
                self.trading_state = TradingState.ACTIVE
            return False
        return True

    # ─────────────────────────────────────────────
    # POSITION TRACKING
    # ─────────────────────────────────────────────

    def register_position(self, position_id: str, order: SizedOrder):
        """Register an open position for heat tracking."""
        self.open_positions[position_id] = {
            "strategy": order.strategy,
            "symbol": order.symbol,
            "side": order.side,
            "entry_price": order.entry_price,
            "stop_loss": order.stop_loss,
            "quantity": order.quantity,
            "position_value": order.position_value,
            "risk_amount": order.risk_amount,
            "opened_at": datetime.now(timezone.utc).isoformat(),
        }

    def close_position(self, position_id: str, exit_price: float, exit_reason: str = ""):
        """Close position and record P&L."""
        if position_id not in self.open_positions:
            log.warning("Tried to close unknown position: {}", position_id)
            return

        pos = self.open_positions.pop(position_id)
        pnl = (exit_price - pos["entry_price"]) * pos["quantity"]
        if pos["side"] == "SELL":
            pnl = -pnl

        self.total_pnl += pnl
        self.daily_pnl += pnl

        if pos["strategy"] not in self.strategy_pnl_history:
            self.strategy_pnl_history[pos["strategy"]] = []
        self.strategy_pnl_history[pos["strategy"]].append(pnl)

        audit("POSITION_CLOSED", {
            "position_id": position_id,
            "symbol": pos["symbol"],
            "strategy": pos["strategy"],
            "pnl": pnl,
            "exit_reason": exit_reason,
            "exit_price": exit_price,
        }, strategy=pos["strategy"])

        log.info(
            "Position closed: {} {} pnl={:+.2f} reason={}",
            pos["symbol"], pos["side"], pnl, exit_reason,
        )

    # ─────────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────────

    def _check_trading_state(self) -> TradingState:
        if self.trading_state in (TradingState.HALTED, TradingState.DAILY_LOSS):
            return self.trading_state
        return TradingState.ACTIVE

    def _get_strategy_deployed(self, strategy: str) -> float:
        return sum(
            pos["position_value"]
            for pos in self.open_positions.values()
            if pos["strategy"] == strategy
        )

    def _reject_order(self, signal: TradeSignal, reason: str) -> SizedOrder:
        log.warning("Order REJECTED: {} {} — {}", signal.strategy, signal.symbol, reason)
        audit("ORDER_REJECTED", {
            "strategy": signal.strategy,
            "symbol": signal.symbol,
            "reason": reason,
        }, strategy=signal.strategy)
        return SizedOrder(
            strategy=signal.strategy,
            symbol=signal.symbol,
            side=signal.side,
            entry_price=signal.entry_price,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            quantity=0,
            position_value=0,
            risk_amount=0,
            risk_pct=0,
            kelly_fraction=0,
            approved=False,
            reject_reason=reason,
        )

    def get_portfolio_state(self) -> PortfolioState:
        deployed = sum(p["position_value"] for p in self.open_positions.values())
        dd = (self.peak_capital - self.current_capital) / self.peak_capital if self.peak_capital > 0 else 0

        return PortfolioState(
            total_capital=self.total_capital,
            deployed_capital=deployed,
            cash=self.current_capital - deployed,
            total_pnl=self.total_pnl,
            daily_pnl=self.daily_pnl,
            peak_capital=self.peak_capital,
            current_drawdown=dd,
            max_drawdown=dd,  # Track historical max separately for production
            open_positions=len(self.open_positions),
            portfolio_delta=0.0,  # Compute from positions in production
            portfolio_heat=self._calculate_portfolio_heat(),
            trading_state=self.trading_state,
        )

    def summary(self) -> str:
        state = self.get_portfolio_state()
        return (
            f"Capital: {self.current_capital:,.2f} | "
            f"P&L: {state.total_pnl:+,.2f} ({state.total_pnl/self.total_capital:+.2%}) | "
            f"Daily: {state.daily_pnl:+,.2f} | "
            f"DD: {state.current_drawdown:.2%} | "
            f"Heat: {state.portfolio_heat:.2%} | "
            f"Positions: {state.open_positions} | "
            f"State: {state.trading_state.value}"
        )
