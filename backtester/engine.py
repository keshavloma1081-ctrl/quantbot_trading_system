"""
Backtesting Engine with Walk-Forward Validation.

The #1 rule of backtesting:
  A backtest without transaction costs, slippage, and walk-forward
  validation is NOT a backtest. It is a lie you tell yourself.

Features:
  - Event-driven engine (processes bar by bar, no look-ahead)
  - Realistic transaction costs (spread + commission + slippage)
  - Walk-forward validation (rolling train/test windows)
  - Full performance metrics (Sharpe, Calmar, Sortino, max DD)
  - Overfitting detection (OOS vs IS Sharpe ratio)
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
from infrastructure.logging.logger import get_logger

log = get_logger("backtester")


class OrderType(Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"


@dataclass
class BacktestOrder:
    timestamp: pd.Timestamp
    symbol: str
    side: str           # BUY | SELL
    order_type: OrderType
    quantity: float
    price: float        # Limit/stop price (ignored for MARKET)
    strategy: str = ""
    filled: bool = False
    fill_price: float = 0.0
    fill_time: Optional[pd.Timestamp] = None


@dataclass
class BacktestPosition:
    symbol: str
    side: str
    quantity: float
    entry_price: float
    entry_time: pd.Timestamp
    stop_loss: float = 0.0
    take_profit: float = 0.0
    strategy: str = ""


@dataclass
class BacktestTrade:
    symbol: str
    strategy: str
    side: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    quantity: float
    gross_pnl: float
    commission: float
    slippage: float
    net_pnl: float
    hold_bars: int
    exit_reason: str = ""

    @property
    def return_pct(self) -> float:
        cost = self.entry_price * self.quantity
        return self.net_pnl / cost if cost > 0 else 0


@dataclass
class PerformanceMetrics:
    """Complete performance report. Target: Sharpe > 1.5, MaxDD < 15%"""
    strategy: str
    period: str
    total_return: float
    annual_return: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    max_drawdown_duration_days: int
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    expectancy: float           # Expected P&L per trade
    total_trades: int
    avg_hold_bars: int
    best_trade: float
    worst_trade: float
    trading_days: int
    annualised_vol: float


class BacktestEngine:
    """
    Event-driven backtesting engine.
    Processes data bar-by-bar to prevent look-ahead bias.
    """

    def __init__(
        self,
        initial_capital: float = 100_000,
        commission: float = 0.001,          # 0.1% per side
        slippage_bps: float = 5,            # 5 bps slippage
        margin_requirement: float = 1.0,    # 1 = no leverage
    ):
        self.initial_capital = initial_capital
        self.commission = commission
        self.slippage_bps = slippage_bps / 10000
        self.margin_requirement = margin_requirement

        # State
        self.capital = initial_capital
        self.positions: Dict[str, BacktestPosition] = {}
        self.pending_orders: List[BacktestOrder] = []
        self.trades: List[BacktestTrade] = []
        self.equity_curve: List[Tuple[pd.Timestamp, float]] = []

    def reset(self):
        self.capital = self.initial_capital
        self.positions = {}
        self.pending_orders = []
        self.trades = []
        self.equity_curve = []

    # ─────────────────────────────────────────────
    # MAIN RUN METHOD
    # ─────────────────────────────────────────────

    def run(
        self,
        data: Dict[str, pd.DataFrame],     # symbol → OHLCV DataFrame
        strategy_fn: Callable,              # fn(bar_data, positions, capital) → List[BacktestOrder]
        strategy_name: str = "strategy",
    ) -> PerformanceMetrics:
        """
        Run backtest bar by bar.
        strategy_fn is called on each bar with current market data and state.
        It returns a list of orders to execute.
        """
        self.reset()
        log.info("Starting backtest: {} | capital={:,.0f}", strategy_name, self.initial_capital)

        # Align all symbols to common timestamp index
        primary_symbol = list(data.keys())[0]
        timestamps = data[primary_symbol]["timestamp"].values

        for i, ts in enumerate(timestamps):
            if i < 20:  # Warmup period for indicators
                continue

            # Build bar snapshot (no future data)
            bar_data = {}
            for symbol, df in data.items():
                subset = df.iloc[:i+1].tail(200)  # Last 200 bars, no look-ahead
                if not subset.empty:
                    bar_data[symbol] = subset

            # Process pending orders against current bar
            current_bar = data[primary_symbol].iloc[i]
            self._process_pending_orders(current_bar, ts)

            # Update positions with stop/target checks
            self._check_stops_and_targets(current_bar, ts)

            # Call strategy function for new signals
            try:
                new_orders = strategy_fn(
                    bar_data=bar_data,
                    positions=self.positions,
                    capital=self.capital,
                    timestamp=ts,
                )
                if new_orders:
                    self.pending_orders.extend(new_orders)
            except Exception as e:
                log.error("Strategy error at {}: {}", ts, e)

            # Record equity
            portfolio_value = self._mark_to_market(current_bar)
            self.equity_curve.append((ts, portfolio_value))

        # Close all open positions at end
        if data:
            last_bar = data[primary_symbol].iloc[-1]
            self._close_all_positions(last_bar, pd.Timestamp(timestamps[-1]))

        metrics = self._calculate_metrics(strategy_name)
        self._log_summary(metrics)
        return metrics

    # ─────────────────────────────────────────────
    # ORDER PROCESSING
    # ─────────────────────────────────────────────

    def _process_pending_orders(self, bar: pd.Series, ts: pd.Timestamp):
        filled = []
        for order in self.pending_orders:
            fill_price = self._simulate_fill(order, bar)
            if fill_price is not None:
                self._execute_fill(order, fill_price, ts)
                filled.append(order)

        for o in filled:
            self.pending_orders.remove(o)

    def _simulate_fill(self, order: BacktestOrder, bar: pd.Series) -> Optional[float]:
        """Simulate realistic fill with slippage."""
        if order.order_type == OrderType.MARKET:
            # Market orders fill at open of next bar + slippage
            raw_price = bar["open"]
            if order.side == "BUY":
                return raw_price * (1 + self.slippage_bps)
            else:
                return raw_price * (1 - self.slippage_bps)

        elif order.order_type == OrderType.LIMIT:
            if order.side == "BUY" and bar["low"] <= order.price:
                return min(order.price, bar["open"])
            elif order.side == "SELL" and bar["high"] >= order.price:
                return max(order.price, bar["open"])

        elif order.order_type == OrderType.STOP:
            if order.side == "BUY" and bar["high"] >= order.price:
                return order.price * (1 + self.slippage_bps)
            elif order.side == "SELL" and bar["low"] <= order.price:
                return order.price * (1 - self.slippage_bps)

        return None

    def _execute_fill(self, order: BacktestOrder, fill_price: float, ts: pd.Timestamp):
        commission_cost = order.quantity * fill_price * self.commission
        slippage_cost = order.quantity * fill_price * self.slippage_bps

        pos_key = f"{order.symbol}_{order.strategy}"

        if order.side == "BUY":
            cost = order.quantity * fill_price + commission_cost
            if cost > self.capital:
                log.debug("Insufficient capital for fill: need {:.2f}, have {:.2f}", cost, self.capital)
                return

            self.capital -= cost
            self.positions[pos_key] = BacktestPosition(
                symbol=order.symbol,
                side="BUY",
                quantity=order.quantity,
                entry_price=fill_price,
                entry_time=ts,
                strategy=order.strategy,
            )

        elif order.side == "SELL":
            if pos_key not in self.positions:
                return  # No position to close

            pos = self.positions.pop(pos_key)
            proceeds = pos.quantity * fill_price - commission_cost
            self.capital += proceeds

            gross_pnl = (fill_price - pos.entry_price) * pos.quantity
            net_pnl = gross_pnl - (commission_cost * 2) - (slippage_cost * 2)

            delta = pd.Timedelta(ts - pos.entry_time)
            hold_bars = max(1, int(delta.total_seconds() / 3600))

            self.trades.append(BacktestTrade(
                symbol=order.symbol,
                strategy=order.strategy,
                side="LONG",
                entry_time=pos.entry_time,
                exit_time=ts,
                entry_price=pos.entry_price,
                exit_price=fill_price,
                quantity=pos.quantity,
                gross_pnl=gross_pnl,
                commission=commission_cost * 2,
                slippage=slippage_cost * 2,
                net_pnl=net_pnl,
                hold_bars=hold_bars,
            ))

    def _check_stops_and_targets(self, bar: pd.Series, ts: pd.Timestamp):
        """Check stop losses and take profits for open positions."""
        to_close = []
        for pos_key, pos in self.positions.items():
            if pos.stop_loss > 0 and bar["low"] <= pos.stop_loss:
                to_close.append((pos_key, pos.stop_loss, "STOP_LOSS"))
            elif pos.take_profit > 0 and bar["high"] >= pos.take_profit:
                to_close.append((pos_key, pos.take_profit, "TAKE_PROFIT"))

        for pos_key, exit_price, reason in to_close:
            pos = self.positions.pop(pos_key)
            commission_cost = pos.quantity * exit_price * self.commission
            gross_pnl = (exit_price - pos.entry_price) * pos.quantity
            net_pnl = gross_pnl - commission_cost * 2

            self.capital += pos.quantity * exit_price - commission_cost
            self.trades.append(BacktestTrade(
                symbol=pos.symbol,
                strategy=pos.strategy,
                side="LONG",
                entry_time=pos.entry_time,
                exit_time=ts,
                entry_price=pos.entry_price,
                exit_price=exit_price,
                quantity=pos.quantity,
                gross_pnl=gross_pnl,
                commission=commission_cost * 2,
                slippage=0,
                net_pnl=net_pnl,
                hold_bars=1,
                exit_reason=reason,
            ))

    def _mark_to_market(self, bar: pd.Series) -> float:
        """Calculate total portfolio value at current prices."""
        position_value = sum(
            pos.quantity * bar.get("close", pos.entry_price)
            for pos in self.positions.values()
        )
        return self.capital + position_value

    def _close_all_positions(self, last_bar: pd.Series, ts: pd.Timestamp):
        for pos_key in list(self.positions.keys()):
            pos = self.positions[pos_key]
            close_price = last_bar["close"]
            order = BacktestOrder(
                timestamp=ts, symbol=pos.symbol,
                side="SELL", order_type=OrderType.MARKET,
                quantity=pos.quantity, price=close_price,
                strategy=pos.strategy,
            )
            self._execute_fill(order, close_price, ts)

    # ─────────────────────────────────────────────
    # PERFORMANCE METRICS
    # ─────────────────────────────────────────────

    def _calculate_metrics(self, strategy_name: str) -> PerformanceMetrics:
        if not self.equity_curve:
            return self._empty_metrics(strategy_name)

        equity = pd.Series(
            [v for _, v in self.equity_curve],
            index=[t for t, _ in self.equity_curve],
        )

        returns = equity.pct_change().dropna()
        trading_days = len(returns)
        annualisation = np.sqrt(252)  # Daily data

        # Returns
        total_return = (equity.iloc[-1] / self.initial_capital) - 1
        annual_return = (1 + total_return) ** (252 / max(trading_days, 1)) - 1

        # Drawdown
        rolling_max = equity.cummax()
        drawdown = (equity - rolling_max) / rolling_max
        max_dd = abs(drawdown.min())

        # Drawdown duration
        in_dd = drawdown < -0.001
        if in_dd.any():
            dd_start = None
            max_dd_dur = 0
            cur_dur = 0
            for is_dd in in_dd:
                if is_dd:
                    cur_dur += 1
                    max_dd_dur = max(max_dd_dur, cur_dur)
                else:
                    cur_dur = 0
            max_dd_duration_days = max_dd_dur
        else:
            max_dd_duration_days = 0

        # Sharpe
        vol = returns.std() * annualisation
        rf_daily = 0.065 / 252  # 6.5% risk-free (India)
        excess_returns = returns - rf_daily
        sharpe = (excess_returns.mean() * 252) / (returns.std() * annualisation + 1e-10)

        # Sortino (downside deviation only)
        downside_returns = returns[returns < 0]
        downside_vol = downside_returns.std() * annualisation if len(downside_returns) > 0 else 1e-10
        sortino = (annual_return - 0.065) / downside_vol

        # Calmar
        calmar = annual_return / max(max_dd, 0.001)

        # Trade statistics
        if self.trades:
            pnls = [t.net_pnl for t in self.trades]
            wins = [p for p in pnls if p > 0]
            losses = [p for p in pnls if p <= 0]
            win_rate = len(wins) / len(pnls)
            avg_win = np.mean(wins) if wins else 0
            avg_loss = np.mean(losses) if losses else 0
            profit_factor = abs(sum(wins) / sum(losses)) if losses and sum(losses) != 0 else float("inf")
            expectancy = np.mean(pnls)
            avg_hold = np.mean([t.hold_bars for t in self.trades])
        else:
            win_rate = avg_win = avg_loss = profit_factor = expectancy = avg_hold = 0

        return PerformanceMetrics(
            strategy=strategy_name,
            period=f"{self.equity_curve[0][0]} → {self.equity_curve[-1][0]}",
            total_return=total_return,
            annual_return=annual_return,
            sharpe_ratio=round(sharpe, 3),
            sortino_ratio=round(sortino, 3),
            calmar_ratio=round(calmar, 3),
            max_drawdown=max_dd,
            max_drawdown_duration_days=max_dd_duration_days,
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            profit_factor=profit_factor,
            expectancy=expectancy,
            total_trades=len(self.trades),
            avg_hold_bars=int(avg_hold),
            best_trade=max([t.net_pnl for t in self.trades]) if self.trades else 0,
            worst_trade=min([t.net_pnl for t in self.trades]) if self.trades else 0,
            trading_days=trading_days,
            annualised_vol=vol,
        )

    def _empty_metrics(self, name: str) -> PerformanceMetrics:
        return PerformanceMetrics(
            strategy=name, period="N/A", total_return=0, annual_return=0,
            sharpe_ratio=0, sortino_ratio=0, calmar_ratio=0, max_drawdown=0,
            max_drawdown_duration_days=0, win_rate=0, avg_win=0, avg_loss=0,
            profit_factor=0, expectancy=0, total_trades=0, avg_hold_bars=0,
            best_trade=0, worst_trade=0, trading_days=0, annualised_vol=0,
        )

    def _log_summary(self, m: PerformanceMetrics):
        log.info("=" * 60)
        log.info("BACKTEST RESULTS: {}", m.strategy)
        log.info("Period: {}", m.period)
        log.info("Total Return: {:.2%}  |  Annual: {:.2%}", m.total_return, m.annual_return)
        log.info("Sharpe: {:.2f}  |  Sortino: {:.2f}  |  Calmar: {:.2f}",
                 m.sharpe_ratio, m.sortino_ratio, m.calmar_ratio)
        log.info("Max Drawdown: {:.2%}  |  DD Duration: {}d",
                 m.max_drawdown, m.max_drawdown_duration_days)
        log.info("Win Rate: {:.2%}  |  PF: {:.2f}  |  Expectancy: {:.2f}",
                 m.win_rate, m.profit_factor, m.expectancy)
        log.info("Trades: {}  |  Avg Hold: {} bars", m.total_trades, m.avg_hold_bars)
        log.info("=" * 60)

        # Overfitting warning
        if m.sharpe_ratio > 3.0:
            log.warning("Sharpe > 3.0 in backtest is a red flag for overfitting. "
                        "Validate with walk-forward before trusting this.")


# ─────────────────────────────────────────────
# WALK-FORWARD VALIDATOR
# ─────────────────────────────────────────────

class WalkForwardValidator:
    """
    Walk-forward validation — the correct way to validate a strategy.

    Rolls a training window forward, tests on the next unseen period,
    and aggregates out-of-sample performance across all windows.

    Rule: If OOS Sharpe < 60% of IS Sharpe → overfitted. Kill it.
    """

    def __init__(
        self,
        train_days: int = 252,
        test_days: int = 63,
        step_days: int = 21,
    ):
        self.train_days = train_days
        self.test_days = test_days
        self.step_days = step_days

    def validate(
        self,
        data: Dict[str, pd.DataFrame],
        strategy_factory: Callable,     # fn(train_data) → strategy_fn
        engine_kwargs: Dict = None,
    ) -> Dict:
        """
        Run walk-forward validation.

        strategy_factory receives training data and returns a fitted strategy_fn.
        This simulates realistic strategy fitting on past data, then testing on future.
        """
        engine_kwargs = engine_kwargs or {}
        primary = list(data.keys())[0]
        df = data[primary].copy()
        n = len(df)

        is_metrics = []
        oos_metrics = []
        windows = []

        i = 0
        while True:
            train_end = i + self.train_days
            test_end = train_end + self.test_days

            if test_end > n:
                break

            # Training window
            train_data = {sym: d.iloc[i:train_end] for sym, d in data.items()}
            # Test window (out-of-sample)
            test_data = {sym: d.iloc[train_end:test_end] for sym, d in data.items()}

            train_ts = df.iloc[i]["timestamp"]
            test_ts = df.iloc[train_end]["timestamp"]
            test_end_ts = df.iloc[test_end - 1]["timestamp"]

            log.info(
                "WF Window {}: train {}-{} | test {}-{}",
                len(windows) + 1,
                str(train_ts)[:10], str(df.iloc[train_end - 1]["timestamp"])[:10],
                str(test_ts)[:10], str(test_end_ts)[:10],
            )

            # Fit strategy on training data
            strategy_fn = strategy_factory(train_data)

            # In-sample performance
            is_engine = BacktestEngine(**engine_kwargs)
            is_result = is_engine.run(train_data, strategy_fn, f"IS_Window_{len(windows)+1}")

            # Out-of-sample performance
            oos_engine = BacktestEngine(**engine_kwargs)
            oos_result = oos_engine.run(test_data, strategy_fn, f"OOS_Window_{len(windows)+1}")

            is_metrics.append(is_result)
            oos_metrics.append(oos_result)
            windows.append({
                "train_start": str(train_ts)[:10],
                "train_end": str(df.iloc[train_end - 1]["timestamp"])[:10],
                "test_start": str(test_ts)[:10],
                "test_end": str(test_end_ts)[:10],
                "is_sharpe": is_result.sharpe_ratio,
                "oos_sharpe": oos_result.sharpe_ratio,
                "is_return": is_result.annual_return,
                "oos_return": oos_result.annual_return,
            })

            i += self.step_days

        if not windows:
            return {"error": "Insufficient data for walk-forward validation"}

        mean_is_sharpe = np.mean([m.sharpe_ratio for m in is_metrics])
        mean_oos_sharpe = np.mean([m.sharpe_ratio for m in oos_metrics])
        sharpe_decay = mean_oos_sharpe / mean_is_sharpe if mean_is_sharpe > 0 else 0
        overfitted = sharpe_decay < 0.60  # OOS < 60% of IS = overfit

        summary = {
            "windows": len(windows),
            "mean_is_sharpe": round(mean_is_sharpe, 3),
            "mean_oos_sharpe": round(mean_oos_sharpe, 3),
            "sharpe_decay": round(sharpe_decay, 3),
            "overfitted": overfitted,
            "mean_oos_return": round(np.mean([m.annual_return for m in oos_metrics]), 4),
            "mean_oos_max_dd": round(np.mean([m.max_drawdown for m in oos_metrics]), 4),
            "window_details": windows,
            "verdict": (
                "OVERFITTED — do not trade this strategy live"
                if overfitted else
                f"VALID — OOS Sharpe {mean_oos_sharpe:.2f} ({sharpe_decay:.0%} of IS)"
            ),
        }

        log.info("Walk-Forward Summary:")
        log.info("  IS Sharpe: {:.2f} | OOS Sharpe: {:.2f} | Decay: {:.0%}",
                 mean_is_sharpe, mean_oos_sharpe, sharpe_decay)
        log.info("  Verdict: {}", summary["verdict"])

        if overfitted:
            log.warning("OVERFITTING DETECTED. This strategy should NOT be traded live.")

        return summary
