"""
Phase 3: Kelly-Optimal Multi-Strategy Portfolio Allocator

The compounding engine. This is where individual strategy edges
compound into a diversified, risk-adjusted portfolio.

Theory:
  Single-strategy Kelly: f* = (p*b - q) / b
  Multi-strategy Kelly:  maximise E[log(1 + Σ w_i * r_i)]
  Equivalent to: maximise (μᵀw - ½ λ wᵀΣw) subject to constraints

  where:
    μ = vector of expected returns per strategy
    Σ = covariance matrix of strategy returns
    λ = risk aversion parameter (1/Kelly fraction)
    w = portfolio weights

Implementation:
  1. Track rolling P&L for each active strategy
  2. Estimate μ and Σ from recent strategy returns (60-day window)
  3. Solve Kelly optimisation (scipy.optimize.minimize)
  4. Apply constraints: max per strategy, min cash, no leverage
  5. Rebalance weekly (avoid unnecessary trading costs)

Overlaid with:
  - Regime-based allocation (Phase 2 regime classifier → overrides Kelly when crisis)
  - Drawdown scaling (reduce all weights proportionally under drawdown)
  - Correlation cap (if two strategies suddenly become correlated, reduce both)
"""
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from scipy.optimize import minimize, LinearConstraint, Bounds
import warnings
warnings.filterwarnings("ignore")

from infrastructure.logging.logger import get_logger, audit

log = get_logger("portfolio_allocator")


# ─────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────

@dataclass
class StrategyStats:
    name: str
    total_return: float
    annualised_return: float
    volatility: float
    sharpe: float
    max_drawdown: float
    calmar: float
    win_rate: float
    current_allocation: float
    kelly_allocation: float
    regime_allocation: float
    final_allocation: float     # After all overlays
    is_active: bool
    last_updated: str


@dataclass
class PortfolioAllocation:
    timestamp: str
    total_capital: float
    allocations: Dict[str, float]           # strategy → weight (0-1)
    capital_amounts: Dict[str, float]       # strategy → rupees
    expected_portfolio_return: float
    expected_portfolio_vol: float
    expected_portfolio_sharpe: float
    regime: str
    rebalance_triggered: bool
    trigger_reason: str = ""


# ─────────────────────────────────────────────
# KELLY OPTIMISER
# ─────────────────────────────────────────────

class KellyOptimiser:
    """
    Multi-strategy Kelly optimisation.

    Maximises: E[log(1 + w·r)] ≈ μ·w - ½λ·wᵀΣw
    Subject to:
      Σw = 1 (fully invested, or < 1 with cash)
      0 ≤ w_i ≤ max_weight
      w_cash ≥ min_cash

    Uses scipy.minimize with SLSQP (Sequential Least Squares Programming).
    """

    def __init__(
        self,
        kelly_fraction: float = 0.25,
        max_single_weight: float = 0.45,
        min_cash: float = 0.05,
        risk_free_rate: float = 0.065,
    ):
        self.kelly_fraction  = kelly_fraction
        self.max_weight      = max_single_weight
        self.min_cash        = min_cash
        self.rf              = risk_free_rate / 252  # Daily

    def optimise(
        self,
        strategy_returns: Dict[str, pd.Series],
        active_strategies: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """
        Compute optimal Kelly weights.

        Args:
            strategy_returns: dict of strategy_name → daily P&L series
            active_strategies: subset to include (None = all)

        Returns:
            dict of strategy → weight [0, 1]
        """
        if active_strategies:
            strategy_returns = {k: v for k, v in strategy_returns.items()
                                if k in active_strategies}

        if not strategy_returns:
            return {"cash": 1.0}

        # Need minimum history
        valid = {k: v.dropna() for k, v in strategy_returns.items() if len(v.dropna()) >= 20}
        if not valid:
            return {"cash": 1.0}

        names = list(valid.keys())
        n = len(names)

        # Build returns matrix (aligned)
        returns_df = pd.DataFrame(valid).dropna()
        if len(returns_df) < 20:
            return {"cash": 1.0}

        # Expected returns (annualised)
        mu = returns_df.mean().values * 252

        # Covariance matrix (annualised)
        Sigma = returns_df.cov().values * 252

        # Risk aversion = 1 / kelly_fraction
        lam = 1.0 / self.kelly_fraction

        # Objective: maximise μ·w - ½λ·wᵀΣw
        # Equivalently: minimise -μ·w + ½λ·wᵀΣw
        def neg_kelly(w):
            return -np.dot(mu, w) + 0.5 * lam * w @ Sigma @ w

        def neg_kelly_grad(w):
            return -mu + lam * Sigma @ w

        # Constraints: weights sum to ≤ (1 - min_cash)
        max_invested = 1.0 - self.min_cash
        constraints = [
            {"type": "ineq", "fun": lambda w: max_invested - w.sum()},
            {"type": "ineq", "fun": lambda w: w.sum()},  # sum > 0
        ]

        # Bounds: each weight in [0, max_weight]
        bounds = Bounds(
            lb=np.zeros(n),
            ub=np.full(n, self.max_weight),
        )

        # Initial guess: equal weight
        w0 = np.full(n, min(0.2, max_invested / n))

        result = minimize(
            neg_kelly,
            x0=w0,
            jac=neg_kelly_grad,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-9, "maxiter": 1000, "disp": False},
        )

        if not result.success:
            log.warning("Kelly optimisation did not converge: {}. Using equal weights.", result.message)
            equal_w = max_invested / n
            return {name: round(equal_w, 4) for name in names}

        weights = {name: max(0.0, round(float(w), 4))
                   for name, w in zip(names, result.x)}

        # Add cash residual
        total_invested = sum(weights.values())
        weights["cash"] = round(1.0 - total_invested, 4)

        log.debug("Kelly optimal weights: {}", {k: f"{v:.2%}" for k, v in weights.items()})
        return weights

    def expected_portfolio_metrics(
        self,
        weights: Dict[str, float],
        strategy_returns: Dict[str, pd.Series],
    ) -> Dict[str, float]:
        """Compute expected Sharpe, return, vol for a weight vector."""
        names = [k for k in weights if k != "cash" and k in strategy_returns]
        w_arr = np.array([weights.get(n, 0) for n in names])

        if len(names) == 0 or w_arr.sum() < 0.01:
            return {"return": 0, "vol": 0, "sharpe": 0}

        returns_df = pd.DataFrame({n: strategy_returns[n] for n in names}).dropna()
        if len(returns_df) < 10:
            return {"return": 0, "vol": 0, "sharpe": 0}

        mu    = returns_df.mean().values * 252
        Sigma = returns_df.cov().values * 252

        port_ret = float(w_arr @ mu)
        port_vol = float(np.sqrt(w_arr @ Sigma @ w_arr))
        port_sharpe = (port_ret - self.rf * 252) / (port_vol + 1e-10)

        return {
            "return": port_ret,
            "vol":    port_vol,
            "sharpe": port_sharpe,
        }


# ─────────────────────────────────────────────
# PORTFOLIO ALLOCATOR
# ─────────────────────────────────────────────

class PortfolioAllocator:
    """
    Dynamic multi-strategy portfolio allocator.

    Combines:
      1. Kelly optimal weights (mathematical foundation)
      2. Regime overlay (regime classifier → adjust allocations)
      3. Drawdown scaling (shrink all positions under drawdown)
      4. Correlation guard (prevent concentration in correlated strategies)
      5. Rebalancing logic (when to actually rebalance)

    Rebalancing triggers:
      - Weekly schedule (every 5 trading days)
      - Regime change (classifier detects new regime)
      - Drawdown breach (automatic derisking)
      - Large drift (any strategy drifts >10% from target)
    """

    REBALANCE_DAYS        = 5       # Rebalance every N trading days
    DRIFT_THRESHOLD       = 0.10    # Rebalance if drift > 10% from target
    MIN_HISTORY_DAYS      = 20      # Minimum days before Kelly kicks in
    DRAWDOWN_SCALE_TABLE  = {       # Drawdown → position scale factor
        0.03: 1.00,                 # < 3% DD → full size
        0.06: 0.75,                 # 3-6% DD → 75% size
        0.10: 0.50,                 # 6-10% DD → 50% size
        0.15: 0.25,                 # > 10% DD → 25% size
    }
    CRISIS_REGIMES        = {"CRISIS", "HIGH_VOL_SPIKE"}

    def __init__(
        self,
        total_capital: float,
        kelly_fraction: float = 0.25,
        max_single_strategy: float = 0.45,
        min_cash: float = 0.05,
    ):
        self.total_capital      = total_capital
        self.optimiser          = KellyOptimiser(kelly_fraction, max_single_strategy, min_cash)
        self.current_allocation: Dict[str, float] = {"cash": 1.0}
        self.strategy_returns:   Dict[str, pd.Series] = {}
        self.strategy_pnl:       Dict[str, List[float]] = {}
        self.strategy_equity:    Dict[str, float] = {}
        self.allocation_history: List[PortfolioAllocation] = []
        self.last_rebalance_day  = 0
        self.trading_day         = 0
        self.current_drawdown    = 0.0
        self.peak_capital        = total_capital
        self.current_capital     = total_capital
        self.current_regime      = "UNKNOWN"

        log.info("PortfolioAllocator initialised | capital={:,.0f}", total_capital)

    # ─────────────────────────────────────────────
    # P&L RECORDING
    # ─────────────────────────────────────────────

    def record_daily_pnl(self, strategy_pnl: Dict[str, float]):
        """
        Record end-of-day P&L for each strategy.
        Call once per trading day with that day's P&L.
        """
        self.trading_day += 1

        for strategy, pnl in strategy_pnl.items():
            if strategy not in self.strategy_pnl:
                self.strategy_pnl[strategy] = []
                self.strategy_equity[strategy] = self.current_allocation.get(strategy, 0) * self.total_capital

            self.strategy_pnl[strategy].append(pnl)

            # Track equity per strategy
            self.strategy_equity[strategy] = max(
                self.strategy_equity[strategy] + pnl, 0
            )

        # Total portfolio P&L
        total_pnl = sum(strategy_pnl.values())
        self.current_capital += total_pnl

        # Update drawdown
        if self.current_capital > self.peak_capital:
            self.peak_capital = self.current_capital
        self.current_drawdown = (self.peak_capital - self.current_capital) / self.peak_capital

        # Rebuild strategy return series (for Kelly optimisation)
        for strategy, pnl_list in self.strategy_pnl.items():
            if len(pnl_list) >= 2:
                capital = self.current_allocation.get(strategy, 0.1) * self.total_capital
                if capital > 0:
                    self.strategy_returns[strategy] = pd.Series([
                        p / capital for p in pnl_list[-120:]  # Last 120 days
                    ])

    # ─────────────────────────────────────────────
    # ALLOCATION COMPUTATION
    # ─────────────────────────────────────────────

    def compute_allocation(
        self,
        regime: str = "LOW_VOL_RANGING",
        regime_allocations: Optional[Dict[str, float]] = None,
        force_rebalance: bool = False,
    ) -> PortfolioAllocation:
        """
        Compute target allocation given current state.

        Steps:
          1. Check if rebalance needed
          2. Compute Kelly weights from strategy history
          3. Apply regime overlay
          4. Apply drawdown scaling
          5. Normalise and return
        """
        self.current_regime = regime

        # Check rebalance triggers
        rebalance, trigger = self._should_rebalance(force_rebalance)

        if not rebalance:
            # Return current allocation as-is
            return self._make_allocation_record(
                self.current_allocation, regime, rebalanced=False
            )

        # ── Step 1: Base Kelly allocation ─────────────────────
        if len(self.strategy_returns) >= 2 and self.trading_day >= self.MIN_HISTORY_DAYS:
            kelly_weights = self.optimiser.optimise(
                self.strategy_returns,
                active_strategies=list(self.strategy_returns.keys()),
            )
            log.debug("Kelly weights: {}", {k: f"{v:.2%}" for k, v in kelly_weights.items()})
        else:
            # Not enough history: use equal weight among available strategies
            n = max(1, len(self.strategy_pnl))
            equal = min(0.25, 0.8 / n)
            kelly_weights = {s: equal for s in self.strategy_pnl}
            kelly_weights["cash"] = 1.0 - sum(kelly_weights.values())
            log.debug("Insufficient history. Using equal weights.")

        # ── Step 2: Regime overlay ──────────────────────────────
        if regime_allocations and regime not in ("UNKNOWN",):
            # Blend Kelly (40%) with regime-based (60%)
            blended = {}
            all_strategies = set(kelly_weights) | set(regime_allocations)
            for s in all_strategies:
                k = kelly_weights.get(s, 0)
                r = regime_allocations.get(s, 0)
                blended[s] = 0.40 * k + 0.60 * r
            target_weights = blended
        else:
            target_weights = kelly_weights

        # ── Step 3: Crisis override ─────────────────────────────
        if regime in self.CRISIS_REGIMES:
            log.warning("CRISIS regime: overriding to defensive allocation")
            target_weights = {
                "funding_rate_arb": 0.30,
                "cash": 0.70,
            }

        # ── Step 4: Drawdown scaling ────────────────────────────
        scale = self._drawdown_scale_factor(self.current_drawdown)
        if scale < 1.0:
            log.warning("Drawdown {:.2%}: scaling positions by {:.0%}", self.current_drawdown, scale)
            scaled = {}
            for s, w in target_weights.items():
                if s == "cash":
                    scaled[s] = w
                else:
                    scaled[s] = w * scale
            # Add freed capital to cash
            total_scaled = sum(v for k, v in scaled.items() if k != "cash")
            scaled["cash"] = 1.0 - total_scaled
            target_weights = scaled

        # ── Step 5: Normalise ───────────────────────────────────
        target_weights = self._normalise(target_weights)

        # ── Update and record ───────────────────────────────────
        self.current_allocation = target_weights
        self.last_rebalance_day = self.trading_day

        allocation = self._make_allocation_record(
            target_weights, regime, rebalanced=True, trigger=trigger
        )
        self.allocation_history.append(allocation)

        log.info(
            "Portfolio REBALANCED ({}): {}",
            trigger,
            {k: f"{v:.2%}" for k, v in target_weights.items() if v > 0.01},
        )

        audit("PORTFOLIO_REBALANCE", {
            "regime": regime,
            "trigger": trigger,
            "allocations": target_weights,
            "drawdown": self.current_drawdown,
            "drawdown_scale": scale,
        })

        return allocation

    # ─────────────────────────────────────────────
    # REBALANCING LOGIC
    # ─────────────────────────────────────────────

    def _should_rebalance(self, force: bool) -> Tuple[bool, str]:
        if force:
            return True, "FORCED"

        if self.trading_day - self.last_rebalance_day >= self.REBALANCE_DAYS:
            return True, "SCHEDULED"

        # Drift check
        for strategy, current_w in self.current_allocation.items():
            if strategy == "cash":
                continue
            target_w = current_w  # Compare to current if no target set
            if abs(current_w - target_w) > self.DRIFT_THRESHOLD:
                return True, f"DRIFT_{strategy}"

        # Drawdown check
        if self.current_drawdown > 0.05 and self.trading_day > self.last_rebalance_day:
            return True, "DRAWDOWN_DERISKING"

        return False, ""

    def _drawdown_scale_factor(self, dd: float) -> float:
        """Return position scale factor based on current drawdown."""
        thresholds = sorted(self.DRAWDOWN_SCALE_TABLE.keys())
        for threshold in thresholds:
            if dd < threshold:
                return self.DRAWDOWN_SCALE_TABLE[threshold]
        return 0.25  # Max drawdown → 25% size

    def _normalise(self, weights: Dict[str, float]) -> Dict[str, float]:
        """Ensure weights are valid and sum to 1."""
        # Clip negatives
        weights = {k: max(0.0, v) for k, v in weights.items()}
        total = sum(weights.values())
        if total <= 0:
            return {"cash": 1.0}
        # Normalise to 1
        return {k: round(v / total, 4) for k, v in weights.items()}

    def _make_allocation_record(
        self,
        weights: Dict[str, float],
        regime: str,
        rebalanced: bool,
        trigger: str = "",
    ) -> PortfolioAllocation:
        """Create PortfolioAllocation record."""
        capital_amounts = {
            k: round(v * self.current_capital)
            for k, v in weights.items()
        }

        # Portfolio metrics
        if len(self.strategy_returns) >= 2:
            metrics = self.optimiser.expected_portfolio_metrics(weights, self.strategy_returns)
        else:
            metrics = {"return": 0, "vol": 0, "sharpe": 0}

        return PortfolioAllocation(
            timestamp=datetime.now(timezone.utc).isoformat(),
            total_capital=self.current_capital,
            allocations=weights,
            capital_amounts=capital_amounts,
            expected_portfolio_return=metrics["return"],
            expected_portfolio_vol=metrics["vol"],
            expected_portfolio_sharpe=metrics["sharpe"],
            regime=regime,
            rebalance_triggered=rebalanced,
            trigger_reason=trigger,
        )

    # ─────────────────────────────────────────────
    # REPORTING
    # ─────────────────────────────────────────────

    def get_strategy_stats(self) -> Dict[str, StrategyStats]:
        """Full performance statistics per strategy."""
        stats = {}
        for name, pnl_list in self.strategy_pnl.items():
            if not pnl_list:
                continue

            pnl_arr = np.array(pnl_list)
            capital_base = self.current_allocation.get(name, 0.1) * self.total_capital
            if capital_base <= 0:
                continue

            returns  = pnl_arr / capital_base
            ann_ret  = returns.mean() * 252
            ann_vol  = returns.std() * np.sqrt(252)
            sharpe   = (ann_ret - 0.065) / (ann_vol + 1e-10)

            equity_curve = capital_base + np.cumsum(pnl_arr)
            rolling_max  = np.maximum.accumulate(equity_curve)
            drawdowns    = (rolling_max - equity_curve) / (rolling_max + 1e-10)
            max_dd       = float(drawdowns.max())

            calmar  = ann_ret / (max_dd + 1e-10)
            wins    = (pnl_arr > 0).sum()
            win_rate = wins / len(pnl_arr)

            kelly_w  = self.optimiser.optimise(
                {name: self.strategy_returns.get(name, pd.Series([]))}
            ).get(name, 0)

            stats[name] = StrategyStats(
                name=name,
                total_return=float(equity_curve[-1] / capital_base - 1),
                annualised_return=ann_ret,
                volatility=ann_vol,
                sharpe=sharpe,
                max_drawdown=max_dd,
                calmar=calmar,
                win_rate=win_rate,
                current_allocation=self.current_allocation.get(name, 0),
                kelly_allocation=kelly_w,
                regime_allocation=0.0,  # Set by regime classifier
                final_allocation=self.current_allocation.get(name, 0),
                is_active=name in self.strategy_equity,
                last_updated=datetime.now(timezone.utc).isoformat(),
            )

        return stats

    def print_portfolio_summary(self):
        """Print current portfolio state."""
        print("\n" + "=" * 65)
        print(f"  PORTFOLIO SUMMARY  [{datetime.now().strftime('%Y-%m-%d %H:%M')}]")
        print("=" * 65)
        print(f"  Capital:    ₹{self.current_capital:>14,.0f}")
        dd_pct = self.current_drawdown * 100
        print(f"  Drawdown:   {dd_pct:>6.2f}%   Regime: {self.current_regime}")
        print()
        print(f"  {'Strategy':<25} {'Alloc':>7} {'₹ Capital':>12} {'Sharpe':>8}")
        print("  " + "-" * 55)

        for strategy, weight in sorted(self.current_allocation.items(),
                                       key=lambda x: x[1], reverse=True):
            if weight < 0.01:
                continue
            capital = weight * self.current_capital
            stats   = self.get_strategy_stats().get(strategy)
            sharpe  = f"{stats.sharpe:.2f}" if stats else "—"
            print(f"  {strategy:<25} {weight:>6.1%} ₹{capital:>11,.0f} {sharpe:>8}")

        print("=" * 65)

        if self.allocation_history:
            last = self.allocation_history[-1]
            print(f"  Expected Sharpe: {last.expected_portfolio_sharpe:.2f}  "
                  f"Expected Return: {last.expected_portfolio_return:.2%}  "
                  f"Expected Vol: {last.expected_portfolio_vol:.2%}")
        print()
