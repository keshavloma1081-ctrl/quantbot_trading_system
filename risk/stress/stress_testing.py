"""
Stress Testing Engine

Before going live with real money, you must answer:
"What does my portfolio lose in a 2020-style crash?"

Three types of tests:
  1. Historical scenario replay    — apply actual 2020/2022/2008 returns
  2. Hypothetical shock scenarios  — BTC -50% in 5 days, vol spikes 3x
  3. Monte Carlo simulation        — 10,000 random paths from fitted distributions

For each scenario, we compute:
  - Portfolio MTM loss (₹ and %)
  - Which strategy causes most loss (risk attribution)
  - Max drawdown during the scenario
  - Recovery time estimate

Output:
  Scenario results table + "worst-case" capital requirement.
  If worst case > 20% of capital → reduce position sizes.
"""
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta, date
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from infrastructure.logging.logger import get_logger, audit

log = get_logger("stress_testing")


# ─────────────────────────────────────────────
# SCENARIO DEFINITIONS
# ─────────────────────────────────────────────

@dataclass
class StressScenario:
    name: str
    description: str
    duration_days: int

    # Asset shocks: symbol → total return over duration (e.g. -0.60 = -60%)
    asset_shocks: Dict[str, float]

    # Vol multiplier: how much vol spikes during scenario
    vol_multiplier: float = 2.0

    # Correlation shift: during crisis, correlations → 1
    correlation_shift: float = 0.5   # Mix with correlation=1 by this amount

    category: str = "historical"


# Hard-coded historical scenarios
STRESS_SCENARIOS = [
    StressScenario(
        name="COVID Crash 2020",
        description="Feb-Mar 2020: Global equity selloff, BTC -60% in 30 days",
        duration_days=30,
        asset_shocks={
            "BTC/USDT": -0.60, "ETH/USDT": -0.65, "BNB/USDT": -0.60,
            "SOL/USDT": -0.70, "NIFTY": -0.38, "GOLD": +0.05,
        },
        vol_multiplier=3.5,
        correlation_shift=0.8,
        category="historical",
    ),
    StressScenario(
        name="Crypto Winter 2022",
        description="LUNA collapse + FTX: BTC -75% over 8 months, sustained drawdown",
        duration_days=180,
        asset_shocks={
            "BTC/USDT": -0.75, "ETH/USDT": -0.78, "BNB/USDT": -0.65,
            "SOL/USDT": -0.95, "NIFTY": -0.15,
        },
        vol_multiplier=2.5,
        correlation_shift=0.7,
        category="historical",
    ),
    StressScenario(
        name="Global Financial Crisis 2008",
        description="Lehman Brothers: Equities -50%, credit crunch, vol explosion",
        duration_days=120,
        asset_shocks={
            "BTC/USDT": -0.50, "ETH/USDT": -0.50,  # Proxy (BTC didn't exist)
            "NIFTY": -0.52, "GOLD": +0.15,
        },
        vol_multiplier=4.0,
        correlation_shift=0.9,
        category="historical",
    ),
    StressScenario(
        name="Flash Crash",
        description="Sudden 30% intraday move, options gamma explosion",
        duration_days=1,
        asset_shocks={
            "BTC/USDT": -0.30, "ETH/USDT": -0.35, "BNB/USDT": -0.30,
            "SOL/USDT": -0.40, "NIFTY": -0.10,
        },
        vol_multiplier=6.0,
        correlation_shift=0.9,
        category="hypothetical",
    ),
    StressScenario(
        name="India Macro Shock",
        description="RBI emergency rate hike + INR depreciation, NSE circuit breaker",
        duration_days=5,
        asset_shocks={
            "NIFTY": -0.15, "BANKNIFTY": -0.20,
            "BTC/USDT": -0.10, "ETH/USDT": -0.10,
        },
        vol_multiplier=2.5,
        correlation_shift=0.6,
        category="hypothetical",
    ),
    StressScenario(
        name="Funding Rate Reversal",
        description="Sustained negative funding rates — arb strategy loses basis",
        duration_days=14,
        asset_shocks={
            "BTC/USDT": -0.20, "ETH/USDT": -0.20,
        },
        vol_multiplier=1.5,
        correlation_shift=0.3,
        category="strategy_specific",
    ),
    StressScenario(
        name="Tail Risk: Moderate",
        description="2-sigma adverse move across all positions",
        duration_days=5,
        asset_shocks={
            "BTC/USDT": -0.20, "ETH/USDT": -0.22,
            "NIFTY": -0.08,
        },
        vol_multiplier=2.0,
        correlation_shift=0.5,
        category="statistical",
    ),
]


# ─────────────────────────────────────────────
# PORTFOLIO SNAPSHOT
# ─────────────────────────────────────────────

@dataclass
class PortfolioSnapshot:
    """Current portfolio state for stress testing."""
    total_capital: float
    cash: float
    positions: Dict[str, Dict]   # strategy → position details

    @classmethod
    def from_paper_trader(cls, paper_trader, arb_strategy=None, pairs_strategy=None):
        """Build snapshot from live paper trader state."""
        positions = {}
        total = paper_trader.risk.current_capital

        # Paper trader open positions
        for pos_id, pos in paper_trader.positions.items():
            positions[pos_id] = {
                "symbol":   pos.symbol,
                "strategy": pos.strategy,
                "side":     pos.side,
                "quantity": pos.quantity,
                "entry":    pos.entry_price,
                "current":  pos.current_price,
                "value":    pos.quantity * pos.current_price,
            }

        # Arb positions
        if arb_strategy:
            for pid, pos in arb_strategy.open_positions.items():
                positions[f"arb_{pid}"] = {
                    "symbol":   pos.symbol,
                    "strategy": "funding_rate_arb",
                    "side":     "DELTA_NEUTRAL",
                    "quantity": pos.spot_qty,
                    "entry":    pos.spot_entry,
                    "current":  pos.spot_entry,
                    "value":    pos.spot_qty * pos.spot_entry,
                }

        return cls(
            total_capital=total,
            cash=paper_trader.cash,
            positions=positions,
        )


# ─────────────────────────────────────────────
# STRESS TEST RESULT
# ─────────────────────────────────────────────

@dataclass
class StressResult:
    scenario: StressScenario
    initial_capital: float
    stressed_capital: float
    loss_amount: float
    loss_pct: float
    max_drawdown_pct: float

    # Attribution: which strategy loses most
    strategy_losses: Dict[str, float] = field(default_factory=dict)

    # Position-level losses
    position_losses: Dict[str, float] = field(default_factory=dict)

    # Survival: can we survive this?
    survives: bool = True
    survival_margin: float = 0.0    # Capital remaining after loss
    recovery_days_est: float = 0.0  # Estimate based on historical Sharpe

    timestamp: str = ""

    @property
    def severity(self) -> str:
        if self.loss_pct < 0.05:   return "MINOR"
        if self.loss_pct < 0.10:   return "MODERATE"
        if self.loss_pct < 0.20:   return "SEVERE"
        return "CRITICAL"


# ─────────────────────────────────────────────
# STRESS TESTING ENGINE
# ─────────────────────────────────────────────

class StressTestingEngine:
    """
    Portfolio stress tester. Run before going live and weekly.

    Key question answered:
      "Given my current positions, what do I lose in each scenario,
       and which strategy is the biggest risk contributor?"
    """

    def __init__(self, halt_threshold: float = 0.20):
        self.halt_threshold = halt_threshold  # Warn if worst case > 20%
        self.results: List[StressResult] = []

    # ── Run All Scenarios ─────────────────────────────────

    def run_all(
        self,
        portfolio: PortfolioSnapshot,
        scenarios: Optional[List[StressScenario]] = None,
    ) -> List[StressResult]:
        """Run all stress scenarios against current portfolio."""
        scenarios = scenarios or STRESS_SCENARIOS
        results = []

        log.info("Running {} stress scenarios on portfolio (₹{:,.0f})",
                 len(scenarios), portfolio.total_capital)

        for scenario in scenarios:
            result = self.run_scenario(portfolio, scenario)
            results.append(result)

        self.results = results
        self._log_summary(results)
        return results

    def run_scenario(
        self,
        portfolio: PortfolioSnapshot,
        scenario: StressScenario,
    ) -> StressResult:
        """Apply a single stress scenario to the portfolio."""
        total_loss = 0.0
        strategy_losses: Dict[str, float] = {}
        position_losses: Dict[str, float] = {}

        for pos_id, pos in portfolio.positions.items():
            symbol   = pos.get("symbol", "")
            strategy = pos.get("strategy", "unknown")
            value    = pos.get("value", 0)
            side     = pos.get("side", "BUY")

            # Get shock for this symbol
            shock = self._get_shock(symbol, scenario)

            # Delta-neutral arb loses only basis risk (small)
            if strategy == "funding_rate_arb" or side == "DELTA_NEUTRAL":
                # Arb can lose from exchange default or large basis moves
                # Model as 10% of price shock (basis risk, not full directional)
                effective_shock = shock * 0.10
            elif side == "SELL" or side == "SHORT":
                effective_shock = -shock  # Short profits from crash
            else:
                effective_shock = shock

            position_loss = value * effective_shock
            total_loss += position_loss

            strategy_losses[strategy] = strategy_losses.get(strategy, 0) + position_loss
            position_losses[pos_id]   = position_loss

        # Vol-sensitive strategies: options theta gets hurt by vol spike
        options_value = sum(
            pos["value"] for pos in portfolio.positions.values()
            if pos.get("strategy") == "options_theta"
        )
        if options_value > 0 and scenario.vol_multiplier > 1.5:
            # Short vega: vol spike = loss on options positions
            # Approximate: 1 vol point = 1% vega loss on notional
            vol_shock_pct   = (scenario.vol_multiplier - 1.0) * 0.15
            options_loss    = options_value * vol_shock_pct
            total_loss     += options_loss
            strategy_losses["options_theta"] = (
                strategy_losses.get("options_theta", 0) + options_loss
            )

        # Pairs trading: correlation shift hurts if positions are correlated
        pairs_value = sum(
            pos["value"] for pos in portfolio.positions.values()
            if pos.get("strategy") == "pairs_trading"
        )
        if pairs_value > 0:
            corr_loss = pairs_value * scenario.correlation_shift * 0.05
            total_loss += corr_loss
            strategy_losses["pairs_trading"] = (
                strategy_losses.get("pairs_trading", 0) + corr_loss
            )

        stressed_capital = portfolio.total_capital + total_loss  # total_loss is negative
        loss_pct = abs(total_loss) / portfolio.total_capital if portfolio.total_capital > 0 else 0
        survives = stressed_capital > portfolio.total_capital * (1 - self.halt_threshold)

        # Estimate recovery time: loss / daily_alpha
        # Assume 0.1% daily alpha (conservative)
        daily_alpha = portfolio.total_capital * 0.001
        recovery_days = abs(total_loss) / max(daily_alpha, 1)

        result = StressResult(
            scenario=scenario,
            initial_capital=portfolio.total_capital,
            stressed_capital=max(0, stressed_capital),
            loss_amount=abs(total_loss),
            loss_pct=loss_pct,
            max_drawdown_pct=loss_pct,
            strategy_losses=strategy_losses,
            position_losses=position_losses,
            survives=survives,
            survival_margin=max(0, stressed_capital),
            recovery_days_est=recovery_days,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

        log.debug(
            "Scenario '{}': loss={:.2%} severity={} survives={}",
            scenario.name, loss_pct, result.severity, survives,
        )

        return result

    # ── Monte Carlo ───────────────────────────────────────

    def monte_carlo(
        self,
        portfolio: PortfolioSnapshot,
        ohlcv: Dict[str, pd.DataFrame],
        n_simulations: int = 5000,
        horizon_days: int = 30,
        confidence_level: float = 0.95,
    ) -> Dict:
        """
        Monte Carlo VaR/CVaR via historical bootstrap.

        Samples blocks of historical returns (preserves autocorrelation)
        and applies them to the current portfolio.

        Returns:
            VaR(95%), CVaR(95%), full loss distribution
        """
        portfolio_returns = []

        for sim in range(n_simulations):
            sim_pnl = 0.0

            for pos in portfolio.positions.values():
                symbol   = pos.get("symbol", "BTC/USDT")
                value    = pos.get("value", 0)
                strategy = pos.get("strategy", "")

                hist_df = ohlcv.get(symbol) or ohlcv.get("BTC/USDT")
                if hist_df is None or len(hist_df) < horizon_days + 10:
                    continue

                close   = hist_df["close"]
                returns = np.log(close / close.shift(1)).dropna().values

                # Block bootstrap: sample a contiguous block
                if len(returns) >= horizon_days:
                    start = np.random.randint(0, len(returns) - horizon_days)
                    block = returns[start:start + horizon_days]
                    total_return = np.exp(block.sum()) - 1
                else:
                    total_return = np.random.normal(-0.01, 0.05)

                # Apply position direction
                if strategy == "funding_rate_arb":
                    # Arb: only basis risk
                    pnl = value * total_return * 0.05
                elif pos.get("side") in ("SELL", "SHORT"):
                    pnl = -value * total_return
                else:
                    pnl = value * total_return

                sim_pnl += pnl

            portfolio_returns.append(sim_pnl / portfolio.total_capital)

        portfolio_returns = np.array(portfolio_returns)
        sorted_returns    = np.sort(portfolio_returns)

        var_idx  = int((1 - confidence_level) * n_simulations)
        var_pct  = abs(sorted_returns[var_idx])
        cvar_pct = abs(sorted_returns[:var_idx].mean()) if var_idx > 0 else var_pct

        result = {
            "simulations":    n_simulations,
            "horizon_days":   horizon_days,
            "confidence":     confidence_level,
            "var_pct":        round(var_pct, 4),
            "cvar_pct":       round(cvar_pct, 4),
            "var_amount":     round(var_pct * portfolio.total_capital, 2),
            "cvar_amount":    round(cvar_pct * portfolio.total_capital, 2),
            "mean_return":    round(portfolio_returns.mean(), 4),
            "std_return":     round(portfolio_returns.std(), 4),
            "best_case":      round(np.percentile(portfolio_returns, 99), 4),
            "worst_case":     round(np.percentile(portfolio_returns, 1), 4),
        }

        log.info(
            "Monte Carlo VaR({:.0%})={:.2%} CVaR={:.2%} over {} days ({} sims)",
            confidence_level, var_pct, cvar_pct, horizon_days, n_simulations,
        )
        return result

    # ── Helpers ───────────────────────────────────────────

    def _get_shock(self, symbol: str, scenario: StressScenario) -> float:
        """Get price shock for a symbol, with interpolation for unknowns."""
        # Direct match
        if symbol in scenario.asset_shocks:
            return scenario.asset_shocks[symbol]

        # Crypto default
        crypto_symbols = ["BTC", "ETH", "BNB", "SOL", "AVAX", "DOGE"]
        if any(sym in symbol for sym in crypto_symbols):
            btc_shock = scenario.asset_shocks.get("BTC/USDT", -0.20)
            return btc_shock * np.random.uniform(0.8, 1.3)

        # Equity default
        if any(idx in symbol for idx in ["NIFTY", "SENSEX", "NSE"]):
            return scenario.asset_shocks.get("NIFTY", -0.15)

        # Unknown: use a conservative 20% haircut
        return -0.20

    def _log_summary(self, results: List[StressResult]):
        worst = max(results, key=lambda r: r.loss_pct)
        fails = [r for r in results if not r.survives]

        log.info("=" * 55)
        log.info("STRESS TEST SUMMARY ({} scenarios)", len(results))
        log.info("=" * 55)
        for r in sorted(results, key=lambda x: x.loss_pct, reverse=True):
            log.info(
                "  {:35s} {:8.2%} [{}] {}",
                r.scenario.name[:35], r.loss_pct,
                r.severity, "⚠ HALT" if not r.survives else "OK",
            )
        log.info("")
        log.info("  Worst case: {} ({:.2%})", worst.scenario.name, worst.loss_pct)
        if fails:
            log.warning("  {} scenarios breach the halt threshold!", len(fails))
        log.info("=" * 55)

        if worst.loss_pct > self.halt_threshold:
            audit("STRESS_TEST_WARNING", {
                "worst_scenario": worst.scenario.name,
                "worst_loss_pct": worst.loss_pct,
                "halt_threshold": self.halt_threshold,
                "recommendation": "Reduce position sizes",
            })

    def print_report(self, results: Optional[List[StressResult]] = None):
        results = results or self.results
        if not results:
            print("No stress test results. Run run_all() first.")
            return

        print("\n" + "═" * 70)
        print("  STRESS TEST REPORT")
        print("═" * 70)
        print(f"  {'Scenario':<35} {'Loss':>8} {'Severity':>10} {'Survives':>9}")
        print("  " + "─" * 65)

        for r in sorted(results, key=lambda x: x.loss_pct, reverse=True):
            survive_str = "✓" if r.survives else "✗ BREACH"
            print(
                f"  {r.scenario.name[:35]:<35} "
                f"{r.loss_pct:>7.2%}  "
                f"{r.severity:>10}  "
                f"{survive_str:>9}"
            )

        print()
        worst = max(results, key=lambda r: r.loss_pct)
        print(f"  Worst case: {worst.scenario.name}")
        print(f"    Capital at risk: ₹{worst.loss_amount:,.0f} ({worst.loss_pct:.2%})")
        print(f"    Recovery est:    {worst.recovery_days_est:.0f} trading days")
        print(f"    Survives halt threshold ({self.halt_threshold:.0%}): {worst.survives}")

        print()
        print("  Strategy risk attribution (worst scenario):")
        for strat, loss in sorted(worst.strategy_losses.items(),
                                   key=lambda x: x[1]):
            print(f"    {strat:<25}  ₹{loss:>+12,.0f}")
        print("═" * 70)
