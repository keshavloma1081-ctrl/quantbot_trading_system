"""
CVaR Risk Attribution + Factor Exposure Monitor

CVaR (Conditional Value at Risk) answers:
  "In the worst 5% of outcomes, what do we expect to lose?"
  Better than VaR because it tells you the *shape* of the tail, not just where it starts.

Factor Exposure Monitor answers:
  "Are we accidentally running a directional bet disguised as an arb?"
  Decomposes P&L into: market beta, vol factor, momentum, carry.

Both feed directly into the Kelly allocator:
  - High CVaR contribution → reduce strategy weight
  - High beta exposure → reduce overall leverage
  - Vol factor overloaded → close some options positions
"""
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from scipy import stats

from infrastructure.logging.logger import get_logger, audit

log = get_logger("risk_attribution")


# ─────────────────────────────────────────────
# CVaR ATTRIBUTION
# ─────────────────────────────────────────────

@dataclass
class CVaRReport:
    confidence_level: float          # e.g. 0.95
    portfolio_var_pct: float         # Portfolio VaR at CL
    portfolio_cvar_pct: float        # Portfolio CVaR at CL
    portfolio_cvar_amount: float     # CVaR in ₹

    # Per-strategy CVaR contribution
    strategy_cvar: Dict[str, float]        # ₹ CVaR per strategy
    strategy_cvar_pct: Dict[str, float]    # % of portfolio CVaR from each strategy
    marginal_cvar: Dict[str, float]        # Marginal CVaR (impact of +1% allocation)

    diversification_ratio: float     # >1 = diversification benefit
    tail_correlation: Dict[str, float]  # How much each strategy co-moves in tail

    n_observations: int
    period: str
    timestamp: str


class CVaRAttributor:
    """
    Decomposes portfolio CVaR into per-strategy contributions.
    Uses historical simulation (no distributional assumptions).
    """

    def __init__(self, confidence: float = 0.95):
        self.confidence = confidence

    def compute(
        self,
        strategy_returns: Dict[str, pd.Series],
        strategy_weights: Dict[str, float],
        total_capital: float,
    ) -> Optional[CVaRReport]:
        """
        Compute CVaR and attribute to each strategy.

        Args:
            strategy_returns: dict of strategy → daily return series
            strategy_weights: current weight of each strategy
            total_capital:    portfolio value
        """
        # Align all strategies
        df = pd.DataFrame(strategy_returns).dropna()
        if len(df) < 30:
            log.warning("Insufficient history for CVaR ({} days)", len(df))
            return None

        # Get active strategies
        active = {k: v for k, v in strategy_weights.items()
                  if k in df.columns and v > 0.001}
        if not active:
            return None

        names   = list(active.keys())
        weights = np.array([active[n] for n in names])
        ret_mat = df[names].values

        # Portfolio returns
        port_returns = ret_mat @ weights

        # VaR and CVaR
        var_threshold = np.percentile(port_returns, (1 - self.confidence) * 100)
        tail_mask     = port_returns <= var_threshold
        cvar          = float(port_returns[tail_mask].mean()) if tail_mask.sum() > 0 else var_threshold

        # Per-strategy CVaR contribution (conditional covariance method)
        # Component CVaR_i = weight_i × Cov(r_i, r_p | r_p ≤ VaR) / CVaR_p
        strategy_cvar   = {}
        strategy_cvar_pct = {}
        marginal_cvar   = {}
        tail_correlation = {}

        for i, name in enumerate(names):
            strat_tail_return = ret_mat[tail_mask, i]
            port_tail_return  = port_returns[tail_mask]

            if len(strat_tail_return) < 5:
                strategy_cvar[name]    = 0.0
                strategy_cvar_pct[name] = 0.0
                marginal_cvar[name]    = 0.0
                tail_correlation[name] = 0.0
                continue

            # Conditional expected return in tail
            cond_exp = float(strat_tail_return.mean())
            component_cvar = weights[i] * cond_exp
            strategy_cvar[name]     = component_cvar * total_capital
            strategy_cvar_pct[name] = component_cvar / cvar if cvar != 0 else 0

            # Marginal CVaR: d(CVaR) / d(weight_i)
            if len(port_tail_return) > 1:
                covariance = float(np.cov(strat_tail_return, port_tail_return)[0, 1])
                marginal_cvar[name] = covariance / abs(cvar) if cvar != 0 else 0
            else:
                marginal_cvar[name] = 0.0

            # Tail correlation
            if len(strat_tail_return) > 3:
                try:
                    tail_corr, _ = stats.pearsonr(strat_tail_return, port_tail_return)
                    tail_correlation[name] = float(tail_corr)
                except Exception:
                    tail_correlation[name] = 0.0

        # Diversification ratio: undiversified CVaR / portfolio CVaR
        individual_cvars = []
        for i, name in enumerate(names):
            strat_ret = df[name].values
            strat_var = np.percentile(strat_ret, (1 - self.confidence) * 100)
            strat_cvar = float(strat_ret[strat_ret <= strat_var].mean()) if (strat_ret <= strat_var).sum() > 0 else strat_var
            individual_cvars.append(abs(strat_cvar) * weights[i])

        undiversified_cvar = sum(individual_cvars)
        div_ratio = undiversified_cvar / abs(cvar) if abs(cvar) > 0 else 1.0

        period = f"{df.index[0]} → {df.index[-1]}"

        report = CVaRReport(
            confidence_level=self.confidence,
            portfolio_var_pct=float(var_threshold),
            portfolio_cvar_pct=float(cvar),
            portfolio_cvar_amount=float(cvar) * total_capital,
            strategy_cvar=strategy_cvar,
            strategy_cvar_pct=strategy_cvar_pct,
            marginal_cvar=marginal_cvar,
            diversification_ratio=float(div_ratio),
            tail_correlation=tail_correlation,
            n_observations=len(df),
            period=str(period),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

        log.info(
            "CVaR({:.0%}): portfolio={:.2%} | div_ratio={:.2f} | {} strategies",
            self.confidence, cvar, div_ratio, len(names),
        )
        for name in sorted(strategy_cvar_pct, key=strategy_cvar_pct.get):
            log.debug("  {} contributes {:.1%} of CVaR", name, strategy_cvar_pct[name])

        return report

    def get_rebalancing_signals(
        self, report: CVaRReport, threshold: float = 0.50
    ) -> Dict[str, str]:
        """
        Recommend rebalancing based on CVaR attribution.
        If a strategy contributes > threshold% of CVaR, reduce it.
        """
        signals = {}
        for strategy, pct in report.strategy_cvar_pct.items():
            if abs(pct) > threshold:
                signals[strategy] = f"REDUCE: contributes {pct:.1%} of portfolio CVaR"
            elif report.marginal_cvar.get(strategy, 0) < -0.01:
                signals[strategy] = f"INCREASE: provides diversification (marginal CVaR={report.marginal_cvar[strategy]:.3f})"
        return signals


# ─────────────────────────────────────────────
# FACTOR EXPOSURE MONITOR
# ─────────────────────────────────────────────

@dataclass
class FactorExposure:
    """Portfolio factor loadings decomposed from returns."""
    beta_market: float          # Directional crypto/equity beta
    beta_vol: float             # Short/long volatility loading
    beta_momentum: float        # Momentum factor loading
    beta_carry: float           # Carry (funding rate level)
    beta_size: float            # Small vs large cap crypto

    r_squared: float            # Explanatory power of factors
    unexplained_alpha: float    # Returns not explained by factors

    # Per-strategy factor loadings
    strategy_betas: Dict[str, Dict[str, float]] = field(default_factory=dict)

    # Alerts
    alerts: List[str] = field(default_factory=list)
    timestamp: str = ""


class FactorExposureMonitor:
    """
    Decomposes portfolio returns into systematic risk factors.

    Factors:
      Market:   BTC daily return (broad crypto market)
      Vol:      Change in realised vol (long vol = positive loading)
      Momentum: 20-day price momentum
      Carry:    Funding rate level (positive = you earn carry)
      Size:     Altcoin vs BTC relative performance

    Target exposures:
      |beta_market|   < 0.20   (not a directional bet)
      |beta_vol|      < 0.30   (not purely short/long vol)
      beta_carry      > 0.05   (we should be earning carry via arb)
    """

    TARGET_EXPOSURES = {
        "beta_market":   (-0.20, 0.20),    # Acceptable range
        "beta_vol":      (-0.30, 0.30),
        "beta_momentum": (-0.40, 0.40),
        "beta_carry":    (-0.10, 1.00),    # Positive carry is good
    }

    def compute(
        self,
        portfolio_returns: pd.Series,
        factor_data: Dict[str, pd.Series],
        strategy_returns: Optional[Dict[str, pd.Series]] = None,
    ) -> FactorExposure:
        """
        OLS regression of portfolio returns on factor returns.

        Args:
            portfolio_returns: daily portfolio P&L as % of capital
            factor_data:       dict of factor_name → daily return series
            strategy_returns:  optional per-strategy returns for detailed attribution
        """
        # Align all series
        all_series = {"portfolio": portfolio_returns, **factor_data}
        df = pd.DataFrame(all_series).dropna()

        if len(df) < 30:
            log.warning("Insufficient data for factor analysis: {} obs", len(df))
            return self._empty_exposure()

        y = df["portfolio"].values
        factor_names = list(factor_data.keys())
        X = df[factor_names].values
        X_const = np.column_stack([np.ones(len(X)), X])

        # OLS
        try:
            coeffs, residuals, rank, sv = np.linalg.lstsq(X_const, y, rcond=None)
        except Exception as e:
            log.error("Factor regression failed: {}", e)
            return self._empty_exposure()

        intercept = coeffs[0]
        betas     = dict(zip(factor_names, coeffs[1:]))

        # R-squared
        y_hat    = X_const @ coeffs
        ss_res   = np.sum((y - y_hat) ** 2)
        ss_tot   = np.sum((y - y.mean()) ** 2)
        r_sq     = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

        # Per-strategy betas
        strategy_betas: Dict[str, Dict[str, float]] = {}
        if strategy_returns:
            for strat_name, strat_ret in strategy_returns.items():
                all_s = {"strat": strat_ret, **factor_data}
                df_s  = pd.DataFrame(all_s).dropna()
                if len(df_s) < 20:
                    continue
                y_s    = df_s["strat"].values
                X_s    = df_s[factor_names].values
                Xc_s   = np.column_stack([np.ones(len(X_s)), X_s])
                try:
                    c_s, _, _, _ = np.linalg.lstsq(Xc_s, y_s, rcond=None)
                    strategy_betas[strat_name] = dict(zip(factor_names, c_s[1:]))
                except Exception:
                    pass

        # Build alerts
        alerts = []
        market_beta = betas.get("market", 0)
        vol_beta    = betas.get("vol", 0)
        carry_beta  = betas.get("carry", 0)

        if abs(market_beta) > 0.30:
            alerts.append(
                f"HIGH MARKET BETA: {market_beta:.2f} — "
                f"portfolio is {'long' if market_beta > 0 else 'short'} crypto beta. "
                f"Reduce directional exposure."
            )
        if abs(vol_beta) > 0.40:
            direction = "SHORT" if vol_beta < 0 else "LONG"
            alerts.append(
                f"HIGH VOL EXPOSURE: {vol_beta:.2f} — "
                f"portfolio is {direction} volatility. "
                f"{'Dangerous in vol spikes.' if vol_beta < 0 else 'Will lose in low-vol regimes.'}"
            )
        if carry_beta < -0.05:
            alerts.append(
                f"NEGATIVE CARRY: {carry_beta:.2f} — "
                f"portfolio is paying carry. Should be earning it via funding arb."
            )

        exposure = FactorExposure(
            beta_market=float(market_beta),
            beta_vol=float(vol_beta),
            beta_momentum=float(betas.get("momentum", 0)),
            beta_carry=float(carry_beta),
            beta_size=float(betas.get("size", 0)),
            r_squared=float(r_sq),
            unexplained_alpha=float(intercept),
            strategy_betas=strategy_betas,
            alerts=alerts,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

        log.info(
            "Factor exposure: market={:.2f} vol={:.2f} carry={:.2f} R²={:.2f} alpha={:.4f}",
            market_beta, vol_beta, carry_beta, r_sq, intercept,
        )

        for alert in alerts:
            log.warning("[FACTOR ALERT] {}", alert)

        if alerts:
            audit("FACTOR_EXPOSURE_ALERT", {
                "alerts": alerts,
                "beta_market": market_beta,
                "beta_vol": vol_beta,
                "beta_carry": carry_beta,
            })

        return exposure

    def build_factor_data(
        self,
        btc_ohlcv: pd.DataFrame,
        funding_rates: Optional[pd.Series] = None,
    ) -> Dict[str, pd.Series]:
        """Build factor return series from market data."""
        close   = btc_ohlcv["close"]
        returns = np.log(close / close.shift(1))

        factors = {}

        # Market factor: BTC daily return
        factors["market"] = returns.dropna()

        # Vol factor: change in realised vol
        rv     = returns.rolling(5).std() * np.sqrt(252)
        factors["vol"] = rv.diff().dropna()

        # Momentum factor: 20-day return
        factors["momentum"] = close.pct_change(20).dropna()

        # Carry factor: funding rate level (if available)
        if funding_rates is not None:
            factors["carry"] = funding_rates.reindex(returns.index).fillna(0)
        else:
            # Proxy: use positive autocorrelation of returns as carry signal
            factors["carry"] = returns.rolling(5).mean().dropna()

        # Size factor: vol spread (proxy for altcoin vs BTC)
        if "volume" in btc_ohlcv.columns:
            norm_vol = btc_ohlcv["volume"] / btc_ohlcv["volume"].rolling(20).mean()
            factors["size"] = (norm_vol - 1).dropna()

        return factors

    def _empty_exposure(self) -> FactorExposure:
        return FactorExposure(
            beta_market=0, beta_vol=0, beta_momentum=0,
            beta_carry=0, beta_size=0, r_squared=0,
            unexplained_alpha=0, alerts=["Insufficient data"],
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
