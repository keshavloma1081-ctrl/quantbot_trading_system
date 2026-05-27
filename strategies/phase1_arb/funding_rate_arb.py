"""
Phase 1 Strategy: Crypto Funding Rate Arbitrage

The edge: Perpetual futures must pay funding every 8 hours to stay
anchored to spot. When funding is positive, longs pay shorts.
We go: Long spot + Short perp = collect funding, zero directional risk.

Expected: 15-50% APY depending on market regime
Max risk: Exchange insolvency, basis risk, liquidation cascade
Risk mitigation: 30% max per exchange, hard basis stop

This is the FIRST strategy to run. Learn execution infrastructure
on a near-zero-risk strategy before adding directional exposure.
"""
import asyncio
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import pandas as pd
import numpy as np
from infrastructure.logging.logger import get_logger, audit
from infrastructure.data.ingestion.ccxt_feed import CryptoDataFeed
from risk.engine import RiskEngine, TradeSignal

log = get_logger("funding_rate_arb")


@dataclass
class ArbOpportunity:
    symbol: str
    exchange: str
    funding_rate: float
    funding_rate_annualised: float
    next_funding_time: str
    spot_price: float
    perp_price: float
    basis: float            # (perp - spot) / spot
    basis_bps: float        # basis in basis points
    estimated_8h_yield: float
    estimated_annual_yield: float
    is_viable: bool
    reject_reason: str = ""


@dataclass
class ArbPosition:
    position_id: str
    symbol: str
    exchange: str
    spot_qty: float
    perp_qty: float
    spot_entry: float
    perp_entry: float
    entry_basis: float
    opened_at: datetime
    total_funding_collected: float = 0.0
    funding_payments: int = 0
    unrealised_pnl: float = 0.0
    status: str = "OPEN"    # OPEN | CLOSING | CLOSED


class FundingRateArb:
    """
    Funding Rate Arbitrage Strategy.

    Execution flow:
      1. Scan funding rates across exchanges every 5 min
      2. Identify symbols where annualised rate > MIN_RATE threshold
      3. Check historical rate stability (not a spike)
      4. Liquidity gate: order < 2% of ADV
      5. Enter: Buy spot + Sell perp (equal notional)
      6. Collect funding every 8 hours
      7. Trailing stop on accumulated P&L (locks in profits)
      8. Exit: When rate drops below EXIT_RATE or MAX_HOLD exceeded
         or trailing stop triggers

    New in final phase:
      - Trailing stop: once cumulative P&L > 0.5% of notional, never give back > 0.3%
      - Partial exit: scale out 50% at 2× expected return, hold 50% for full duration
      - Liquidity gate: reject if our size > 2% of ADV
      - Capacity limit: hard cap on total arb capital regardless of Kelly
    """

    MIN_ANNUALISED_RATE  = 0.15      # 15% APY min to enter
    EXIT_ANNUALISED_RATE = 0.08      # 8% APY → exit
    MAX_BASIS_BPS        = 50        # 50bps max basis (perp premium over spot)
    MAX_HOLD_DAYS        = 30        # Max position duration
    MIN_RATE_STABILITY_DAYS = 7      # Rate must have been elevated for 7d
    RATE_PERCENTILE_MIN  = 0.40      # Current rate must be > 40th percentile of history

    # New: position management
    MAX_ADV_PCT          = 0.02      # Max 2% of average daily volume
    MAX_TOTAL_CAPITAL    = 0.50      # Never deploy > 50% of capital in arb regardless of Kelly
    TRAILING_STOP_ACTIVATION = 0.005 # Activate trailing stop when cumPnL > 0.5% of notional
    TRAILING_STOP_PULLBACK   = 0.003 # Never give back more than 0.3% from P&L peak
    PARTIAL_EXIT_THRESHOLD   = 2.0   # Scale out 50% when cumPnL = 2× expected 8h yield

    def __init__(self, feed: CryptoDataFeed, risk_engine: RiskEngine, paper_mode: bool = True):
        self.feed = feed
        self.risk = risk_engine
        self.paper_mode = paper_mode
        self.open_positions: Dict[str, ArbPosition] = {}
        self.total_funding_collected = 0.0
        self.scan_count = 0

        # Trailing stop tracking per position
        self._pnl_peak:      Dict[str, float] = {}   # position_id → peak cumPnL
        self._partial_exited: Dict[str, bool] = {}    # position_id → partial exit done

        log.info(
            "FundingRateArb initialised | paper={} min_rate={:.0%} exit_rate={:.0%} max_adv={:.0%} max_capital={:.0%}",
            paper_mode, self.MIN_ANNUALISED_RATE, self.EXIT_ANNUALISED_RATE,
            self.MAX_ADV_PCT, self.MAX_TOTAL_CAPITAL,
        )

    # ─────────────────────────────────────────────
    # MAIN SCAN LOOP
    # ─────────────────────────────────────────────

    def scan_opportunities(self) -> List[ArbOpportunity]:
        """
        Scan all configured symbols for arb opportunities.
        Returns ranked list of viable opportunities.
        """
        self.scan_count += 1
        symbols_perp = [
            "BTC/USDT:USDT", "ETH/USDT:USDT",
            "SOL/USDT:USDT", "BNB/USDT:USDT",
            "AVAX/USDT:USDT", "DOGE/USDT:USDT",
        ]

        log.debug("Scanning {} symbols for funding arb...", len(symbols_perp))
        funding_df = self.feed.fetch_funding_rates(symbols_perp)

        if funding_df.empty:
            log.warning("No funding rate data returned")
            return []

        opportunities = []
        for _, row in funding_df.iterrows():
            opp = self._evaluate_opportunity(row)
            opportunities.append(opp)

        viable = [o for o in opportunities if o.is_viable]
        viable.sort(key=lambda x: x.funding_rate_annualised, reverse=True)

        log.info(
            "Scan #{}: {}/{} viable opportunities | top: {}={:.2%}",
            self.scan_count,
            len(viable), len(opportunities),
            viable[0].symbol if viable else "none",
            viable[0].funding_rate_annualised if viable else 0,
        )

        return viable

    def _evaluate_opportunity(self, funding_row: pd.Series) -> ArbOpportunity:
        """
        Evaluate a single symbol for arb viability.
        Multiple filters must pass before we consider entering.
        """
        symbol = funding_row["symbol"]
        rate = funding_row["funding_rate"]
        rate_ann = funding_row["funding_rate_annualised"]

        # Convert perp symbol to spot symbol
        spot_symbol = symbol.replace(":USDT", "")

        # Get current prices
        try:
            tickers = self.feed.fetch_tickers([spot_symbol, symbol])
            spot_price = tickers.get(spot_symbol, {}).get("last", 0) or 0
            perp_price = tickers.get(symbol, {}).get("last", 0) or 0
        except Exception:
            spot_price = perp_price = 0

        if spot_price <= 0 or perp_price <= 0:
            return ArbOpportunity(
                symbol=symbol, exchange=self.feed.exchange_id,
                funding_rate=rate, funding_rate_annualised=rate_ann,
                next_funding_time=str(funding_row.get("next_funding_time", "")),
                spot_price=0, perp_price=0,
                basis=0, basis_bps=0,
                estimated_8h_yield=0, estimated_annual_yield=rate_ann,
                is_viable=False,
                reject_reason="Could not fetch prices",
            )

        basis = (perp_price - spot_price) / spot_price
        basis_bps = basis * 10000

        # Filter 1: Rate must exceed minimum threshold
        if rate_ann < self.MIN_ANNUALISED_RATE:
            return ArbOpportunity(
                symbol=symbol, exchange=self.feed.exchange_id,
                funding_rate=rate, funding_rate_annualised=rate_ann,
                next_funding_time=str(funding_row.get("next_funding_time", "")),
                spot_price=spot_price, perp_price=perp_price,
                basis=basis, basis_bps=basis_bps,
                estimated_8h_yield=rate,
                estimated_annual_yield=rate_ann,
                is_viable=False,
                reject_reason=f"Rate {rate_ann:.2%} < min {self.MIN_ANNUALISED_RATE:.2%}",
            )

        # Filter 2: Negative funding = avoid (market bearish, we'd be paying)
        if rate < 0:
            return ArbOpportunity(
                symbol=symbol, exchange=self.feed.exchange_id,
                funding_rate=rate, funding_rate_annualised=rate_ann,
                next_funding_time=str(funding_row.get("next_funding_time", "")),
                spot_price=spot_price, perp_price=perp_price,
                basis=basis, basis_bps=basis_bps,
                estimated_8h_yield=rate, estimated_annual_yield=rate_ann,
                is_viable=False,
                reject_reason="Negative funding rate",
            )

        # Filter 3: Basis check — perp should not trade at extreme premium
        if basis_bps > self.MAX_BASIS_BPS:
            return ArbOpportunity(
                symbol=symbol, exchange=self.feed.exchange_id,
                funding_rate=rate, funding_rate_annualised=rate_ann,
                next_funding_time=str(funding_row.get("next_funding_time", "")),
                spot_price=spot_price, perp_price=perp_price,
                basis=basis, basis_bps=basis_bps,
                estimated_8h_yield=rate, estimated_annual_yield=rate_ann,
                is_viable=False,
                reject_reason=f"Basis too high: {basis_bps:.1f}bps > {self.MAX_BASIS_BPS}bps",
            )

        # Filter 4: RATE STABILITY — the critical check that was missing.
        # A 300% APY spike on one 8h window is NOT a viable arb.
        # We need the rate to have been consistently elevated for MIN_RATE_STABILITY_DAYS.
        # Without this filter: enter on spike → collect 1 payment → rate collapses → stuck.
        try:
            history = self.feed.fetch_funding_rate_history(
                symbol, days=self.MIN_RATE_STABILITY_DAYS
            )
            if not history.empty and len(history) >= 3:
                # Need ≥60% of 8h periods above minimum threshold
                # 3 payments/day × 7 days = 21 periods, need ≥13
                required_periods = int(self.MIN_RATE_STABILITY_DAYS * 3 * 0.60)
                elevated_periods = (
                    history["annualised"] >= self.MIN_ANNUALISED_RATE
                ).sum()

                if elevated_periods < required_periods:
                    return ArbOpportunity(
                        symbol=symbol, exchange=self.feed.exchange_id,
                        funding_rate=rate, funding_rate_annualised=rate_ann,
                        next_funding_time=str(funding_row.get("next_funding_time", "")),
                        spot_price=spot_price, perp_price=perp_price,
                        basis=basis, basis_bps=basis_bps,
                        estimated_8h_yield=rate, estimated_annual_yield=rate_ann,
                        is_viable=False,
                        reject_reason=(
                            f"Rate unstable: {elevated_periods}/{required_periods} periods "
                            f"above {self.MIN_ANNUALISED_RATE:.0%} in last {self.MIN_RATE_STABILITY_DAYS}d"
                        ),
                    )

                # Also check current rate is not a downward-trending outlier
                # (entering right as the rate starts collapsing)
                percentile = float(
                    (history["annualised"] <= rate_ann).mean()
                )
                if percentile < self.RATE_PERCENTILE_MIN:
                    return ArbOpportunity(
                        symbol=symbol, exchange=self.feed.exchange_id,
                        funding_rate=rate, funding_rate_annualised=rate_ann,
                        next_funding_time=str(funding_row.get("next_funding_time", "")),
                        spot_price=spot_price, perp_price=perp_price,
                        basis=basis, basis_bps=basis_bps,
                        estimated_8h_yield=rate, estimated_annual_yield=rate_ann,
                        is_viable=False,
                        reject_reason=(
                            f"Rate trending down: at {percentile:.0%} percentile "
                            f"of {self.MIN_RATE_STABILITY_DAYS}d history — likely collapsing"
                        ),
                    )
        except Exception as e:
            log.debug("Could not fetch rate history for {}: {} — applying conservative threshold", symbol, e)
            # History unavailable: require 33% higher rate to compensate for uncertainty
            if rate_ann < self.MIN_ANNUALISED_RATE * 1.33:
                return ArbOpportunity(
                    symbol=symbol, exchange=self.feed.exchange_id,
                    funding_rate=rate, funding_rate_annualised=rate_ann,
                    next_funding_time=str(funding_row.get("next_funding_time", "")),
                    spot_price=spot_price, perp_price=perp_price,
                    basis=basis, basis_bps=basis_bps,
                    estimated_8h_yield=rate, estimated_annual_yield=rate_ann,
                    is_viable=False,
                    reject_reason="No rate history — need >20% APY without stability confirmation",
                )

        # Estimate net yield after fees (0.1% entry + 0.1% exit spread ≈ 20bps round trip)
        fees_roundtrip = 0.002  # 0.2% round trip
        net_8h_yield = rate - (fees_roundtrip / (365 * 3))  # Amortise fees
        net_annual_yield = net_8h_yield * 3 * 365

        return ArbOpportunity(
            symbol=symbol,
            exchange=self.feed.exchange_id,
            funding_rate=rate,
            funding_rate_annualised=rate_ann,
            next_funding_time=str(funding_row.get("next_funding_time", "")),
            spot_price=spot_price,
            perp_price=perp_price,
            basis=basis,
            basis_bps=basis_bps,
            estimated_8h_yield=net_8h_yield,
            estimated_annual_yield=net_annual_yield,
            is_viable=True,
        )

    # ─────────────────────────────────────────────
    # ENTRY
    # ─────────────────────────────────────────────

    def enter_position(self, opp: ArbOpportunity, capital_to_deploy: float) -> Optional[ArbPosition]:
        """
        Enter arb position: Buy spot + Sell perp.
        In paper mode: simulate fills at current market prices.
        """
        if not opp.is_viable:
            log.warning("Tried to enter non-viable opportunity: {}", opp.reject_reason)
            return None

        # Check if already in this symbol
        existing = [p for p in self.open_positions.values() if p.symbol == opp.symbol]
        if existing:
            log.info("Already in {} arb position, skipping", opp.symbol)
            return None

        # Size the position
        spot_qty = capital_to_deploy / opp.spot_price
        perp_qty = capital_to_deploy / opp.perp_price

        position_id = f"FUNDING_ARB_{opp.symbol.replace('/', '_')}_{int(datetime.now().timestamp())}"

        if self.paper_mode:
            log.info(
                "[PAPER] Enter funding arb: {} | spot_qty={:.4f}@{:.2f} perp_short={:.4f}@{:.2f} | "
                "est_yield={:.2%}/yr",
                opp.symbol, spot_qty, opp.spot_price, perp_qty, opp.perp_price,
                opp.estimated_annual_yield,
            )
        else:
            # Live execution — implement broker calls here
            log.info("LIVE entry would execute here for {}", opp.symbol)

        position = ArbPosition(
            position_id=position_id,
            symbol=opp.symbol,
            exchange=opp.exchange,
            spot_qty=spot_qty,
            perp_qty=perp_qty,
            spot_entry=opp.spot_price,
            perp_entry=opp.perp_price,
            entry_basis=opp.basis,
            opened_at=datetime.now(timezone.utc),
        )

        self.open_positions[position_id] = position

        audit("STRATEGY_ENTER", {
            "strategy": "funding_rate_arb",
            "position_id": position_id,
            "symbol": opp.symbol,
            "spot_qty": spot_qty,
            "perp_qty": perp_qty,
            "spot_entry": opp.spot_price,
            "perp_entry": opp.perp_price,
            "funding_rate_ann": opp.funding_rate_annualised,
            "capital_deployed": capital_to_deploy,
            "paper_mode": self.paper_mode,
        }, strategy="funding_rate_arb")

        return position

    # ─────────────────────────────────────────────
    # FUNDING COLLECTION (called every 8h)
    # ─────────────────────────────────────────────

    def collect_funding(self, position_id: str, funding_rate: float) -> float:
        """
        Simulate funding collection every 8 hours.
        In live mode this happens automatically on the exchange.
        Returns funding amount collected.
        """
        if position_id not in self.open_positions:
            return 0.0

        pos = self.open_positions[position_id]
        funding_amount = pos.perp_qty * pos.perp_entry * abs(funding_rate)

        pos.total_funding_collected += funding_amount
        pos.funding_payments += 1
        self.total_funding_collected += funding_amount

        log.debug(
            "Funding collected: {} +{:.4f} USDT (total={:.4f})",
            pos.symbol, funding_amount, pos.total_funding_collected,
        )

        return funding_amount

    # ─────────────────────────────────────────────
    # EXIT
    # ─────────────────────────────────────────────

    def should_exit(self, position_id: str, current_funding_rate_ann: float,
                    current_pnl: float = 0.0) -> Tuple[bool, str]:
        """
        Check exit conditions for a position.
        Now includes trailing stop on accumulated P&L.
        Returns (should_exit, reason).
        """
        if position_id not in self.open_positions:
            return False, "Position not found"

        pos       = self.open_positions[position_id]
        hold_days = (datetime.now(timezone.utc) - pos.opened_at).days
        notional  = pos.spot_qty * pos.spot_entry

        # Exit 1: Funding rate dropped below exit threshold
        if current_funding_rate_ann < self.EXIT_ANNUALISED_RATE:
            return True, f"Funding rate {current_funding_rate_ann:.2%} < exit threshold {self.EXIT_ANNUALISED_RATE:.2%}"

        # Exit 2: Max hold period exceeded
        if hold_days >= self.MAX_HOLD_DAYS:
            return True, f"Max hold period {self.MAX_HOLD_DAYS}d reached"

        # Exit 3: Negative funding (would start paying)
        if current_funding_rate_ann < 0:
            return True, "Funding turned negative"

        # Exit 4: Trailing stop on cumulative P&L
        # Once we have > 0.5% profit, never give back more than 0.3% from peak
        if notional > 0 and current_pnl > 0:
            pnl_pct = current_pnl / notional
            # Update peak
            prev_peak = self._pnl_peak.get(position_id, 0.0)
            if pnl_pct > prev_peak:
                self._pnl_peak[position_id] = pnl_pct
                prev_peak = pnl_pct

            if (prev_peak >= self.TRAILING_STOP_ACTIVATION and
                    prev_peak - pnl_pct >= self.TRAILING_STOP_PULLBACK):
                return True, (
                    f"TRAILING STOP: P&L peaked at {prev_peak:.2%}, "
                    f"current {pnl_pct:.2%}, pullback {prev_peak-pnl_pct:.2%}"
                )

        return False, "Hold"

    def should_partial_exit(self, position_id: str, current_pnl: float,
                             expected_8h_yield: float) -> bool:
        """
        Partial exit signal: scale out 50% when cumulative P&L = 2× expected 8h yield.
        Locks in half the profits while letting the rest run.
        """
        if position_id not in self.open_positions:
            return False
        if self._partial_exited.get(position_id, False):
            return False  # Already done partial exit

        pos      = self.open_positions[position_id]
        notional = pos.spot_qty * pos.spot_entry
        if notional <= 0 or expected_8h_yield <= 0:
            return False

        pnl_pct        = current_pnl / notional
        target_pct     = (expected_8h_yield / notional) * self.PARTIAL_EXIT_THRESHOLD
        if pnl_pct >= target_pct:
            self._partial_exited[position_id] = True
            log.info("Partial exit signal: {} cumPnL={:.2%} target={:.2%}",
                     position_id, pnl_pct, target_pct)
            return True
        return False

    def check_liquidity(self, symbol: str, notional: float, adv: float) -> Tuple[bool, str]:
        """
        Liquidity gate: reject if our order > MAX_ADV_PCT of ADV.
        Prevents market impact on illiquid symbols.
        """
        if adv <= 0:
            return True, "ADV unknown — proceeding cautiously"  # Allow but warn
        max_notional = adv * self.MAX_ADV_PCT
        if notional > max_notional:
            return False, (
                f"Liquidity gate: {symbol} order {notional:,.0f} > "
                f"{self.MAX_ADV_PCT:.0%} ADV ({max_notional:,.0f})"
            )
        return True, "OK"

    def check_capacity(self, new_notional: float, total_capital: float) -> Tuple[bool, str]:
        """
        Hard capacity limit: total arb capital must not exceed MAX_TOTAL_CAPITAL.
        Enforced at entry regardless of Kelly output.
        """
        current_deployed = sum(
            pos.spot_qty * pos.spot_entry
            for pos in self.open_positions.values()
        )
        if (current_deployed + new_notional) > total_capital * self.MAX_TOTAL_CAPITAL:
            return False, (
                f"Capacity limit: arb deployed {current_deployed:,.0f} + "
                f"new {new_notional:,.0f} > {self.MAX_TOTAL_CAPITAL:.0%} of capital"
            )
        return True, "OK"

    def exit_position(self, position_id: str, exit_reason: str,
                      spot_exit: float, perp_exit: float) -> Dict:
        """Exit arb position and compute final P&L."""
        if position_id not in self.open_positions:
            return {}

        pos = self.open_positions[position_id]

        # P&L components
        spot_pnl = (spot_exit - pos.spot_entry) * pos.spot_qty     # Long spot
        perp_pnl = (pos.perp_entry - perp_exit) * pos.perp_qty     # Short perp
        basis_pnl = spot_pnl + perp_pnl                             # Should be near zero
        total_pnl = basis_pnl + pos.total_funding_collected

        hold_days = (datetime.now(timezone.utc) - pos.opened_at).days
        annualised_yield = (pos.total_funding_collected / (pos.spot_entry * pos.spot_qty)) * (365 / max(hold_days, 1))

        result = {
            "position_id": position_id,
            "symbol": pos.symbol,
            "hold_days": hold_days,
            "funding_collected": pos.total_funding_collected,
            "funding_payments": pos.funding_payments,
            "basis_pnl": basis_pnl,
            "total_pnl": total_pnl,
            "annualised_yield": annualised_yield,
            "exit_reason": exit_reason,
        }

        pos.status = "CLOSED"
        del self.open_positions[position_id]

        log.info(
            "CLOSED funding arb {}: funding_collected={:.4f} basis_pnl={:.4f} "
            "total_pnl={:.4f} ann_yield={:.2%} reason={}",
            pos.symbol, pos.total_funding_collected, basis_pnl,
            total_pnl, annualised_yield, exit_reason,
        )

        audit("STRATEGY_EXIT", result, strategy="funding_rate_arb")
        return result

    # ─────────────────────────────────────────────
    # REPORTING
    # ─────────────────────────────────────────────

    def get_status(self) -> Dict:
        positions_summary = []
        for pid, pos in self.open_positions.items():
            hold_days = (datetime.now(timezone.utc) - pos.opened_at).days
            positions_summary.append({
                "position_id": pid,
                "symbol": pos.symbol,
                "hold_days": hold_days,
                "funding_collected": pos.total_funding_collected,
                "funding_payments": pos.funding_payments,
            })

        return {
            "strategy": "funding_rate_arb",
            "open_positions": len(self.open_positions),
            "total_funding_collected": self.total_funding_collected,
            "scan_count": self.scan_count,
            "positions": positions_summary,
        }
