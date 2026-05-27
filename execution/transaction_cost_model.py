"""
Transaction Cost Model (TCM)

Every backtest without a real cost model is fiction.
This module provides per-trade cost estimation including:

  1. Bid-ask spread cost       — half-spread paid on market orders
  2. Market impact (Kyle λ)    — price moves against you as you trade
  3. Timing cost               — opportunity cost of not trading instantly
  4. Commission                — exchange fees (maker vs taker)
  5. Slippage tracking         — actual vs expected fill, fed back for calibration

Kyle's Lambda:
  Δp = λ × Q (signed order flow)
  λ = σ / (2 × √ADV)   where σ = daily vol, ADV = avg daily volume

  Intuition: if you trade 1% of daily volume, price moves λ% against you.
  Large positions on illiquid symbols = large market impact.

Usage:
    tcm = TransactionCostModel()
    cost = tcm.estimate("BTC/USDT", side="BUY", quantity=0.5,
                         price=65000, orderbook=ob_snapshot)
    # Returns: total_cost_bps, breakdown dict
"""
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass, field
from pathlib import Path
import json

from infrastructure.logging.logger import get_logger, audit

log = get_logger("transaction_cost_model")

CACHE_FILE = Path("./data_cache/tcm_params.json")


@dataclass
class CostEstimate:
    symbol: str
    side: str
    quantity: float
    price: float
    notional: float

    spread_bps: float         # Half-spread cost
    impact_bps: float         # Kyle lambda market impact
    commission_bps: float     # Exchange fee
    timing_bps: float         # Timing/opportunity cost (for limit orders)
    total_bps: float          # Sum of all costs

    total_cost: float         # In quote currency (USDT/INR)
    slippage_pct: float       # total_bps / 10000

    kyle_lambda: float        # Estimated lambda for this symbol
    adv_estimate: float       # Estimated average daily volume
    volume_participation: float  # Our order as % of ADV

    timestamp: str = ""
    notes: str = ""


@dataclass
class FillRecord:
    """Actual fill for slippage tracking and model calibration."""
    symbol: str
    side: str
    quantity: float
    expected_price: float     # Mid-price at order submission
    actual_fill_price: float
    actual_slippage_bps: float
    estimated_slippage_bps: float
    timestamp: str
    strategy: str


class TransactionCostModel:
    """
    Realistic transaction cost estimation and tracking.
    Calibrates itself over time using actual fill records.
    """

    # Default commission rates (exchange-specific)
    COMMISSION = {
        "binance_taker": 0.0010,   # 10bps taker
        "binance_maker": 0.0002,   # 2bps maker (rebate-eligible)
        "okx_taker":     0.0008,
        "okx_maker":     0.0002,
        "nse_equity":    0.0003,   # 3bps + STT
        "nse_options":   0.0005,
    }

    # Typical ADV estimates (USDT) for sizing
    ADV_ESTIMATES = {
        "BTC/USDT":  2_000_000_000,   # $2B/day
        "ETH/USDT":  1_000_000_000,
        "SOL/USDT":  500_000_000,
        "BNB/USDT":  400_000_000,
        "default":   100_000_000,
    }

    def __init__(self, exchange: str = "binance"):
        self.exchange     = exchange
        self.fill_records: List[FillRecord] = []
        self.kyle_lambdas: Dict[str, float] = {}
        self.spread_history: Dict[str, List[float]] = {}
        self._load_cached_params()

    # ── Main Estimate ────────────────────────────────────

    def estimate(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        orderbook: Optional[Dict] = None,
        order_type: str = "MARKET",
        ohlcv: Optional[pd.DataFrame] = None,
    ) -> CostEstimate:
        """
        Estimate total transaction cost for a proposed trade.

        Args:
            symbol:     Trading pair
            side:       BUY or SELL
            quantity:   Order size (base currency units)
            price:      Current mid-price
            orderbook:  Live orderbook snapshot (for spread)
            order_type: MARKET or LIMIT
            ohlcv:      Recent OHLCV for vol/volume estimation

        Returns:
            CostEstimate with full breakdown
        """
        notional = quantity * price

        # 1. Spread cost
        spread_bps = self._estimate_spread(symbol, orderbook)

        # 2. Kyle lambda market impact
        kyle_lambda, adv = self._get_kyle_lambda(symbol, ohlcv)
        vol_participation = notional / max(adv, 1)
        impact_bps = kyle_lambda * vol_participation * 10000

        # 3. Commission
        if order_type == "LIMIT":
            commission_rate = self.COMMISSION.get(f"{self.exchange}_maker", 0.0002)
        else:
            commission_rate = self.COMMISSION.get(f"{self.exchange}_taker", 0.0010)
        commission_bps = commission_rate * 10000

        # 4. Timing cost (LIMIT orders wait → price may move)
        timing_bps = 2.0 if order_type == "LIMIT" else 0.0

        # 5. Calibration adjustment from historical fills
        calib_adj = self._get_calibration_adjustment(symbol)

        total_bps = spread_bps + impact_bps + commission_bps + timing_bps + calib_adj
        total_cost = notional * total_bps / 10000

        estimate = CostEstimate(
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=price,
            notional=notional,
            spread_bps=round(spread_bps, 2),
            impact_bps=round(impact_bps, 2),
            commission_bps=round(commission_bps, 2),
            timing_bps=round(timing_bps, 2),
            total_bps=round(total_bps, 2),
            total_cost=round(total_cost, 4),
            slippage_pct=total_bps / 10000,
            kyle_lambda=kyle_lambda,
            adv_estimate=adv,
            volume_participation=vol_participation,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

        log.debug(
            "TCM {}: spread={:.1f} impact={:.1f} comm={:.1f} TOTAL={:.1f}bps = {:.4f}",
            symbol, spread_bps, impact_bps, commission_bps, total_bps, total_cost,
        )

        return estimate

    # ── Kyle Lambda ──────────────────────────────────────

    def _get_kyle_lambda(
        self,
        symbol: str,
        ohlcv: Optional[pd.DataFrame] = None,
    ) -> Tuple[float, float]:
        """
        Estimate Kyle's lambda for price impact.

        λ = σ_daily / (2 × √ADV)

        Higher lambda = more price impact per unit traded.
        Illiquid symbols have much higher lambda.
        """
        adv = self.ADV_ESTIMATES.get(symbol, self.ADV_ESTIMATES["default"])

        if ohlcv is not None and len(ohlcv) >= 20:
            # Use actual vol and volume from data
            close = ohlcv["close"]
            returns = np.log(close / close.shift(1)).dropna()
            daily_vol = float(returns.std())  # Daily vol in decimal

            if "volume" in ohlcv.columns:
                # Volume in base currency → convert to notional
                adv_base = float(ohlcv["volume"].tail(20).mean())
                adv = adv_base * float(close.iloc[-1])
        else:
            # Use default vol estimate
            daily_vol = 0.025  # 2.5% daily vol (conservative for crypto)

        # Kyle lambda: σ / (2√ADV)
        lambda_val = daily_vol / (2 * np.sqrt(max(adv, 1e6)))

        # Cache it
        self.kyle_lambdas[symbol] = lambda_val
        return lambda_val, adv

    # ── Spread Estimation ─────────────────────────────────

    def _estimate_spread(
        self,
        symbol: str,
        orderbook: Optional[Dict] = None,
    ) -> float:
        """Estimate bid-ask half-spread in bps."""
        if orderbook and orderbook.get("spread_bps"):
            raw_spread = float(orderbook["spread_bps"])
            half_spread = raw_spread / 2

            # Update rolling history
            if symbol not in self.spread_history:
                self.spread_history[symbol] = []
            self.spread_history[symbol].append(half_spread)
            if len(self.spread_history[symbol]) > 100:
                self.spread_history[symbol].pop(0)

            return half_spread

        # Use cached historical average
        if symbol in self.spread_history and self.spread_history[symbol]:
            return np.mean(self.spread_history[symbol])

        # Default estimates by symbol tier
        defaults = {
            "BTC/USDT": 1.5, "ETH/USDT": 2.0, "BNB/USDT": 3.0,
            "SOL/USDT": 4.0, "default": 8.0,
        }
        return defaults.get(symbol, defaults["default"])

    # ── Calibration ──────────────────────────────────────

    def record_fill(
        self,
        symbol: str,
        side: str,
        quantity: float,
        expected_price: float,
        actual_fill_price: float,
        strategy: str = "",
    ) -> FillRecord:
        """
        Record actual fill for model calibration.
        Call after every completed order fill.
        """
        actual_slip_bps = (
            abs(actual_fill_price - expected_price) / expected_price * 10000
        )
        if side == "BUY" and actual_fill_price < expected_price:
            actual_slip_bps = -actual_slip_bps  # Positive slippage (got better price)

        record = FillRecord(
            symbol=symbol,
            side=side,
            quantity=quantity,
            expected_price=expected_price,
            actual_fill_price=actual_fill_price,
            actual_slippage_bps=actual_slip_bps,
            estimated_slippage_bps=0.0,  # Will be updated
            timestamp=datetime.now(timezone.utc).isoformat(),
            strategy=strategy,
        )

        self.fill_records.append(record)
        if len(self.fill_records) > 1000:
            self.fill_records.pop(0)

        log.debug(
            "Fill recorded: {} {} actual_slip={:.1f}bps",
            symbol, side, actual_slip_bps,
        )
        return record

    def _get_calibration_adjustment(self, symbol: str) -> float:
        """
        Adjustment factor based on historical fill accuracy.
        If we've been systematically underestimating, add a buffer.
        """
        recent = [
            r for r in self.fill_records[-50:]
            if r.symbol == symbol and r.estimated_slippage_bps > 0
        ]
        if len(recent) < 10:
            return 0.0

        errors = [r.actual_slippage_bps - r.estimated_slippage_bps for r in recent]
        mean_error = np.mean(errors)

        # If systematically underestimating by > 2bps, add that as buffer
        return max(0.0, mean_error - 2.0)

    def get_cost_report(self) -> Dict:
        """Summary of actual transaction costs."""
        if not self.fill_records:
            return {"fills": 0, "avg_slippage_bps": 0}

        slippages = [r.actual_slippage_bps for r in self.fill_records]
        by_symbol: Dict[str, List] = {}
        for r in self.fill_records:
            by_symbol.setdefault(r.symbol, []).append(r.actual_slippage_bps)

        return {
            "fills":              len(self.fill_records),
            "avg_slippage_bps":   round(np.mean(slippages), 2),
            "p95_slippage_bps":   round(np.percentile(slippages, 95), 2),
            "total_cost_estimate": round(
                sum(r.quantity * abs(r.actual_fill_price - r.expected_price)
                    for r in self.fill_records), 2
            ),
            "by_symbol": {
                sym: round(np.mean(slips), 2)
                for sym, slips in by_symbol.items()
            },
        }

    def _load_cached_params(self):
        if CACHE_FILE.exists():
            try:
                with open(CACHE_FILE) as f:
                    data = json.load(f)
                self.kyle_lambdas    = data.get("kyle_lambdas", {})
                self.spread_history  = data.get("spread_history", {})
                log.debug("TCM params loaded from cache")
            except Exception:
                pass

    def save_params(self):
        with open(CACHE_FILE, "w") as f:
            json.dump({
                "kyle_lambdas":   self.kyle_lambdas,
                "spread_history": {k: v[-20:] for k, v in self.spread_history.items()},
            }, f)
