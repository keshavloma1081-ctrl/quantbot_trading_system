"""
Phase 2 Strategy: NSE Options Theta Decay (Iron Condor / Short Strangle)

The edge: ~70% of NSE weekly options expire worthless.
Theta (time decay) accelerates sharply in the last 4 days before expiry.
We sell that decay and manage the risk.

Structure:
  Base: Short Strangle (sell OTM call + OTM put, delta ~0.15 each)
  Hedged: Iron Condor (add long wings 100-150pts further out)
  Benefit: Caps max loss, allows higher position sizing

Capital at risk (Iron Condor):
  Max loss = (wing width - premium received) × lot size × lots
  Typical: ₹5,000 max loss per spread for ₹2,000 premium received

Greeks management:
  Delta: Hedge when portfolio delta > ±30 (buy/sell underlying futures)
  Gamma: Close early if gamma risk exceeds threshold near expiry
  Theta: Target +₹500-2000/day theta collection
  Vega: Reduce size when VIX > 20 (elevated vol = dangerous for short vol)

Risk rules (non-negotiable):
  1. NEVER carry naked short options overnight into RBI/Fed day
  2. Hard stop if underlying moves > 1.5× expected move (IV-implied)
  3. Close entire position if loss > 2× premium collected
  4. No new entries on expiry day (gamma risk too high)
  5. Reduce size by 50% when VIX > 18

Note on data: This module uses a simplified BS model for paper trading.
For live trading you need real NSE option chain data (NSEpy or Dhan API).
"""
import numpy as np
import pandas as pd
from datetime import datetime, date, timezone, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from scipy.stats import norm
from scipy.optimize import brentq

from infrastructure.logging.logger import get_logger, audit

log = get_logger("options_theta")


# ─────────────────────────────────────────────
# BLACK-SCHOLES ENGINE
# ─────────────────────────────────────────────

class BlackScholes:
    """
    Black-Scholes option pricing and Greeks.
    Used for paper trading simulation.
    In production: use actual NSE market prices.
    """

    @staticmethod
    def d1(S, K, T, r, sigma):
        if T <= 0 or sigma <= 0:
            return 0
        return (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))

    @staticmethod
    def d2(S, K, T, r, sigma):
        if T <= 0 or sigma <= 0:
            return 0
        return BlackScholes.d1(S, K, T, r, sigma) - sigma * np.sqrt(T)

    @classmethod
    def call_price(cls, S, K, T, r, sigma):
        if T <= 0:
            return max(0, S - K)
        d1 = cls.d1(S, K, T, r, sigma)
        d2 = cls.d2(S, K, T, r, sigma)
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

    @classmethod
    def put_price(cls, S, K, T, r, sigma):
        if T <= 0:
            return max(0, K - S)
        d1 = cls.d1(S, K, T, r, sigma)
        d2 = cls.d2(S, K, T, r, sigma)
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

    @classmethod
    def greeks(cls, S, K, T, r, sigma, option_type="call"):
        """Returns dict of all Greeks."""
        if T <= 0 or sigma <= 0:
            return {"delta": 0, "gamma": 0, "theta": 0, "vega": 0, "price": 0}

        d1 = cls.d1(S, K, T, r, sigma)
        d2 = cls.d2(S, K, T, r, sigma)

        gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
        vega = S * norm.pdf(d1) * np.sqrt(T) / 100  # Per 1% vol change

        if option_type == "call":
            delta = norm.cdf(d1)
            theta = (-(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
                     - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
            price = cls.call_price(S, K, T, r, sigma)
        else:
            delta = norm.cdf(d1) - 1
            theta = (-(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
                     + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
            price = cls.put_price(S, K, T, r, sigma)

        return {
            "price": price,
            "delta": delta,
            "gamma": gamma,
            "theta": theta,     # Daily theta (positive = decay per day for holder)
            "vega": vega,
        }

    @classmethod
    def implied_vol(cls, market_price, S, K, T, r, option_type="call"):
        """Compute implied volatility from market price using Brent's method."""
        if T <= 0 or market_price <= 0:
            return 0.0
        intrinsic = max(0, S - K) if option_type == "call" else max(0, K - S)
        if market_price <= intrinsic:
            return 0.0
        try:
            def objective(sigma):
                if option_type == "call":
                    return cls.call_price(S, K, T, r, sigma) - market_price
                return cls.put_price(S, K, T, r, sigma) - market_price
            iv = brentq(objective, 0.001, 5.0, xtol=1e-6, maxiter=100)
            return iv
        except Exception:
            return 0.0

    @staticmethod
    def expected_move(S, sigma, T_days):
        """1σ expected move over T days."""
        return S * sigma * np.sqrt(T_days / 365)


# ─────────────────────────────────────────────
# OPTION CHAIN SIMULATOR
# ─────────────────────────────────────────────

class NiftyOptionChain:
    """
    Simulates NSE Nifty option chain for paper trading.
    Generates strikes at 50pt intervals (standard NSE spacing).
    
    In production: replace with real NSEpy or Dhan API data.
    """

    NIFTY_LOT_SIZE = 50     # Nifty lot = 50 units
    STRIKE_INTERVAL = 50    # NSE strike spacing in points
    RISK_FREE_RATE = 0.065  # ~6.5% India risk-free rate

    def __init__(self, spot: float, iv: float = 0.14, days_to_expiry: int = 5):
        self.spot = spot
        self.iv = iv
        self.dte = days_to_expiry
        self.T = days_to_expiry / 365.0
        self.bs = BlackScholes()

    def get_atm_strike(self) -> float:
        """Nearest 50-point strike to current spot."""
        return round(self.spot / self.STRIKE_INTERVAL) * self.STRIKE_INTERVAL

    def get_strikes(self, n_each_side: int = 10) -> List[float]:
        """Get list of available strikes."""
        atm = self.get_atm_strike()
        return [atm + i * self.STRIKE_INTERVAL for i in range(-n_each_side, n_each_side + 1)]

    def get_option_chain(self) -> pd.DataFrame:
        """Full option chain with prices and Greeks for all strikes."""
        strikes = self.get_strikes(15)
        rows = []
        for K in strikes:
            call_g = self.bs.greeks(self.spot, K, self.T, self.RISK_FREE_RATE, self.iv, "call")
            put_g = self.bs.greeks(self.spot, K, self.T, self.RISK_FREE_RATE, self.iv, "put")
            rows.append({
                "strike": K,
                "moneyness": (K - self.spot) / self.spot,
                "call_price": call_g["price"],
                "put_price": put_g["price"],
                "call_delta": call_g["delta"],
                "put_delta": put_g["delta"],
                "call_gamma": call_g["gamma"],
                "put_gamma": put_g["gamma"],
                "call_theta": call_g["theta"],
                "put_theta": put_g["theta"],
                "call_vega": call_g["vega"],
                "put_vega": put_g["vega"],
                "iv": self.iv,
            })
        return pd.DataFrame(rows)

    def find_delta_strike(self, target_delta: float, option_type: str = "call") -> Tuple[float, Dict]:
        """Find strike closest to target delta (e.g., 0.15 for OTM options)."""
        chain = self.get_option_chain()
        delta_col = f"{option_type}_delta"

        if option_type == "call":
            diff = (chain[delta_col] - target_delta).abs()
        else:
            diff = (chain[delta_col] - (-target_delta)).abs()  # Puts have negative delta

        idx = diff.idxmin()
        row = chain.iloc[idx]
        strike = row["strike"]
        greeks = self.bs.greeks(self.spot, strike, self.T,
                                 self.RISK_FREE_RATE, self.iv, option_type)
        return strike, greeks


# ─────────────────────────────────────────────
# IRON CONDOR POSITION
# ─────────────────────────────────────────────

@dataclass
class IronCondorPosition:
    """
    Iron Condor = Short Strangle + Long wings

    Structure:
      Long put at K1 (lowest)
      Short put at K2
      Short call at K3
      Long call at K4 (highest)
      K1 < K2 < spot < K3 < K4

    Max profit = premium collected (all options expire OTM)
    Max loss = (K2 - K1) × lot_size - premium
    """
    position_id: str
    underlying: str
    expiry_date: date
    spot_at_entry: float
    iv_at_entry: float
    dte_at_entry: int
    lots: int
    lot_size: int

    # Strikes
    short_put_strike: float
    long_put_strike: float
    short_call_strike: float
    long_call_strike: float

    # Premium (negative = received, positive = paid)
    short_put_premium: float
    long_put_premium: float
    short_call_premium: float
    long_call_premium: float

    # Greeks at entry
    entry_delta: float
    entry_gamma: float
    entry_theta: float      # Daily theta collected (+ve = good for seller)
    entry_vega: float

    opened_at: str
    status: str = "OPEN"

    # P&L tracking
    realised_pnl: float = 0.0
    delta_hedge_pnl: float = 0.0
    hedge_trades: int = 0

    @property
    def net_premium_received(self) -> float:
        """Total premium received per lot (before fees)."""
        return (self.short_put_premium + self.short_call_premium
                - self.long_put_premium - self.long_call_premium)

    @property
    def max_profit(self) -> float:
        return self.net_premium_received * self.lot_size * self.lots

    @property
    def max_loss(self) -> float:
        wing_width = min(
            self.short_put_strike - self.long_put_strike,
            self.long_call_strike - self.short_call_strike,
        )
        return (wing_width - self.net_premium_received) * self.lot_size * self.lots

    @property
    def risk_reward(self) -> float:
        return abs(self.max_profit / self.max_loss) if self.max_loss != 0 else 0


# ─────────────────────────────────────────────
# THETA STRATEGY
# ─────────────────────────────────────────────

class OptionsThetaStrategy:
    """
    NSE Nifty Weekly Options Theta Strategy.

    Entry rules (all must pass):
      - DTE: 3-5 days before expiry (optimal theta/vega ratio)
      - VIX: below 18 (high vol = dangerous for short vega)
      - No major events in next 3 days
      - Short put/call at ~0.15 delta
      - Long wings 100-150pts further out

    Exit rules:
      - Profit target: 50% of max profit (do NOT get greedy)
      - Stop loss: 2× premium received
      - DTE = 0 (expiry day): close all by 3pm
      - Delta breach: hedge when |portfolio delta| > 30 Nifty points

    Position sizing:
      - Max 3 Iron Condors at once
      - Size so max loss ≤ 2% of capital per position
    """

    MAX_VIX = 18.0
    TARGET_DELTA = 0.15         # Sell 15-delta options
    WING_WIDTH_PTS = 100        # Long wings 100pts further out
    PROFIT_TARGET_PCT = 0.50    # Close at 50% of max profit
    STOP_LOSS_MULT = 2.0        # Close at 2× premium received
    MAX_POSITIONS = 3
    DELTA_HEDGE_THRESHOLD = 30  # Hedge when delta > ±30
    RISK_PER_TRADE = 0.02       # Max 2% capital at risk per IC

    def __init__(self, capital: float, paper_mode: bool = True):
        self.capital = capital
        self.paper_mode = paper_mode
        self.bs = BlackScholes()
        self.open_positions: Dict[str, IronCondorPosition] = {}
        self.closed_trades: List[Dict] = []
        self.total_theta_collected = 0.0
        self.total_delta_hedge_pnl = 0.0

        log.info("OptionsThetaStrategy initialised | capital={:,.0f}", capital)

    def should_enter(self, spot: float, vix: float, dte: int,
                     event_in_next_3_days: bool = False) -> Tuple[bool, str]:
        """Gate checks before entry."""
        if dte < 3 or dte > 6:
            return False, f"DTE {dte} outside entry window [3,6]"
        if vix > self.MAX_VIX:
            return False, f"VIX {vix:.1f} > max {self.MAX_VIX}"
        if event_in_next_3_days:
            return False, "Major event in next 3 days"
        if len(self.open_positions) >= self.MAX_POSITIONS:
            return False, f"Max positions ({self.MAX_POSITIONS}) reached"
        return True, "OK"

    def construct_iron_condor(
        self,
        spot: float,
        iv: float,
        dte: int,
        expiry_date: date,
        underlying: str = "NIFTY",
    ) -> Optional[IronCondorPosition]:
        """
        Construct Iron Condor at optimal strikes.
        """
        chain = NiftyOptionChain(spot, iv, dte)
        lot_size = NiftyOptionChain.NIFTY_LOT_SIZE

        # Find ~0.15 delta strikes for short legs
        short_call_strike, short_call_greeks = chain.find_delta_strike(self.TARGET_DELTA, "call")
        short_put_strike, short_put_greeks = chain.find_delta_strike(self.TARGET_DELTA, "put")

        # Long wings: 100pts further OTM
        long_call_strike = short_call_strike + self.WING_WIDTH_PTS
        long_put_strike = short_put_strike - self.WING_WIDTH_PTS

        long_call_greeks = self.bs.greeks(spot, long_call_strike, dte/365,
                                           NiftyOptionChain.RISK_FREE_RATE, iv, "call")
        long_put_greeks = self.bs.greeks(spot, long_put_strike, dte/365,
                                          NiftyOptionChain.RISK_FREE_RATE, iv, "put")

        # Net premium per unit
        net_premium = (short_call_greeks["price"] + short_put_greeks["price"]
                       - long_call_greeks["price"] - long_put_greeks["price"])

        if net_premium < 30:  # Min ₹30/unit = ₹1500 per lot
            log.warning("Net premium {:.1f} too low, skipping entry", net_premium)
            return None

        # Position sizing: max loss ≤ RISK_PER_TRADE × capital
        max_risk_capital = self.capital * self.RISK_PER_TRADE
        wing_width = self.WING_WIDTH_PTS
        max_loss_per_lot = (wing_width - net_premium) * lot_size
        lots = max(1, int(max_risk_capital / max_loss_per_lot))
        lots = min(lots, 5)  # Hard cap at 5 lots

        # Portfolio Greeks (short positions have opposite sign)
        portfolio_delta = (-short_call_greeks["delta"] - short_put_greeks["delta"]
                           + long_call_greeks["delta"] + long_put_greeks["delta"]) * lots * lot_size
        portfolio_theta = (-short_call_greeks["theta"] - short_put_greeks["theta"]
                           + long_call_greeks["theta"] + long_put_greeks["theta"]) * lots * lot_size
        portfolio_vega = (-short_call_greeks["vega"] - short_put_greeks["vega"]
                          + long_call_greeks["vega"] + long_put_greeks["vega"]) * lots * lot_size
        portfolio_gamma = (-short_call_greeks["gamma"] - short_put_greeks["gamma"]
                           + long_call_greeks["gamma"] + long_put_greeks["gamma"]) * lots * lot_size

        position_id = f"IC_NIFTY_{expiry_date}_{int(datetime.now().timestamp())}"

        position = IronCondorPosition(
            position_id=position_id,
            underlying=underlying,
            expiry_date=expiry_date,
            spot_at_entry=spot,
            iv_at_entry=iv,
            dte_at_entry=dte,
            lots=lots,
            lot_size=lot_size,
            short_put_strike=short_put_strike,
            long_put_strike=long_put_strike,
            short_call_strike=short_call_strike,
            long_call_strike=long_call_strike,
            short_put_premium=short_put_greeks["price"],
            long_put_premium=long_put_greeks["price"],
            short_call_premium=short_call_greeks["price"],
            long_call_premium=long_call_greeks["price"],
            entry_delta=portfolio_delta,
            entry_gamma=portfolio_gamma,
            entry_theta=portfolio_theta,   # Negative = theta per day (benefit for seller as +theta received)
            entry_vega=portfolio_vega,
            opened_at=datetime.now(timezone.utc).isoformat(),
        )

        log.info(
            "[PAPER] Iron Condor entered: {} exp={} | "
            "strikes=[{}/{}/{}/{}] | net_premium={:.1f} | lots={} | "
            "max_profit={:,.0f} | max_loss={:,.0f} | RR={:.2f}",
            underlying, expiry_date,
            long_put_strike, short_put_strike, short_call_strike, long_call_strike,
            net_premium, lots,
            position.max_profit, position.max_loss, position.risk_reward,
        )

        audit("STRATEGY_ENTER", {
            "strategy": "options_theta",
            "position_id": position_id,
            "underlying": underlying,
            "expiry": str(expiry_date),
            "strikes": [long_put_strike, short_put_strike, short_call_strike, long_call_strike],
            "net_premium": net_premium,
            "lots": lots,
            "max_profit": position.max_profit,
            "max_loss": position.max_loss,
            "entry_theta": portfolio_theta,
        }, strategy="options_theta")

        self.open_positions[position_id] = position
        return position

    def mark_to_market(self, position_id: str, current_spot: float,
                       current_iv: float, current_dte: int) -> Dict:
        """
        Calculate current P&L and Greeks for an open position.
        Returns dict with current values and exit recommendation.
        """
        if position_id not in self.open_positions:
            return {}

        pos = self.open_positions[position_id]
        chain = NiftyOptionChain(current_spot, current_iv, current_dte)
        T = current_dte / 365.0
        r = NiftyOptionChain.RISK_FREE_RATE

        # Current option prices
        curr_sc = self.bs.greeks(current_spot, pos.short_call_strike, T, r, current_iv, "call")
        curr_sp = self.bs.greeks(current_spot, pos.short_put_strike, T, r, current_iv, "put")
        curr_lc = self.bs.greeks(current_spot, pos.long_call_strike, T, r, current_iv, "call")
        curr_lp = self.bs.greeks(current_spot, pos.long_put_strike, T, r, current_iv, "put")

        # Current net position value (from our perspective as seller)
        current_net = (curr_sc["price"] + curr_sp["price"]
                       - curr_lc["price"] - curr_lp["price"])

        # P&L = premium received at entry - current cost to close
        pnl_per_unit = pos.net_premium_received - current_net
        total_pnl = pnl_per_unit * pos.lot_size * pos.lots

        # Current Greeks
        curr_delta = (-curr_sc["delta"] - curr_sp["delta"]
                      + curr_lc["delta"] + curr_lp["delta"]) * pos.lots * pos.lot_size
        curr_theta = (-curr_sc["theta"] - curr_sp["theta"]
                      + curr_lc["theta"] + curr_lp["theta"]) * pos.lots * pos.lot_size
        curr_gamma = (-curr_sc["gamma"] - curr_sp["gamma"]
                      + curr_lc["gamma"] + curr_lp["gamma"]) * pos.lots * pos.lot_size

        # Theta accrual since last mark
        self.total_theta_collected += abs(curr_theta)

        # Exit checks
        pnl_pct = pnl_per_unit / pos.net_premium_received if pos.net_premium_received > 0 else 0
        exit_reason = None

        if pnl_pct >= self.PROFIT_TARGET_PCT:
            exit_reason = f"PROFIT_TARGET: {pnl_pct:.0%} of max profit"
        elif pnl_per_unit < -pos.net_premium_received * self.STOP_LOSS_MULT:
            exit_reason = f"STOP_LOSS: loss > {self.STOP_LOSS_MULT}× premium"
        elif current_dte <= 0:
            exit_reason = "EXPIRY"

        # Delta hedge signal
        needs_hedge = abs(curr_delta) > self.DELTA_HEDGE_THRESHOLD

        mtm = {
            "position_id": position_id,
            "current_spot": current_spot,
            "current_dte": current_dte,
            "pnl_per_unit": pnl_per_unit,
            "total_pnl": total_pnl,
            "pnl_pct": pnl_pct,
            "current_delta": curr_delta,
            "current_theta": curr_theta,
            "current_gamma": curr_gamma,
            "exit_reason": exit_reason,
            "needs_delta_hedge": needs_hedge,
            "hedge_qty": -curr_delta if needs_hedge else 0,  # Futures to buy/sell
        }

        return mtm

    def close_position(self, position_id: str, current_spot: float,
                       current_iv: float, current_dte: int, reason: str) -> Dict:
        """Close an Iron Condor position."""
        if position_id not in self.open_positions:
            return {}

        pos = self.open_positions[position_id]
        mtm = self.mark_to_market(position_id, current_spot, current_iv, current_dte)

        result = {
            "position_id": position_id,
            "underlying": pos.underlying,
            "expiry": str(pos.expiry_date),
            "dte_at_entry": pos.dte_at_entry,
            "dte_at_exit": current_dte,
            "lots": pos.lots,
            "max_profit": pos.max_profit,
            "max_loss": pos.max_loss,
            "net_pnl": mtm.get("total_pnl", 0),
            "pnl_pct_of_max": mtm.get("pnl_pct", 0),
            "exit_reason": reason,
            "theta_collected": pos.dte_at_entry * abs(pos.entry_theta),  # Approximate
            "hedge_trades": pos.hedge_trades,
        }

        self.closed_trades.append(result)
        pos.status = "CLOSED"
        del self.open_positions[position_id]

        log.info(
            "Iron Condor CLOSED: {} | pnl={:+,.0f} ({:.0%} of max) | reason={}",
            position_id, result["net_pnl"], result["pnl_pct_of_max"], reason,
        )
        audit("STRATEGY_EXIT", result, strategy="options_theta")
        return result

    def get_portfolio_greeks(self) -> Dict:
        """Aggregate Greeks across all open positions."""
        if not self.open_positions:
            return {"delta": 0, "gamma": 0, "theta": 0, "vega": 0}

        totals = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
        for pos in self.open_positions.values():
            totals["delta"] += pos.entry_delta
            totals["gamma"] += pos.entry_gamma
            totals["theta"] += pos.entry_theta
            totals["vega"] += pos.entry_vega

        return totals

    def summary(self) -> Dict:
        if not self.closed_trades:
            return {"strategy": "options_theta", "trades": 0}

        pnls = [t["net_pnl"] for t in self.closed_trades]
        wins = [p for p in pnls if p > 0]

        return {
            "strategy": "options_theta",
            "total_trades": len(self.closed_trades),
            "open_positions": len(self.open_positions),
            "total_pnl": sum(pnls),
            "win_rate": len(wins) / len(pnls),
            "avg_pnl": np.mean(pnls),
            "theta_collected_approx": self.total_theta_collected,
            "trades": self.closed_trades,
        }
