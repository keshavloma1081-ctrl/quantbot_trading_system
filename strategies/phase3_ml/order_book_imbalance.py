"""
Phase 3: Order Book Imbalance (OBI) Signal

The edge: When bid volume >> ask volume at top 5 levels,
informed buyers are accumulating. Price moves up in the
next 30-60 seconds with ~55-58% probability.

Small edge. But:
  - High frequency = many trades per day
  - Low correlation with other strategies
  - Sharpe ratio 1.5-2.0 with proper execution

Signal construction:
  L1 OBI = (bid_vol_L1 - ask_vol_L1) / (bid_vol_L1 + ask_vol_L1)
  Weighted OBI = Σ (bid_vol_i - ask_vol_i) × weight_i / total_vol
                 where weight_i = 1 / (1 + distance_from_mid_i)

Feature: Signed trade flow imbalance (tick direction × size)
  TFI = Σ signed_trades_size_last_N / total_volume

Execution requirement: < 500ms from signal to order.
Works on: Binance (excellent API), NSE harder (needs Dhan/Zerodha WebSocket).

This module:
  1. Receives live order book snapshots
  2. Computes multi-level OBI
  3. Generates short-term direction signals
  4. Tracks signal quality (% times price moved predicted direction)

Note: This is a HIGH-FREQUENCY signal. Do not combine with
position-sizing logic from Phase 1-2. Keep positions small,
hold time short (minutes, not hours).
"""
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple, Deque
from dataclasses import dataclass, field
from collections import deque
import warnings
warnings.filterwarnings("ignore")

from infrastructure.logging.logger import get_logger, audit

log = get_logger("order_book_imbalance")


# ─────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────

@dataclass
class OrderBookSnapshot:
    symbol: str
    timestamp: str
    bids: List[List[float]]     # [[price, qty], ...] sorted desc
    asks: List[List[float]]     # [[price, qty], ...] sorted asc
    best_bid: float
    best_ask: float
    mid_price: float
    spread_bps: float

    @classmethod
    def from_ccxt(cls, symbol: str, ob_dict: Dict) -> "OrderBookSnapshot":
        bids = ob_dict.get("bids", [])[:20]
        asks = ob_dict.get("asks", [])[:20]
        best_bid = bids[0][0] if bids else 0
        best_ask = asks[0][0] if asks else 0
        mid = (best_bid + best_ask) / 2
        spread_bps = ((best_ask - best_bid) / mid * 10000) if mid > 0 else 0

        return cls(
            symbol=symbol,
            timestamp=datetime.now(timezone.utc).isoformat(),
            bids=bids,
            asks=asks,
            best_bid=best_bid,
            best_ask=best_ask,
            mid_price=mid,
            spread_bps=spread_bps,
        )


@dataclass
class OBISignal:
    symbol: str
    timestamp: str
    obi_l1: float           # Level 1 imbalance only
    obi_l5: float           # Top 5 levels
    obi_weighted: float     # Distance-weighted imbalance
    tfi: float              # Trade flow imbalance
    spread_bps: float
    mid_price: float
    direction: int          # 1=buy, -1=sell, 0=neutral
    confidence: float
    hold_seconds: int = 30  # Expected hold time for this signal type


@dataclass
class TradeRecord:
    symbol: str
    timestamp: str
    side: int   # 1=buy, -1=sell
    price: float
    quantity: float
    aggressor: bool  # True if market order (taker)


# ─────────────────────────────────────────────
# OBI CALCULATOR
# ─────────────────────────────────────────────

class OrderBookImbalanceCalculator:
    """
    Compute multi-level order book imbalance metrics.

    OBI captures information asymmetry between buyers and sellers.
    When informed traders accumulate, they leave footprints in the
    order book before the price moves.
    """

    def __init__(self, n_levels: int = 5):
        self.n_levels = n_levels

    def compute_obi(self, snapshot: OrderBookSnapshot) -> Dict[str, float]:
        """
        Compute OBI at multiple levels.

        OBI_n = (Σ bid_qty_1..n - Σ ask_qty_1..n) / (Σ bid_qty_1..n + Σ ask_qty_1..n)

        Range: [-1, +1]
        +1 = all bids (buy pressure)
        -1 = all asks (sell pressure)
        0  = balanced
        """
        bids = np.array(snapshot.bids[:self.n_levels]) if snapshot.bids else np.zeros((1, 2))
        asks = np.array(snapshot.asks[:self.n_levels]) if snapshot.asks else np.zeros((1, 2))

        if len(bids) == 0 or len(asks) == 0:
            return {"obi_l1": 0.0, "obi_l5": 0.0, "obi_weighted": 0.0}

        # L1 (best bid/ask only)
        bid_l1 = bids[0, 1] if len(bids) > 0 else 0
        ask_l1 = asks[0, 1] if len(asks) > 0 else 0
        obi_l1 = (bid_l1 - ask_l1) / (bid_l1 + ask_l1 + 1e-10)

        # L5 (top 5 levels)
        bid_vol_5 = bids[:, 1].sum()
        ask_vol_5 = asks[:, 1].sum()
        obi_l5 = (bid_vol_5 - ask_vol_5) / (bid_vol_5 + ask_vol_5 + 1e-10)

        # Weighted OBI (closer levels get higher weight)
        mid = snapshot.mid_price
        if mid > 0 and len(bids) > 0 and len(asks) > 0:
            bid_weights = np.array([
                1.0 / (1.0 + abs(bids[i, 0] - mid) / mid * 100)
                for i in range(min(len(bids), self.n_levels))
            ])
            ask_weights = np.array([
                1.0 / (1.0 + abs(asks[i, 0] - mid) / mid * 100)
                for i in range(min(len(asks), self.n_levels))
            ])

            w_bid = (bids[:len(bid_weights), 1] * bid_weights).sum()
            w_ask = (asks[:len(ask_weights), 1] * ask_weights).sum()
            obi_weighted = (w_bid - w_ask) / (w_bid + w_ask + 1e-10)
        else:
            obi_weighted = obi_l5

        return {
            "obi_l1": float(obi_l1),
            "obi_l5": float(obi_l5),
            "obi_weighted": float(obi_weighted),
        }

    def compute_tfi(self, trades: List[TradeRecord], window_seconds: int = 60) -> float:
        """
        Trade Flow Imbalance.
        Measures net buying/selling pressure from actual executed trades.

        TFI = (buy_volume - sell_volume) / (buy_volume + sell_volume)
        where buy = aggressor buy (market buy order), sell = aggressor sell
        """
        if not trades:
            return 0.0

        cutoff = datetime.now(timezone.utc) - timedelta(seconds=window_seconds)
        recent = [t for t in trades if
                  datetime.fromisoformat(t.timestamp.replace("Z", "+00:00")) > cutoff]

        if not recent:
            return 0.0

        buy_vol  = sum(t.quantity for t in recent if t.side == 1)
        sell_vol = sum(t.quantity for t in recent if t.side == -1)
        total    = buy_vol + sell_vol

        return (buy_vol - sell_vol) / (total + 1e-10)


# ─────────────────────────────────────────────
# OBI SIGNAL ENGINE
# ─────────────────────────────────────────────

class OBISignalEngine:
    """
    Full OBI signal engine with rolling history and signal quality tracking.

    Signal logic:
      1. Compute OBI_weighted for current snapshot
      2. Compute rolling Z-score of OBI (detect unusual imbalance)
      3. Combine with TFI (confirm with actual trade flow)
      4. Generate signal when Z-score > 1.5 AND TFI confirms
      5. Track outcome: did price move in predicted direction?
    """

    OBI_HISTORY_SIZE = 200          # Rolling window for Z-score
    MIN_SPREAD_BPS   = 2            # Don't trade if spread too tight (toxic flow)
    MAX_SPREAD_BPS   = 20           # Don't trade if spread too wide (illiquid)
    SIGNAL_THRESHOLD = 1.5          # OBI Z-score threshold for signal
    TFI_CONFIRM_MIN  = 0.10         # TFI must be > 10% in same direction

    def __init__(self, symbol: str):
        self.symbol = symbol
        self.calc   = OrderBookImbalanceCalculator()
        self.obi_history: Deque[float] = deque(maxlen=self.OBI_HISTORY_SIZE)
        self.snapshot_history: Deque[OrderBookSnapshot] = deque(maxlen=500)
        self.signal_history: List[OBISignal] = []
        self.trade_buffer: List[TradeRecord] = []

        # Signal quality tracking
        self.signal_outcomes: List[Dict] = []
        self.bar_count = 0
        self.last_signal_time = None

        log.info("OBISignalEngine initialised for {}", symbol)

    def on_snapshot(self, snapshot: OrderBookSnapshot) -> Optional[OBISignal]:
        """
        Process new order book snapshot. Returns signal or None.
        Call on every order book update (typically every 100-500ms in prod).
        """
        self.bar_count += 1
        self.snapshot_history.append(snapshot)

        # Compute OBI metrics
        obi_metrics = self.calc.compute_obi(snapshot)
        obi_weighted = obi_metrics["obi_weighted"]
        obi_l5       = obi_metrics["obi_l5"]

        # Update rolling history
        self.obi_history.append(obi_weighted)

        # Need warmup period
        if len(self.obi_history) < 30:
            return None

        # Spread filter (don't trade in anomalous spread conditions)
        if snapshot.spread_bps < self.MIN_SPREAD_BPS or snapshot.spread_bps > self.MAX_SPREAD_BPS:
            return None

        # OBI Z-score (how unusual is current imbalance vs recent history)
        history_arr = np.array(self.obi_history)
        obi_mean    = history_arr.mean()
        obi_std     = history_arr.std()
        obi_zscore  = (obi_weighted - obi_mean) / (obi_std + 1e-10)

        # Trade flow imbalance confirmation
        tfi = self.calc.compute_tfi(self.trade_buffer, window_seconds=30)

        # Signal generation
        direction = 0
        confidence = 0.0

        if obi_zscore > self.SIGNAL_THRESHOLD and tfi > self.TFI_CONFIRM_MIN:
            direction = 1
            confidence = min(1.0, abs(obi_zscore) / 3.0)
        elif obi_zscore < -self.SIGNAL_THRESHOLD and tfi < -self.TFI_CONFIRM_MIN:
            direction = -1
            confidence = min(1.0, abs(obi_zscore) / 3.0)

        if direction == 0:
            return None

        # Cooldown: don't fire signals faster than every 30 seconds
        now = datetime.now(timezone.utc)
        if self.last_signal_time and (now - self.last_signal_time).seconds < 30:
            return None

        self.last_signal_time = now

        signal = OBISignal(
            symbol=self.symbol,
            timestamp=now.isoformat(),
            obi_l1=obi_metrics["obi_l1"],
            obi_l5=obi_l5,
            obi_weighted=obi_weighted,
            tfi=tfi,
            spread_bps=snapshot.spread_bps,
            mid_price=snapshot.mid_price,
            direction=direction,
            confidence=confidence,
        )

        self.signal_history.append(signal)

        log.debug(
            "OBI SIGNAL {}: dir={:+d} obi_z={:.2f} tfi={:.2f} conf={:.2%}",
            self.symbol, direction, obi_zscore, tfi, confidence,
        )

        audit("OBI_SIGNAL", {
            "symbol": self.symbol,
            "direction": direction,
            "obi_zscore": obi_zscore,
            "obi_weighted": obi_weighted,
            "tfi": tfi,
            "spread_bps": snapshot.spread_bps,
            "confidence": confidence,
        })

        return signal

    def on_trade(self, trade: TradeRecord):
        """Record a trade for TFI computation."""
        self.trade_buffer.append(trade)
        # Keep only last 5 minutes of trades
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=5)
        self.trade_buffer = [
            t for t in self.trade_buffer
            if datetime.fromisoformat(t.timestamp.replace("Z", "+00:00")) > cutoff
        ]

    def record_outcome(self, signal: OBISignal, exit_price: float):
        """Record whether signal was correct (for quality tracking)."""
        if signal.direction == 1:
            correct = exit_price > signal.mid_price
        else:
            correct = exit_price < signal.mid_price

        pnl_bps = (exit_price - signal.mid_price) / signal.mid_price * 10000 * signal.direction

        self.signal_outcomes.append({
            "timestamp": signal.timestamp,
            "direction": signal.direction,
            "correct": correct,
            "pnl_bps": pnl_bps,
            "spread_bps": signal.spread_bps,
        })

    def get_signal_quality(self) -> Dict:
        """Signal accuracy and P&L statistics."""
        if not self.signal_outcomes:
            return {"accuracy": 0.5, "mean_pnl_bps": 0.0, "signals": 0}

        correct = sum(1 for o in self.signal_outcomes if o["correct"])
        pnls    = [o["pnl_bps"] for o in self.signal_outcomes]

        return {
            "signals": len(self.signal_outcomes),
            "accuracy": correct / len(self.signal_outcomes),
            "mean_pnl_bps": np.mean(pnls),
            "sharpe": np.mean(pnls) / (np.std(pnls) + 1e-10) * np.sqrt(252 * 24 * 60),
            "win_rate": correct / len(self.signal_outcomes),
        }

    def simulate_from_ohlcv(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """
        Simulate OBI signals from OHLCV data.
        Uses HL range proxy for order book imbalance.
        (Real OBI requires L2 tick data — this is for backtesting only)
        """
        close = ohlcv["close"]
        high  = ohlcv["high"]
        low   = ohlcv["low"]
        vol   = ohlcv.get("volume", pd.Series(1, index=ohlcv.index))

        # Proxy: bar close position within HL range → OBI estimate
        obi_proxy = (close - low) / (high - low + 1e-10) * 2 - 1  # -1 to +1

        # TFI proxy: signed volume
        ret = close.pct_change()
        tfi_proxy = np.sign(ret) * vol / (vol.rolling(20).mean() + 1e-10)
        tfi_proxy = tfi_proxy / tfi_proxy.abs().rolling(20).mean()

        # Spread proxy: ATR/close
        tr = pd.concat([high - low, (high - close.shift(1)).abs(),
                        (low - close.shift(1)).abs()], axis=1).max(axis=1)
        spread_proxy = tr / close * 10000  # BPS

        # OBI Z-score
        obi_mean = obi_proxy.rolling(self.OBI_HISTORY_SIZE).mean()
        obi_std  = obi_proxy.rolling(self.OBI_HISTORY_SIZE).std()
        obi_z    = (obi_proxy - obi_mean) / (obi_std + 1e-10)

        # Signals
        signals = pd.DataFrame(index=ohlcv.index)
        signals["obi_proxy"]  = obi_proxy
        signals["obi_zscore"] = obi_z
        signals["tfi_proxy"]  = tfi_proxy
        signals["spread_bps"] = spread_proxy

        signals["signal"] = 0
        signals.loc[(obi_z > self.SIGNAL_THRESHOLD) & (tfi_proxy > 0.1), "signal"] = 1
        signals.loc[(obi_z < -self.SIGNAL_THRESHOLD) & (tfi_proxy < -0.1), "signal"] = -1

        # Forward returns (signal quality)
        fwd_ret = close.pct_change(1).shift(-1)
        signals["fwd_ret_1bar"]  = fwd_ret
        signals["signal_pnl"]   = signals["signal"] * fwd_ret * 10000  # BPS
        signals["correct"]      = (
            ((signals["signal"] == 1)  & (fwd_ret > 0)) |
            ((signals["signal"] == -1) & (fwd_ret < 0))
        )

        active = signals[signals["signal"] != 0]
        if len(active) > 0:
            acc    = active["correct"].mean()
            sharpe = (active["signal_pnl"].mean() /
                      (active["signal_pnl"].std() + 1e-10) * np.sqrt(252 * 24))
            log.info(
                "OBI simulation: {} signals, accuracy={:.2%}, sharpe={:.2f}",
                len(active), acc, sharpe,
            )
        return signals
