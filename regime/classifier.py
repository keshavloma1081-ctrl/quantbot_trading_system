"""
Market Regime Classifier

The meta-strategy. Routes capital between strategies based on
what the market is currently doing.

Jane Street principle: The same strategy that makes money in
a trending market loses money in a ranging one. Knowing the
regime is worth more than any single strategy edge.

Regimes detected:
  1. LOW_VOL_TRENDING    → Momentum works. Mean reversion dangerous.
  2. LOW_VOL_RANGING     → Mean reversion works. Momentum fails.
  3. HIGH_VOL_SPIKE      → Reduce ALL risk. Short vol (options) lethal.
  4. HIGH_VOL_TRENDING   → Momentum works but with wide stops.
  5. CRISIS              → Cash is king. Close everything.

Detection method:
  - ADX (Average Directional Index) → trend strength
  - ATR regime (normalised volatility)
  - VIX level and slope (vol of vol)
  - Hurst exponent (mean-reverting vs trending)
  - Realised vol vs implied vol ratio

ML layer:
  - LightGBM trained on labelled historical regimes
  - Features: vol metrics, momentum metrics, correlation metrics
  - Output: probability distribution over 5 regimes
  - Retrained every 20 trading days (walk-forward)

Capital routing:
  Regime → Strategy allocation map
  LOW_VOL_RANGING    → 40% pairs, 40% options_theta, 20% arb
  LOW_VOL_TRENDING   → 60% momentum (Phase 3), 20% arb, 20% cash
  HIGH_VOL_SPIKE     → 100% arb (no directional), no options
  HIGH_VOL_TRENDING  → 40% momentum (reduced size), 60% arb
  CRISIS             → 100% cash / arb only
"""
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import warnings
warnings.filterwarnings("ignore")

from infrastructure.logging.logger import get_logger, audit

log = get_logger("regime_classifier")


# ─────────────────────────────────────────────
# REGIME DEFINITIONS
# ─────────────────────────────────────────────

class Regime(Enum):
    LOW_VOL_RANGING   = "LOW_VOL_RANGING"
    LOW_VOL_TRENDING  = "LOW_VOL_TRENDING"
    HIGH_VOL_SPIKE    = "HIGH_VOL_SPIKE"
    HIGH_VOL_TRENDING = "HIGH_VOL_TRENDING"
    CRISIS            = "CRISIS"
    UNKNOWN           = "UNKNOWN"


# Strategy allocation per regime
REGIME_ALLOCATIONS = {
    Regime.LOW_VOL_RANGING: {
        "funding_rate_arb": 0.20,
        "pairs_trading":    0.40,
        "options_theta":    0.35,
        "cash":             0.05,
        "note": "Best regime for theta and pairs",
    },
    Regime.LOW_VOL_TRENDING: {
        "funding_rate_arb": 0.20,
        "pairs_trading":    0.15,
        "options_theta":    0.20,
        "momentum":         0.40,  # Phase 3
        "cash":             0.05,
        "note": "Add momentum layer",
    },
    Regime.HIGH_VOL_SPIKE: {
        "funding_rate_arb": 0.50,
        "pairs_trading":    0.10,  # Reduced — correlations unstable
        "options_theta":    0.00,  # NEVER short vol in a spike
        "cash":             0.40,
        "note": "Avoid short vega. Arb and cash only.",
    },
    Regime.HIGH_VOL_TRENDING: {
        "funding_rate_arb": 0.40,
        "pairs_trading":    0.10,
        "options_theta":    0.00,
        "momentum":         0.30,  # Momentum works, but wider stops
        "cash":             0.20,
        "note": "Trend following with wide stops",
    },
    Regime.CRISIS: {
        "funding_rate_arb": 0.30,  # Only if exchange risk acceptable
        "cash":             0.70,
        "note": "Capital preservation. Close everything directional.",
    },
    Regime.UNKNOWN: {
        "funding_rate_arb": 0.30,
        "cash":             0.70,
        "note": "Insufficient data — conservative stance",
    },
}


@dataclass
class RegimeState:
    regime: Regime
    confidence: float           # 0-1, model confidence
    adx: float                  # Trend strength (>25 = trending)
    atr_pct: float              # Normalised ATR (vol proxy)
    hurst: float                # >0.5 = trending, <0.5 = mean-reverting
    realised_vol_5d: float
    realised_vol_20d: float
    vol_ratio: float            # 5d/20d vol — >1 = vol spike
    vix_proxy: float
    allocation: Dict[str, float]
    detected_at: str
    previous_regime: Optional[str] = None
    regime_duration_bars: int = 0


# ─────────────────────────────────────────────
# TECHNICAL INDICATORS
# ─────────────────────────────────────────────

class TechnicalIndicators:
    """Compute regime-detection indicators from OHLCV data."""

    @staticmethod
    def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.ewm(span=period, min_periods=period).mean()

    @staticmethod
    def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """Average Directional Index — trend strength regardless of direction."""
        up_move = high - high.shift(1)
        down_move = low.shift(1) - low

        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)

        atr_vals = TechnicalIndicators.atr(high, low, close, period)

        plus_di = 100 * pd.Series(plus_dm, index=high.index).ewm(span=period).mean() / (atr_vals + 1e-10)
        minus_di = 100 * pd.Series(minus_dm, index=high.index).ewm(span=period).mean() / (atr_vals + 1e-10)

        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
        adx = dx.ewm(span=period).mean()
        return adx

    @staticmethod
    def hurst_exponent(price_series: pd.Series, max_lag: int = 20) -> float:
        """
        Hurst Exponent via R/S analysis.
        H > 0.5: Trending (persistent)
        H = 0.5: Random walk
        H < 0.5: Mean-reverting (anti-persistent)
        """
        if len(price_series) < max_lag * 2:
            return 0.5

        lags = range(2, max_lag)
        rs_vals = []

        for lag in lags:
            sub_series = np.log(price_series.pct_change(lag).dropna() + 1)
            if len(sub_series) < 4:
                continue
            mean = sub_series.mean()
            deviations = (sub_series - mean).cumsum()
            R = deviations.max() - deviations.min()
            S = sub_series.std()
            if S > 0:
                rs_vals.append(np.log(R / S + 1e-10))

        if len(rs_vals) < 3:
            return 0.5

        log_lags = np.log(list(lags[:len(rs_vals)]))
        try:
            hurst = np.polyfit(log_lags, rs_vals, 1)[0]
            return float(np.clip(hurst, 0.1, 0.9))
        except Exception:
            return 0.5

    @staticmethod
    def realised_vol(returns: pd.Series, window: int = 20) -> pd.Series:
        """Annualised realised volatility."""
        return returns.rolling(window).std() * np.sqrt(252)

    @staticmethod
    def vix_proxy(returns: pd.Series, window: int = 30) -> pd.Series:
        """Simple VIX proxy from realised vol (use actual VIX in production)."""
        return returns.rolling(window).std() * np.sqrt(252) * 100


# ─────────────────────────────────────────────
# RULE-BASED REGIME DETECTOR
# ─────────────────────────────────────────────

class RuleBasedRegimeDetector:
    """
    Deterministic regime detection using thresholds.
    Fast, interpretable, no training required.
    Used as a fallback when ML model lacks sufficient data.
    """

    # Thresholds (tuned for crypto / NSE indices)
    ADX_TRENDING_THRESHOLD = 25
    ADX_STRONG_TREND = 35
    VOL_SPIKE_RATIO = 1.5       # 5d vol > 1.5× 20d vol = spike
    CRISIS_VOL_THRESHOLD = 0.60 # 60% annualised vol = crisis
    HURST_TRENDING = 0.55
    HURST_RANGING = 0.45

    def detect(self, ohlcv: pd.DataFrame) -> Tuple[Regime, float, Dict]:
        """
        Detect regime from OHLCV data.
        Returns (regime, confidence, indicators_dict)
        """
        if len(ohlcv) < 30:
            return Regime.UNKNOWN, 0.0, {}

        close = ohlcv["close"]
        high = ohlcv["high"]
        low = ohlcv["low"]
        returns = close.pct_change().dropna()

        ti = TechnicalIndicators()

        # Compute indicators
        adx_val = float(ti.adx(high, low, close).iloc[-1])
        atr_val = float(ti.atr(high, low, close).iloc[-1])
        atr_pct = atr_val / float(close.iloc[-1])

        hurst = ti.hurst_exponent(close.tail(100))

        rv_5 = float(ti.realised_vol(returns, 5).iloc[-1])
        rv_20 = float(ti.realised_vol(returns, 20).iloc[-1])
        vol_ratio = rv_5 / (rv_20 + 1e-10)

        vix_proxy = float(ti.vix_proxy(returns).iloc[-1])

        indicators = {
            "adx": adx_val,
            "atr_pct": atr_pct,
            "hurst": hurst,
            "rv_5d": rv_5,
            "rv_20d": rv_20,
            "vol_ratio": vol_ratio,
            "vix_proxy": vix_proxy,
        }

        # Regime decision tree
        if rv_20 > self.CRISIS_VOL_THRESHOLD and vol_ratio > 2.0:
            return Regime.CRISIS, 0.90, indicators

        if vol_ratio > self.VOL_SPIKE_RATIO:
            if adx_val > self.ADX_TRENDING_THRESHOLD:
                return Regime.HIGH_VOL_TRENDING, 0.75, indicators
            else:
                return Regime.HIGH_VOL_SPIKE, 0.80, indicators

        # Low vol environment
        if adx_val > self.ADX_TRENDING_THRESHOLD or hurst > self.HURST_TRENDING:
            return Regime.LOW_VOL_TRENDING, 0.70, indicators
        elif hurst < self.HURST_RANGING:
            return Regime.LOW_VOL_RANGING, 0.70, indicators
        else:
            # Ambiguous — lean toward low vol ranging (safer default)
            return Regime.LOW_VOL_RANGING, 0.45, indicators


# ─────────────────────────────────────────────
# ML REGIME CLASSIFIER
# ─────────────────────────────────────────────

class MLRegimeClassifier:
    """
    LightGBM regime classifier.
    Trained on labelled historical data (labels from rule-based detector).
    Walk-forward retrained every 20 days.

    Features: Technical indicators + cross-asset signals.
    Output: Probability distribution over all 5 regimes.
    """

    REGIME_LABELS = {
        Regime.LOW_VOL_RANGING:   0,
        Regime.LOW_VOL_TRENDING:  1,
        Regime.HIGH_VOL_SPIKE:    2,
        Regime.HIGH_VOL_TRENDING: 3,
        Regime.CRISIS:            4,
    }
    LABEL_TO_REGIME = {v: k for k, v in REGIME_LABELS.items()}

    def __init__(self):
        self.model = None
        self.is_trained = False
        self.last_trained_bar = 0
        self.retrain_every = 20
        self.scaler = None

    def build_features(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """Rich feature set for regime classification."""
        close = ohlcv["close"]
        high = ohlcv["high"]
        low = ohlcv["low"]
        returns = close.pct_change()
        ti = TechnicalIndicators()

        f = pd.DataFrame(index=ohlcv.index)

        # Volatility features
        f["rv_5"]  = ti.realised_vol(returns, 5)
        f["rv_10"] = ti.realised_vol(returns, 10)
        f["rv_20"] = ti.realised_vol(returns, 20)
        f["rv_60"] = ti.realised_vol(returns, 60)
        f["vol_ratio_5_20"]  = f["rv_5"] / (f["rv_20"] + 1e-10)
        f["vol_ratio_10_60"] = f["rv_10"] / (f["rv_60"] + 1e-10)
        f["vol_acceleration"] = f["rv_5"] - f["rv_5"].shift(5)

        # Trend features
        f["adx_14"]  = ti.adx(high, low, close, 14)
        f["adx_21"]  = ti.adx(high, low, close, 21)
        f["atr_pct"] = ti.atr(high, low, close) / close

        # Price momentum
        for p in [5, 10, 20, 60]:
            f[f"mom_{p}"] = close.pct_change(p)
        f["mom_5_vs_20"] = f["mom_5"] - f["mom_20"]

        # Moving average spread (trend direction)
        f["ma_20_vs_50"]  = close.rolling(20).mean() / close.rolling(50).mean() - 1
        f["ma_50_vs_200"] = close.rolling(50).mean() / close.rolling(200).mean() - 1

        # Return distribution features
        f["skew_20"]  = returns.rolling(20).skew()
        f["kurt_20"]  = returns.rolling(20).kurt()
        f["downside_vol"] = returns.where(returns < 0).rolling(20).std() * np.sqrt(252)

        # Drawdown features
        rolling_max = close.rolling(60).max()
        f["drawdown_60"] = (close - rolling_max) / rolling_max

        return f.dropna()

    def create_labels(self, ohlcv: pd.DataFrame) -> pd.Series:
        """Auto-label using rule-based detector."""
        detector = RuleBasedRegimeDetector()
        labels = []
        indices = []

        for i in range(30, len(ohlcv)):
            subset = ohlcv.iloc[max(0, i-60):i+1]
            regime, conf, _ = detector.detect(subset)
            labels.append(self.REGIME_LABELS.get(regime, 0))
            indices.append(ohlcv.index[i])

        return pd.Series(labels, index=indices)

    def train(self, ohlcv: pd.DataFrame) -> bool:
        """Train on historical data."""
        try:
            import lightgbm as lgb
        except ImportError:
            return False

        if len(ohlcv) < 200:
            return False

        features = self.build_features(ohlcv)
        labels = self.create_labels(ohlcv)

        common = features.index.intersection(labels.index)
        X = features.loc[common]
        y = labels.loc[common]

        if len(X) < 100:
            return False

        split = int(len(X) * 0.80)
        X_tr, X_val = X.iloc[:split], X.iloc[split:]
        y_tr, y_val = y.iloc[:split], y.iloc[split:]

        self.model = lgb.LGBMClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.04,
            num_leaves=20,
            min_child_samples=15,
            subsample=0.8,
            colsample_bytree=0.7,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
            objective="multiclass",
            num_class=5,
        )
        self.model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)],
        )

        val_acc = self.model.score(X_val, y_val)
        self.is_trained = True
        log.info("ML regime classifier trained: val_acc={:.2%}", val_acc)
        return True

    def predict(self, ohlcv: pd.DataFrame) -> Tuple[Regime, float, Dict[Regime, float]]:
        """
        Predict current regime.
        Returns (regime, confidence, probabilities_dict)
        """
        if not self.is_trained:
            return Regime.UNKNOWN, 0.0, {}

        features = self.build_features(ohlcv.tail(220))
        if len(features) == 0:
            return Regime.UNKNOWN, 0.0, {}

        latest = features.iloc[[-1]]
        try:
            probs = self.model.predict_proba(latest)[0]
            pred_label = int(np.argmax(probs))
            regime = self.LABEL_TO_REGIME.get(pred_label, Regime.UNKNOWN)
            confidence = float(probs[pred_label])
            prob_dict = {self.LABEL_TO_REGIME[i]: float(p) for i, p in enumerate(probs)}
            return regime, confidence, prob_dict
        except Exception as e:
            log.warning("ML regime prediction failed: {}", e)
            return Regime.UNKNOWN, 0.0, {}


# ─────────────────────────────────────────────
# MAIN REGIME CLASSIFIER
# ─────────────────────────────────────────────

class RegimeClassifier:
    """
    Combined regime classifier.
    Uses rule-based as primary + ML as confirmation layer.
    Switches to rule-based if ML confidence < threshold.

    This is the strategy router — it decides where capital goes.
    """

    ML_CONFIDENCE_THRESHOLD = 0.55
    REGIME_CHANGE_CONFIRMATION = 3  # Regime must persist N bars before routing

    def __init__(self):
        self.rule_detector = RuleBasedRegimeDetector()
        self.ml_classifier = MLRegimeClassifier()
        self.current_regime = Regime.UNKNOWN
        self.regime_history: List[Tuple[str, Regime, float]] = []
        self.consecutive_bars: Dict[Regime, int] = {}
        self.trained = False
        self.bar_count = 0

    def train(self, ohlcv: pd.DataFrame) -> bool:
        """Train ML layer."""
        success = self.ml_classifier.train(ohlcv)
        self.trained = success
        return success

    def detect(self, ohlcv: pd.DataFrame,
               retrain_if_needed: bool = True) -> RegimeState:
        """
        Detect current market regime.
        Combines rule-based + ML with confidence weighting.
        """
        self.bar_count += 1

        # Rule-based (always runs)
        rule_regime, rule_conf, indicators = self.rule_detector.detect(ohlcv)

        # ML (if trained)
        ml_regime, ml_conf, ml_probs = Regime.UNKNOWN, 0.0, {}
        if self.trained and len(ohlcv) >= 200:
            ml_regime, ml_conf, ml_probs = self.ml_classifier.predict(ohlcv)

            # Retrain every N bars
            if retrain_if_needed and self.bar_count % self.ml_classifier.retrain_every == 0:
                log.info("Retraining regime classifier (bar {})", self.bar_count)
                self.ml_classifier.train(ohlcv)

        # Decision: use ML if confident, else rule-based
        if self.trained and ml_conf >= self.ML_CONFIDENCE_THRESHOLD:
            detected_regime = ml_regime
            confidence = ml_conf
            method = "ML"
        else:
            detected_regime = rule_regime
            confidence = rule_conf
            method = "RULE"

        # Regime change confirmation (avoid false signals)
        if detected_regime not in self.consecutive_bars:
            self.consecutive_bars[detected_regime] = 0
        self.consecutive_bars[detected_regime] += 1

        # Reset other regimes' counters
        for r in Regime:
            if r != detected_regime:
                self.consecutive_bars[r] = 0

        # Only switch if regime persisted for confirmation period
        if (self.consecutive_bars[detected_regime] >= self.REGIME_CHANGE_CONFIRMATION
                and detected_regime != self.current_regime):
            prev = self.current_regime
            self.current_regime = detected_regime
            log.info(
                "REGIME CHANGE: {} → {} (conf={:.2%}, method={}, bars={})",
                prev.value, detected_regime.value, confidence, method,
                self.consecutive_bars[detected_regime],
            )
            audit("REGIME_CHANGE", {
                "previous": prev.value,
                "new": detected_regime.value,
                "confidence": confidence,
                "method": method,
                "adx": indicators.get("adx", 0),
                "vol_ratio": indicators.get("vol_ratio", 0),
                "hurst": indicators.get("hurst", 0),
            })

        allocation = REGIME_ALLOCATIONS.get(self.current_regime, REGIME_ALLOCATIONS[Regime.UNKNOWN])

        state = RegimeState(
            regime=self.current_regime,
            confidence=confidence,
            adx=indicators.get("adx", 0),
            atr_pct=indicators.get("atr_pct", 0),
            hurst=indicators.get("hurst", 0.5),
            realised_vol_5d=indicators.get("rv_5d", 0),
            realised_vol_20d=indicators.get("rv_20d", 0),
            vol_ratio=indicators.get("vol_ratio", 1.0),
            vix_proxy=indicators.get("vix_proxy", 0),
            allocation=allocation,
            detected_at=datetime.now(timezone.utc).isoformat(),
            previous_regime=self.regime_history[-1][1].value if self.regime_history else None,
            regime_duration_bars=self.consecutive_bars.get(self.current_regime, 0),
        )

        self.regime_history.append((state.detected_at, self.current_regime, confidence))

        return state

    def get_strategy_allocation(self) -> Dict[str, float]:
        """
        Current capital allocation across strategies.
        This is the output that the portfolio manager uses.
        """
        return REGIME_ALLOCATIONS.get(
            self.current_regime,
            REGIME_ALLOCATIONS[Regime.UNKNOWN]
        )

    def regime_summary(self) -> str:
        return (
            f"Regime: {self.current_regime.value} | "
            f"Duration: {self.consecutive_bars.get(self.current_regime, 0)} bars | "
            f"Method: {'ML' if self.trained else 'RULE'}"
        )
