"""
Phase 2 Strategy: Statistical Pairs Trading

The edge: Two cointegrated assets share a long-run equilibrium.
When the spread between them deviates beyond 2σ, mean reversion
is statistically likely. We trade the spread, not the direction.

This is NOT correlation trading. Correlation is not cointegration.
Two stocks can be highly correlated but NOT cointegrated.
We test for cointegration — shared stochastic trend — using
the Engle-Granger and Johansen procedures.

Pairs this works on (historically):
  Crypto:  BTC/ETH, BNB/ETH
  India:   HDFCBANK/ICICIBANK, RELIANCE/ONGC, INFY/TCS

Signal logic:
  1. Test cointegration (ADF on residuals, p < 0.05)
  2. Fit hedge ratio via OLS (dynamic: rolling 60-day)
  3. Compute spread Z-score (rolling mean + std)
  4. Enter at |Z| > 2.0 (long cheap, short expensive)
  5. Exit at |Z| < 0.5 (mean reversion complete)
  6. Stop at |Z| > 3.5 (relationship breaking down)
  7. ML filter: LightGBM predicts reversion probability

Jane Street principle: Only trade pairs where you understand
WHY they are cointegrated (same sector, same commodity input,
regulatory linkage). Random mining of 1000 pairs will find
spurious correlations that fail out-of-sample.
"""
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
import warnings
warnings.filterwarnings("ignore")

from infrastructure.logging.logger import get_logger, audit

log = get_logger("pairs_trading")


# ─────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────

@dataclass
class CointegrationResult:
    asset_a: str
    asset_b: str
    is_cointegrated: bool
    adf_pvalue: float           # ADF test on residuals (< 0.05 = cointegrated)
    coint_pvalue: float         # Engle-Granger p-value
    hedge_ratio: float          # OLS beta: spread = price_a - hedge_ratio * price_b
    half_life_days: float       # Mean reversion speed
    correlation: float
    tested_at: str = ""

    @property
    def quality(self) -> str:
        if self.adf_pvalue < 0.01 and self.half_life_days < 20:
            return "STRONG"
        elif self.adf_pvalue < 0.05 and self.half_life_days < 40:
            return "MODERATE"
        else:
            return "WEAK"


@dataclass
class SpreadState:
    asset_a: str
    asset_b: str
    hedge_ratio: float
    spread: float
    spread_mean: float
    spread_std: float
    zscore: float
    zscore_prev: float
    half_life: float
    lookback: int
    timestamp: str


@dataclass
class PairPosition:
    position_id: str
    asset_a: str
    asset_b: str
    side: str                   # LONG_SPREAD | SHORT_SPREAD
    qty_a: float
    qty_b: float
    entry_price_a: float
    entry_price_b: float
    entry_spread: float
    entry_zscore: float
    hedge_ratio: float
    opened_at: str
    stop_zscore: float = 3.5
    target_zscore: float = 0.3
    unrealised_pnl: float = 0.0
    status: str = "OPEN"


# ─────────────────────────────────────────────
# COINTEGRATION TESTER
# ─────────────────────────────────────────────

class CointegrationTester:
    """
    Tests whether two price series share a cointegrating relationship.

    Method:
      1. Engle-Granger two-step procedure
      2. ADF test on OLS residuals
      3. Half-life estimation (OU process)
      4. Dynamic hedge ratio via rolling OLS
    """

    def __init__(self, min_obs: int = 120, significance: float = 0.05):
        self.min_obs = min_obs
        self.significance = significance

    def test(self, prices_a: pd.Series, prices_b: pd.Series,
             name_a: str = "A", name_b: str = "B") -> CointegrationResult:
        """Full cointegration test battery."""
        if len(prices_a) < self.min_obs or len(prices_b) < self.min_obs:
            return self._failed_result(name_a, name_b, "Insufficient data")

        # Align series
        df = pd.DataFrame({"a": prices_a, "b": prices_b}).dropna()
        if len(df) < self.min_obs:
            return self._failed_result(name_a, name_b, "Too many NaN")

        a = df["a"].values
        b = df["b"].values

        # Step 1: Engle-Granger cointegration test
        try:
            _, coint_pval, _ = coint(np.log(a), np.log(b))
        except Exception:
            coint_pval = 1.0

        # Step 2: OLS hedge ratio
        b_const = add_constant(np.log(b))
        ols_result = OLS(np.log(a), b_const).fit()
        hedge_ratio = ols_result.params[1]
        residuals = ols_result.resid

        # Step 3: ADF test on residuals (key test for cointegration)
        try:
            adf_stat, adf_pval, _, _, adf_crit, _ = adfuller(residuals, autolag="AIC")
        except Exception:
            adf_pval = 1.0

        # Step 4: Half-life (OU process fit)
        half_life = self._estimate_half_life(residuals)

        # Step 5: Correlation
        correlation = float(np.corrcoef(np.log(a), np.log(b))[0, 1])

        # Verdict
        is_cointegrated = (
            adf_pval < self.significance
            and coint_pval < self.significance
            and 2 < half_life < 60  # Not too fast (noise) or too slow (not tradeable)
            and hedge_ratio > 0      # Must be positive relationship
        )

        result = CointegrationResult(
            asset_a=name_a,
            asset_b=name_b,
            is_cointegrated=is_cointegrated,
            adf_pvalue=float(adf_pval),
            coint_pvalue=float(coint_pval),
            hedge_ratio=float(hedge_ratio),
            half_life_days=float(half_life),
            correlation=correlation,
            tested_at=datetime.now(timezone.utc).isoformat(),
        )

        log.info(
            "Cointegration {}/{}: coint={:.3f} adf={:.3f} hl={:.1f}d corr={:.2f} → {}",
            name_a, name_b, coint_pval, adf_pval, half_life,
            correlation, "COINTEGRATED" if is_cointegrated else "NOT COINTEGRATED",
        )

        return result

    def _estimate_half_life(self, residuals: np.ndarray) -> float:
        """
        Estimate OU process half-life.
        Fit: Δy_t = λ * y_{t-1} + ε  (λ < 0 = mean-reverting)
        Half-life = -log(2) / log(1 + λ)   [discrete-time correct formula]
        """
        try:
            delta_y = pd.Series(residuals[1:] - residuals[:-1])
            y_lag = pd.Series(residuals[:-1])
            ols = OLS(delta_y.values, add_constant(y_lag.values)).fit()
            lam = float(ols.params[1])
            if lam >= 0:
                return 999.0  # Non-mean-reverting
            log_arg = 1 + lam
            if log_arg <= 0:
                return 999.0
            half_life = -np.log(2) / np.log(log_arg)
            return float(np.clip(half_life, 0.5, 999))
        except Exception:
            return 999.0

    def _failed_result(self, a, b, reason) -> CointegrationResult:
        log.debug("Cointegration test failed {}/{}: {}", a, b, reason)
        return CointegrationResult(
            asset_a=a, asset_b=b, is_cointegrated=False,
            adf_pvalue=1.0, coint_pvalue=1.0,
            hedge_ratio=1.0, half_life_days=999,
            correlation=0.0,
        )

    def rolling_hedge_ratio(self, prices_a: pd.Series, prices_b: pd.Series,
                            window: int = 60) -> pd.Series:
        """
        Dynamic hedge ratio — re-estimated every window bars.
        Prevents stale static hedge ratio in regime shifts.
        """
        hedge_ratios = []
        for i in range(len(prices_a)):
            if i < window:
                hedge_ratios.append(np.nan)
                continue
            a_w = np.log(prices_a.iloc[i-window:i].values)
            b_w = np.log(prices_b.iloc[i-window:i].values)
            try:
                ols = OLS(a_w, add_constant(b_w)).fit()
                hedge_ratios.append(ols.params[1])
            except Exception:
                hedge_ratios.append(hedge_ratios[-1] if hedge_ratios else 1.0)

        return pd.Series(hedge_ratios, index=prices_a.index)


# ─────────────────────────────────────────────
# SPREAD CALCULATOR
# ─────────────────────────────────────────────

class SpreadCalculator:
    """Computes spread, Z-score, and generates trade signals."""

    def __init__(self, lookback: int = 60, entry_z: float = 2.0,
                 exit_z: float = 0.3, stop_z: float = 3.5):
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.stop_z = stop_z

    def compute_spread(self, prices_a: pd.Series, prices_b: pd.Series,
                       hedge_ratio: float) -> pd.DataFrame:
        """
        Compute spread and Z-score time series.
        spread = log(price_a) - hedge_ratio * log(price_b)
        """
        log_a = np.log(prices_a)
        log_b = np.log(prices_b)
        spread = log_a - hedge_ratio * log_b

        roll_mean = spread.rolling(self.lookback, min_periods=30).mean()
        roll_std = spread.rolling(self.lookback, min_periods=30).std()
        zscore = (spread - roll_mean) / (roll_std + 1e-10)

        return pd.DataFrame({
            "price_a": prices_a,
            "price_b": prices_b,
            "log_a": log_a,
            "log_b": log_b,
            "spread": spread,
            "spread_mean": roll_mean,
            "spread_std": roll_std,
            "zscore": zscore,
        })

    def current_state(self, spread_df: pd.DataFrame,
                      asset_a: str, asset_b: str,
                      hedge_ratio: float, half_life: float) -> SpreadState:
        """Get current spread state from latest data."""
        latest = spread_df.iloc[-1]
        prev = spread_df.iloc[-2] if len(spread_df) > 1 else latest

        return SpreadState(
            asset_a=asset_a,
            asset_b=asset_b,
            hedge_ratio=hedge_ratio,
            spread=float(latest["spread"]),
            spread_mean=float(latest["spread_mean"]),
            spread_std=float(latest["spread_std"]),
            zscore=float(latest["zscore"]),
            zscore_prev=float(prev["zscore"]),
            half_life=half_life,
            lookback=self.lookback,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def get_signal(self, state: SpreadState) -> Optional[str]:
        """
        Generate trading signal from spread state.
        Returns: LONG_SPREAD | SHORT_SPREAD | EXIT | STOP | None
        """
        z = state.zscore
        z_prev = state.zscore_prev

        # Stop loss — relationship breaking down
        if abs(z) > self.stop_z:
            return "STOP"

        # Entry signals (Z-score threshold)
        if z < -self.entry_z and z_prev >= -self.entry_z:  # Crossed below -2
            return "LONG_SPREAD"   # A cheap vs B, expect A to rise / B to fall
        elif z > self.entry_z and z_prev <= self.entry_z:  # Crossed above +2
            return "SHORT_SPREAD"  # A expensive vs B, expect A to fall / B to rise

        # Exit signals (mean reversion complete)
        if abs(z) < self.exit_z:
            return "EXIT"

        return None


# ─────────────────────────────────────────────
# ML FILTER
# ─────────────────────────────────────────────

class MLSpreadFilter:
    """
    LightGBM classifier to filter spread trade signals.
    Predicts probability of mean reversion within half_life days.

    Features:
      - Current Z-score and recent Z-score history
      - Spread momentum (Z-score direction of change)
      - Rolling correlation (regime check)
      - Volatility of spread
      - Market regime (VIX proxy)
      - Time-of-day / day-of-week for crypto
    """

    def __init__(self, min_training_samples: int = 200):
        self.model = None
        self.is_trained = False
        self.min_samples = min_training_samples
        self.feature_names = []

    def build_features(self, spread_df: pd.DataFrame) -> pd.DataFrame:
        """Engineer features from spread time series."""
        df = spread_df.copy()
        z = df["zscore"]

        features = pd.DataFrame(index=df.index)

        # Z-score levels and history
        features["zscore"] = z
        features["zscore_abs"] = z.abs()
        features["zscore_lag1"] = z.shift(1)
        features["zscore_lag3"] = z.shift(3)
        features["zscore_lag5"] = z.shift(5)

        # Momentum — direction and speed of mean reversion
        features["zscore_momentum_3"] = z - z.shift(3)
        features["zscore_momentum_5"] = z - z.shift(5)
        features["zscore_direction"] = np.sign(z - z.shift(1))

        # Spread volatility regimes
        features["spread_vol_5"] = df["spread"].rolling(5).std()
        features["spread_vol_20"] = df["spread"].rolling(20).std()
        features["vol_ratio"] = features["spread_vol_5"] / (features["spread_vol_20"] + 1e-10)

        # Rolling correlation (relationship stability)
        log_a = df["log_a"]
        log_b = df["log_b"]
        features["corr_20"] = log_a.rolling(20).corr(log_b)
        features["corr_60"] = log_a.rolling(60).corr(log_b)
        features["corr_delta"] = features["corr_20"] - features["corr_60"]

        # Return features for individual assets
        features["ret_a_5"] = df["price_a"].pct_change(5)
        features["ret_b_5"] = df["price_b"].pct_change(5)
        features["ret_divergence"] = features["ret_a_5"] - features["ret_b_5"]

        # Z-score exceedance duration
        above_2 = (z.abs() > 2.0).astype(int)
        features["bars_above_2"] = above_2.groupby((~above_2.astype(bool)).cumsum()).cumsum()

        self.feature_names = list(features.columns)
        return features.dropna()

    def create_labels(self, spread_df: pd.DataFrame, half_life: float) -> pd.Series:
        """
        Create binary labels for training.
        Label = 1 if spread reverts within half_life days, 0 otherwise.
        """
        z = spread_df["zscore"]
        horizon = max(3, int(half_life))
        labels = []

        for i in range(len(z)):
            if i + horizon >= len(z):
                labels.append(np.nan)
                continue
            current_z = z.iloc[i]
            future_z = z.iloc[i+1:i+horizon+1]
            # Reversion: spread moves toward zero
            if current_z > 0:
                reverted = (future_z < 0.5).any()
            else:
                reverted = (future_z > -0.5).any()
            labels.append(1 if reverted else 0)

        return pd.Series(labels, index=z.index)

    def train(self, spread_df: pd.DataFrame, half_life: float) -> bool:
        """Train ML filter on historical spread data."""
        try:
            import lightgbm as lgb
        except ImportError:
            log.warning("LightGBM not available, ML filter disabled")
            return False

        features = self.build_features(spread_df)
        labels = self.create_labels(spread_df, half_life)

        # Align
        common_idx = features.index.intersection(labels.dropna().index)
        X = features.loc[common_idx]
        y = labels.loc[common_idx]

        # Only train on bars where |Z| > 1.5 (potential entry zones)
        trade_zone = spread_df.loc[common_idx, "zscore"].abs() > 1.5
        X = X[trade_zone]
        y = y[trade_zone]

        if len(X) < self.min_samples:
            log.warning("Insufficient training samples for ML filter: {}/{}", len(X), self.min_samples)
            return False

        # Train/val split (temporal — never shuffle time series)
        split = int(len(X) * 0.80)
        X_train, X_val = X.iloc[:split], X.iloc[split:]
        y_train, y_val = y.iloc[:split], y.iloc[split:]

        self.model = lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        )
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(20, verbose=False), lgb.log_evaluation(0)],
        )

        val_acc = self.model.score(X_val, y_val)
        self.is_trained = True

        log.info(
            "ML filter trained: {} samples, val_accuracy={:.2%}",
            len(X_train), val_acc,
        )
        return True

    def predict_reversion_probability(self, spread_df: pd.DataFrame) -> float:
        """
        Return probability of mean reversion for current bar.
        Returns 0.5 (neutral) if model not trained.
        """
        if not self.is_trained or self.model is None:
            return 0.5

        features = self.build_features(spread_df)
        if len(features) == 0:
            return 0.5

        latest = features.iloc[[-1]][self.feature_names]
        try:
            prob = self.model.predict_proba(latest)[0][1]
            return float(prob)
        except Exception as e:
            log.warning("ML prediction failed: {}", e)
            return 0.5


# ─────────────────────────────────────────────
# PAIRS TRADING STRATEGY
# ─────────────────────────────────────────────

class PairsTradingStrategy:
    """
    Full pairs trading strategy engine.

    Flow:
      1. Initialise with configured pairs
      2. Test cointegration on warmup data
      3. On each bar: compute spread → check signal → ML filter → execute
      4. Manage open positions (exits, stops)
    """

    # Default pairs with fundamental justification
    DEFAULT_PAIRS = [
        ("BTC/USDT", "ETH/USDT",      "Crypto market cap leaders, same demand drivers"),
        ("BNB/USDT", "ETH/USDT",      "Competing smart contract platforms"),
    ]

    ENTRY_Z = 2.0
    EXIT_Z = 0.3
    STOP_Z = 3.5
    LOOKBACK = 60
    ML_MIN_PROB = 0.55              # Minimum ML reversion probability to enter
    MAX_POSITIONS = 3               # Max concurrent pair positions
    CAPITAL_PER_PAIR = 0.15         # 15% of capital per pair

    # Structural break & retest settings
    RETEST_EVERY_BARS     = 500     # Re-run cointegration test every N bars (~20 trading days hourly)
    MIN_CORRELATION_LIVE  = 0.55    # Pause if rolling 20d correlation drops below this
    STRUCTURAL_BREAK_PVAL = 0.10    # ADF p-value above this = relationship breaking down
    CORRELATION_WINDOW    = 20      # Days for rolling correlation check

    def __init__(self, capital: float, paper_mode: bool = True):
        self.capital = capital
        self.paper_mode = paper_mode

        self.tester = CointegrationTester()
        self.calculator = SpreadCalculator(
            lookback=self.LOOKBACK,
            entry_z=self.ENTRY_Z,
            exit_z=self.EXIT_Z,
            stop_z=self.STOP_Z,
        )

        self.cointegration_results: Dict[str, CointegrationResult] = {}
        self.ml_filters: Dict[str, MLSpreadFilter] = {}
        self.open_positions: Dict[str, PairPosition] = {}
        self.closed_trades: List[Dict] = []
        self.spread_history: Dict[str, pd.DataFrame] = {}

        # Structural break / retest tracking
        self._bar_counts: Dict[str, int] = {}       # bars since last cointegration retest
        self._paused_pairs: Dict[str, str] = {}     # pair_key → pause reason
        self._last_adf_pval: Dict[str, float] = {}  # rolling ADF check

        log.info("PairsTradingStrategy initialised | capital={:,.0f} | paper={}", capital, paper_mode)

    def initialise_pair(self, price_data: Dict[str, pd.DataFrame],
                        asset_a: str, asset_b: str) -> CointegrationResult:
        """
        Test cointegration and train ML filter for a pair.
        Call this on startup and periodically re-test (monthly).
        """
        pair_key = f"{asset_a}_{asset_b}"

        if asset_a not in price_data or asset_b not in price_data:
            log.error("Price data missing for pair {}/{}", asset_a, asset_b)
            return self.tester._failed_result(asset_a, asset_b, "Missing data")

        prices_a = price_data[asset_a]["close"]
        prices_b = price_data[asset_b]["close"]

        # Cointegration test
        result = self.tester.test(prices_a, prices_b, asset_a, asset_b)
        self.cointegration_results[pair_key] = result

        if not result.is_cointegrated:
            log.warning("Pair {}/{} NOT cointegrated (adf={:.3f}). Skipping.",
                        asset_a, asset_b, result.adf_pvalue)
            return result

        # Build spread history
        spread_df = self.calculator.compute_spread(prices_a, prices_b, result.hedge_ratio)
        self.spread_history[pair_key] = spread_df

        # Train ML filter
        ml_filter = MLSpreadFilter()
        trained = ml_filter.train(spread_df, result.half_life_days)
        self.ml_filters[pair_key] = ml_filter

        log.info(
            "Pair {}/{} initialised: hl={:.1f}d hedge={:.3f} quality={} ml_trained={}",
            asset_a, asset_b, result.half_life_days, result.hedge_ratio,
            result.quality, trained,
        )

        return result

    def on_bar(self, price_data: Dict[str, pd.DataFrame],
               asset_a: str, asset_b: str) -> Optional[Dict]:
        """
        Process latest bar. Returns trade signal dict or None.
        Called on every new price bar.
        """
        pair_key = f"{asset_a}_{asset_b}"

        # Check pair is initialised
        if pair_key not in self.cointegration_results:
            return None

        coint_result = self.cointegration_results[pair_key]
        if not coint_result.is_cointegrated:
            return None

        # Increment bar counter
        self._bar_counts[pair_key] = self._bar_counts.get(pair_key, 0) + 1

        # Check position limit
        if len(self.open_positions) >= self.MAX_POSITIONS:
            return None

        # Get latest prices
        if asset_a not in price_data or asset_b not in price_data:
            return None

        price_a = price_data[asset_a]["close"].iloc[-1]
        price_b = price_data[asset_b]["close"].iloc[-1]

        # Update spread history
        prices_a = price_data[asset_a]["close"]
        prices_b = price_data[asset_b]["close"]

        # ── Structural Break Detection (every bar) ─────────────
        # Re-check ADF on recent residuals. If p-value rises above
        # STRUCTURAL_BREAK_PVAL, the pair is no longer mean-reverting.
        # This catches regime changes BEFORE the Z-score stop fires.
        if len(prices_a) >= 60:
            try:
                from statsmodels.tsa.stattools import adfuller
                log_a = np.log(prices_a.tail(120))
                log_b = np.log(prices_b.tail(120))
                from statsmodels.regression.linear_model import OLS
                from statsmodels.tools import add_constant
                residuals = OLS(log_a.values, add_constant(log_b.values)).fit().resid
                _, adf_pval, *_ = adfuller(residuals, autolag="AIC")
                self._last_adf_pval[pair_key] = float(adf_pval)

                if adf_pval > self.STRUCTURAL_BREAK_PVAL:
                    # Close any open position in this pair
                    if pair_key in self.open_positions:
                        pos = self.open_positions[pair_key]
                        result = self._check_exit(
                            pair_key,
                            self.calculator.current_state(
                                self.calculator.compute_spread(prices_a, prices_b, coint_result.hedge_ratio),
                                asset_a, asset_b, coint_result.hedge_ratio, coint_result.half_life_days,
                            ),
                            price_a, price_b,
                        )
                        if result:
                            result["exit_reason"] = f"STRUCTURAL_BREAK: ADF p={adf_pval:.3f}"
                            return result
                    self._paused_pairs[pair_key] = f"ADF p={adf_pval:.3f} > {self.STRUCTURAL_BREAK_PVAL}"
                    log.warning("Structural break detected in {}: ADF p={:.3f}. No new entries for 30 days.",
                                pair_key, adf_pval)
                    return None
                elif pair_key in self._paused_pairs and adf_pval < self.STRUCTURAL_BREAK_PVAL * 0.5:
                    # Cointegration restored — unpause
                    del self._paused_pairs[pair_key]
                    log.info("Pair {} cointegration restored (ADF p={:.3f}). Resuming.", pair_key, adf_pval)

            except Exception:
                pass  # Don't block trading on indicator failure

        # ── Check if pair is paused ─────────────────────────────
        if pair_key in self._paused_pairs:
            return None

        # ── Rolling Correlation Check ───────────────────────────
        # If 20-day rolling correlation drops below MIN_CORRELATION_LIVE,
        # the pair relationship is weakening — pause new entries.
        if len(prices_a) >= self.CORRELATION_WINDOW:
            ret_a = prices_a.pct_change().tail(self.CORRELATION_WINDOW)
            ret_b = prices_b.pct_change().tail(self.CORRELATION_WINDOW)
            rolling_corr = float(ret_a.corr(ret_b))
            if rolling_corr < self.MIN_CORRELATION_LIVE:
                self._paused_pairs[pair_key] = f"Low correlation: {rolling_corr:.2f} < {self.MIN_CORRELATION_LIVE}"
                log.warning("Pair {} correlation dropped to {:.2f}. Pausing new entries.", pair_key, rolling_corr)
                return None

        # ── Periodic Cointegration Retest ────────────────────────
        # Every RETEST_EVERY_BARS bars, re-run full cointegration test.
        # Market structure changes — a pair cointegrated 6 months ago
        # may not be cointegrated today. This catches that.
        if self._bar_counts.get(pair_key, 0) % self.RETEST_EVERY_BARS == 0 and self._bar_counts.get(pair_key, 0) > 0:
            log.info("Periodic cointegration retest for {} (bar {})", pair_key, self._bar_counts[pair_key])
            new_result = self.tester.test(prices_a, prices_b, asset_a, asset_b)
            if not new_result.is_cointegrated:
                self.cointegration_results[pair_key] = new_result
                self._paused_pairs[pair_key] = f"Failed periodic retest (ADF p={new_result.adf_pvalue:.3f})"
                log.warning("Pair {} FAILED periodic retest — pausing. Retest in {} bars.",
                            pair_key, self.RETEST_EVERY_BARS)
                return None
            else:
                # Update with fresh hedge ratio
                self.cointegration_results[pair_key] = new_result
                log.info("Pair {} passed periodic retest. HL={:.1f}d hedge={:.3f}",
                         pair_key, new_result.half_life_days, new_result.hedge_ratio)
                coint_result = new_result

        # Dynamic hedge ratio (rolling OLS)
        if len(prices_a) >= 60:
            recent_hedge = self.tester.rolling_hedge_ratio(
                prices_a.tail(100), prices_b.tail(100), window=60
            ).iloc[-1]
            if not np.isnan(recent_hedge):
                hedge_ratio = recent_hedge
            else:
                hedge_ratio = coint_result.hedge_ratio
        else:
            hedge_ratio = coint_result.hedge_ratio

        spread_df = self.calculator.compute_spread(prices_a, prices_b, hedge_ratio)
        self.spread_history[pair_key] = spread_df

        state = self.calculator.current_state(
            spread_df, asset_a, asset_b, hedge_ratio, coint_result.half_life_days
        )

        # Check exit for existing position
        if pair_key in self.open_positions:
            return self._check_exit(pair_key, state, price_a, price_b)

        # Check entry
        signal = self.calculator.get_signal(state)
        if signal not in ("LONG_SPREAD", "SHORT_SPREAD"):
            return None

        # ML filter
        ml_prob = 0.5
        if pair_key in self.ml_filters:
            ml_prob = self.ml_filters[pair_key].predict_reversion_probability(spread_df)
            if ml_prob < self.ML_MIN_PROB:
                log.debug(
                    "ML filter blocked entry {}/{}: prob={:.2%} < {:.2%}",
                    asset_a, asset_b, ml_prob, self.ML_MIN_PROB,
                )
                return None

        # Size position
        capital_to_deploy = self.capital * self.CAPITAL_PER_PAIR
        qty_a = capital_to_deploy / (2 * price_a)      # Half capital in each leg
        qty_b = (qty_a * price_a * hedge_ratio) / price_b

        # Enter position
        position_id = f"PAIRS_{pair_key}_{int(datetime.now().timestamp())}"
        position = PairPosition(
            position_id=position_id,
            asset_a=asset_a,
            asset_b=asset_b,
            side=signal,
            qty_a=qty_a,
            qty_b=qty_b,
            entry_price_a=price_a,
            entry_price_b=price_b,
            entry_spread=state.spread,
            entry_zscore=state.zscore,
            hedge_ratio=hedge_ratio,
            opened_at=datetime.now(timezone.utc).isoformat(),
        )
        self.open_positions[pair_key] = position

        trade_signal = {
            "action": "ENTER",
            "pair": pair_key,
            "side": signal,
            "asset_a": asset_a,
            "asset_b": asset_b,
            "qty_a": qty_a,
            "qty_b": qty_b,
            "price_a": price_a,
            "price_b": price_b,
            "zscore": state.zscore,
            "hedge_ratio": hedge_ratio,
            "ml_probability": ml_prob,
            "half_life": coint_result.half_life_days,
        }

        log.info(
            "[PAPER] PAIRS ENTRY: {} | side={} z={:.2f} ml_prob={:.2%} hl={:.1f}d",
            pair_key, signal, state.zscore, ml_prob, coint_result.half_life_days,
        )
        audit("STRATEGY_ENTER", trade_signal, strategy="pairs_trading")
        return trade_signal

    def _check_exit(self, pair_key: str, state: SpreadState,
                    price_a: float, price_b: float) -> Optional[Dict]:
        """Check exit conditions for open pair position."""
        pos = self.open_positions[pair_key]
        z = state.zscore

        exit_signal = self.calculator.get_signal(state)

        reason = None
        if exit_signal == "STOP":
            reason = f"STOP: Z={z:.2f} > {self.STOP_Z}"
        elif exit_signal == "EXIT":
            reason = f"TARGET: Z={z:.2f} < {self.EXIT_Z}"
        elif abs(z) < self.EXIT_Z:
            reason = "MEAN_REVERSION_COMPLETE"

        if reason is None:
            # Update unrealised P&L
            if pos.side == "LONG_SPREAD":
                pnl_a = (price_a - pos.entry_price_a) * pos.qty_a
                pnl_b = (pos.entry_price_b - price_b) * pos.qty_b
            else:
                pnl_a = (pos.entry_price_a - price_a) * pos.qty_a
                pnl_b = (price_b - pos.entry_price_b) * pos.qty_b
            pos.unrealised_pnl = pnl_a + pnl_b
            return None

        # Close position
        if pos.side == "LONG_SPREAD":
            pnl_a = (price_a - pos.entry_price_a) * pos.qty_a
            pnl_b = (pos.entry_price_b - price_b) * pos.qty_b
        else:
            pnl_a = (pos.entry_price_a - price_a) * pos.qty_a
            pnl_b = (price_b - pos.entry_price_b) * pos.qty_b

        gross_pnl = pnl_a + pnl_b
        commission = (pos.qty_a * price_a + pos.qty_b * price_b) * 0.001 * 2
        net_pnl = gross_pnl - commission

        trade_record = {
            "action": "EXIT",
            "pair": pair_key,
            "side": pos.side,
            "entry_zscore": pos.entry_zscore,
            "exit_zscore": z,
            "pnl_a": pnl_a,
            "pnl_b": pnl_b,
            "gross_pnl": gross_pnl,
            "net_pnl": net_pnl,
            "exit_reason": reason,
        }

        self.closed_trades.append(trade_record)
        del self.open_positions[pair_key]

        log.info(
            "PAIRS EXIT: {} | pnl={:+.4f} reason={}",
            pair_key, net_pnl, reason,
        )
        audit("STRATEGY_EXIT", trade_record, strategy="pairs_trading")
        return trade_record

    def get_spread_zscore(self, asset_a: str, asset_b: str) -> Optional[float]:
        """Get current Z-score for a pair."""
        pair_key = f"{asset_a}_{asset_b}"
        if pair_key not in self.spread_history:
            return None
        spread_df = self.spread_history[pair_key]
        if spread_df.empty:
            return None
        return float(spread_df["zscore"].iloc[-1])

    def summary(self) -> Dict:
        """Performance summary across all pairs."""
        if not self.closed_trades:
            pf = win_rate = avg_pnl = 0
        else:
            pnls = [t["net_pnl"] for t in self.closed_trades]
            wins = [p for p in pnls if p > 0]
            losses = [p for p in pnls if p <= 0]
            win_rate = len(wins) / len(pnls)
            avg_pnl = np.mean(pnls)
            pf = abs(sum(wins) / sum(losses)) if losses and sum(losses) != 0 else 999

        return {
            "strategy": "pairs_trading",
            "cointegrated_pairs": sum(1 for r in self.cointegration_results.values() if r.is_cointegrated),
            "open_positions": len(self.open_positions),
            "closed_trades": len(self.closed_trades),
            "win_rate": win_rate,
            "avg_pnl": avg_pnl,
            "profit_factor": pf,
            "total_pnl": sum(t["net_pnl"] for t in self.closed_trades),
        }
