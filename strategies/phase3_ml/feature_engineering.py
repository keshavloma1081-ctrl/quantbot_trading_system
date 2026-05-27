"""
Feature Engineering Pipeline

The quality of features determines the quality of predictions.
This is where your data science edge lives.

Feature families:
  1. Price action       — OHLCV transforms, returns, log-returns
  2. Technical          — RSI, MACD, Bollinger, ATR, ADX
  3. Microstructure     — Order book imbalance, spread, volume profile
  4. Volatility regime  — Realised vol, vol of vol, GARCH estimates
  5. Momentum           — Multi-period returns, trend strength
  6. Mean reversion     — Z-scores, deviation from rolling mean
  7. Calendar           — Hour, day-of-week, expiry proximity (NSE)
  8. Cross-asset        — BTC dominance, DXY proxy, correlation regime
  9. Interaction        — Feature crosses for non-linear capture

Jane Street rule: Features must have a CAUSAL explanation.
"This feature predicts because X happens in the market structure."
Pure data mining without causal reasoning produces features that
work in-sample and fail immediately out-of-sample.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")

from infrastructure.logging.logger import get_logger

log = get_logger("feature_engineering")


class FeatureEngineer:
    """
    Builds the complete feature matrix from OHLCV + optional auxiliary data.

    Usage:
        fe = FeatureEngineer()
        features_df = fe.build(ohlcv_df, orderbook_df=ob_df)
        X_train = features_df.dropna()
    """

    def __init__(self, include_calendar: bool = True,
                 include_microstructure: bool = False):
        self.include_calendar = include_calendar
        self.include_microstructure = include_microstructure
        self.feature_names_: List[str] = []
        self.n_features_: int = 0

    def build(self, ohlcv: pd.DataFrame,
              orderbook_df: Optional[pd.DataFrame] = None,
              auxiliary: Optional[Dict[str, pd.Series]] = None) -> pd.DataFrame:
        """
        Build full feature matrix. Runs all feature families.

        Args:
            ohlcv:        DataFrame with open/high/low/close/volume + timestamp index
            orderbook_df: Optional L2 orderbook snapshots
            auxiliary:    Optional dict of external series (vix, dxy, btc_dom, etc.)

        Returns:
            DataFrame of features, same index as ohlcv
        """
        if len(ohlcv) < 60:
            log.warning("Insufficient data for feature engineering: {} rows", len(ohlcv))
            return pd.DataFrame()

        df = ohlcv.copy()
        features = pd.DataFrame(index=df.index)

        # ── 1. Price action features ──────────────────────────────
        features = self._price_action(df, features)

        # ── 2. Technical indicators ───────────────────────────────
        features = self._technical_indicators(df, features)

        # ── 3. Volatility features ────────────────────────────────
        features = self._volatility_features(df, features)

        # ── 4. Momentum features ──────────────────────────────────
        features = self._momentum_features(df, features)

        # ── 5. Mean reversion features ────────────────────────────
        features = self._mean_reversion_features(df, features)

        # ── 6. Volume features ────────────────────────────────────
        features = self._volume_features(df, features)

        # ── 7. Calendar features ──────────────────────────────────
        if self.include_calendar and hasattr(df.index, 'hour'):
            features = self._calendar_features(df, features)

        # ── 8. Microstructure (optional) ─────────────────────────
        if self.include_microstructure and orderbook_df is not None:
            features = self._microstructure_features(orderbook_df, features)

        # ── 9. Cross-asset features ───────────────────────────────
        if auxiliary:
            features = self._cross_asset_features(auxiliary, features)

        # ── 10. Interaction features ──────────────────────────────
        features = self._interaction_features(features)

        self.feature_names_ = list(features.columns)
        self.n_features_ = len(self.feature_names_)

        log.debug("Feature matrix built: {} rows × {} features", len(features), self.n_features_)
        return features

    # ─────────────────────────────────────────────
    # 1. Price Action
    # ─────────────────────────────────────────────

    def _price_action(self, df: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
        close = df["close"]
        open_ = df["open"]
        high  = df["high"]
        low   = df["low"]

        # Log returns (stationary, normally distributed)
        log_ret = np.log(close / close.shift(1))
        f["log_ret_1"]  = log_ret
        f["log_ret_2"]  = np.log(close / close.shift(2))
        f["log_ret_5"]  = np.log(close / close.shift(5))
        f["log_ret_10"] = np.log(close / close.shift(10))
        f["log_ret_20"] = np.log(close / close.shift(20))

        # Bar characteristics
        f["bar_range"]    = (high - low) / close           # Normalised range
        f["bar_body"]     = (close - open_) / (high - low + 1e-10)  # Body ratio
        f["upper_wick"]   = (high - np.maximum(open_, close)) / (high - low + 1e-10)
        f["lower_wick"]   = (np.minimum(open_, close) - low) / (high - low + 1e-10)
        f["gap_open"]     = (open_ - close.shift(1)) / close.shift(1)  # Overnight gap

        # Price position within range
        f["close_vs_high"]  = (high - close) / (high - low + 1e-10)
        f["close_vs_low"]   = (close - low)  / (high - low + 1e-10)
        f["hl_range_20d"]   = (high.rolling(20).max() - low.rolling(20).min()) / close

        return f

    # ─────────────────────────────────────────────
    # 2. Technical Indicators
    # ─────────────────────────────────────────────

    def _technical_indicators(self, df: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
        close = df["close"]
        high  = df["high"]
        low   = df["low"]

        # RSI (multiple periods)
        for period in [7, 14, 21]:
            f[f"rsi_{period}"] = self._rsi(close, period)

        # MACD
        ema12 = close.ewm(span=12, min_periods=12).mean()
        ema26 = close.ewm(span=26, min_periods=26).mean()
        macd  = ema12 - ema26
        signal = macd.ewm(span=9, min_periods=9).mean()
        f["macd"]          = macd / close          # Normalised
        f["macd_signal"]   = signal / close
        f["macd_histogram"] = (macd - signal) / close
        f["macd_cross"]    = np.sign(macd - signal) - np.sign((macd - signal).shift(1))

        # Bollinger Bands
        for window in [20, 50]:
            mid = close.rolling(window).mean()
            std = close.rolling(window).std()
            f[f"bb_position_{window}"] = (close - mid) / (2 * std + 1e-10)  # -1 to 1
            f[f"bb_width_{window}"]    = (4 * std) / (mid + 1e-10)          # Band squeeze

        # ATR (normalised)
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low  - close.shift(1)).abs()
        tr  = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        for period in [7, 14]:
            f[f"atr_pct_{period}"] = tr.ewm(span=period).mean() / close

        # ADX
        f["adx_14"] = self._adx(high, low, close, 14)

        # Stochastic
        low_14  = low.rolling(14).min()
        high_14 = high.rolling(14).max()
        f["stoch_k"] = (close - low_14) / (high_14 - low_14 + 1e-10)
        f["stoch_d"] = f["stoch_k"].rolling(3).mean()

        # Williams %R
        f["williams_r"] = (high_14 - close) / (high_14 - low_14 + 1e-10)

        # CCI
        tp = (high + low + close) / 3
        tp_mean = tp.rolling(20).mean()
        tp_std  = tp.rolling(20).std()
        f["cci_20"] = (tp - tp_mean) / (0.015 * tp_std + 1e-10)

        return f

    # ─────────────────────────────────────────────
    # 3. Volatility Features
    # ─────────────────────────────────────────────

    def _volatility_features(self, df: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
        close = df["close"]
        returns = np.log(close / close.shift(1))

        # Realised volatility (multiple windows)
        for w in [5, 10, 20, 60]:
            f[f"rv_{w}"] = returns.rolling(w).std() * np.sqrt(252)

        # Volatility ratios (regime detection)
        f["vol_ratio_5_20"]  = f["rv_5"]  / (f["rv_20"] + 1e-10)
        f["vol_ratio_10_60"] = f["rv_10"] / (f["rv_60"] + 1e-10)

        # Volatility of volatility (vol-of-vol)
        f["vol_of_vol"] = f["rv_20"].rolling(20).std()

        # Parkinson volatility (uses high-low, more efficient than close-to-close)
        f["parkinson_vol"] = (
            np.sqrt(1 / (4 * np.log(2)) *
                    (np.log(df["high"] / df["low"])**2).rolling(20).mean()) * np.sqrt(252)
        )

        # Volatility acceleration
        f["vol_accel_5"]  = f["rv_5"]  - f["rv_5"].shift(5)
        f["vol_accel_10"] = f["rv_10"] - f["rv_10"].shift(5)

        # Z-score of current vol vs its own history
        rv20_mean = f["rv_20"].rolling(60).mean()
        rv20_std  = f["rv_20"].rolling(60).std()
        f["vol_zscore"] = (f["rv_20"] - rv20_mean) / (rv20_std + 1e-10)

        # Skewness and kurtosis of returns
        f["return_skew_20"] = returns.rolling(20).skew()
        f["return_kurt_20"] = returns.rolling(20).kurt()

        return f

    # ─────────────────────────────────────────────
    # 4. Momentum Features
    # ─────────────────────────────────────────────

    def _momentum_features(self, df: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
        close = df["close"]

        # Time-series momentum (Jegadeesh-Titman style)
        for period in [5, 10, 20, 60, 120]:
            f[f"mom_{period}"] = close.pct_change(period)

        # Momentum consistency (fraction of positive days in window)
        daily_ret = close.pct_change()
        f["mom_consistency_20"] = (daily_ret > 0).rolling(20).mean()
        f["mom_consistency_60"] = (daily_ret > 0).rolling(60).mean()

        # Momentum acceleration (change in momentum)
        f["mom_accel_5"]  = f["mom_5"]  - f["mom_5"].shift(5)
        f["mom_accel_20"] = f["mom_20"] - f["mom_20"].shift(10)

        # Moving average alignment (trend quality)
        ma5   = close.rolling(5).mean()
        ma20  = close.rolling(20).mean()
        ma50  = close.rolling(50).mean()
        ma200 = close.rolling(200).mean()

        f["price_vs_ma20"]  = (close - ma20)  / (ma20  + 1e-10)
        f["price_vs_ma50"]  = (close - ma50)  / (ma50  + 1e-10)
        f["ma5_vs_ma20"]    = (ma5  - ma20)   / (ma20  + 1e-10)
        f["ma20_vs_ma50"]   = (ma20 - ma50)   / (ma50  + 1e-10)
        f["ma50_vs_ma200"]  = (ma50 - ma200)  / (ma200 + 1e-10)

        # MA crossover signals (1=golden cross, -1=death cross, 0=neutral)
        f["ma_cross_5_20"]  = np.sign(ma5  - ma20)
        f["ma_cross_20_50"] = np.sign(ma20 - ma50)

        # 52-week high proximity (breakout potential)
        rolling_high = close.rolling(252, min_periods=60).max()
        f["pct_from_52w_high"] = (close - rolling_high) / (rolling_high + 1e-10)

        return f

    # ─────────────────────────────────────────────
    # 5. Mean Reversion Features
    # ─────────────────────────────────────────────

    def _mean_reversion_features(self, df: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
        close = df["close"]

        # Z-scores vs rolling means (how stretched is price?)
        for window in [10, 20, 60]:
            mean = close.rolling(window).mean()
            std  = close.rolling(window).std()
            f[f"zscore_{window}"] = (close - mean) / (std + 1e-10)

        # Mean reversion velocity (how fast is it reverting?)
        f["mr_velocity_5"]  = -f["zscore_20"].diff(5)
        f["mr_velocity_10"] = -f["zscore_20"].diff(10)

        # RSI extremes (oversold/overbought)
        rsi14 = self._rsi(close, 14)
        f["rsi_extreme_high"] = (rsi14 > 70).astype(float)
        f["rsi_extreme_low"]  = (rsi14 < 30).astype(float)
        f["rsi_from_extreme"] = rsi14 - 50  # Signed deviation from neutral

        # Consecutive up/down bars
        daily_sign = np.sign(close.pct_change())
        f["consec_up"]   = (daily_sign == 1).groupby(
            (daily_sign != 1).cumsum()).cumsum() * (daily_sign == 1)
        f["consec_down"]  = (daily_sign == -1).groupby(
            (daily_sign != -1).cumsum()).cumsum() * (daily_sign == -1)

        return f

    # ─────────────────────────────────────────────
    # 6. Volume Features
    # ─────────────────────────────────────────────

    def _volume_features(self, df: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
        if "volume" not in df.columns:
            return f

        vol = df["volume"]
        close = df["close"]

        # Volume ratios
        f["vol_ratio_5_20"]   = vol.rolling(5).mean()  / (vol.rolling(20).mean()  + 1e-10)
        f["vol_ratio_1_5"]    = vol / (vol.rolling(5).mean() + 1e-10)

        # Volume Z-score
        vol_mean = vol.rolling(20).mean()
        vol_std  = vol.rolling(20).std()
        f["vol_zscore"] = (vol - vol_mean) / (vol_std + 1e-10)

        # On-Balance Volume (cumulative volume signed by price direction)
        daily_ret = close.pct_change()
        obv = (np.sign(daily_ret) * vol).cumsum()
        f["obv_ratio"] = obv / (obv.rolling(20).mean() + 1e-10) - 1

        # Volume-weighted price deviation (VWAP proxy)
        vwap_20 = (close * vol).rolling(20).sum() / (vol.rolling(20).sum() + 1e-10)
        f["price_vs_vwap"] = (close - vwap_20) / (vwap_20 + 1e-10)

        # Chaikin Money Flow
        hl_range = df["high"] - df["low"] + 1e-10
        mf_mult  = ((close - df["low"]) - (df["high"] - close)) / hl_range
        f["cmf_20"] = (mf_mult * vol).rolling(20).sum() / (vol.rolling(20).sum() + 1e-10)

        # Volume divergence (price up but volume down = weakness)
        price_mom_5 = close.pct_change(5)
        vol_mom_5   = vol.rolling(5).mean() / (vol.rolling(20).mean() + 1e-10)
        f["vol_price_divergence"] = np.sign(price_mom_5) * np.sign(1 - vol_mom_5)

        return f

    # ─────────────────────────────────────────────
    # 7. Calendar Features
    # ─────────────────────────────────────────────

    def _calendar_features(self, df: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
        try:
            idx = pd.DatetimeIndex(df.index)
        except Exception:
            if "timestamp" in df.columns:
                idx = pd.DatetimeIndex(df["timestamp"])
            else:
                return f

        # Hour of day (crypto trades 24/7, patterns differ by hour)
        hour = idx.hour
        f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        f["hour_cos"] = np.cos(2 * np.pi * hour / 24)

        # Day of week
        dow = idx.dayofweek
        f["dow_sin"] = np.sin(2 * np.pi * dow / 7)
        f["dow_cos"] = np.cos(2 * np.pi * dow / 7)

        # Month
        month = idx.month
        f["month_sin"] = np.sin(2 * np.pi * month / 12)
        f["month_cos"] = np.cos(2 * np.pi * month / 12)

        # NSE-specific: proximity to weekly Thursday expiry
        days_to_thursday = (3 - dow) % 7  # 0 = Thursday
        f["days_to_expiry"] = days_to_thursday
        f["expiry_week"] = (days_to_thursday <= 2).astype(float)

        # Month-end effect (institutional rebalancing)
        days_in_month = idx.days_in_month
        day_of_month  = idx.day
        f["days_to_month_end"] = days_in_month - day_of_month
        f["is_month_end"] = (f["days_to_month_end"] <= 3).astype(float)

        return f

    # ─────────────────────────────────────────────
    # 8. Microstructure Features (order book)
    # ─────────────────────────────────────────────

    def _microstructure_features(self, ob_df: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
        """
        Order book imbalance features.
        ob_df must have: bid_volume, ask_volume, spread_bps, mid columns.
        """
        if "bid_volume" not in ob_df.columns:
            return f

        # Order book imbalance (OBI) — core microstructure signal
        bid = ob_df["bid_volume"]
        ask = ob_df["ask_volume"]
        f["obi"]          = (bid - ask) / (bid + ask + 1e-10)
        f["obi_ma5"]       = f["obi"].rolling(5).mean()
        f["obi_momentum"]  = f["obi"] - f["obi"].shift(5)

        # Spread as % of mid
        if "spread_bps" in ob_df.columns:
            f["spread_bps"] = ob_df["spread_bps"]
            f["spread_zscore"] = (
                (ob_df["spread_bps"] - ob_df["spread_bps"].rolling(20).mean()) /
                (ob_df["spread_bps"].rolling(20).std() + 1e-10)
            )

        # Volume ratio (buy pressure)
        f["vol_imbalance"] = (bid - ask) / (bid + ask + 1e-10)

        return f

    # ─────────────────────────────────────────────
    # 9. Cross-Asset Features
    # ─────────────────────────────────────────────

    def _cross_asset_features(self, auxiliary: Dict[str, pd.Series],
                               f: pd.DataFrame) -> pd.DataFrame:
        """
        Cross-asset signal features.
        auxiliary keys: 'btc_dom', 'eth_btc', 'dxy', 'vix', 'us10y'
        """
        for name, series in auxiliary.items():
            if series is None or len(series) < 5:
                continue
            aligned = series.reindex(f.index, method="ffill")

            f[f"aux_{name}"]         = aligned
            f[f"aux_{name}_ret_5"]   = aligned.pct_change(5)
            f[f"aux_{name}_zscore"]  = (
                (aligned - aligned.rolling(20).mean()) /
                (aligned.rolling(20).std() + 1e-10)
            )

        return f

    # ─────────────────────────────────────────────
    # 10. Interaction Features
    # ─────────────────────────────────────────────

    def _interaction_features(self, f: pd.DataFrame) -> pd.DataFrame:
        """
        Hand-crafted feature crosses based on market logic.
        "High volume + high momentum = strong trend"
        "High vol + oversold RSI = possible reversal"
        """
        # Momentum × Volume (confirms momentum with volume)
        if "mom_5" in f.columns and "vol_ratio_1_5" in f.columns:
            f["mom_vol_confirm"] = f["mom_5"] * f["vol_ratio_1_5"]

        # Volatility × RSI extreme (vol spike at extreme = potential reversal)
        if "vol_zscore" in f.columns and "rsi_from_extreme" in f.columns:
            f["vol_rsi_interaction"] = f["vol_zscore"] * f["rsi_from_extreme"].abs()

        # Trend × Mean reversion (ADX confirms whether to follow trend or fade)
        if "adx_14" in f.columns and "zscore_20" in f.columns:
            f["adx_mr_interact"] = f["adx_14"] * f["zscore_20"].abs()

        # BB position × volume (breakout confirmation)
        if "bb_position_20" in f.columns and "vol_zscore" in f.columns:
            f["bb_vol_breakout"] = f["bb_position_20"] * f["vol_zscore"]

        return f

    # ─────────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────────

    @staticmethod
    def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
        delta = close.diff()
        gain  = delta.where(delta > 0, 0).ewm(com=period-1, min_periods=period).mean()
        loss  = (-delta.where(delta < 0, 0)).ewm(com=period-1, min_periods=period).mean()
        rs    = gain / (loss + 1e-10)
        return 100 - (100 / (1 + rs))

    @staticmethod
    def _adx(high: pd.Series, low: pd.Series, close: pd.Series,
             period: int = 14) -> pd.Series:
        up   = high - high.shift(1)
        down = low.shift(1) - low
        plus_dm  = np.where((up > down) & (up > 0), up, 0.0)
        minus_dm = np.where((down > up) & (down > 0), down, 0.0)

        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low  - close.shift(1)).abs()
        tr  = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.ewm(span=period, min_periods=period).mean()

        plus_di  = 100 * pd.Series(plus_dm,  index=high.index).ewm(span=period).mean() / (atr + 1e-10)
        minus_di = 100 * pd.Series(minus_dm, index=high.index).ewm(span=period).mean() / (atr + 1e-10)
        dx  = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
        return dx.ewm(span=period).mean()

    def get_feature_names(self) -> List[str]:
        return self.feature_names_

    def remove_low_variance(self, features: pd.DataFrame,
                            threshold: float = 1e-6) -> pd.DataFrame:
        """Remove features with near-zero variance (no predictive power)."""
        var = features.var()
        keep = var[var > threshold].index
        removed = len(features.columns) - len(keep)
        if removed > 0:
            log.debug("Removed {} low-variance features", removed)
        return features[keep]

    def remove_high_correlation(self, features: pd.DataFrame,
                                threshold: float = 0.95) -> pd.DataFrame:
        """Remove highly correlated features (redundant information)."""
        corr_matrix = features.corr().abs()
        upper = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
        if to_drop:
            log.debug("Removed {} highly correlated features", len(to_drop))
        return features.drop(columns=to_drop)


# ─────────────────────────────────────────────
# LABEL GENERATOR
# ─────────────────────────────────────────────

class LabelGenerator:
    """
    Generates training labels for supervised ML.

    Types:
      - DIRECTION:   1 = up, 0 = down (N bars forward)
      - TRIPLE_BAR:  1 = hit take profit, -1 = hit stop, 0 = timeout
      - SHARPE:      Continuous: forward Sharpe ratio
      - QUANTILE:    Top/bottom quantile of forward returns
    """

    @staticmethod
    def direction(close: pd.Series, horizon: int = 5,
                  min_move_bps: float = 10) -> pd.Series:
        """
        Binary direction label.
        1 = close will be higher in `horizon` bars (by at least min_move_bps)
        0 = close will be lower or flat
        """
        fwd_ret = close.shift(-horizon) / close - 1
        min_move = min_move_bps / 10000
        label = (fwd_ret > min_move).astype(int)
        label[fwd_ret.isna()] = np.nan
        return label

    @staticmethod
    def triple_barrier(close: pd.Series, atr: pd.Series,
                       horizon: int = 20, atr_mult_tp: float = 2.0,
                       atr_mult_sl: float = 1.0) -> pd.Series:
        """
        Triple barrier labeling (Lopez de Prado method).

        For each bar, look forward up to `horizon` bars:
          +1: price hits take-profit first (atr_mult_tp × ATR above entry)
          -1: price hits stop-loss first  (atr_mult_sl × ATR below entry)
           0: neither hit within horizon (timeout)

        Better than simple direction labels because it accounts for
        path dependency — the actual trade outcome, not just the endpoint.
        """
        labels = []
        for i in range(len(close)):
            if i + horizon >= len(close):
                labels.append(np.nan)
                continue

            entry = close.iloc[i]
            atr_val = atr.iloc[i]
            tp = entry + atr_mult_tp * atr_val
            sl = entry - atr_mult_sl * atr_val

            label = 0
            for j in range(1, horizon + 1):
                future_price = close.iloc[i + j]
                if future_price >= tp:
                    label = 1
                    break
                elif future_price <= sl:
                    label = -1
                    break

            labels.append(label)

        return pd.Series(labels, index=close.index)

    @staticmethod
    def forward_sharpe(returns: pd.Series, horizon: int = 20) -> pd.Series:
        """
        Continuous label: Sharpe ratio of next `horizon` bars.
        Models predict "is the next N bars going to be good risk-adjusted?"
        """
        fwd_sharpe = []
        for i in range(len(returns)):
            if i + horizon >= len(returns):
                fwd_sharpe.append(np.nan)
                continue
            fwd = returns.iloc[i+1:i+horizon+1]
            if fwd.std() > 0:
                fwd_sharpe.append(fwd.mean() / fwd.std() * np.sqrt(252 / horizon))
            else:
                fwd_sharpe.append(0.0)
        return pd.Series(fwd_sharpe, index=returns.index)

    @staticmethod
    def quantile_label(forward_returns: pd.Series,
                       top_pct: float = 0.3, bottom_pct: float = 0.3) -> pd.Series:
        """
        Quantile label: 1 = top X%, -1 = bottom X%, 0 = middle.
        Used for long/short portfolio construction.
        """
        top_thresh    = forward_returns.quantile(1 - top_pct)
        bottom_thresh = forward_returns.quantile(bottom_pct)

        label = pd.Series(0, index=forward_returns.index)
        label[forward_returns >= top_thresh]    = 1
        label[forward_returns <= bottom_thresh] = -1
        return label
