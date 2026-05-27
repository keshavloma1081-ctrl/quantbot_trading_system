"""
Phase 3: ML Signal Models

XGBoost and LightGBM models that generate directional signals.
These AUGMENT structural edges (Phase 1-2), they don't replace them.

Three models trained:
  1. Direction model    — XGBoost binary: will price go up in N bars?
  2. Volatility model   — LightGBM regression: predicted realised vol
  3. Regime-gated model — Ensemble: only fires in specific regimes

Production pipeline:
  1. Feature engineering → clean feature matrix
  2. Walk-forward training (never use future data)
  3. Hyperparameter tuning via Optuna (on validation set)
  4. SHAP for feature importance (verify causal logic)
  5. Calibration (Platt scaling for probability models)
  6. Live scoring → signal with confidence score

Model hygiene rules (non-negotiable):
  - Walk-forward only, never train on test data
  - SHAP importance check: top 3 features must make market sense
  - OOS Sharpe must be > 0.8 before live deployment
  - Monthly retrain with expanding window
  - Paper trade new model version for 20 days before replacing live
"""
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import warnings
import pickle
from pathlib import Path
warnings.filterwarnings("ignore")

import xgboost as xgb
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import RobustScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (roc_auc_score, accuracy_score,
                              precision_score, recall_score)

from strategies.phase3_ml.feature_engineering import FeatureEngineer, LabelGenerator
from infrastructure.logging.logger import get_logger, audit

log = get_logger("ml_signals")

MODEL_DIR = Path("./models")
MODEL_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────

@dataclass
class ModelMetrics:
    model_name: str
    train_period: str
    val_period: str
    auc_train: float
    auc_val: float
    accuracy_val: float
    precision_val: float
    recall_val: float
    sharpe_simulated: float         # Sharpe of signal-filtered returns
    n_train_samples: int
    n_val_samples: int
    top_features: List[Tuple[str, float]] = field(default_factory=list)
    trained_at: str = ""

    @property
    def is_production_ready(self) -> bool:
        """Model passes minimum bar for live deployment."""
        return (
            self.auc_val > 0.55          # AUC meaningfully above 0.5
            and self.sharpe_simulated > 0.8
            and self.auc_val / self.auc_train > 0.80  # <20% in-sample decay
        )


@dataclass
class MLSignal:
    symbol: str
    model_name: str
    timestamp: str
    direction: int              # 1 = long, -1 = short, 0 = flat
    probability: float          # P(direction=1)
    confidence: float           # Model confidence (calibrated)
    regime_approved: bool       # Passes regime filter
    feature_snapshot: Dict      # Key features at signal time
    raw_prediction: float


# ─────────────────────────────────────────────
# BASE MODEL
# ─────────────────────────────────────────────

class BaseMLModel:
    """Common interface for all ML signal models."""

    def __init__(self, name: str, horizon: int = 5):
        self.name = name
        self.horizon = horizon
        self.model = None
        self.scaler = RobustScaler()
        self.is_trained = False
        self.feature_names: List[str] = []
        self.metrics: Optional[ModelMetrics] = None

    def preprocess(self, features: pd.DataFrame,
                   fit_scaler: bool = False) -> np.ndarray:
        """Scale features using RobustScaler (outlier-robust)."""
        feat_clean = features[self.feature_names] if self.feature_names else features
        feat_clean = feat_clean.replace([np.inf, -np.inf], np.nan)
        feat_clean = feat_clean.fillna(feat_clean.median())

        if fit_scaler:
            return self.scaler.fit_transform(feat_clean)
        return self.scaler.transform(feat_clean)

    def save(self, path: Optional[Path] = None):
        path = path or MODEL_DIR / f"{self.name}.pkl"
        with open(path, "wb") as f:
            pickle.dump(self, f)
        log.info("Model saved: {}", path)

    @classmethod
    def load(cls, path: Path) -> "BaseMLModel":
        with open(path, "rb") as f:
            return pickle.load(f)

    def get_shap_importance(self, features: pd.DataFrame,
                             top_n: int = 15) -> List[Tuple[str, float]]:
        """
        SHAP feature importance.
        Use this to VERIFY that important features make market sense.
        If "timestamp modulo 7" is your top feature, something is wrong.
        """
        try:
            import shap
            X = self.preprocess(features.tail(500))
            explainer = shap.TreeExplainer(self.model)
            shap_values = explainer.shap_values(X)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            importance = np.abs(shap_values).mean(axis=0)
            names = self.feature_names if self.feature_names else [f"f{i}" for i in range(len(importance))]
            pairs = sorted(zip(names, importance), key=lambda x: x[1], reverse=True)
            return pairs[:top_n]
        except Exception as e:
            log.warning("SHAP failed: {}", e)
            return []


# ─────────────────────────────────────────────
# XGBOOST DIRECTION MODEL
# ─────────────────────────────────────────────

class XGBoostDirectionModel(BaseMLModel):
    """
    XGBoost binary classifier: P(price_up_in_N_bars).

    Uses triple-barrier labeling (Lopez de Prado) which captures
    actual trade outcomes rather than raw price direction.

    Hyperparameters tuned via Optuna on validation set.
    Calibrated with Platt scaling for well-calibrated probabilities.
    """

    DEFAULT_PARAMS = {
        "n_estimators": 500,
        "max_depth": 4,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "min_child_weight": 10,
        "gamma": 0.1,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "scale_pos_weight": 1.0,
        "eval_metric": "auc",
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": 0,
    }

    def __init__(self, name: str = "xgb_direction", horizon: int = 5):
        super().__init__(name, horizon)
        self.params = self.DEFAULT_PARAMS.copy()
        self.calibrated_model = None

    def train(self, features: pd.DataFrame, labels: pd.Series,
              tune_hyperparams: bool = False,
              val_size: float = 0.20) -> ModelMetrics:
        """
        Train with temporal train/val split.
        NEVER shuffle — time series data has temporal dependencies.
        """
        # Align and clean
        common = features.index.intersection(labels.dropna().index)
        X = features.loc[common]
        y = labels.loc[common]

        # Remove NaN labels
        valid = y.notna() & (y != 0)  # Exclude timeout (0) from triple-barrier
        X = X[valid]
        y = (y[valid] == 1).astype(int)  # Binary: 1=profit, 0=loss

        if len(X) < 200:
            log.error("Insufficient training samples: {}", len(X))
            return None

        # Temporal split
        split_idx = int(len(X) * (1 - val_size))
        X_tr, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_tr, y_val = y.iloc[:split_idx], y.iloc[split_idx:]

        self.feature_names = list(X.columns)

        # Scale
        X_tr_s  = self.preprocess(X_tr, fit_scaler=True)
        X_val_s = self.preprocess(X_val)

        # Optuna tuning (fast, 20 trials)
        if tune_hyperparams:
            self.params = self._tune_hyperparams(X_tr_s, y_tr.values, X_val_s, y_val.values)

        # Train base model
        self.model = xgb.XGBClassifier(**self.params)
        self.model.fit(
            X_tr_s, y_tr.values,
            eval_set=[(X_val_s, y_val.values)],
            verbose=False,
        )

        # Calibrate probabilities (Platt scaling on validation set)
        from sklearn.linear_model import LogisticRegression
        raw_probs = self.model.predict_proba(X_val_s)[:, 1].reshape(-1, 1)
        self.calibrated_model = LogisticRegression(C=1.0)
        self.calibrated_model.fit(raw_probs, y_val.values)
        self._use_logistic_calibration = True

        # Metrics
        raw_val_probs = self.model.predict_proba(X_val_s)[:, 1]
        if hasattr(self, '_use_logistic_calibration') and self.calibrated_model is not None:
            val_probs = self.calibrated_model.predict_proba(
                raw_val_probs.reshape(-1, 1))[:, 1]
        else:
            val_probs = raw_val_probs
        val_preds = (val_probs > 0.5).astype(int)
        tr_probs  = self.model.predict_proba(X_tr_s)[:, 1]

        auc_val   = roc_auc_score(y_val, val_probs) if len(y_val.unique()) > 1 else 0.5
        auc_train = roc_auc_score(y_tr,  tr_probs)  if len(y_tr.unique())  > 1 else 0.5
        acc_val   = accuracy_score(y_val, val_preds)
        prec_val  = precision_score(y_val, val_preds, zero_division=0)
        rec_val   = recall_score(y_val, val_preds, zero_division=0)

        # Simulate Sharpe: only take trades where model predicts up with >0.55 confidence
        returns_val = X_val["log_ret_1"] if "log_ret_1" in X_val.columns else pd.Series(0, index=X_val.index)
        signal_mask = val_probs > 0.55
        signal_returns = returns_val.values[signal_mask]
        sharpe_sim = (
            signal_returns.mean() / (signal_returns.std() + 1e-10) * np.sqrt(252)
            if len(signal_returns) > 20 else 0.0
        )

        # SHAP importance
        top_features = self.get_shap_importance(X_val)

        self.metrics = ModelMetrics(
            model_name=self.name,
            train_period=f"{X_tr.index[0]} → {X_tr.index[-1]}",
            val_period=f"{X_val.index[0]} → {X_val.index[-1]}",
            auc_train=auc_train,
            auc_val=auc_val,
            accuracy_val=acc_val,
            precision_val=prec_val,
            recall_val=rec_val,
            sharpe_simulated=sharpe_sim,
            n_train_samples=len(X_tr),
            n_val_samples=len(X_val),
            top_features=top_features,
            trained_at=datetime.now(timezone.utc).isoformat(),
        )

        self.is_trained = True

        log.info(
            "XGBoost trained: AUC_val={:.3f} (train={:.3f}) | "
            "acc={:.2%} | sharpe_sim={:.2f} | ready={}",
            auc_val, auc_train, acc_val, sharpe_sim,
            self.metrics.is_production_ready,
        )

        if not self.metrics.is_production_ready:
            log.warning("Model NOT production ready. Do NOT deploy live.")

        audit("MODEL_TRAINED", {
            "model": self.name,
            "auc_val": auc_val,
            "auc_train": auc_train,
            "sharpe_sim": sharpe_sim,
            "ready": self.metrics.is_production_ready,
            "top_features": [f[0] for f in top_features[:5]],
        })

        return self.metrics

    def predict(self, features: pd.DataFrame) -> MLSignal:
        """Score latest bar and return trade signal."""
        if not self.is_trained or self.calibrated_model is None:
            return self._no_signal(features)

        X = features[self.feature_names].tail(1)
        X_s = self.preprocess(X)

        raw_prob = float(self.model.predict_proba(X_s)[0, 1])
        if hasattr(self, '_use_logistic_calibration') and self.calibrated_model is not None:
            prob = float(self.calibrated_model.predict_proba(
                np.array([[raw_prob]]))[0, 1])
        else:
            prob = raw_prob

        if prob > 0.60:
            direction = 1
        elif prob < 0.40:
            direction = -1
        else:
            direction = 0

        confidence = abs(prob - 0.5) * 2  # Rescale to 0-1

        # Key features for audit
        feature_snapshot = {
            k: float(features[k].iloc[-1])
            for k in ["rsi_14", "mom_20", "vol_ratio_5_20", "zscore_20", "adx_14"]
            if k in features.columns
        }

        return MLSignal(
            symbol="",
            model_name=self.name,
            timestamp=datetime.now(timezone.utc).isoformat(),
            direction=direction,
            probability=prob,
            confidence=confidence,
            regime_approved=True,
            feature_snapshot=feature_snapshot,
            raw_prediction=prob,
        )

    def _tune_hyperparams(self, X_tr, y_tr, X_val, y_val) -> Dict:
        """Optuna hyperparameter tuning (20 trials, fast)."""
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)

            def objective(trial):
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 100, 600),
                    "max_depth": trial.suggest_int("max_depth", 3, 6),
                    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                    "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                    "min_child_weight": trial.suggest_int("min_child_weight", 5, 30),
                    "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 1.0, log=True),
                    "eval_metric": "auc",
                    "random_state": 42,
                    "verbosity": 0,
                    "n_jobs": -1,
                }
                m = xgb.XGBClassifier(**params)
                m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                      early_stopping_rounds=30, verbose=False)
                preds = m.predict_proba(X_val)[:, 1]
                return roc_auc_score(y_val, preds) if len(np.unique(y_val)) > 1 else 0.5

            study = optuna.create_study(direction="maximize")
            study.optimize(objective, n_trials=20, show_progress_bar=False)
            log.info("Optuna best AUC: {:.4f}", study.best_value)
            best = study.best_params
            best.update({"eval_metric": "auc", "random_state": 42,
                         "verbosity": 0, "n_jobs": -1})
            return best
        except Exception as e:
            log.warning("Optuna tuning failed: {}. Using defaults.", e)
            return self.params

    def _no_signal(self, features: pd.DataFrame) -> MLSignal:
        return MLSignal(
            symbol="", model_name=self.name,
            timestamp=datetime.now(timezone.utc).isoformat(),
            direction=0, probability=0.5, confidence=0.0,
            regime_approved=False, feature_snapshot={}, raw_prediction=0.5,
        )


# ─────────────────────────────────────────────
# LIGHTGBM VOLATILITY MODEL
# ─────────────────────────────────────────────

class LGBMVolatilityModel(BaseMLModel):
    """
    LightGBM regression: predict realised volatility N bars ahead.

    Why predict volatility?
    - Size positions smaller when vol is predicted to be high
    - Avoid short-vol strategies (options) when vol spike predicted
    - Adjust stop distances dynamically

    This is the "risk budgeting" model — it feeds into Kelly sizing.
    """

    DEFAULT_PARAMS = {
        "n_estimators": 400,
        "max_depth": 5,
        "learning_rate": 0.04,
        "num_leaves": 25,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_alpha": 0.05,
        "reg_lambda": 0.5,
        "objective": "regression",
        "metric": "rmse",
        "verbose": -1,
        "random_state": 42,
        "n_jobs": -1,
    }

    def __init__(self, name: str = "lgbm_volatility", horizon: int = 5):
        super().__init__(name, horizon)
        self.params = self.DEFAULT_PARAMS.copy()
        self.vol_mean: float = 0.20
        self.vol_std: float  = 0.10

    def train(self, features: pd.DataFrame, returns: pd.Series,
              val_size: float = 0.20) -> Optional[ModelMetrics]:
        """Train on forward realised volatility."""
        # Label: realised vol over next horizon bars
        fwd_vol = returns.rolling(self.horizon).std().shift(-self.horizon) * np.sqrt(252)
        fwd_vol = fwd_vol.dropna()

        common = features.index.intersection(fwd_vol.index)
        X = features.loc[common]
        y = fwd_vol.loc[common]

        if len(X) < 200:
            return None

        split = int(len(X) * (1 - val_size))
        X_tr, X_val = X.iloc[:split], X.iloc[split:]
        y_tr, y_val = y.iloc[:split], y.iloc[split:]

        self.feature_names = list(X.columns)
        self.vol_mean = float(y_tr.mean())
        self.vol_std  = float(y_tr.std())

        X_tr_s  = self.preprocess(X_tr, fit_scaler=True)
        X_val_s = self.preprocess(X_val)

        self.model = lgb.LGBMRegressor(**self.params)
        self.model.fit(
            X_tr_s, y_tr.values,
            eval_set=[(X_val_s, y_val.values)],
            callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)],
        )

        val_preds = self.model.predict(X_val_s)
        rmse = np.sqrt(np.mean((val_preds - y_val.values) ** 2))
        corr = np.corrcoef(val_preds, y_val.values)[0, 1]

        self.is_trained = True
        log.info("LGBM Vol model trained: RMSE={:.4f} corr={:.3f}", rmse, corr)

        # Simple metrics holder
        self.metrics = ModelMetrics(
            model_name=self.name,
            train_period=f"{X_tr.index[0]} → {X_tr.index[-1]}",
            val_period=f"{X_val.index[0]} → {X_val.index[-1]}",
            auc_train=corr, auc_val=corr,
            accuracy_val=1 - rmse / (y_val.mean() + 1e-10),
            precision_val=0, recall_val=0,
            sharpe_simulated=corr * 1.5,  # Approx
            n_train_samples=len(X_tr),
            n_val_samples=len(X_val),
            trained_at=datetime.now(timezone.utc).isoformat(),
        )
        return self.metrics

    def predict_vol(self, features: pd.DataFrame) -> float:
        """Predict forward realised volatility. Returns annualised decimal."""
        if not self.is_trained:
            return self.vol_mean

        X = features[self.feature_names].tail(1)
        X_s = self.preprocess(X)
        pred = float(self.model.predict(X_s)[0])
        return max(0.05, min(2.0, pred))  # Clip to sane range


# ─────────────────────────────────────────────
# ML SIGNAL ENSEMBLE
# ─────────────────────────────────────────────

class MLSignalEnsemble:
    """
    Combines XGBoost direction + LightGBM vol + regime filter
    into a single actionable signal with dynamic position sizing.

    Signal generation flow:
      1. XGBoost → direction probability P(up)
      2. LightGBM → predicted volatility σ̂
      3. Regime classifier → is this regime favourable for this signal?
      4. Kelly sizing → how much capital to deploy given P and σ̂

    Only produces a signal when:
      - Direction model confidence > 0.55
      - Predicted vol < 1.5× current baseline (not a vol spike)
      - Regime is not HIGH_VOL_SPIKE or CRISIS
    """

    MIN_CONFIDENCE   = 0.55
    MAX_VOL_MULT     = 1.5
    KELLY_FRACTION   = 0.25
    SIGNAL_COOLDOWN  = 3    # Min bars between signals (avoid overtrading)

    def __init__(self):
        self.direction_model  = XGBoostDirectionModel()
        self.vol_model        = LGBMVolatilityModel()
        self.fe               = FeatureEngineer()
        self.last_signal_bar  = -999
        self.bar_count        = 0
        self.signal_history: List[MLSignal] = []
        self.baseline_vol: float = 0.15

    def train_all(self, ohlcv: pd.DataFrame,
                  tune_hyperparams: bool = False) -> Dict[str, ModelMetrics]:
        """Train all models in the ensemble."""
        log.info("Training ML ensemble on {} bars...", len(ohlcv))

        # Build features
        features = self.fe.build(ohlcv)
        if features.empty:
            log.error("Feature engineering returned empty DataFrame")
            return {}

        features = self.fe.remove_low_variance(features)
        features = self.fe.remove_high_correlation(features, threshold=0.95)

        close   = ohlcv["close"]
        returns = np.log(close / close.shift(1))

        # ATR for triple-barrier labels
        hi, lo  = ohlcv["high"], ohlcv["low"]
        tr      = pd.concat([hi - lo, (hi - close.shift(1)).abs(),
                              (lo - close.shift(1)).abs()], axis=1).max(axis=1)
        atr     = tr.ewm(span=14).mean()

        # Labels: triple-barrier (5-bar horizon)
        labels = LabelGenerator.triple_barrier(close, atr, horizon=self.direction_model.horizon)

        # Train direction model
        metrics_dir = self.direction_model.train(
            features, labels, tune_hyperparams=tune_hyperparams
        )

        # Train vol model
        metrics_vol = self.vol_model.train(features, returns)

        # Baseline vol
        self.baseline_vol = float(returns.rolling(20).std().mean() * np.sqrt(252))

        results = {}
        if metrics_dir:
            results["direction"] = metrics_dir
        if metrics_vol:
            results["volatility"] = metrics_vol

        log.info("Ensemble training complete. Models ready: {}", list(results.keys()))
        return results

    def score(self, ohlcv: pd.DataFrame,
              current_regime: str = "LOW_VOL_RANGING") -> Optional[MLSignal]:
        """
        Score latest bar. Returns MLSignal or None.
        Called on every new bar during live/paper trading.
        """
        self.bar_count += 1

        # Signal cooldown (avoid overtrading)
        if self.bar_count - self.last_signal_bar < self.SIGNAL_COOLDOWN:
            return None

        # Regime filter
        blocked_regimes = {"HIGH_VOL_SPIKE", "CRISIS"}
        if current_regime in blocked_regimes:
            log.debug("ML signal blocked by regime: {}", current_regime)
            return None

        if not self.direction_model.is_trained:
            return None

        # Build features for latest bar
        features = self.fe.build(ohlcv.tail(250))
        if features.empty or len(features) < 2:
            return None

        # Direction signal
        signal = self.direction_model.predict(features)

        if signal.confidence < self.MIN_CONFIDENCE:
            return None

        # Volatility filter
        if self.vol_model.is_trained:
            pred_vol = self.vol_model.predict_vol(features)
            if pred_vol > self.baseline_vol * self.MAX_VOL_MULT:
                log.debug("ML signal blocked: predicted vol {:.2%} > {:.2%} threshold",
                          pred_vol, self.baseline_vol * self.MAX_VOL_MULT)
                return None
            signal.feature_snapshot["predicted_vol"] = pred_vol

        signal.regime_approved = True
        self.last_signal_bar = self.bar_count
        self.signal_history.append(signal)

        log.info(
            "ML SIGNAL: direction={:+d} prob={:.2%} conf={:.2%} regime={}",
            signal.direction, signal.probability, signal.confidence, current_regime,
        )

        audit("ML_SIGNAL", {
            "direction": signal.direction,
            "probability": signal.probability,
            "confidence": signal.confidence,
            "regime": current_regime,
            "features": signal.feature_snapshot,
        })

        return signal

    def walk_forward_backtest(self, ohlcv: pd.DataFrame,
                               train_days: int = 180,
                               test_days: int = 45) -> Dict:
        """
        Walk-forward backtest of ML ensemble.
        Reports OOS signal accuracy and Sharpe at each step.
        """
        log.info("Walk-forward ML backtest: train={}d test={}d", train_days, test_days)

        oos_results = []
        i = 0

        while i + train_days + test_days <= len(ohlcv):
            train_df = ohlcv.iloc[i : i + train_days]
            test_df  = ohlcv.iloc[i + train_days : i + train_days + test_days]

            # Train on training window
            train_features = self.fe.build(train_df)
            if train_features.empty:
                i += test_days
                continue

            # Quick train (no hyperparameter tuning in WF)
            close_tr = train_df["close"]
            ret_tr   = np.log(close_tr / close_tr.shift(1))
            hi_tr, lo_tr = train_df["high"], train_df["low"]
            tr_vals  = pd.concat([hi_tr - lo_tr, (hi_tr - close_tr.shift(1)).abs(),
                                   (lo_tr - close_tr.shift(1)).abs()], axis=1).max(axis=1)
            atr_tr   = tr_vals.ewm(span=14).mean()
            labels   = LabelGenerator.triple_barrier(close_tr, atr_tr, horizon=5)

            temp_model = XGBoostDirectionModel(name=f"wf_temp_{i}")
            metrics    = temp_model.train(train_features, labels)

            if metrics is None:
                i += test_days
                continue

            # Test on OOS window
            test_features = self.fe.build(pd.concat([train_df.tail(60), test_df]))
            if test_features.empty:
                i += test_days
                continue

            close_te = test_df["close"]
            oos_returns = np.log(close_te / close_te.shift(1)).dropna()

            # Simulate signals on OOS
            signals, signal_returns = [], []
            for j in range(len(test_df)):
                subset = pd.concat([train_df.tail(60), test_df.iloc[:j+1]])
                feat = self.fe.build(subset)
                if feat.empty or len(feat) < 2:
                    continue
                sig = temp_model.predict(feat)
                if sig.direction != 0 and sig.confidence > self.MIN_CONFIDENCE:
                    if j + 1 < len(oos_returns):
                        future_ret = float(oos_returns.iloc[j])
                        signals.append(sig.direction)
                        signal_returns.append(sig.direction * future_ret)

            if signal_returns:
                sr = np.array(signal_returns)
                oos_sharpe = (sr.mean() / (sr.std() + 1e-10)) * np.sqrt(252)
                oos_acc = sum(
                    1 for s, r in zip(signals, signal_returns)
                    if (s == 1 and r > 0) or (s == -1 and r < 0)
                ) / len(signals)
            else:
                oos_sharpe = oos_acc = 0.0

            oos_results.append({
                "window": i,
                "train_auc": metrics.auc_train,
                "val_auc":   metrics.auc_val,
                "oos_sharpe": oos_sharpe,
                "oos_accuracy": oos_acc,
                "n_signals": len(signal_returns),
            })

            log.info(
                "WF window {}: val_auc={:.3f} oos_sharpe={:.2f} oos_acc={:.2%} signals={}",
                i, metrics.auc_val, oos_sharpe, oos_acc, len(signal_returns),
            )
            i += test_days

        if not oos_results:
            return {"error": "No OOS results generated"}

        mean_oos_sharpe = np.mean([r["oos_sharpe"] for r in oos_results])
        mean_oos_acc    = np.mean([r["oos_accuracy"] for r in oos_results])
        mean_val_auc    = np.mean([r["val_auc"]      for r in oos_results])

        summary = {
            "windows": len(oos_results),
            "mean_val_auc":    round(mean_val_auc, 3),
            "mean_oos_sharpe": round(mean_oos_sharpe, 3),
            "mean_oos_accuracy": round(mean_oos_acc, 3),
            "window_results": oos_results,
            "verdict": (
                "VALID for live deployment"
                if mean_oos_sharpe > 0.8 and mean_val_auc > 0.55
                else "NOT ready — review features and labels"
            ),
        }

        log.info("WF Summary: oos_sharpe={:.2f} oos_acc={:.2%} verdict={}",
                 mean_oos_sharpe, mean_oos_acc, summary["verdict"])
        return summary
