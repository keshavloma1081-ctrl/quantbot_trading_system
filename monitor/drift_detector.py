"""
Model Drift Detector

ML models decay. The market changes. Features that predicted
price movements in 2022 may be noise in 2024.

This module detects drift early — before losses accumulate:

  1. PSI (Population Stability Index)
     Tracks feature distribution shift over time.
     PSI < 0.10: stable
     PSI 0.10-0.25: investigate
     PSI > 0.25: retrain now

  2. Live AUC monitoring
     Tracks model accuracy on recent live signals.
     If live AUC drops > 0.05 below backtest AUC → alert.

  3. Signal quality decay
     Win rate, P&L per signal trending down → model aging.

  4. Concept drift detection (ADWIN)
     Statistical change-point detection on signal P&L stream.
     No fixed window — detects drift as soon as it's statistically significant.
"""
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque

from infrastructure.logging.logger import get_logger, audit

log = get_logger("drift_detector")


@dataclass
class DriftReport:
    model_name: str
    timestamp: str

    # PSI
    psi_scores: Dict[str, float]      # feature → PSI
    max_psi: float
    psi_status: str                   # STABLE / INVESTIGATE / RETRAIN

    # AUC drift
    backtest_auc: float
    recent_auc: float
    auc_decay: float
    auc_status: str

    # Signal quality
    recent_win_rate: float
    baseline_win_rate: float
    win_rate_trend: float              # slope over time

    # Overall verdict
    should_retrain: bool
    urgency: str                      # LOW / MEDIUM / HIGH / CRITICAL


class PSICalculator:
    """
    Population Stability Index for feature distribution monitoring.
    Compares current feature distribution to training-time baseline.
    """

    N_BINS = 10

    def compute(
        self,
        baseline: np.ndarray,
        current: np.ndarray,
        epsilon: float = 1e-6,
    ) -> float:
        """
        PSI = Σ (P_current - P_baseline) × ln(P_current / P_baseline)

        Returns PSI value.
        Thresholds: <0.10 stable, 0.10-0.25 investigate, >0.25 retrain.
        """
        if len(baseline) < 10 or len(current) < 5:
            return 0.0

        # Use baseline to determine bin edges
        bins = np.percentile(baseline, np.linspace(0, 100, self.N_BINS + 1))
        bins[0]  -= 1e-6
        bins[-1] += 1e-6

        # Compute bin frequencies
        base_counts, _ = np.histogram(baseline, bins=bins)
        curr_counts, _ = np.histogram(current,  bins=bins)

        base_pct = base_counts / (len(baseline) + epsilon)
        curr_pct = curr_counts / (len(current)  + epsilon)

        # Avoid log(0)
        base_pct = np.clip(base_pct, epsilon, None)
        curr_pct = np.clip(curr_pct, epsilon, None)

        psi = np.sum((curr_pct - base_pct) * np.log(curr_pct / base_pct))
        return float(psi)

    def compute_all_features(
        self,
        baseline_df: pd.DataFrame,
        current_df: pd.DataFrame,
        top_n: int = 20,
    ) -> Dict[str, float]:
        """Compute PSI for all features in the dataframe."""
        psi_scores = {}
        common_cols = [c for c in baseline_df.columns if c in current_df.columns]

        for col in common_cols[:top_n]:
            try:
                baseline_vals = baseline_df[col].dropna().values
                current_vals  = current_df[col].dropna().values
                if len(baseline_vals) < 10 or len(current_vals) < 5:
                    continue
                psi_scores[col] = self.compute(baseline_vals, current_vals)
            except Exception:
                continue

        return psi_scores


class ADWINDetector:
    """
    ADWIN (Adaptive Windowing) drift detector.
    Detects change points in a stream without a fixed window.
    More sensitive and faster than fixed-window approaches.
    """

    def __init__(self, delta: float = 0.002):
        self.delta  = delta     # Confidence parameter (lower = more sensitive)
        self.window = deque()
        self.total  = 0.0
        self.n      = 0
        self.drift_detected = False

    def add(self, value: float) -> bool:
        """
        Add new observation. Returns True if drift detected.
        """
        self.window.append(value)
        self.total += value
        self.n += 1
        return self._check_drift()

    def _check_drift(self) -> bool:
        """
        Test if there's a statistically significant change point
        anywhere in the current window.
        """
        if self.n < 30:
            return False

        window_arr = np.array(self.window)
        n = len(window_arr)
        mean_total = window_arr.mean()

        # Test each possible split point
        for split in range(20, n - 10):
            w0 = window_arr[:split]
            w1 = window_arr[split:]

            n0, n1 = len(w0), len(w1)
            m0, m1 = w0.mean(), w1.mean()

            # ADWIN bound
            delta_prime = self.delta / np.log(n)
            m = 1.0 / (1.0/n0 + 1.0/n1)

            # Using Hoeffding bound (simplified ADWIN)
            bound = np.sqrt((1.0 / (2 * m)) * np.log(4 * n / delta_prime))

            if abs(m0 - m1) > bound:
                # Drift detected — shrink window to newer data
                for _ in range(split):
                    removed = self.window.popleft()
                    self.total -= removed
                    self.n -= 1
                self.drift_detected = True
                return True

        return False


class ModelDriftDetector:
    """
    Unified drift detection for all ML models.
    Checks PSI + AUC + ADWIN on every batch of new signals.
    """

    PSI_THRESHOLDS = {
        "stable":       0.10,
        "investigate":  0.25,
        # > 0.25 = retrain
    }
    AUC_DECAY_THRESHOLD = 0.05    # Alert if live AUC drops > 5%
    MIN_SIGNALS_FOR_AUC = 30      # Need this many live signals to compute AUC

    def __init__(self):
        self.psi_calc     = PSICalculator()
        self.adwin        = ADWINDetector(delta=0.002)

        # Baselines (set at training time)
        self.baseline_features: Optional[pd.DataFrame] = None
        self.baseline_auc:      float = 0.0
        self.baseline_win_rate: float = 0.0
        self.model_name:        str   = ""

        # Live tracking
        self.live_signals:      List[Dict] = []
        self.win_rate_history:  List[float] = []
        self.psi_history:       List[Dict]  = []

    def set_baseline(
        self,
        model_name: str,
        features_df: pd.DataFrame,
        backtest_auc: float,
        backtest_win_rate: float,
    ):
        """Set training-time baseline. Call after each model training."""
        self.model_name        = model_name
        self.baseline_features = features_df.copy()
        self.baseline_auc      = backtest_auc
        self.baseline_win_rate = backtest_win_rate
        log.info(
            "Drift baseline set: model={} auc={:.3f} win_rate={:.2%}",
            model_name, backtest_auc, backtest_win_rate,
        )

    def record_signal(
        self,
        signal_id: str,
        features: Dict[str, float],
        predicted_prob: float,
        actual_outcome: Optional[int] = None,  # 1=correct, 0=wrong
    ):
        """Record a live signal for drift monitoring."""
        self.live_signals.append({
            "id":        signal_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "features":  features,
            "prob":      predicted_prob,
            "outcome":   actual_outcome,
        })

        # Update ADWIN with signal profitability
        if actual_outcome is not None:
            drift = self.adwin.add(float(actual_outcome))
            if drift:
                log.warning(
                    "[DRIFT] ADWIN detected distribution change in {} signal outcomes",
                    self.model_name,
                )

        # Keep only last 500 signals
        if len(self.live_signals) > 500:
            self.live_signals = self.live_signals[-500:]

    def check_drift(
        self,
        current_features_df: Optional[pd.DataFrame] = None,
        window_signals: int = 50,
    ) -> DriftReport:
        """
        Run full drift check. Call daily or after every N signals.
        """
        now = datetime.now(timezone.utc).isoformat()

        # ── PSI Check ─────────────────────────────────────
        psi_scores = {}
        max_psi    = 0.0
        psi_status = "STABLE"

        if (self.baseline_features is not None
                and current_features_df is not None
                and len(current_features_df) >= 20):

            psi_scores = self.psi_calc.compute_all_features(
                self.baseline_features, current_features_df, top_n=15
            )
            if psi_scores:
                max_psi = max(psi_scores.values())
                if max_psi > self.PSI_THRESHOLDS["investigate"]:
                    psi_status = "RETRAIN"
                elif max_psi > self.PSI_THRESHOLDS["stable"]:
                    psi_status = "INVESTIGATE"

        # ── AUC Check ─────────────────────────────────────
        recent = [s for s in self.live_signals[-window_signals:]
                  if s["outcome"] is not None]
        recent_auc = self.baseline_auc  # Default: no decay
        auc_status = "STABLE"

        if len(recent) >= self.MIN_SIGNALS_FOR_AUC:
            outcomes = np.array([s["outcome"] for s in recent])
            probs    = np.array([s["prob"]    for s in recent])
            if len(np.unique(outcomes)) > 1:
                try:
                    from sklearn.metrics import roc_auc_score
                    recent_auc = float(roc_auc_score(outcomes, probs))
                except Exception:
                    recent_auc = self.baseline_auc

            auc_decay = self.baseline_auc - recent_auc
            if auc_decay > self.AUC_DECAY_THRESHOLD * 2:
                auc_status = "RETRAIN"
            elif auc_decay > self.AUC_DECAY_THRESHOLD:
                auc_status = "INVESTIGATE"
        else:
            auc_decay = 0.0

        # ── Win Rate Trend ─────────────────────────────────
        resolved = [s for s in self.live_signals if s["outcome"] is not None]
        recent_win_rate = (np.mean([s["outcome"] for s in resolved[-30:]])
                           if len(resolved) >= 10 else self.baseline_win_rate)

        # Compute trend (slope over recent win rate history)
        self.win_rate_history.append(recent_win_rate)
        if len(self.win_rate_history) > 100:
            self.win_rate_history.pop(0)

        win_rate_trend = 0.0
        if len(self.win_rate_history) >= 10:
            x = np.arange(len(self.win_rate_history))
            win_rate_trend = float(np.polyfit(x, self.win_rate_history, 1)[0])

        # ── Overall Verdict ────────────────────────────────
        should_retrain = (
            psi_status == "RETRAIN"
            or auc_status == "RETRAIN"
            or self.adwin.drift_detected
        )

        if psi_status == "RETRAIN" or auc_status == "RETRAIN":
            urgency = "HIGH"
        elif psi_status == "INVESTIGATE" or auc_status == "INVESTIGATE":
            urgency = "MEDIUM"
        elif win_rate_trend < -0.001:
            urgency = "LOW"
        else:
            urgency = "NONE"

        report = DriftReport(
            model_name=self.model_name,
            timestamp=now,
            psi_scores=psi_scores,
            max_psi=max_psi,
            psi_status=psi_status,
            backtest_auc=self.baseline_auc,
            recent_auc=recent_auc,
            auc_decay=self.baseline_auc - recent_auc,
            auc_status=auc_status,
            recent_win_rate=recent_win_rate,
            baseline_win_rate=self.baseline_win_rate,
            win_rate_trend=win_rate_trend,
            should_retrain=should_retrain,
            urgency=urgency,
        )

        if should_retrain:
            log.warning(
                "[DRIFT ALERT] {} needs retraining! PSI={} AUC={} urgency={}",
                self.model_name, psi_status, auc_status, urgency,
            )
            audit("MODEL_DRIFT_DETECTED", {
                "model":          self.model_name,
                "psi_status":     psi_status,
                "max_psi":        max_psi,
                "auc_decay":      self.baseline_auc - recent_auc,
                "should_retrain": should_retrain,
            })

        self.psi_history.append({"timestamp": now, "max_psi": max_psi})
        return report

    def top_drifted_features(self, n: int = 5) -> List[Tuple[str, float]]:
        """Return the features with highest PSI (most drifted)."""
        if not self.psi_history:
            return []
        latest = self.psi_history[-1]
        # Reconstruct from last check_drift call
        if not hasattr(self, "_last_psi_scores"):
            return []
        return sorted(
            self._last_psi_scores.items(), key=lambda x: x[1], reverse=True
        )[:n]
