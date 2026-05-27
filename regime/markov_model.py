"""
Markov Regime Model (Hidden Markov Model)

Replaces the hard-label regime classifier with a probabilistic
state machine that:

  1. Learns regime transition probabilities from history
  2. Outputs full probability distribution over regimes
  3. Detects transitions before they fully materialise
  4. Feeds continuous probability weights into Kelly sizing

Architecture:
  Observable: returns, realised vol, vol-ratio, momentum, vol-of-vol
  Hidden:     true market regime (what we want to know)
  Transition: P(regime_t+1 | regime_t)  ← learned by EM
  Emission:   P(observations | regime)  ← learned by EM
  Inference:  P(regime_t | obs_1..t)    ← forward algorithm (Viterbi for path)

Key advantage over rule-based:
  Rule-based says: "ADX > 25 AND vol_ratio < 1.2 → LOW_VOL_TRENDING"
  HMM says: "P(LOW_VOL_TRENDING)=0.68, P(HIGH_VOL_SPIKE)=0.22 → scale positions by 0.80"
  The second is continuous, probabilistic, and pre-adapts before regime flips.
"""
import numpy as np
import pandas as pd
import warnings
import pickle
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

warnings.filterwarnings("ignore")

from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

from infrastructure.logging.logger import get_logger, audit

log = get_logger("markov_regime")

MODEL_DIR = Path("./models")
MODEL_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────
# REGIME DEFINITIONS
# ─────────────────────────────────────────────

class HMMRegime(Enum):
    LOW_VOL_RANGING   = "LOW_VOL_RANGING"
    LOW_VOL_TRENDING  = "LOW_VOL_TRENDING"
    HIGH_VOL_SPIKE    = "HIGH_VOL_SPIKE"
    HIGH_VOL_TRENDING = "HIGH_VOL_TRENDING"
    CRISIS            = "CRISIS"

# Risk reduction per regime: how much to reduce positions when in this state
REGIME_RISK_REDUCTION = {
    HMMRegime.LOW_VOL_RANGING:   0.00,   # No reduction — optimal regime
    HMMRegime.LOW_VOL_TRENDING:  0.00,   # No reduction
    HMMRegime.HIGH_VOL_SPIKE:    0.50,   # Reduce by 50%
    HMMRegime.HIGH_VOL_TRENDING: 0.25,   # Reduce by 25%
    HMMRegime.CRISIS:            0.85,   # Reduce by 85% — emergency
}


# ─────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────

@dataclass
class MarkovRegimeState:
    """
    Full probabilistic regime state. Richer than rule-based RegimeState.
    Use regime_probs for everything — not just .regime.
    """
    regime: HMMRegime                          # Most likely regime (argmax)
    confidence: float                          # P(most likely regime)
    regime_probs: Dict[str, float]             # Full distribution: name → P
    transition_probs: Dict[str, float]         # 1-step forecast: name → P
    expected_stay_days: float                  # Expected time until regime switch
    position_scale: float                      # [0,1] — scale all positions by this
    regime_velocity: float                     # Is current regime strengthening?
    recent_path: List[str] = field(default_factory=list)
    detected_at: str = ""
    n_observations: int = 0


@dataclass
class TransitionAlert:
    from_regime: str
    to_regime: str
    probability: float
    threshold: float
    action: str
    detected_at: str


# ─────────────────────────────────────────────
# FEATURE BUILDER
# ─────────────────────────────────────────────

class HMMFeatureBuilder:
    """
    Builds 5-feature observation sequence for HMM.
    Small feature set avoids curse of dimensionality in Gaussian.
    """
    FEATURES = ["log_ret", "rv_5d", "vol_ratio", "momentum_20", "vol_of_vol"]

    def build(self, ohlcv: pd.DataFrame, min_rows: int = 60) -> Optional[np.ndarray]:
        if len(ohlcv) < min_rows:
            return None
        close = ohlcv["close"]
        r = np.log(close / close.shift(1))
        f = pd.DataFrame(index=ohlcv.index)
        f["log_ret"]     = r
        f["rv_5d"]       = r.rolling(5).std() * np.sqrt(252)
        f["vol_ratio"]   = r.rolling(5).std() / (r.rolling(20).std() + 1e-10)
        f["momentum_20"] = close.pct_change(20)
        f["vol_of_vol"]  = r.rolling(5).std().rolling(10).std()
        f = f.dropna()
        if len(f) < min_rows:
            return None
        return f[self.FEATURES].values


# ─────────────────────────────────────────────
# GAUSSIAN HMM REGIME MODEL
# ─────────────────────────────────────────────

class GaussianHMMRegimeModel:
    """
    Gaussian Hidden Markov Model: 4 states, full covariance.

    4 states (not 5) because with daily data and 5 features,
    4 gives better statistical separation. CRISIS and HIGH_VOL_SPIKE
    sometimes merge — that's fine, both require risk reduction.
    """

    N_STATES   = 4
    N_ITER     = 200
    ALERT_THRESHOLD = 0.25  # Alert if dangerous regime P > 25%

    def __init__(self):
        self.model: Optional[GaussianHMM] = None
        self.scaler = StandardScaler()
        self.fb     = HMMFeatureBuilder()
        self.state_to_regime: Dict[int, HMMRegime] = {}
        self.is_trained = False
        self.n_obs_trained = 0
        self._prob_history: List[np.ndarray] = []

    # ── Training ──────────────────────────────────────────

    def train(self, ohlcv: pd.DataFrame, n_restarts: int = 5) -> bool:
        obs = self.fb.build(ohlcv)
        if obs is None:
            log.error("HMM: insufficient data for training")
            return False

        obs_s = self.scaler.fit_transform(obs)
        best_model, best_ll = None, -np.inf

        log.info("Training HMM ({} states, {} obs, {} restarts)...",
                 self.N_STATES, len(obs_s), n_restarts)

        for seed in range(n_restarts):
            try:
                m = GaussianHMM(
                    n_components=self.N_STATES,
                    covariance_type="full",
                    n_iter=self.N_ITER,
                    tol=1e-4,
                    random_state=seed * 7,
                    verbose=False,
                )
                m.fit(obs_s)
                ll = m.score(obs_s)
                if ll > best_ll:
                    best_ll, best_model = ll, m
            except Exception as e:
                log.debug("HMM restart {} failed: {}", seed, e)

        if best_model is None:
            log.error("All HMM restarts failed")
            return False

        self.model = best_model
        self.n_obs_trained = len(obs_s)
        self._map_states(obs_s)
        self.is_trained = True
        self._log_transitions()

        log.info("HMM trained: ll={:.1f} mapping={}",
                 best_ll, {k: v.value for k, v in self.state_to_regime.items()})
        audit("HMM_TRAINED", {
            "n_states": self.N_STATES, "n_obs": len(obs_s),
            "log_likelihood": best_ll,
            "mapping": {k: v.value for k, v in self.state_to_regime.items()},
        })
        return True

    def _map_states(self, obs_s: np.ndarray):
        """Map HMM state indices → economic regimes using state means."""
        means = self.model.means_  # (n_states, 5)
        # Features: [log_ret, rv_5d, vol_ratio, momentum_20, vol_of_vol]
        vol_order = np.argsort(means[:, 1])   # Sort by rv_5d
        ret_order = np.argsort(means[:, 0])   # Sort by log_ret
        mom_order = np.argsort(means[:, 3])   # Sort by momentum

        mapping = {}
        for i in range(self.N_STATES):
            vol_rank = int(np.where(vol_order == i)[0][0])
            ret_rank = int(np.where(ret_order == i)[0][0])
            mom_rank = int(np.where(mom_order == i)[0][0])
            n = self.N_STATES
            if vol_rank == n - 1:           # Highest vol
                mapping[i] = HMMRegime.CRISIS if ret_rank == 0 else HMMRegime.HIGH_VOL_SPIKE
            elif vol_rank >= n // 2:        # Medium-high vol
                mapping[i] = HMMRegime.HIGH_VOL_TRENDING if mom_rank >= n // 2 else HMMRegime.HIGH_VOL_SPIKE
            else:                           # Low vol
                mapping[i] = HMMRegime.LOW_VOL_TRENDING if mom_rank >= n // 2 else HMMRegime.LOW_VOL_RANGING
        self.state_to_regime = mapping

    def _log_transitions(self):
        A = self.model.transmat_
        log.info("Transition matrix (learned):")
        for i in range(self.N_STATES):
            fr = self.state_to_regime.get(i, HMMRegime.LOW_VOL_RANGING).value[:12]
            row = f"  {fr:<14} → " + " | ".join(
                f"{self.state_to_regime.get(j, HMMRegime.LOW_VOL_RANGING).value[:8]}: {A[i,j]:.2f}"
                for j in range(self.N_STATES)
            )
            log.info(row)

    # ── Inference ─────────────────────────────────────────

    def detect(self, ohlcv: pd.DataFrame) -> Optional[MarkovRegimeState]:
        """
        Run forward algorithm → filtered state posteriors.
        Returns full probability distribution, not just argmax.
        """
        if not self.is_trained:
            return None
        obs = self.fb.build(ohlcv)
        if obs is None:
            return None
        obs_s = self.scaler.transform(obs)

        try:
            _, posteriors  = self.model.score_samples(obs_s)
            _, viterbi     = self.model.decode(obs_s, algorithm="viterbi")

            curr = posteriors[-1]                           # Current bar posteriors

            # Aggregate state posteriors → regime probabilities
            regime_probs = self._aggregate_to_regimes(curr)

            # Most likely regime
            best_regime = max(regime_probs, key=regime_probs.get)
            confidence  = regime_probs[best_regime]
            current_regime = HMMRegime(best_regime)

            # One-step-ahead transitions: curr @ A
            curr_state_idx = int(np.argmax(curr))
            fwd_row = curr @ self.model.transmat_
            transition_probs = self._aggregate_to_regimes(fwd_row)

            # Expected stay duration: 1 / (1 - P_stay)
            p_stay = float(self.model.transmat_[curr_state_idx, curr_state_idx])
            expected_stay = 1.0 / max(1e-6, 1.0 - p_stay)

            # Position scale: probability-weighted risk reduction
            # If P(crisis)=0.20 → scale = 1 - 0.20×0.85 - ... = e.g. 0.83
            position_scale = 1.0 - sum(
                regime_probs.get(r.value, 0) * reduction
                for r, reduction in REGIME_RISK_REDUCTION.items()
            )
            position_scale = float(np.clip(position_scale, 0.1, 1.0))

            # Velocity: slope of current state's probability over last 5 bars
            self._prob_history.append(curr.copy())
            if len(self._prob_history) > 20:
                self._prob_history.pop(0)
            if len(self._prob_history) >= 5:
                recent = np.array([h[curr_state_idx] for h in self._prob_history[-5:]])
                velocity = float(np.polyfit(np.arange(5), recent, 1)[0])
            else:
                velocity = 0.0

            recent_path = [
                self.state_to_regime.get(int(s), HMMRegime.LOW_VOL_RANGING).value
                for s in viterbi[-5:]
            ]

            return MarkovRegimeState(
                regime=current_regime,
                confidence=confidence,
                regime_probs=regime_probs,
                transition_probs=transition_probs,
                expected_stay_days=expected_stay,
                position_scale=position_scale,
                regime_velocity=velocity,
                recent_path=recent_path,
                detected_at=datetime.now(timezone.utc).isoformat(),
                n_observations=len(obs_s),
            )

        except Exception as e:
            log.error("HMM inference failed: {}", e)
            return None

    def _aggregate_to_regimes(self, state_probs: np.ndarray) -> Dict[str, float]:
        """Sum state posteriors grouped by regime."""
        regime_probs: Dict[str, float] = {r.value: 0.0 for r in HMMRegime}
        for state_idx, p in enumerate(state_probs):
            regime = self.state_to_regime.get(state_idx, HMMRegime.LOW_VOL_RANGING)
            regime_probs[regime.value] += float(p)
        total = sum(regime_probs.values()) + 1e-10
        return {k: v / total for k, v in regime_probs.items()}

    # ── Transition Alerts ─────────────────────────────────

    def check_alerts(self, state: MarkovRegimeState) -> List[TransitionAlert]:
        """Fire early-warning alerts when dangerous regime transitions become likely."""
        alerts = []
        danger = {HMMRegime.HIGH_VOL_SPIKE.value, HMMRegime.CRISIS.value}
        actions = {
            HMMRegime.CRISIS.value:          "CLOSE options/pairs immediately. Reduce to 15% arb only.",
            HMMRegime.HIGH_VOL_SPIKE.value:  "Close options theta. Reduce pairs 50%. Hold arb.",
            HMMRegime.HIGH_VOL_TRENDING.value: "Tighten stops 30%. Reduce new entries.",
        }
        for to_regime, p in state.transition_probs.items():
            if to_regime in danger and p > self.ALERT_THRESHOLD:
                alert = TransitionAlert(
                    from_regime=state.regime.value,
                    to_regime=to_regime,
                    probability=p,
                    threshold=self.ALERT_THRESHOLD,
                    action=actions.get(to_regime, "Reduce risk."),
                    detected_at=state.detected_at,
                )
                alerts.append(alert)
                log.warning(
                    "⚠ TRANSITION ALERT: {} → {} P={:.1%} | {}",
                    state.regime.value, to_regime, p, alert.action,
                )
                audit("TRANSITION_ALERT", {
                    "from": state.regime.value, "to": to_regime,
                    "probability": p, "action": alert.action,
                })
        return alerts

    # ── Probability-weighted Allocation ───────────────────

    def probability_weighted_allocation(
        self,
        base_allocations: Dict[str, Dict[str, float]],
        state: MarkovRegimeState,
    ) -> Dict[str, float]:
        """
        Blend regime allocations using P(regime) as weights.

        Instead of hard switch: "regime=X → use allocation_X"
        We compute: allocation = Σ P(regime_i) × allocation_i

        This means as P(HIGH_VOL_SPIKE) creeps from 5% → 25%,
        your options theta allocation smoothly shrinks from 35% → ~8%
        rather than snapping to zero at a hard threshold.
        """
        blended: Dict[str, float] = {}
        total_p = 0.0

        for regime_name, p in state.regime_probs.items():
            if p < 0.02 or regime_name not in base_allocations:
                continue
            total_p += p
            for strategy, w in base_allocations[regime_name].items():
                if strategy == "note" or not isinstance(w, float):
                    continue
                blended[strategy] = blended.get(strategy, 0.0) + p * w

        # Normalise
        if total_p > 0:
            blended = {k: v / total_p for k, v in blended.items()}

        # Apply position scale (continuous risk overlay)
        scaled = {
            k: (v * state.position_scale if k != "cash" else v)
            for k, v in blended.items()
        }
        invested = sum(v for k, v in scaled.items() if k != "cash")
        scaled["cash"] = max(0.05, 1.0 - invested)

        return scaled

    # ── Diagnostics ───────────────────────────────────────

    def regime_statistics(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """Backfill regime labels over full history + return statistics."""
        if not self.is_trained:
            return pd.DataFrame()
        obs = self.fb.build(ohlcv)
        if obs is None:
            return pd.DataFrame()
        obs_s = self.scaler.transform(obs)
        try:
            _, posteriors = self.model.score_samples(obs_s)
            _, viterbi    = self.model.decode(obs_s, algorithm="viterbi")
            close = ohlcv["close"].iloc[len(ohlcv) - len(obs):]
            returns = np.log(close / close.shift(1))

            df = pd.DataFrame(index=close.index)
            df["close"]   = close.values
            df["return"]  = returns.values
            df["regime"]  = [
                self.state_to_regime.get(int(s), HMMRegime.LOW_VOL_RANGING).value
                for s in viterbi
            ]
            for i in range(self.N_STATES):
                r = self.state_to_regime.get(i, HMMRegime.LOW_VOL_RANGING).value
                df[f"p_{r[:10]}"] = posteriors[:, i]

            stats = df.groupby("regime")["return"].agg(["mean", "std", "count"])
            stats["ann_return"] = stats["mean"] * 252
            stats["ann_vol"]    = stats["std"] * np.sqrt(252)
            stats["sharpe"]     = stats["ann_return"] / (stats["ann_vol"] + 1e-10)
            stats["pct_time"]   = stats["count"] / len(df)
            log.info("Regime statistics (backfilled):\n{}", stats.round(4).to_string())
            return df
        except Exception as e:
            log.error("Regime statistics failed: {}", e)
            return pd.DataFrame()

    def print_summary(self):
        if not self.model:
            print("Not trained."); return
        A = self.model.transmat_
        print("\n" + "═" * 65)
        print("  HIDDEN MARKOV MODEL  —  REGIME SUMMARY")
        print("═" * 65)
        print(f"  States: {self.N_STATES}   Trained on: {self.n_obs_trained} observations\n")
        print("  State → Regime:")
        for i, regime in self.state_to_regime.items():
            m = self.model.means_[i]
            stay = 1.0 / max(1e-6, 1.0 - A[i, i])
            print(f"    [{i}] {regime.value:<24} "
                  f"ret={m[0]:+.4f}  rv={m[1]:.3f}  stay={stay:.1f}d")
        print()
        print("  Transition matrix:")
        labels = [self.state_to_regime.get(i, HMMRegime.LOW_VOL_RANGING).value[:10]
                  for i in range(self.N_STATES)]
        header = "              " + "  ".join(f"{l:<10}" for l in labels)
        print("  " + header)
        for i in range(self.N_STATES):
            row = f"  {labels[i]:<12}  " + "  ".join(f"{A[i,j]:.3f}     " for j in range(self.N_STATES))
            print(row)
        print("═" * 65)

    # ── Persistence ───────────────────────────────────────

    def save(self, path: Optional[Path] = None):
        p = path or MODEL_DIR / "hmm_regime.pkl"
        with open(p, "wb") as f:
            pickle.dump(self, f)
        log.info("HMM saved: {}", p)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> Optional["GaussianHMMRegimeModel"]:
        p = path or MODEL_DIR / "hmm_regime.pkl"
        if not p.exists():
            return None
        with open(p, "rb") as f:
            return pickle.load(f)


# ─────────────────────────────────────────────
# DROP-IN ENHANCED CLASSIFIER
# ─────────────────────────────────────────────

class MarkovEnhancedRegimeClassifier:
    """
    Drop-in upgrade for RegimeClassifier.
    Same interface — just richer output.

    Upgrade path:
        # Before
        from regime.classifier import RegimeClassifier
        clf = RegimeClassifier()

        # After (everything else stays the same)
        from regime.markov_model import MarkovEnhancedRegimeClassifier
        clf = MarkovEnhancedRegimeClassifier()
    """

    def __init__(self):
        self.hmm = GaussianHMMRegimeModel()
        try:
            from regime.classifier import REGIME_ALLOCATIONS
            self.base_allocations = {k.value: v for k, v in REGIME_ALLOCATIONS.items()}
        except Exception:
            self.base_allocations = {}
        self.trained = False

    def train(self, ohlcv: pd.DataFrame, n_restarts: int = 5) -> bool:
        ok = self.hmm.train(ohlcv, n_restarts=n_restarts)
        self.trained = ok
        if ok:
            self.hmm.save()
        return ok

    def detect(self, ohlcv: pd.DataFrame) -> Optional[MarkovRegimeState]:
        if not self.trained:
            return None
        return self.hmm.detect(ohlcv)

    def get_allocation(self, state: MarkovRegimeState) -> Dict[str, float]:
        return self.hmm.probability_weighted_allocation(self.base_allocations, state)

    def get_transition_alerts(self, state: MarkovRegimeState) -> List[TransitionAlert]:
        return self.hmm.check_alerts(state)

    def regime_statistics(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        return self.hmm.regime_statistics(ohlcv)

    def print_summary(self):
        self.hmm.print_summary()
