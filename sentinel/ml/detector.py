"""Streaming anomaly detector: IsolationForest + robust z-score + EWMA.

Features are causal: each update only uses the current point and the past.
Per metric we use
  - the current value,
  - deviation from the mean of the previous WINDOW values,
  - the first derivative (current minus previous value).

Models (each produces a raw score where larger means more anomalous):
  - zscore:  max over metrics of |x - median| / (1.4826 * MAD), median/MAD from
             fault-free training data.
  - ewma:    max over metrics of |x - ewma_prev| / residual_scale, where the
             EWMA tracks recent history and residual_scale is the robust spread
             of one-step residuals on training data.
  - iforest: negated IsolationForest.score_samples on the 15 causal features.

Thresholds: each model's threshold is the CAL_QUANTILE quantile of its raw
score on fault-free calibration runs from seeds disjoint from the training
seeds (and from the evaluation seeds in evaluate.py). Nothing is tuned on
faulty or test data.

Voting rule: a point is a "candidate" when at least 2 of the 3 models exceed
their threshold. is_anomaly is True only once there have been DEBOUNCE
consecutive candidates (simple debounce to suppress single-point blips).
The reported score is the median of the three threshold-normalised scores
(raw / threshold), so score > 1 exactly when at least 2 models vote.
"""
from collections import deque

import numpy as np
from sklearn.ensemble import IsolationForest

from .simulator import METRICS, Simulator

WINDOW = 30
EWMA_ALPHA = 0.1
CAL_QUANTILE = 0.995
DEBOUNCE = 3
MIN_VOTES = 2
TRAIN_STEPS = 900
CAL_STEPS = 900
MAD_K = 1.4826

FEATURE_NAMES = [f"{m}:{kind}" for kind in ("value", "dev", "deriv") for m in METRICS]


def train_seeds(seed):
    return [10_000 + seed * 10 + i for i in range(3)]


def calibration_seeds(seed):
    return [20_000 + seed * 10 + i for i in range(3)]


def _normal_run(seed, steps):
    sim = Simulator(seed=seed)
    return [sim.step()["metrics"] for _ in range(steps)]


def _robust_scale(x):
    mad = np.median(np.abs(x - np.median(x)))
    return max(MAD_K * mad, 1e-6)


class AnomalyDetector:
    def __init__(self, median, scale, resid_scale, iforest, thresholds):
        self.median = median            # np.array per metric
        self.scale = scale              # robust std per metric
        self.resid_scale = resid_scale  # robust std of EWMA residuals per metric
        self.iforest = iforest
        self.thresholds = thresholds    # {"zscore", "ewma", "iforest"}
        self.reset()

    def reset(self):
        self.history = deque(maxlen=WINDOW)
        self.ewma = None
        self.streak = 0

    # ---- feature extraction / raw scores ------------------------------------
    def _features(self, x):
        if self.history:
            prev = self.history[-1]
            mean = np.mean(self.history, axis=0)
        else:
            prev = mean = x
        return np.concatenate([x, x - mean, x - prev])

    def _advance(self, metrics):
        """Advance causal state by one point; return (z, features, partial raw scores without iforest)."""
        x = np.array([float(metrics[m]) for m in METRICS])
        feats = self._features(x)
        z = (x - self.median) / self.scale
        ewma_prev = x if self.ewma is None else self.ewma
        raw = {
            "zscore": float(np.max(np.abs(z))),
            "ewma": float(np.max(np.abs((x - ewma_prev) / self.resid_scale))),
        }
        self.history.append(x)
        self.ewma = x if self.ewma is None else EWMA_ALPHA * x + (1 - EWMA_ALPHA) * self.ewma
        return z, feats, raw

    def _iforest_scores(self, feats):
        return -self.iforest.score_samples(np.atleast_2d(feats))

    def _decide(self, z, raw):
        """Apply thresholds, voting rule and debounce; build the public output dict."""
        norm = {k: raw[k] / self.thresholds[k] for k in ("zscore", "ewma", "iforest")}
        votes = {k: bool(v > 1.0) for k, v in norm.items()}
        candidate = sum(votes.values()) >= MIN_VOTES
        self.streak = self.streak + 1 if candidate else 0
        zt = self.thresholds["zscore"]
        bands = {m: [float(self.median[i] - zt * self.scale[i]), float(self.median[i] + zt * self.scale[i])]
                 for i, m in enumerate(METRICS)}
        contributions = sorted(
            ({"metric": m, "z": float(round(z[i], 3))} for i, m in enumerate(METRICS)),
            key=lambda c: -abs(c["z"]),
        )
        return {
            "score": float(np.median(list(norm.values()))),
            "is_anomaly": bool(self.streak >= DEBOUNCE),
            "votes": votes,
            "bands": bands,
            "contributions": contributions,
        }

    # ---- public API ---------------------------------------------------------
    def update(self, metrics):
        z, feats, raw = self._advance(metrics)
        raw["iforest"] = float(self._iforest_scores(feats)[0])
        return self._decide(z, raw)

    def run_series(self, series):
        """Reset, then process a whole list of metric dicts exactly as repeated update() calls
        would, but with one batched IsolationForest call (much faster offline).
        Returns (outputs, features array, raw score dicts)."""
        self.reset()
        steps = [self._advance(m) for m in series]
        feats = np.array([f for _, f, _ in steps])
        iso = self._iforest_scores(feats)
        outputs, raws = [], []
        for (z, _, raw), s in zip(steps, iso):
            raw["iforest"] = float(s)
            outputs.append(self._decide(z, raw))
            raws.append(raw)
        return outputs, feats, raws

    @classmethod
    def train(cls, seed=0):
        """Fit on fault-free runs, then calibrate thresholds on separate fault-free seeds."""
        runs = [np.array([[p[m] for m in METRICS] for p in _normal_run(s, TRAIN_STEPS)])
                for s in train_seeds(seed)]
        allx = np.vstack(runs)
        median = np.median(allx, axis=0)
        scale = np.array([_robust_scale(allx[:, i]) for i in range(len(METRICS))])

        resid, feats = [], []
        for run in runs:
            ewma = run[0]
            for t, x in enumerate(run):
                resid.append(x - ewma)
                ewma = EWMA_ALPHA * x + (1 - EWMA_ALPHA) * ewma
                hist = run[max(0, t - WINDOW):t]
                prev, mean = (hist[-1], hist.mean(axis=0)) if len(hist) else (x, x)
                feats.append(np.concatenate([x, x - mean, x - prev]))
        resid = np.array(resid)
        resid_scale = np.array([_robust_scale(resid[:, i]) for i in range(len(METRICS))])
        iforest = IsolationForest(n_estimators=100, random_state=seed).fit(np.array(feats))

        det = cls(median, scale, resid_scale, iforest, {"zscore": 1.0, "ewma": 1.0, "iforest": 1.0})
        scores = {"zscore": [], "ewma": [], "iforest": []}
        for s in calibration_seeds(seed):
            for raw in det.run_series(_normal_run(s, CAL_STEPS))[2]:
                for k in scores:
                    scores[k].append(raw[k])
        det.thresholds = {k: float(np.quantile(v, CAL_QUANTILE)) for k, v in scores.items()}
        det.reset()
        return det
