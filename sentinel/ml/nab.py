"""Evaluate the detector design on the public Numenta Anomaly Benchmark (NAB) data.

    git clone --depth 1 https://github.com/numenta/NAB ../NAB
    python -m sentinel.ml.nab ../NAB

This is NOT the official NAB score. NAB series have one metric each, so this uses
the single-metric form of the same three models, vote rule and debounce.

Protocol, fixed before the first run: the first 15% of each file (NAB's
probationary period) is split into 2/3 for fitting and 1/3 for thresholds.
Only the remaining 85% is scored. No labels are used to fit or tune. The early
data is assumed to be mostly normal, which is not guaranteed.
"""
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest

from .detector import CAL_QUANTILE, DEBOUNCE, EWMA_ALPHA, MAD_K, MIN_VOTES, WINDOW

GROUPS = ("realKnownCause", "realAWSCloudwatch")
MODELS = ("zscore", "ewma", "iforest", "ensemble")


def _scale(x):
    # Falls back to the standard deviation when over half the values are identical.
    mad = MAD_K * np.median(np.abs(x - np.median(x)))
    return max(mad if mad > 0 else x.std(), 1e-6)


def _causal(x):
    """Return (features, one-step EWMA residuals); both use past values only."""
    feats, resid, ewma = [], [], x[0]
    for t, value in enumerate(x):
        past = x[max(0, t - WINDOW):t]
        mean, prev = (past.mean(), past[-1]) if len(past) else (value, value)
        feats.append((value, value - mean, value - prev))
        resid.append(value - ewma)
        ewma = EWMA_ALPHA * value + (1 - EWMA_ALPHA) * ewma
    return np.array(feats), np.array(resid)


def _debounce(flags):
    run, out = 0, []
    for flag in flags:
        run = run + 1 if flag else 0
        out.append(run >= DEBOUNCE)
    return np.array(out)


def detect(x):
    """Alarms per model for one series, plus the index where scoring starts."""
    probation = int(len(x) * 0.15)
    fit = probation * 2 // 3
    feats, resid = _causal(x)
    forest = IsolationForest(n_estimators=100, random_state=0).fit(feats[:fit])
    raw = {
        "zscore": np.abs(x - np.median(x[:fit])) / _scale(x[:fit]),
        "ewma": np.abs(resid) / _scale(resid[:fit]),
        "iforest": -forest.score_samples(feats),
    }
    votes = {k: v > np.quantile(v[fit:probation], CAL_QUANTILE) for k, v in raw.items()}
    alarms = {k: _debounce(v) for k, v in votes.items()}
    alarms["ensemble"] = _debounce(sum(v.astype(int) for v in votes.values()) >= MIN_VOTES)
    return alarms, probation


def _parse(stamp):
    return datetime.fromisoformat(stamp)


def run(root):
    root = Path(root)
    windows = json.loads((root / "labels/combined_windows.json").read_text())
    totals = {m: dict(tp=0, fp=0, fn=0, tn=0, hit=0, false_episodes=0) for m in MODELS}
    files = windows_total = 0
    for group in GROUPS:
        for path in sorted((root / "data" / group).glob("*.csv")):
            with path.open() as f:
                rows = list(csv.DictReader(f))
            stamps = [_parse(r["timestamp"]) for r in rows]
            alarms, start = detect(np.array([float(r["value"]) for r in rows]))
            truth = np.zeros(len(rows), dtype=bool)
            spans = []
            for begin, end in windows[f"{group}/{path.name}"]:
                idx = [i for i in range(start, len(rows)) if _parse(begin) <= stamps[i] <= _parse(end)]
                if idx:
                    truth[idx] = True
                    spans.append(idx)
            files += 1
            windows_total += len(spans)
            t = truth[start:]
            for m in MODELS:
                a = alarms[m][start:]
                c = totals[m]
                c["tp"] += int(np.sum(a & t))
                c["fp"] += int(np.sum(a & ~t))
                c["fn"] += int(np.sum(~a & t))
                c["tn"] += int(np.sum(~a & ~t))
                c["hit"] += sum(bool(alarms[m][idx].any()) for idx in spans)
                edges = np.flatnonzero(np.diff(np.r_[False, a].astype(int)) == 1)
                ends = np.flatnonzero(np.diff(np.r_[a, False].astype(int)) == -1)
                c["false_episodes"] += sum(not t[s:e + 1].any() for s, e in zip(edges, ends))
    out = {"files": files, "windows": windows_total, "models": {}}
    for m, c in totals.items():
        precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
        recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
        out["models"][m] = {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(2 * precision * recall / (precision + recall), 3) if precision + recall else 0.0,
            "false_positive_rate": round(c["fp"] / (c["fp"] + c["tn"]), 3),
            "windows_detected": c["hit"],
            "false_alarm_episodes": int(c["false_episodes"]),
        }
    points = sum(totals["zscore"][k] for k in ("tp", "fp", "fn", "tn"))
    out["anomalous_fraction"] = round((totals["zscore"]["tp"] + totals["zscore"]["fn"]) / points, 3)
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m sentinel.ml.nab <path to NAB checkout>")
    print(json.dumps(run(sys.argv[1]), indent=2))
