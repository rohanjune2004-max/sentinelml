"""Evaluate the detector design on the public Numenta Anomaly Benchmark (NAB) data.

    git clone --depth 1 https://github.com/numenta/NAB ../NAB
    python -m sentinel.ml.nab ../NAB

This is NOT the official NAB score. NAB series have one metric each, so this uses
the single-metric form of the same three models, vote rule and debounce.

Protocol, fixed before the first run: the first 15% of each file (NAB's
probationary period) is split into 2/3 for fitting and 1/3 for thresholds.
Only the remaining 85% is scored. The early data is assumed to be mostly normal,
which is not guaranteed.

Rolling thresholds (optional): instead of one threshold per series taken from the
calibration third, each model's threshold at time t is the `quantile` percentile of
its own raw score over the previous `window` points (current point excluded). The
window starts as the calibration scores repeated, so early thresholds match the
fixed method.

Tuning protocol: files are split once into `tune` and `holdout` in
sentinel/data/nab_split.json, fixed before any tuning. Parameters are chosen by
ensemble point F1 on `tune` only; `holdout` is scored once with the chosen values.
The first README table, from before the split, already covered all 24 files.
"""
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.ndimage import percentile_filter
from sklearn.ensemble import IsolationForest

from .detector import CAL_QUANTILE, DEBOUNCE, EWMA_ALPHA, MAD_K, MIN_VOTES, WINDOW

GROUPS = ("realKnownCause", "realAWSCloudwatch")
MODELS = ("zscore", "ewma", "iforest", "ensemble")
SPLIT_FILE = Path(__file__).resolve().parent.parent / "data" / "nab_split.json"
# Rolling-threshold search space, used only on the tuning split.
GRID_WINDOWS = (101, 301, 1001, 2001)          # points; NAB data is mostly 5-minute, 288 a day
GRID_QUANTILES = (99.0, 99.5, 99.9)


def split_files(name):
    """File keys ("group/file.csv") for split "tune", "holdout" or "all"."""
    split = json.loads(SPLIT_FILE.read_text())
    return sorted(split["tune"] + split["holdout"]) if name == "all" else split[name]


def trailing_percentile(scores, q, window, pad):
    """out[t] = q-th percentile of the `window` values before t (t excluded).

    The history before the first point is `pad` repeated, so nothing from the future is used.
    """
    window += 1 - window % 2                    # odd size, so the filter centre is exact
    y = np.r_[np.resize(pad, window), scores]
    half = window // 2
    return percentile_filter(y, q, size=window, mode="nearest")[half:half + len(scores)]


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


def _debounce(flags, k=DEBOUNCE):
    run, out = 0, []
    for flag in flags:
        run = run + 1 if flag else 0
        out.append(run >= k)
    return np.array(out)


def detect(x, window=None, quantile=CAL_QUANTILE * 100, debounce=DEBOUNCE):
    """Alarms per model for one series, plus the index where scoring starts.

    window=None uses one fixed threshold per model (the original method);
    otherwise thresholds roll over the previous `window` points.
    """
    probation = int(len(x) * 0.15)
    fit = probation * 2 // 3
    feats, resid = _causal(x)
    forest = IsolationForest(n_estimators=100, random_state=0).fit(feats[:fit])
    raw = {
        "zscore": np.abs(x - np.median(x[:fit])) / _scale(x[:fit]),
        "ewma": np.abs(resid) / _scale(resid[:fit]),
        "iforest": -forest.score_samples(feats),
    }
    votes = {}
    for k, v in raw.items():
        cal = v[fit:probation]
        if window is None:
            votes[k] = v > np.percentile(cal, quantile)
        else:
            votes[k] = np.zeros(len(v), dtype=bool)
            votes[k][fit:] = v[fit:] > trailing_percentile(v[fit:], quantile, window, cal)
    alarms = {k: _debounce(v, debounce) for k, v in votes.items()}
    alarms["ensemble"] = _debounce(sum(v.astype(int) for v in votes.values()) >= MIN_VOTES, debounce)
    return alarms, probation


def _parse(stamp):
    return datetime.fromisoformat(stamp)


_CACHE = {}


def _load(root, key):
    """(values, timestamps) of one NAB file, cached across calls."""
    if (root, key) not in _CACHE:
        with (root / "data" / key).open() as f:
            rows = list(csv.DictReader(f))
        _CACHE[root, key] = (np.array([float(r["value"]) for r in rows]),
                             [_parse(r["timestamp"]) for r in rows])
    return _CACHE[root, key]


def run(root, split="all", **params):
    """Score one split. params go to detect() (window, quantile, debounce)."""
    root = Path(root)
    windows = json.loads((root / "labels/combined_windows.json").read_text())
    totals = {m: dict(tp=0, fp=0, fn=0, tn=0, hit=0, false_episodes=0) for m in MODELS}
    files = windows_total = 0
    for key in split_files(split):
        if key.split("/")[0] in GROUPS:
            values, stamps = _load(root, key)
            alarms, start = detect(values, **params)
            truth = np.zeros(len(values), dtype=bool)
            spans = []
            for begin, end in windows[key]:
                lo, hi = _parse(begin), _parse(end)
                idx = [i for i in range(start, len(values)) if lo <= stamps[i] <= hi]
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
    out = {"split": split, "params": params, "files": files, "windows": windows_total, "models": {}}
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


def tune(root):
    """Grid search over rolling-threshold settings on the tuning split only."""
    rows = []
    for window in GRID_WINDOWS:
        for quantile in GRID_QUANTILES:
            for debounce in (1, 2, DEBOUNCE):
                r = run(root, "tune", window=window, quantile=quantile, debounce=debounce)
                rows.append({"window": window, "quantile": quantile, "debounce": debounce,
                             **{m: r["models"][m]["f1"] for m in MODELS}})
    rows.sort(key=lambda r: -r["ensemble"])
    return rows


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m sentinel.ml.nab")
    ap.add_argument("root", help="path to a NAB checkout")
    ap.add_argument("--split", choices=("all", "tune", "holdout"), default="all")
    ap.add_argument("--window", type=int, help="rolling threshold window in points (default: fixed thresholds)")
    ap.add_argument("--quantile", type=float, default=CAL_QUANTILE * 100)
    ap.add_argument("--debounce", type=int, default=DEBOUNCE)
    ap.add_argument("--tune", action="store_true", help="grid search on the tuning split")
    a = ap.parse_args(argv)
    if a.tune:
        print(json.dumps(tune(a.root), indent=1))
    else:
        print(json.dumps(run(a.root, a.split, window=a.window, quantile=a.quantile, debounce=a.debounce), indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
