"""Offline evaluation on held-out simulator seeds.

Setup
- Detector trained/calibrated with AnomalyDetector.train(seed=0), which uses
  fault-free runs from its own train and calibration seeds.
- Test episodes use TEST_SEEDS, disjoint from both. Each episode is
  NORMAL_STEPS healthy points, FAULT_STEPS of one scenario, then
  RECOVERY_STEPS healthy points. Points whose simulator label is a fault are
  positives.
- Per-model metrics use the same debounce as the ensemble (an alarm needs
  DEBOUNCE consecutive votes from that model), so they are comparable.
- MTTD = steps (seconds) from fault start to the first alarm inside the fault
  window, averaged over detected episodes.
- Feature importance: permutation importance for the IsolationForest alone,
  measured as the drop in ROC AUC of its raw score on the test points when one
  feature column is shuffled (mean over PERM_REPEATS shuffles).
- Retrieval and incidents: each test episode is replayed through the live
  Pipeline, one simulated second per point. Retrieval scores the runbook
  matches stored for the first incident opened at or after the fault start.
  The pipeline builds that query from the incident's contributing metrics
  (|z| >= 3) and the templates of WARN/ERROR log clusters from 10 s before the
  incident onwards (normal traffic also emits WARN/ERROR lines), refreshed
  every REFRESH_EVERY points while the detector is anomalous. A hit means a
  returned postmortem's "scenario" field equals the injected scenario; an
  episode with no incident counts as a miss.
- Not held out: QUIET_POINTS_TO_RESOLVE (30 points), which closes an incident,
  was chosen after looking at incident fragmentation on these same test
  episodes. It affects the incident counts and the retrieval figures, not the
  detection metrics, which do not use the pipeline.
"""
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from .detector import CAL_QUANTILE, DEBOUNCE, FEATURE_NAMES, AnomalyDetector, calibration_seeds, train_seeds
from .retrieval import load_postmortems
from .simulator import SCENARIOS, Simulator

TEST_SEEDS = [30_000 + i for i in range(4)]
NORMAL_STEPS = 200
FAULT_STEPS = 90
RECOVERY_STEPS = 60
PERM_REPEATS = 3
MODELS = ("zscore", "ewma", "iforest", "ensemble")


def _debounce(votes, k=DEBOUNCE):
    out, streak = [], 0
    for v in votes:
        streak = streak + 1 if v else 0
        out.append(streak >= k)
    return np.array(out)


def _run_episode(det, seed, scenario):
    sim = Simulator(seed=seed)
    points = []
    plan = [("normal", NORMAL_STEPS), (scenario, FAULT_STEPS), ("normal", RECOVERY_STEPS)]
    for phase, steps in plan:
        sim.start(phase)
        points.extend(sim.step() for _ in range(steps))
    outputs, feats, raws = det.run_series([p["metrics"] for p in points])
    labels = np.array([p["label"] is not None for p in points])
    logs = [l for p in points if p["label"] is not None for l in p["logs"]]
    alarms = {m: _debounce([o["votes"][m] for o in outputs]) for m in ("zscore", "ewma", "iforest")}
    alarms["ensemble"] = np.array([o["is_anomaly"] for o in outputs])
    iscore = np.array([r["iforest"] for r in raws])
    return labels, alarms, feats, iscore, points


def _metrics(labels, alarms, ttds):
    tp = int(np.sum(labels & alarms))
    fp = int(np.sum(~labels & alarms))
    fn = int(np.sum(labels & ~alarms))
    tn = int(np.sum(~labels & ~alarms))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fp / (fp + tn), 4) if fp + tn else 0.0,
        "mttd": round(float(np.mean(ttds)), 2) if ttds else None,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def _live_diagnosis(det, points, fault_start):
    """Replay an episode through the real Pipeline, one simulated second per step.

    Returns the runbook matches of the first incident opened during the fault,
    and how many incidents opened from the fault onwards.
    """
    # Imported here so the ML modules do not depend on the application at import time.
    from ..pipeline import Pipeline
    from ..store import Store

    now = [0.0]
    store = Store(":memory:")
    det.reset()
    pipe = Pipeline(store, lambda event: None, detector=det, clock=lambda: now[0])
    for i, point in enumerate(points):
        now[0] = float(i)
        pipe.add_logs(point["logs"])
        pipe.add_metrics(point["metrics"])
    found = [x for x in store.recent("incidents", 100) if x["started_at"] >= fault_start]
    store.close()
    return (found[0]["matches"] if found else []), len(found)


def run():
    from ..pipeline import QUIET_POINTS_TO_RESOLVE  # local import, as in _live_diagnosis
    t0 = time.time()
    det = AnomalyDetector.train(seed=0)
    docs = load_postmortems()

    all_labels, all_feats, all_iscore = [], [], []
    all_alarms = {m: [] for m in MODELS}
    ttds = {m: [] for m in MODELS}
    by_scenario = {s: {"detected": 0, "total": 0, "ttds": []} for s in SCENARIOS}
    hits1 = hits3 = queries = 0
    incident_counts = []

    for seed in TEST_SEEDS:
        for i, scenario in enumerate(SCENARIOS):
            labels, alarms, feats, iscore, points = _run_episode(det, seed * 10 + i, scenario)
            fault_idx = np.flatnonzero(labels)
            start = fault_idx[0]
            for m in MODELS:
                hit = np.flatnonzero(alarms[m][fault_idx])
                if len(hit):
                    ttds[m].append(int(hit[0]))
                all_alarms[m].append(alarms[m])
            hit = np.flatnonzero(alarms["ensemble"][fault_idx])
            bs = by_scenario[scenario]
            bs["total"] += 1
            if len(hit):
                bs["detected"] += 1
                bs["ttds"].append(int(hit[0]))
            all_labels.append(labels)
            all_feats.append(feats)
            all_iscore.append(iscore)
            assert start == NORMAL_STEPS

            matches, count = _live_diagnosis(det, points, start)
            by_id = {d["id"]: d.get("scenario") for d in docs}
            got = [by_id.get(r["id"]) for r in matches]
            queries += 1
            hits1 += bool(got) and got[0] == scenario
            hits3 += scenario in got
            incident_counts.append(count)

    labels = np.concatenate(all_labels)
    phase = np.tile(np.r_[np.zeros(NORMAL_STEPS), np.ones(FAULT_STEPS), np.full(RECOVERY_STEPS, 2)], len(all_labels))
    ewma_alarms = np.concatenate(all_alarms["ewma"])
    ewma_fp = {"normal": int(np.sum(ewma_alarms & (phase == 0))), "recovery": int(np.sum(ewma_alarms & (phase == 2)))}
    models = {m: _metrics(labels, np.concatenate(all_alarms[m]), ttds[m]) for m in MODELS}

    feats = np.vstack(all_feats)
    base_auc = roc_auc_score(labels, np.concatenate(all_iscore))
    rng = np.random.default_rng(0)
    importance = []
    for j, name in enumerate(FEATURE_NAMES):
        drops = []
        for _ in range(PERM_REPEATS):
            shuffled = feats.copy()
            shuffled[:, j] = rng.permutation(shuffled[:, j])
            drops.append(base_auc - roc_auc_score(labels, -det.iforest.score_samples(shuffled)))
        importance.append({"feature": name, "importance": round(float(np.mean(drops)), 4)})
    importance.sort(key=lambda d: -d["importance"])

    notes = [
        f"Train seeds {train_seeds(0)}, calibration seeds {calibration_seeds(0)}, test episode seeds "
        f"{', '.join(f'{s * 10}-{s * 10 + len(SCENARIOS) - 1}' for s in TEST_SEEDS)}; all disjoint.",
        f"Detector thresholds are the {CAL_QUANTILE * 100:g}th percentile of each model's score on fault-free "
        "calibration runs; no detector setting was tuned on test seeds. Not held out: the "
        f"{QUIET_POINTS_TO_RESOLVE}-point quiet period that closes an incident was chosen after looking at "
        "incident fragmentation on these test episodes, so the incident counts and retrieval figures are "
        "optimistic. Detection metrics do not use it.",
        f"Ensemble rule: >=2 of 3 model votes for {DEBOUNCE} consecutive points. Per-model rows use the same debounce.",
        f"Episodes: {NORMAL_STEPS} normal + {FAULT_STEPS} fault + {RECOVERY_STEPS} recovery steps; "
        "point-level metrics count the whole fault window as positive, so ramp-up and debounce lag lower recall.",
        f"IsolationForest ROC AUC on test points: {base_auc:.3f}. Importance = mean AUC drop when the feature is shuffled.",
        "Retrieval replays each episode through the live Pipeline and scores the runbook matches of the "
        "first incident opened at or after the fault start; the pipeline's query is that incident's "
        "contributing metrics (|z| >= 3) plus its WARN/ERROR log-cluster templates (normal traffic also "
        "emits WARN/ERROR lines). A hit means a returned postmortem's 'scenario' equals the injected "
        f"scenario; an episode with no incident is a miss. Corpus has {len(docs)} postmortems.",
        f"EWMA false positives by phase: {ewma_fp['normal']} in normal, {ewma_fp['recovery']} in recovery. "
        "A likely cause: after a fault stops, the EWMA is still adapted to faulty values, so the return to "
        "normal looks like a jump.",
        "Data is synthetic: the simulator and postmortems were written by the same team, so these numbers "
        "describe this toy setup, not real production behaviour.",
        f"Incidents opened per episode in the live replay: {sum(c == 1 for c in incident_counts)} of "
        f"{len(incident_counts)} episodes opened exactly one, {sum(c == 0 for c in incident_counts)} none, "
        f"{sum(c > 1 for c in incident_counts)} more than one.",
        f"Evaluation took {time.time() - t0:.1f}s.",
    ]
    return {
        "models": models,
        "by_scenario": {s: {"detected": v["detected"], "total": v["total"],
                            "mttd": round(float(np.mean(v["ttds"])), 2) if v["ttds"] else None}
                        for s, v in by_scenario.items()},
        "feature_importance": importance,
        "retrieval": {"top1": round(hits1 / queries, 4), "top3": round(hits3 / queries, 4), "queries": queries},
        "notes": notes,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=2))
