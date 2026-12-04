import json

import numpy as np
import pytest

from sentinel.ml.detector import AnomalyDetector, calibration_seeds, train_seeds
from sentinel.ml.retrieval import BM25, Retriever, tokenize
from sentinel.ml.simulator import METRICS, SCENARIOS, Simulator
from sentinel.ml.templates import cluster_logs, mask
from sentinel.ml import evaluate


@pytest.fixture(scope="module")
def detector():
    return AnomalyDetector.train(seed=0)


# ---- simulator ---------------------------------------------------------------

def test_simulator_shape_and_determinism():
    a, b = Simulator(seed=3), Simulator(seed=3)
    pa, pb = a.step(), b.step()
    assert pa == pb
    assert set(pa["metrics"]) == set(METRICS)
    assert pa["label"] is None
    assert all(l["level"] in ("INFO", "WARN", "ERROR") for l in pa["logs"])


def test_simulator_fault_labels_and_stop():
    sim = Simulator(seed=1)
    sim.start("db_lockup")
    assert sim.step()["label"] == "db_lockup"
    sim.start("normal")
    assert sim.step()["label"] is None
    with pytest.raises(ValueError):
        sim.start("nope")


def test_fault_logs_differ_per_scenario():
    vocab = {}
    for s in SCENARIOS:
        sim = Simulator(seed=7)
        sim.start(s)
        msgs = {mask(l["message"]) for _ in range(200) for l in sim.step()["logs"]}
        vocab[s] = msgs
    for s in SCENARIOS:
        others = set().union(*(vocab[o] for o in SCENARIOS if o != s))
        assert vocab[s] - others, f"{s} has no distinctive log templates"


def test_background_has_benign_warn_and_error():
    sim = Simulator(seed=2)
    levels = {l["level"] for _ in range(500) for l in sim.step()["logs"]}
    assert {"WARN", "ERROR"} <= levels


# ---- detector ----------------------------------------------------------------

def test_seed_sets_disjoint():
    test_seeds = {s * 10 + i for s in evaluate.TEST_SEEDS for i in range(len(SCENARIOS))}
    tr, cal = set(train_seeds(0)), set(calibration_seeds(0))
    assert not (tr & cal) and not (tr & test_seeds) and not (cal & test_seeds)


def test_update_output_is_json_native(detector):
    detector.reset()
    out = detector.update(Simulator(seed=99).step()["metrics"])
    json.dumps(out)  # raises if anything is a numpy type
    assert set(out) == {"score", "is_anomaly", "votes", "bands", "contributions"}
    assert set(out["votes"]) == {"zscore", "ewma", "iforest"}
    assert set(out["bands"]) == set(METRICS)
    assert all(lo < hi for lo, hi in out["bands"].values())


def test_detects_fault_and_quiet_on_normal(detector):
    sim = Simulator(seed=4242)
    detector.reset()
    normal = [detector.update(sim.step()["metrics"])["is_anomaly"] for _ in range(200)]
    sim.start("cascading_500")
    fault = [detector.update(sim.step()["metrics"])["is_anomaly"] for _ in range(30)]
    assert sum(normal) <= 2
    assert any(fault)


def test_contributions_point_at_faulty_metric(detector):
    sim = Simulator(seed=4243)
    detector.reset()
    for _ in range(50):
        detector.update(sim.step()["metrics"])
    sim.start("cascading_500")
    for _ in range(20):
        out = detector.update(sim.step()["metrics"])
    assert out["contributions"][0]["metric"] == "error_rate"


def test_debounce_requires_consecutive_votes(detector):
    detector.reset()
    sim = Simulator(seed=5)
    for _ in range(40):
        detector.update(sim.step()["metrics"])
    spike = dict(sim.step()["metrics"], error_rate=60.0, latency_ms=2000.0)
    first = detector.update(spike)
    assert sum(first["votes"].values()) >= 2
    assert first["is_anomaly"] is False  # one point is not enough


def test_run_series_matches_update(detector):
    sim = Simulator(seed=77)
    series = [sim.step()["metrics"] for _ in range(60)]
    batch, _, _ = detector.run_series(series)
    detector.reset()
    online = [detector.update(m) for m in series]
    for a, b in zip(batch, online):
        assert a["is_anomaly"] == b["is_anomaly"] and a["votes"] == b["votes"]
        assert a["score"] == pytest.approx(b["score"])


# ---- templates ---------------------------------------------------------------

def test_mask():
    assert mask("user 4821 logged in from 10.1.2.3") == "user <NUM> logged in from <IP>"
    assert mask("GC pause 850ms heap 91% used") == "GC pause <NUM>ms heap <NUM>% used"
    assert mask("key 'abc' id 0xdeadbeef") == "key <STR> id <HEX>"


def test_cluster_logs():
    logs = ([{"level": "INFO", "service": "web", "message": f"GET /a/{i} 200 {i}ms"} for i in range(10)]
            + [{"level": "ERROR", "service": "db", "message": f"lock wait timeout exceeded txn {i}"} for i in range(4)]
            + [{"level": "WARN", "service": "api", "message": f"lock wait timeout exceeded txn {i} retrying"}
               for i in range(2)])
    clusters = cluster_logs(logs)
    assert [c["count"] for c in clusters] == sorted((c["count"] for c in clusters), reverse=True)
    assert sum(c["count"] for c in clusters) == len(logs)
    assert clusters[0]["count"] == 10 and clusters[0]["level"] == "INFO"
    lock = [c for c in clusters if "lock" in c["template"]]
    assert len(lock) == 1 and lock[0]["count"] == 6 and lock[0]["level"] == "ERROR"
    assert lock[0]["services"] == ["api", "db"]
    assert cluster_logs([]) == []


# ---- retrieval ---------------------------------------------------------------

DOCS = [
    {"id": "PM-1", "title": "Database deadlock on orders table", "scenario": "db_lockup",
     "symptoms": "lock wait timeout exceeded, connection pool exhausted", "cause": "long transaction held row locks",
     "remediation": ["shorten transactions", "add index"]},
    {"id": "PM-2", "title": "Heap exhaustion in session cache", "scenario": "memory_leak",
     "symptoms": "GC pauses and OutOfMemoryError, heap usage climbing", "cause": "cache never evicted",
     "remediation": ["bound the cache"]},
    {"id": "PM-3", "title": "Payment gateway slow responses", "scenario": "latency_spike",
     "symptoms": "upstream responded slowly, timeouts and retries", "cause": "provider degradation",
     "remediation": ["lower timeout", "add fallback"]},
    {"id": "PM-4", "title": "Marketing launch traffic surge", "scenario": "traffic_spike",
     "symptoms": "rate limiter rejecting requests, autoscaler scaling replicas", "cause": "unplanned campaign",
     "remediation": ["pre-scale"]},
]


def test_bm25_prefers_matching_doc():
    toks = [tokenize(f"{d['title']} {d['symptoms']}") for d in DOCS]
    scores = BM25(toks).scores(tokenize("deadlock lock wait"))
    assert int(np.argmax(scores)) == 0
    assert scores[1] == 0


def test_retriever_search():
    r = Retriever(DOCS)
    res = r.search("java.lang.OutOfMemoryError heap GC pause", k=3)
    assert len(res) == 3 and res[0]["id"] == "PM-2"
    json.dumps(res)
    for x in res:
        assert 0.0 <= x["confidence"] <= 1.0
        assert x["bm25_rank"] >= 1 and x["dense_rank"] >= 1
    assert [x["score"] for x in res] == sorted((x["score"] for x in res), reverse=True)


# ---- evaluation --------------------------------------------------------------

def test_evaluate_run_contract():
    out = evaluate.run()
    assert set(out["models"]) == {"zscore", "ewma", "iforest", "ensemble"}
    for m in out["models"].values():
        assert set(m) == {"precision", "recall", "f1", "false_positive_rate", "mttd", "confusion"}
        assert set(m["confusion"]) == {"tp", "fp", "fn", "tn"}
    assert set(out["by_scenario"]) == set(SCENARIOS)
    assert len(out["feature_importance"]) == 15
    assert 0 <= out["retrieval"]["top1"] <= out["retrieval"]["top3"] <= 1
    assert out["retrieval"]["queries"] > 0
    assert out["notes"]
    json.dumps(out)
