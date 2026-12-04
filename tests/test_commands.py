import json

import pytest

from sentinel.ml import command_corpus as corpus
from sentinel.ml.commands import CommandAnomalyDetector, _training_data


def test_splits_are_disjoint():
    assert not set(corpus.BENIGN_TRAIN) & set(corpus.BENIGN_TEST)
    assert not set(corpus.TRAIN_PAYLOADS) & set(corpus.TEST_PAYLOADS)
    families = [set(corpus.TRAIN_FAMILIES), set(corpus.TEST_FAMILIES), set(corpus.FRESH_FAMILIES)]
    assert all(not a & b for i, a in enumerate(families) for b in families[i + 1:])


def test_test_payloads_never_use_training_addresses():
    for cmd in corpus.plain_malicious(200, 1, test_payloads=True):
        assert "203.0.113." not in cmd and "example.invalid" not in cmd
    for cmd in corpus.plain_malicious(200, 1, test_payloads=False):
        assert "198.51.100." not in cmd and "example.test" not in cmd


def test_training_data_has_no_held_out_family():
    _, bad = _training_data(0, corpus.BENIGN_TRAIN, tuple(corpus.TRAIN_FAMILIES))
    assert not any("| rev |" in c or "eval $'" in c or "gunzip" in c for c in bad)


@pytest.fixture(scope="module")
def detector():
    return CommandAnomalyDetector.train(seed=0)


def test_check_output_is_json_native(detector):
    out = detector.check("ls -la /var/log")
    json.dumps(out)
    assert set(out) == {"score", "is_anomaly", "votes", "reasons"}


def test_flags_obfuscation_but_not_ordinary_commands(detector):
    assert not any(detector.check(c)["is_anomaly"] for c in corpus.benign(50, 99, corpus.BENIGN_TEST))
    hidden = corpus.obfuscated(20, 99, "octal_ansi_c", test_payloads=True)   # held-out family
    assert sum(detector.check(c)["is_anomaly"] for c in hidden) >= 15


def test_check_many_matches_check(detector):
    cmds = corpus.benign(10, 5, corpus.BENIGN_TEST) + corpus.obfuscated(10, 5, "hex_printf", test_payloads=True)
    batch, single = detector.check_many(cmds), [detector.check(c) for c in cmds]
    for b, o in zip(batch, single):   # batched maths can differ in the last floating-point digit
        assert b["score"] == pytest.approx(o["score"], abs=1e-9)
        assert {k: b[k] for k in ("is_anomaly", "votes", "reasons")} == {k: o[k] for k in ("is_anomaly", "votes", "reasons")}
