"""Command-log anomaly detection: flag obfuscated shell command lines.

    python -m sentinel.ml.commands              # final evaluation report (JSON)
    python -m sentinel.ml.commands --validate   # validation inside the training data

Models (raw score, larger = more suspicious):
  - classifier: logistic regression on generic character statistics, trained on benign
                commands and the TRAIN_FAMILIES obfuscations. This makes the decision.
  - outlier:    IsolationForest on the same statistics, fitted on benign commands only.
                Reported as a baseline that has never seen an obfuscated command.

Statistics are generic, not one rule per trick: length, entropy, character-class shares,
the share of every ASCII punctuation character, token shape, and the share of words never
seen in benign training.

Thresholds come from out-of-fold scores: the benign templates are split into OOF_FOLDS
groups, a model is fitted without each group, and that group's commands are scored. The
THRESHOLD_QUANTILE of those scores targets a 1% false positive rate on unfamiliar commands.

How the design was chosen (see README): a first test run used in-sample thresholds and
character n-grams; it flagged 27% of benign commands from unseen templates. After that run,
every choice was made with validate(), which holds out benign templates and one training
family at a time inside the training data. Because the test families had been seen once,
FRESH_FAMILIES and fresh benign templates were written afterwards and scored only once.

This module looks for obfuscation, not intent: plain malicious commands are reported
separately and are expected to pass mostly unflagged. All data is synthetic and AI-written,
and the same author wrote the generator and the features.
"""
import json
import math
import re
import string
import sys
from collections import Counter

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from . import command_corpus as corpus

THRESHOLD_QUANTILE = 0.99
OOF_FOLDS = 4
N_BENIGN_TRAIN = 3000
N_BENIGN_CAL = 1000
N_PER_FAMILY_TRAIN = 300
N_TEST = 500
MODELS = ("classifier", "outlier")

_PUNCT = string.punctuation
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
STAT_NAMES = (["log_length", "entropy", "alpha", "digit", "upper", "space", "non_ascii",
               "tokens", "max_token", "mean_token", "unknown_words"]
              + [f"punct:{c}" for c in _PUNCT])


def _entropy(text):
    n = len(text)
    return -sum(c / n * math.log2(c / n) for c in Counter(text).values()) if n else 0.0


def _stats(cmd, vocab):
    n = max(len(cmd), 1)
    tokens = cmd.split()
    words = _WORD.findall(cmd)
    counts = Counter(cmd)
    row = [
        math.log1p(len(cmd)),
        _entropy(cmd),
        sum(ch.isalpha() for ch in cmd) / n,
        sum(ch.isdigit() for ch in cmd) / n,
        sum(ch.isupper() for ch in cmd) / n,
        sum(ch.isspace() for ch in cmd) / n,
        sum(ord(ch) > 127 for ch in cmd) / n,
        math.log1p(len(tokens)),
        max((len(t) for t in tokens), default=0) / n,
        float(np.mean([len(t) for t in tokens])) if tokens else 0.0,
        sum(w.lower() not in vocab for w in words) / len(words) if words else 1.0,
    ]
    return row + [counts.get(c, 0) / n for c in _PUNCT]


def _training_data(seed, templates, families):
    benign = corpus.benign(N_BENIGN_TRAIN, 1000 + seed, templates)
    bad = [c for i, fam in enumerate(families)
           for c in corpus.obfuscated(N_PER_FAMILY_TRAIN, 2000 + seed * 10 + i, fam, test_payloads=False)]
    return benign, bad


class CommandAnomalyDetector:
    def __init__(self, vocab, scaler, forest, clf):
        self.vocab, self.scaler, self.forest, self.clf = vocab, scaler, forest, clf
        self.thresholds = {m: 0.0 for m in MODELS}

    def _features(self, cmds):
        return self.scaler.transform(np.array([_stats(c, self.vocab) for c in cmds]))

    def raw_scores(self, cmds):
        x = self._features(cmds)
        return {"classifier": self.clf.decision_function(x), "outlier": -self.forest.score_samples(x)}

    def score(self, cmds):
        """Scores relative to each model's threshold; > 0 means flagged."""
        return {m: s - self.thresholds[m] for m, s in self.raw_scores(cmds).items()}

    def check(self, cmd):
        """One command -> {"score", "is_anomaly", "votes", "reasons"} (JSON-native types)."""
        return self.check_many([cmd])[0]

    def check_many(self, cmds):
        """check() for a batch, scored in one call. Commands are treated as text only."""
        if not cmds:
            return []
        x = self._features(cmds)
        raw = {"classifier": self.clf.decision_function(x), "outlier": -self.forest.score_samples(x)}
        out = []
        for j, z in enumerate(x):
            s = {m: float(raw[m][j] - self.thresholds[m]) for m in MODELS}
            reasons = [{"feature": STAT_NAMES[i], "z": round(float(z[i]), 2)}
                       for i in np.argsort(-np.abs(z))[:3] if abs(z[i]) > 3]
            out.append({"score": s["classifier"], "is_anomaly": s["classifier"] > 0,
                        "votes": {m: s[m] > 0 for m in MODELS}, "reasons": reasons})
        return out

    @classmethod
    def fit(cls, benign, bad, seed=0):
        """Fit both models. Thresholds are left at 0; set them with calibrate()."""
        vocab = {w.lower() for c in benign for w in _WORD.findall(c)}
        scaler = StandardScaler().fit(np.array([_stats(c, vocab) for c in benign]))
        det = cls(vocab, scaler, None, None)
        xb = det._features(benign)
        det.forest = IsolationForest(n_estimators=200, random_state=seed).fit(xb)
        x = np.vstack([xb, det._features(bad)])
        y = np.r_[np.zeros(len(benign)), np.ones(len(bad))]
        det.clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(x, y)
        return det

    def calibrate(self, raw):
        self.thresholds = {m: float(np.quantile(raw[m], THRESHOLD_QUANTILE)) for m in MODELS}

    @classmethod
    def train(cls, seed=0, templates=corpus.BENIGN_TRAIN, families=tuple(corpus.TRAIN_FAMILIES), oof=OOF_FOLDS):
        det = cls.fit(*_training_data(seed, templates, families), seed=seed)
        if not oof:   # in-sample thresholds, as in the first test run
            det.calibrate(det.raw_scores(corpus.benign(N_BENIGN_CAL, 3000 + seed, templates)))
            return det
        order = np.random.default_rng(seed).permutation(len(templates))
        raw = {m: [] for m in MODELS}
        for k in range(oof):
            held = tuple(templates[i] for i in order[k::oof])
            inner = cls.fit(*_training_data(seed, tuple(t for t in templates if t not in held), families), seed=seed)
            for m, s in inner.raw_scores(corpus.benign(N_BENIGN_CAL // oof, 3000 + seed * 10 + k, held)).items():
                raw[m].extend(s)
        det.calibrate(raw)
        return det


def validate(seed=0, folds=5, oof=OOF_FOLDS):
    """Inside the training data only: each fold holds out a group of benign training templates
    and one training family, trains on the rest as train() does, and measures false positives
    on the held-out templates and detection of the held-out family."""
    templates, families = list(corpus.BENIGN_TRAIN), list(corpus.TRAIN_FAMILIES)
    order = np.random.default_rng(seed).permutation(len(templates))
    rows = []
    for k in range(folds):
        held_t = tuple(templates[i] for i in order[k::folds])
        held_f = families[k % len(families)]
        det = CommandAnomalyDetector.train(seed, tuple(t for t in templates if t not in held_t),
                                           tuple(f for f in families if f != held_f), oof=oof)
        fp = det.score(corpus.benign(N_TEST, 6000 + k, held_t))
        tp = det.score(corpus.obfuscated(N_TEST, 6100 + k, held_f, test_payloads=False))
        rows.append({"held_family": held_f, **{f"fpr_{m}": round(float(np.mean(fp[m] > 0)), 3) for m in MODELS},
                     **{f"detected_{m}": round(float(np.mean(tp[m] > 0)), 3) for m in MODELS}})
    mean = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0] if k != "held_family"}
    return {"folds": rows, "mean": mean}


def run(seed=0):
    det = CommandAnomalyDetector.train(seed)
    benign_sets = {
        "unseen_templates": corpus.benign(N_TEST, 4000 + seed, corpus.BENIGN_TEST),
        "fresh_templates": corpus.fresh_benign(N_TEST, 4300 + seed),
        "seen_templates": corpus.benign(N_TEST, 4100 + seed, corpus.BENIGN_TRAIN),
    }
    groups = {"seen_families": corpus.TRAIN_FAMILIES, "held_out_families": corpus.TEST_FAMILIES,
              "fresh_families": corpus.FRESH_FAMILIES}
    attack_sets = {"plain_malicious": corpus.plain_malicious(N_TEST, 4200 + seed, test_payloads=True)}
    for i, fam in enumerate([f for g in groups.values() for f in g]):
        attack_sets[fam] = corpus.obfuscated(N_TEST, 5000 + seed * 100 + i, fam, test_payloads=True)

    benign_scores = {k: det.score(v) for k, v in benign_sets.items()}
    reference = {m: np.r_[benign_scores["unseen_templates"][m], benign_scores["fresh_templates"][m]] for m in MODELS}

    def attack_row(name):
        s = det.score(attack_sets[name])
        out = {}
        for m in MODELS:
            y = np.r_[np.zeros(len(reference[m])), np.ones(len(s[m]))]
            out[m] = {"detected": round(float(np.mean(s[m] > 0)), 3),
                      "auc_vs_unseen_benign": round(float(roc_auc_score(y, np.r_[reference[m], s[m]])), 3)}
        return out

    result = {
        "false_positive_rate": {k: {m: round(float(np.mean(v[m] > 0)), 3) for m in MODELS}
                                for k, v in benign_scores.items()},
        **{g: {f: attack_row(f) for f in fams} for g, fams in groups.items()},
        "plain_malicious": attack_row("plain_malicious"),
    }
    result["mean_detected"] = {g: {m: round(float(np.mean([result[g][f][m]["detected"] for f in fams])), 3)
                                   for m in MODELS} for g, fams in groups.items()}
    result["notes"] = [
        f"Thresholds: {THRESHOLD_QUANTILE:.0%} quantile of out-of-fold benign scores ({OOF_FOLDS} template groups).",
        f"{N_TEST} commands per test set. Attack test sets use payloads and address ranges never seen in training.",
        "held_out_families were scored once before the design was fixed (with a different design); "
        "fresh_families and fresh_templates were written afterwards and scored once.",
        "Synthetic, AI-written data; the feature author knew the held-out families. Treat as optimistic.",
    ]
    return result


if __name__ == "__main__":
    print(json.dumps(validate() if "--validate" in sys.argv[1:] else run(), indent=2))
