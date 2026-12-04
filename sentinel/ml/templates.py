"""Log template mining.

1. mask(): replace variable parts (UUIDs, IPs, hex, numbers, quoted strings)
   with placeholders so lines from the same code path collapse to one string.
2. cluster_logs(): group identical masked templates, then merge similar ones
   with TF-IDF vectors + agglomerative clustering (cosine distance, average
   linkage). Input is bounded: only the last MAX_LOGS lines are used, and only
   the MAX_TEMPLATES most frequent distinct templates go into the clustering;
   rarer templates are assigned to the nearest cluster centroid.
"""
import re
from collections import Counter

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MAX_LOGS = 5000
MAX_TEMPLATES = 300
DISTANCE_THRESHOLD = 0.5  # cosine distance under which templates are merged

_LEVEL_RANK = {"INFO": 0, "WARN": 1, "ERROR": 2}

_MASKS = [
    (re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"), "<UUID>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"), "<IP>"),
    (re.compile(r"\b0x[0-9a-fA-F]+\b"), "<HEX>"),
    (re.compile(r"'[^']*'|\"[^\"]*\""), "<STR>"),
    (re.compile(r"(?<![A-Za-z])\d+(?:\.\d+)?"), "<NUM>"),
]


def mask(message):
    for pattern, token in _MASKS:
        message = pattern.sub(token, message)
    return re.sub(r"\s+", " ", message).strip()


def _merge(templates):
    """Token-wise merge: positions that differ become <*> (only if lengths match)."""
    split = [t.split(" ") for t in templates]
    if len({len(s) for s in split}) != 1:
        return None
    return " ".join(col[0] if len(set(col)) == 1 else "<*>" for col in zip(*split))


def cluster_logs(logs):
    logs = list(logs)[-MAX_LOGS:]
    if not logs:
        return []
    masked = [mask(l["message"]) for l in logs]
    counts = Counter(masked)
    uniq = [t for t, _ in counts.most_common()]
    head, tail = uniq[:MAX_TEMPLATES], uniq[MAX_TEMPLATES:]

    if len(head) == 1:
        labels = np.zeros(1, dtype=int)
        vec = mat = None
    else:
        vec = TfidfVectorizer(token_pattern=r"[A-Za-z<>*_\-]+")
        mat = vec.fit_transform(head).toarray()
        labels = AgglomerativeClustering(
            n_clusters=None, metric="cosine", linkage="average", distance_threshold=DISTANCE_THRESHOLD
        ).fit_predict(mat + 1e-12)  # tiny offset avoids zero vectors for cosine
    template_label = dict(zip(head, labels))

    if tail and vec is not None:
        centroids = np.array([mat[labels == c].mean(axis=0) for c in range(labels.max() + 1)])
        nearest = cosine_similarity(vec.transform(tail).toarray(), centroids).argmax(axis=1)
        template_label.update(zip(tail, nearest))
    elif tail:
        template_label.update((t, 0) for t in tail)

    groups = {}
    for log, m in zip(logs, masked):
        groups.setdefault(int(template_label[m]), []).append((log, m))

    out = []
    for members in groups.values():
        tmpl_counts = Counter(m for _, m in members)
        template = _merge(list(tmpl_counts)) or tmpl_counts.most_common(1)[0][0]
        levels = [l.get("level", "INFO") for l, _ in members]
        out.append({
            "template": template,
            "count": len(members),
            "level": max(levels, key=lambda lv: _LEVEL_RANK.get(lv, 0)),
            "services": sorted({str(l.get("service", "")) for l, _ in members}),
            "example": members[0][0]["message"],
        })
    out.sort(key=lambda c: -c["count"])
    for i, c in enumerate(out):
        c["cluster"] = i
    return [{"cluster": c["cluster"], **{k: c[k] for k in ("template", "count", "level", "services", "example")}}
            for c in out]
