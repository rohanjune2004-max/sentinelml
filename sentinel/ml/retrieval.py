"""Hybrid postmortem retrieval: hand-written BM25 + LSA, fused with Reciprocal Rank Fusion.

- Sparse: Okapi BM25 (k1=1.5, b=0.75) implemented below.
- "Dense": TF-IDF followed by TruncatedSVD (latent semantic analysis), cosine similarity.
- Fusion: RRF, score(d) = sum over rankers of 1 / (RRF_K + rank(d)).

confidence is a RELATIVE HEURISTIC, not a probability: it is the mean of the
reciprocal ranks the two rankers gave the document, (1/bm25_rank + 1/dense_rank)/2.
1.0 means both rankers put it first, 0.75 means first and second, 0.5 means
both put it second, and so on. It measures ranker agreement within this corpus
and says nothing calibrated about how likely the match is to be correct (a
query unrelated to every postmortem still gets a top document with some
confidence). It is also forced to 0 when the query shares no terms with the
document in either representation.
"""
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "postmortems.json"
RRF_K = 60
SVD_DIMS = 64

STOPWORDS = set("""a an and are as at be by for from has have in is it its of on or that the this to was were
with not no but after before during into over under than then there these those which while will would can
num str ip hex uuid""".split())


def load_postmortems(path=DATA_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS and not t.isdigit()]


def doc_text(doc):
    return " ".join([doc.get("title", ""), doc.get("symptoms", ""), doc.get("cause", ""),
                     " ".join(doc.get("remediation", []))])


class BM25:
    def __init__(self, corpus_tokens, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(toks) for toks in corpus_tokens]
        self.lens = np.array([len(toks) for toks in corpus_tokens], dtype=float)
        self.avgdl = max(self.lens.mean(), 1.0) if len(self.lens) else 1.0
        n = len(corpus_tokens)
        df = Counter(t for toks in corpus_tokens for t in set(toks))
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, query_tokens):
        out = np.zeros(len(self.tfs))
        for i, tf in enumerate(self.tfs):
            norm = self.k1 * (1 - self.b + self.b * self.lens[i] / self.avgdl)
            for t in query_tokens:
                f = tf.get(t, 0)
                if f:
                    out[i] += self.idf[t] * f * (self.k1 + 1) / (f + norm)
        return out


def _ranks(scores):
    """1-based ranks, highest score first (ties broken by document order)."""
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


class Retriever:
    def __init__(self, docs):
        self.docs = list(docs)
        texts = [doc_text(d) for d in self.docs]
        self.bm25 = BM25([tokenize(t) for t in texts])
        self.tfidf = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True)
        x = self.tfidf.fit_transform(texts)
        dims = min(SVD_DIMS, x.shape[0] - 1, x.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=dims, random_state=0) if dims >= 2 else None
        dense = self.svd.fit_transform(x) if self.svd else x.toarray()
        self.dense = normalize(dense)

    def _dense_scores(self, query):
        q = self.tfidf.transform([query])
        q = self.svd.transform(q) if self.svd else q.toarray()
        return self.dense @ normalize(q)[0]

    def search(self, query, k=3):
        if not self.docs:
            return []
        bm_scores = self.bm25.scores(tokenize(query))
        dn_scores = self._dense_scores(query)
        bm_rank, dn_rank = _ranks(bm_scores), _ranks(dn_scores)
        fused = 1.0 / (RRF_K + bm_rank) + 1.0 / (RRF_K + dn_rank)
        results = []
        for i in np.argsort(-fused, kind="stable")[:k]:
            d = self.docs[i]
            results.append({
                "id": d.get("id"),
                "title": d.get("title", ""),
                "cause": d.get("cause", ""),
                "remediation": list(d.get("remediation", [])),
                "score": float(fused[i]),
                "bm25_rank": int(bm_rank[i]),
                "dense_rank": int(dn_rank[i]),
                "confidence": 0.0 if bm_scores[i] <= 0 and dn_scores[i] <= 1e-9
                else float((1.0 / bm_rank[i] + 1.0 / dn_rank[i]) / 2),
            })
        return results
