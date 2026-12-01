"""Classical representations: TF-IDF and BM25 indexes over chunks. Owner: Julian.

Both share the interface of the dense index: fit(texts) once, search(queries, k) -> (scores, indices).

BM25 (Robertson & Zaragoza, 2009), for query q and chunk d with term frequency f(t, d), length |d|:

    score(q, d) = sum_{t in q} idf(t) * f(t,d) (k1 + 1) / (f(t,d) + k1 (1 - b + b |d| / avgdl)),
    idf(t) = log(1 + (N - n_t + 0.5) / (n_t + 0.5))          (Lucene's always-positive idf)

The document side does not depend on the query, so it is precomputed as one sparse matrix W (chunks x
terms); scoring a batch of queries is then a single sparse product Q W^T with Q the query term counts.
"""
from __future__ import annotations

import numpy as np

TOKEN_PATTERN = r"(?u)\b\w\w+\b"          # unicode words, keeps Polish diacritics


def _top_k(S, k):
    k = min(k, S.shape[1])
    idx = np.argsort(-S, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(S, idx, axis=1), idx


class TfidfIndex:
    name = "tfidf"

    def __init__(self, **kw):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(lowercase=True, sublinear_tf=True, token_pattern=TOKEN_PATTERN, **kw)

    def fit(self, texts):
        self.X = self.vec.fit_transform(texts)              # rows are L2-normalised
        return self

    def search(self, queries, k):
        S = (self.vec.transform(queries) @ self.X.T).toarray()
        return _top_k(S, k)


class BM25Index:
    name = "bm25"

    def __init__(self, k1=1.5, b=0.75):
        from sklearn.feature_extraction.text import CountVectorizer
        self.k1, self.b = k1, b
        self.vec = CountVectorizer(lowercase=True, token_pattern=TOKEN_PATTERN)

    def fit(self, texts):
        F = self.vec.fit_transform(texts).tocsr().astype(np.float64)    # f(t, d)
        N, dl = F.shape[0], np.asarray(F.sum(1)).ravel()
        n_t = np.bincount(F.indices, minlength=F.shape[1])              # document frequency
        self.idf = np.log1p((N - n_t + 0.5) / (n_t + 0.5))
        norm = self.k1 * (1 - self.b + self.b * dl / dl.mean())          # per document
        W = F.copy()
        rows = np.repeat(np.arange(N), np.diff(F.indptr))
        W.data = self.idf[F.indices] * F.data * (self.k1 + 1) / (F.data + norm[rows])
        self.W = W
        return self

    def search(self, queries, k):
        Q = self.vec.transform(queries)                                 # query term counts
        return _top_k((Q @ self.W.T).toarray(), k)

    def score_naive(self, query, texts):
        """Direct transcription of the formula, one document at a time (for checking `search`)."""
        analyze = self.vec.build_analyzer()
        docs = [analyze(t) for t in texts]
        avgdl = np.mean([len(d) for d in docs])
        vocab = self.vec.vocabulary_
        out = []
        for d in docs:
            s = 0.0
            for t in analyze(query):
                if t not in vocab:
                    continue
                f = d.count(t)
                s += self.idf[vocab[t]] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / avgdl))
            out.append(s)
        return np.array(out)
