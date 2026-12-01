"""Dense multilingual embeddings, vector index (FAISS), top-k retrieval, cross-lingual queries. Owner: Julian.

Encoder: intfloat/multilingual-e5-base (XLM-R, 768 dims, 512 tokens). A text becomes the mean of its
contextual token states over the attention mask, L2-normalised; questions get the prefix "query: ",
chunks "passage: " (E5 was trained with these asymmetric prefixes). The same space holds Polish and
English, so a PL question can retrieve EN chunks and the reverse.

Store: unit vectors, so inner product = cosine, and top-k by cosine = k nearest neighbours in Euclidean
distance (||u - v||^2 = 2 - 2 cos). A few thousand chunks: exact search (FAISS IndexFlatIP, or numpy).
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from .features import BM25Index, TfidfIndex, _top_k
from .utils import dtype_kwarg, get_device, half_dtype, path


# --------------------------------------------------------------------------- encoders

class Encoder:
    def __init__(self, model, pooling="mean", query_prefix="", passage_prefix="", max_length=512,
                 batch_size=32, device="auto"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.device = torch, get_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModel.from_pretrained(model, **dtype_kwarg(half_dtype(self.device))).to(self.device).eval()
        self.pooling, self.max_length, self.batch_size = pooling, max_length, batch_size
        self.query_prefix, self.passage_prefix = query_prefix, passage_prefix
        self.spec = {"model": model, "pooling": pooling, "qp": query_prefix, "pp": passage_prefix,
                     "max_length": max_length}

    def encode(self, texts):
        torch = self.torch
        order = np.argsort([-len(t) for t in texts])                   # similar lengths per batch
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                idx = order[i:i + self.batch_size]
                enc = self.tokenizer([texts[j] for j in idx], padding=True, truncation=True,
                                     max_length=self.max_length, return_tensors="pt").to(self.device)
                h = self.model(**enc).last_hidden_state.float()
                if self.pooling == "cls":
                    v = h[:, 0]
                else:
                    m = enc["attention_mask"].unsqueeze(-1).float()
                    v = (h * m).sum(1) / m.sum(1)
                out[idx] = torch.nn.functional.normalize(v, dim=1).cpu().numpy()
        return out

    def encode_queries(self, texts):
        return self.encode([self.query_prefix + t for t in texts])

    def encode_passages(self, texts):
        return self.encode([self.passage_prefix + t for t in texts])


class HashingEncoder:
    """Character 3-5-gram hashing, sublinear tf, L2. No model, no GPU: for offline tests only."""

    def __init__(self, n_features=2**14, **_):
        from sklearn.feature_extraction.text import HashingVectorizer
        self.vec = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=n_features,
                                     alternate_sign=False, norm=None)
        self.spec = {"model": "hashing", "n_features": n_features}

    def encode(self, texts):
        X = self.vec.transform(texts).astype(np.float32)
        X.data = 1 + np.log(X.data)
        X = X.toarray()
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)

    encode_queries = encode_passages = encode


def make_encoder(cfg):
    e = cfg["embedding"]
    if e["backend"] == "hashing":
        return HashingEncoder()
    return Encoder(e["model"], e["pooling"], e["query_prefix"], e["passage_prefix"], e["max_length"],
                   e["batch_size"], e["device"])


# --------------------------------------------------------------------------- store and indexes

class VectorStore:
    """Exact maximum inner product search; FAISS if installed, numpy otherwise (same neighbours)."""

    def __init__(self, E, backend="faiss"):
        self.E = np.ascontiguousarray(E, dtype=np.float32)
        self.backend = backend
        if backend == "faiss":
            try:
                import faiss
                self.index = faiss.IndexFlatIP(self.E.shape[1])
                self.index.add(self.E)
            except ImportError:
                self.backend = "numpy"

    def search(self, Q, k):
        Q = np.ascontiguousarray(np.atleast_2d(Q), dtype=np.float32)
        k = min(k, len(self.E))
        if self.backend == "faiss":
            return self.index.search(Q, k)
        return _top_k(Q @ self.E.T, k)


class DenseIndex:
    name = "dense"

    def __init__(self, encoder, cfg):
        self.encoder, self.cfg = encoder, cfg

    def fit(self, texts):
        key = hashlib.sha256(json.dumps([self.encoder.spec, texts], ensure_ascii=False).encode()).hexdigest()[:20]
        cache = path(self.cfg, "cache") / f"emb_{key}.npy"          # content-addressed cache
        if cache.exists():
            E = np.load(cache)
        else:
            E = self.encoder.encode_passages(texts)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, E)
        self.store = VectorStore(E, self.cfg["retrieval"]["vector_store"])
        return self

    def search(self, queries, k):
        return self.store.search(self.encoder.encode_queries(list(queries)), k)


def make_index(method, cfg, encoder=None):
    if method == "tfidf":
        return TfidfIndex()
    if method == "bm25":
        return BM25Index(**cfg["retrieval"]["bm25"])
    if method == "dense":
        return DenseIndex(encoder or make_encoder(cfg), cfg)
    raise ValueError(f"unknown retrieval method {method!r}")


class Retriever:
    """One index per (chunk set, document language); queries in any language."""

    def __init__(self, chunks, method, cfg, encoder=None):
        self.chunks, self.method = chunks, method                         # chunks[(chunk_set, lang)]
        self.indexes = {key: make_index(method, cfg, encoder).fit([c["text"] for c in cs])
                        for key, cs in chunks.items()}

    def search(self, queries, chunk_set, doc_lang, k):
        scores, idx = self.indexes[chunk_set, doc_lang].search(list(queries), k)
        cs = self.chunks[chunk_set, doc_lang]
        return [[{"rank": r + 1, "score": float(s), "chunk": cs[i]} for r, (s, i) in enumerate(zip(srow, irow))]
                for srow, irow in zip(scores, idx)]


# --------------------------------------------------------------------------- evaluation

def retrieval_metrics(hits, gold, ks=(1, 3, 5, 10)):
    """recall@k = share of gold units covered by the top-k chunks; MRR from the first chunk hitting any gold unit."""
    gold = set(gold)
    seen, row, first = set(), {}, None
    for h in hits:
        units = set(h["chunk"]["unit_ids"])
        if first is None and units & gold:
            first = h["rank"]
        seen |= units
        if h["rank"] in ks:
            row[f"recall@{h['rank']}"] = len(seen & gold) / len(gold)
    for k in ks:                                                         # fewer chunks than k
        row.setdefault(f"recall@{k}", len(seen & gold) / len(gold))
    row["mrr"] = 0.0 if first is None else 1.0 / first
    return row


def evaluate_retrieval(retriever, questions, chunk_sets, q_langs, doc_langs, ks=(1, 3, 5, 10)):
    """Per-question metrics for every (chunk set, question language, document language). Answerable questions only."""
    qs = [q for q in questions if q["answerable"] and q["gold_units"]]
    rows = []
    for cs in chunk_sets:
        for ql in q_langs:
            for dl in doc_langs:
                for q, hits in zip(qs, retriever.search([q[f"question_{ql}"] for q in qs], cs, dl, max(ks))):
                    rows.append({"id": q["id"], "category": q["category"], "chunk_set": cs, "q_lang": ql,
                                 "doc_lang": dl, "method": retriever.method, **retrieval_metrics(hits, q["gold_units"], ks)})
    return pd.DataFrame(rows)


def summary_table(df, ks=(1, 3, 5, 10)):
    df = df.assign(pair=df.q_lang.str.upper() + "->" + df.doc_lang.str.upper())
    cols = [f"recall@{k}" for k in ks] + ["mrr"]
    return df.groupby(["method", "chunk_set", "pair"])[cols].mean().round(3)
