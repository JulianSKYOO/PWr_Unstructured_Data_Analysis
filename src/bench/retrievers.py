"""Stand-in retrievers (BM25, dense bge-m3 via Ollama, hybrid RRF) behind the interface Julian's retriever implements.

Interface: Retriever.retrieve(query, k, doc_lang) -> list[RetrievedChunk]. Register new ones in configs/retrieval.yaml
(`plugins`) or with register_retriever().
"""
from __future__ import annotations

import hashlib
import importlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from src.bench.normalize import normalize
from src.llms import ROOT, ollama_embed


@dataclass
class RetrievedChunk:
    chunk_id: str
    article: int
    lang: str
    score: float
    text: str
    rank: int
    title: str = ""


class Retriever(Protocol):
    def retrieve(self, query: str, k: int, doc_lang: str | None) -> list[RetrievedChunk]: ...


def load_chunks(path: str | Path) -> list[dict]:
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    if not p.is_file():
        raise FileNotFoundError(f"chunk file not found: {p}")
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _mk(row: dict, score: float, rank: int) -> RetrievedChunk:
    m = row["metadata"]
    return RetrievedChunk(row["chunk_id"], int(m["article"]), m["language"], float(score), row["text"], rank, m.get("article_title", ""))


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", normalize(text))


def _top(rows: list[dict], scores: np.ndarray, k: int) -> list[RetrievedChunk]:
    order = np.argsort(-scores, kind="stable")[:k]
    return [_mk(rows[i], scores[i], r) for r, i in enumerate(order, 1)]


class BM25Retriever:
    """BM25Okapi, one index per document language (plus one over all). No stemming (see docs: limitations)."""

    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        from rank_bm25 import BM25Okapi

        self.index: dict[str | None, tuple[list[dict], BM25Okapi]] = {}
        for lang in (None, *sorted({c["metadata"]["language"] for c in chunks})):
            rows = [c for c in chunks if lang is None or c["metadata"]["language"] == lang]
            self.index[lang] = (rows, BM25Okapi([_tokens(r["text"]) for r in rows], k1=k1, b=b))

    def retrieve(self, query: str, k: int, doc_lang: str | None = None) -> list[RetrievedChunk]:
        rows, bm = self.index[doc_lang]
        return _top(rows, np.asarray(bm.get_scores(_tokens(query))), k)


class DenseRetriever:
    """Cosine similarity over embeddings; chunk embeddings are cached on disk per (chunk set, model, content hash).

    With query_dir, query embeddings are cached too (one .npy per query text), so a re-run needs no embedding backend."""

    def __init__(self, chunks: list[dict], embed: Callable[[list[str]], np.ndarray], cache_file: Path | None = None, batch: int = 8,
                 query_dir: Path | None = None):
        self.chunks, self.embed, self.query_dir = chunks, embed, query_dir
        key = hashlib.sha256("".join(c["chunk_id"] + c["text"] for c in chunks).encode()).hexdigest()[:16]
        f = cache_file.with_name(f"{cache_file.stem}_{key}.npy") if cache_file else None
        if f and f.is_file():
            mat = np.load(f)
        else:
            mat = np.vstack([embed([c["text"] for c in chunks[i:i + batch]]) for i in range(0, len(chunks), batch)])
            if f:
                f.parent.mkdir(parents=True, exist_ok=True)
                np.save(f, mat)
        self.mat = mat / np.linalg.norm(mat, axis=1, keepdims=True)

    def _embed_query(self, query: str) -> np.ndarray:
        f = self.query_dir / f"{hashlib.sha256(query.encode()).hexdigest()}.npy" if self.query_dir else None
        if f and f.is_file():
            return np.load(f)
        q = self.embed([query])[0]
        if f:
            f.parent.mkdir(parents=True, exist_ok=True)
            np.save(f, q)
        return q

    def retrieve(self, query: str, k: int, doc_lang: str | None = None) -> list[RetrievedChunk]:
        idx = [i for i, c in enumerate(self.chunks) if doc_lang is None or c["metadata"]["language"] == doc_lang]
        q = self._embed_query(query)
        scores = self.mat[idx] @ (q / np.linalg.norm(q))
        return _top([self.chunks[i] for i in idx], scores, k)


class HybridRetriever:
    """Reciprocal rank fusion of several retrievers."""

    def __init__(self, parts: list[Retriever], rrf_k: int = 60, depth: int = 50):
        self.parts, self.rrf_k, self.depth = parts, rrf_k, depth

    def retrieve(self, query: str, k: int, doc_lang: str | None = None) -> list[RetrievedChunk]:
        fused: dict[str, tuple[float, RetrievedChunk]] = {}
        for part in self.parts:
            for c in part.retrieve(query, self.depth, doc_lang):
                s = fused.get(c.chunk_id, (0.0, c))[0] + 1.0 / (self.rrf_k + c.rank)
                fused[c.chunk_id] = (s, c)
        best = sorted(fused.values(), key=lambda t: -t[0])[:k]
        return [RetrievedChunk(c.chunk_id, c.article, c.lang, s, c.text, r, c.title) for r, (s, c) in enumerate(best, 1)]


# --- registry ----------------------------------------------------------------------------------
Factory = Callable[[str, list[dict], dict], Retriever]
_REGISTRY: dict[str, Factory] = {}


def register_retriever(name: str, factory: Factory) -> None:
    _REGISTRY[name] = factory


def _bm25(chunk_set, chunks, cfg):
    return BM25Retriever(chunks, **(cfg.get("bm25") or {}))


def _dense(chunk_set, chunks, cfg):
    host, model = cfg.get("ollama_host", "http://localhost:11434"), cfg.get("embedding_model", "bge-m3:latest")
    cdir = Path(cfg.get("cache_dir", "data/processed/cache/emb"))
    cdir = cdir if cdir.is_absolute() else ROOT / cdir
    safe = re.sub(r"\W", "_", model)
    return DenseRetriever(chunks, lambda t: ollama_embed(t, model, host), cdir / f"{chunk_set}_{safe}.npy", cfg.get("embed_batch_size", 8),
                          query_dir=cdir / "queries" / safe)


def _hybrid(chunk_set, chunks, cfg):
    return HybridRetriever([_bm25(chunk_set, chunks, cfg), _dense(chunk_set, chunks, cfg)], cfg.get("rrf_k", 60))


register_retriever("bm25", _bm25)
register_retriever("dense", _dense)
register_retriever("hybrid", _hybrid)


def known_retrievers(cfg: dict) -> list[str]:
    return sorted({*_REGISTRY, *(cfg.get("plugins") or {})})


def make_retriever(name: str, chunk_set: str, cfg: dict) -> Retriever:
    """Build retriever `name` over chunk set `chunk_set` ('fixed' | 'article') using configs/retrieval.yaml content."""
    plugin = (cfg.get("plugins") or {}).get(name)
    if plugin:
        mod, _, fn = plugin.partition(":")
        factory = getattr(importlib.import_module(mod), fn)
    elif name in _REGISTRY:
        factory = _REGISTRY[name]
    else:
        raise ValueError(f"unknown retriever '{name}' (known: {known_retrievers(cfg)})")
    if chunk_set not in cfg["chunk_files"]:
        raise ValueError(f"unknown chunk set '{chunk_set}' (known: {sorted(cfg['chunk_files'])})")
    return factory(chunk_set, load_chunks(cfg["chunk_files"][chunk_set]), cfg)
