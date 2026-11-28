import numpy as np

from src.bench.retrievers import BM25Retriever, DenseRetriever, HybridRetriever, load_chunks, make_retriever
from tests.conftest import FIX

CHUNKS = load_chunks(FIX / "chunks_article.jsonl")


def test_bm25_finds_right_article_per_language():
    bm = BM25Retriever(CHUNKS)
    en = bm.retrieve("administrative fines for prohibited AI practices 35 000 000", 3, "EN")
    assert en[0].article == 99 and en[0].rank == 1 and {c.lang for c in en} == {"EN"}
    pl = bm.retrieve("kary pieniężne 35 000 000 EUR", 2, "PL")
    assert pl[0].article == 99 and pl[0].lang == "PL"
    assert {c.lang for c in bm.retrieve("AI literacy kompetencji", 8, None)} == {"EN", "PL"}  # cross-lingual pool


def test_bm25_soft_hyphen_and_linebreak_normalised():
    rows = [dict(c) for c in CHUNKS]
    rows[1]["text"] = rows[1]["text"].replace("administrative", "adminis­trative").replace("fines of", "fines\nof")
    assert BM25Retriever(rows).retrieve("administrative fines", 1, "EN")[0].article == 99


def _embed(texts):  # bag-of-letters toy embedding, deterministic
    return np.array([[t.lower().count(c) + 0.1 for c in "etaoinsrh"] for t in texts], dtype=np.float32)


def test_dense_cosine_and_disk_cache(tmp_path):
    f = tmp_path / "emb.npy"
    d = DenseRetriever(CHUNKS, _embed, f, batch=3)
    top = d.retrieve("AI literacy of staff", 2, "EN")
    assert len(top) == 2 and top[0].score >= top[1].score and {c.lang for c in top} == {"EN"}
    assert list(tmp_path.glob("emb_*.npy"))
    calls = []
    DenseRetriever(CHUNKS, lambda t: calls.append(t) or _embed(t), f)
    assert not calls  # second construction loads the cached matrix


def test_hybrid_rrf_and_registry(tmp_path):
    h = HybridRetriever([BM25Retriever(CHUNKS), DenseRetriever(CHUNKS, _embed)], rrf_k=60)
    top = h.retrieve("administrative fines 35 000 000", 3, "EN")
    assert [c.rank for c in top] == [1, 2, 3] and 99 in {c.article for c in top}
    cfg = {"chunk_files": {"article": str(FIX / "chunks_article.jsonl")}, "plugins": {}}
    assert make_retriever("bm25", "article", cfg).retrieve("fines", 1, "EN")
    import pytest
    with pytest.raises(ValueError, match="unknown retriever"):
        make_retriever("nope", "article", cfg)


def test_plugin_retriever(tmp_path):
    cfg = {"chunk_files": {"article": str(FIX / "chunks_article.jsonl")}, "plugins": {"mine": "tests.test_retrievers:_factory"}}
    assert make_retriever("mine", "article", cfg) == "plugin-ok"


def _factory(chunk_set, chunks, cfg):
    return "plugin-ok"


def test_dense_query_embeddings_are_cached(tmp_path):
    f, qd = tmp_path / "emb.npy", tmp_path / "queries"
    first = DenseRetriever(CHUNKS, _embed, f, query_dir=qd).retrieve("AI literacy of staff", 3, "EN")
    calls = []
    again = DenseRetriever(CHUNKS, lambda t: calls.append(t) or _embed(t), f, query_dir=qd).retrieve("AI literacy of staff", 3, "EN")
    assert not calls and [(c.chunk_id, c.score) for c in first] == [(c.chunk_id, c.score) for c in again]  # no backend needed on a re-run
    DenseRetriever(CHUNKS, lambda t: calls.append(t) or _embed(t), f, query_dir=qd).retrieve("another query", 1, "EN")
    assert calls == [["another query"]]


def test_unknown_chunk_set_is_a_clear_error():
    import pytest
    with pytest.raises(ValueError, match="unknown chunk set 'articles'"):
        make_retriever("bm25", "articles", {"chunk_files": {"article": str(FIX / "chunks_article.jsonl")}, "plugins": {}})
