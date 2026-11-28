"""Per-question metrics: retrieval (Hit/Recall/MRR), answer quality, refusal/hallucination, citations."""
from __future__ import annotations

from src.bench.normalize import (answer_language, cited_articles, is_refusal, key_fact_recall, partial_refusal, refusal_suspected,
                                 trap_label)
from src.questions import Question


def retrieval_metrics(retrieved_articles: list[int], gold: list[int], k: int) -> dict:
    """retrieved_articles in rank order (one entry per chunk). Matching is by article number.

    Hit@k: any gold article in the top k chunks. Recall@k: share of gold articles present. MRR: 1/rank of the first gold chunk
    (over all retrieved chunks, not cut at k). Returns {} for questions without gold articles (traps).
    """
    if not gold:
        return {}
    g, top = set(gold), retrieved_articles[:k]
    rr = next((1 / r for r, a in enumerate(retrieved_articles, 1) if a in g), 0.0)
    return {"hit": float(bool(g & set(top))), "recall": len(g & set(top)) / len(g), "mrr": rr}


_KEYS = ["invalid", "refused", "partial_refusal", "refusal_suspected", "wrong_language", "cited_articles", "correct_refusal", "hallucinated",
         "trap_unclear", "false_refusal", "key_fact_recall", "answer_correct", "citation_precision", "citation_recall"]


def score_answer(q: Question, answer: str, threshold: float = 1.0) -> dict:
    """Deterministic answer metrics.

    Empty answers are 'invalid': every metric is None so they stay out of accuracy and hallucination rates. A refusal is the
    sentinel at the start; a sentinel later is 'partial_refusal' (key_fact_recall is kept). Traps get a 3-way label:
    correct_refusal / hallucinated / trap_unclear (see normalize.trap_label). Answerable refused answers get key_fact_recall 0.
    """
    if not answer.strip():
        return {k: {"invalid": True, "cited_articles": []}.get(k) for k in _KEYS}
    refused = is_refusal(answer)
    cited = cited_articles(answer)
    gold = set(q.gold_articles)
    lang = answer_language(answer)
    m: dict = {"invalid": False, "refused": refused, "partial_refusal": partial_refusal(answer), "refusal_suspected": refusal_suspected(answer),
               "wrong_language": None if lang is None else lang != q.lang, "cited_articles": sorted(cited)}
    if not q.answerable:
        label = trap_label(answer, q.reference_answer)
        return {**m, "correct_refusal": label == "rejection", "hallucinated": label == "hallucinated", "trap_unclear": label == "unclear",
                "false_refusal": None, "key_fact_recall": None, "answer_correct": None, "citation_precision": None, "citation_recall": None}
    kfr = 0.0 if refused else key_fact_recall(q.key_facts, answer, q.question, q.lang)
    return {
        **m, "correct_refusal": None, "hallucinated": None, "trap_unclear": None, "false_refusal": refused, "key_fact_recall": kfr,
        "answer_correct": (not refused) and kfr >= threshold,
        "citation_precision": len(cited & gold) / len(cited) if cited else None,
        "citation_recall": len(cited & gold) / len(gold),
    }
