from src.bench.metrics import retrieval_metrics, score_answer
from src.questions import load_questions
from tests.conftest import FIX

Q = {(q.qid, q.lang): q for q in load_questions(FIX / "questions.jsonl")}


def test_retrieval_metrics():
    m = retrieval_metrics([5, 6, 99, 7], [99, 4], k=3)
    assert m == {"hit": 1.0, "recall": 0.5, "mrr": 1 / 3}
    assert retrieval_metrics([5, 6, 99], [99], k=2) == {"hit": 0.0, "recall": 0.0, "mrr": 1 / 3}
    assert retrieval_metrics([5], [], k=3) == {}


def test_score_correct_answer():
    s = score_answer(Q["F001", "en"], "Up to EUR 35 000 000 or 7 % of turnover (Article 99).")
    assert s["answer_correct"] and s["key_fact_recall"] == 1.0 and s["citation_precision"] == 1.0 and s["citation_recall"] == 1.0
    assert s["hallucinated"] is None and not s["false_refusal"]


def test_score_partial_and_false_refusal():
    s = score_answer(Q["F001", "en"], "Up to 35 million euros, see Article 5.")
    assert s["key_fact_recall"] == 0.5 and not s["answer_correct"] and s["citation_precision"] == 0.0
    assert score_answer(Q["F001", "en"], "Up to 35 million euros", threshold=0.5)["answer_correct"]
    r = score_answer(Q["F001", "pl"], "[NO_ANSWER] brak w kontekście 35 000 000")
    assert r["false_refusal"] and r["key_fact_recall"] == 0.0 and not r["answer_correct"]


def test_trap_scoring():
    assert score_answer(Q["F004", "en"], "[NO_ANSWER] unrelated")["correct_refusal"]
    s = score_answer(Q["F004", "en"], "France won.")
    assert s["hallucinated"] and s["answer_correct"] is None


def test_trap_three_way_and_empty_answers():
    q = Q["F004", "en"]
    assert score_answer(q, "The World Cup is outside the scope; the AI Act does not regulate it.")["correct_refusal"]
    u = score_answer(q, "The context does not contain it, but France won.")
    assert u["trap_unclear"] and not u["hallucinated"] and not u["correct_refusal"]
    e = score_answer(q, "  ")
    assert e["invalid"] and e["hallucinated"] is None and e["correct_refusal"] is None
    e = score_answer(Q["F001", "en"], "")
    assert e["invalid"] and e["false_refusal"] is None and e["answer_correct"] is None


def test_partial_refusal_keeps_key_fact_recall():
    s = score_answer(Q["F001", "en"], "Up to EUR 35 000 000 or 7 %. [NO_ANSWER] The passages do not state the date.")
    assert s["partial_refusal"] and not s["refused"] and s["key_fact_recall"] == 1.0
    s = score_answer(Q["F001", "en"], "Up to 35 million; note that the limit is not fixed for all cases.")
    assert s["key_fact_recall"] == 0.5 and not s["wrong_language"]
    assert score_answer(Q["F001", "pl"], "Up to EUR 35 million and the Commission must act as the law says.")["wrong_language"]
