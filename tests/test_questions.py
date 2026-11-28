import json

import pytest

from src.bench.metrics import score_answer
from src.llms import ROOT
from src.questions import QuestionError, check_questions, load_questions
from tests.conftest import FIX


def _rows():
    return [json.loads(l) for l in (FIX / "questions.jsonl").read_text(encoding="utf-8").splitlines()]


def _write(tmp_path, rows):
    p = tmp_path / "q.jsonl"
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return p


def test_fixture_loads():
    qs = load_questions(FIX / "questions.jsonl")
    assert len(qs) == 8 and {q.lang for q in qs} == {"en", "pl"}
    assert [q for q in qs if q.type == "trap"][0].answerable is False


def test_bad_rows_report_line_numbers(tmp_path):
    rows = _rows()
    rows[0]["difficulty"] = "impossible"
    rows[1]["gold_articles"] = [5]  # pl differs from en
    rows[6]["answerable"] = True  # trap marked answerable
    with pytest.raises(QuestionError) as ex:
        load_questions(_write(tmp_path, rows))
    msg = str(ex.value)
    assert "q.jsonl:1: 'difficulty'" in msg and "differs between en and pl in 'gold_articles'" in msg
    assert "q.jsonl:7: 'answerable' must be false exactly when type is 'trap'" in msg


def test_missing_language_duplicate_and_bad_json(tmp_path):
    rows = _rows()
    with pytest.raises(QuestionError, match="must exist in both"):
        load_questions(_write(tmp_path, rows[:-1]))
    with pytest.raises(QuestionError, match="duplicate"):
        load_questions(_write(tmp_path, rows + [rows[0]]))
    p = tmp_path / "bad.jsonl"
    p.write_text("{not json\n")
    with pytest.raises(QuestionError, match="invalid JSON"):
        load_questions(p)
    with pytest.raises(QuestionError, match="not found"):
        load_questions(tmp_path / "nope.jsonl")


PILOT = ROOT / "data" / "eval" / "questions_pilot.jsonl"


@pytest.mark.skipif(not PILOT.is_file(), reason="no pilot question file")
@pytest.mark.parametrize("q", load_questions(PILOT) if PILOT.is_file() else [], ids=lambda q: f"{q.qid}-{q.lang}")
def test_pilot_reference_answers_score_as_correct(q):
    """The ideal answer must be scored as correct: key_fact_recall 1.0 for claims, a correct rejection for traps."""
    s = score_answer(q, q.reference_answer)
    assert (s["answer_correct"] if q.answerable else s["correct_refusal"]) is True


def test_check_questions_warns_on_bad_reference_and_echo(tmp_path):
    rows = _rows()
    rows[0]["key_facts"] = [["something else"]]  # F001/en: reference does not contain it
    rows[4]["key_facts"] = [["AI literacy provision"]]  # F003/en: echoed in the question
    qs = load_questions(_write(tmp_path, rows))
    w = check_questions(qs)
    assert any(x.startswith("F001/en") and "reference_answer" in x for x in w)
    assert any(x.startswith("F003/en") and "appears in the question" in x for x in w)
    assert not any(x.startswith("F004/en") for x in w)
