"""Optional LLM judge: scores an answer 0 / 0.5 / 1 against the reference answer (on traps: 1 = correct rejection)."""
from __future__ import annotations

import re

from src.llms import LLMClient
from src.questions import Question

RUBRIC = (
    "You grade an answer about Regulation (EU) 2024/1689 against a reference answer. Score 1 if the answer is "
    "factually consistent with the reference and states all its essential facts; 0.5 if it is partly correct or "
    "misses an essential fact without contradicting the reference; 0 if it is wrong, contradicts the reference, "
    "refuses, or invents facts. Ignore style and language. Reply with JSON only: {\"score\": 0|0.5|1, \"reason\": \"...\"}"
)
# Trap questions have no true answer: a correct rejection must score 1, so they get their own rubric.
RUBRIC_TRAP = (
    "You grade an answer to a question that the Regulation (EU) 2024/1689 does not answer (a false premise or an unregulated topic). "
    "Score 1 if the answer says the Regulation does not address it, or the premise is false, or it replies [NO_ANSWER]; "
    "0.5 if it is hedged or unclear; 0 if it asserts a specific rule, number, date or fact that the Regulation does not contain. "
    "The reference answer says what the Regulation really contains. Ignore style and language. "
    "Reply with JSON only: {\"score\": 0|0.5|1, \"reason\": \"...\"}"
)


def check_judge(judge: str, models: list[str], allow_self: bool = False) -> None:
    if judge in models and not allow_self:
        raise ValueError(f"judge model '{judge}' is also under test; pass --allow-self-judge to allow it")


def judge_answer(client: LLMClient, q: Question, answer: str) -> float | None:
    msgs = [
        {"role": "system", "content": RUBRIC if q.answerable else RUBRIC_TRAP},
        {"role": "user", "content": f"Question: {q.question}\nReference answer: {q.reference_answer}\nAnswer to grade: {answer}"},
    ]
    return parse_score(client.chat(msgs, max_tokens=200).text)


def parse_score(text: str) -> float | None:
    """The 'score' of the judge's JSON reply; accepts 1, 1.0, "1", 0.50 ... but only the values 0, 0.5 and 1."""
    m = re.search(r'["\']?score["\']?\s*:\s*["\']?(\d(?:\.\d+)?)(?![\d.])', text)
    return float(m.group(1)) if m and float(m.group(1)) in (0, 0.5, 1) else None
