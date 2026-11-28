"""Load and validate question files (schema: spec / docs/benchmark.md). Owner: Karol (loader written by Michal)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

TYPES = {"fact", "definition", "numeric", "multi_article", "scope", "cross_lingual", "trap", "paraphrase"}
DIFFICULTIES = {"easy", "medium", "hard"}
SPLITS = {"pilot", "dev", "test"}
LANGS = {"en", "pl"}
_CONSISTENT = ("type", "gold_articles", "answerable", "split")


class QuestionError(ValueError):
    """Raised with one line per problem, each prefixed with file:line."""


@dataclass(frozen=True)
class Question:
    qid: str
    lang: str
    question: str
    type: str
    reference_answer: str
    key_facts: list[list[str]]
    gold_articles: list[int]
    answerable: bool
    difficulty: str
    split: str
    source: str
    notes: str = ""


def _check(row: dict) -> list[str]:
    e = []
    for f in ("qid", "question", "reference_answer", "source"):
        if not isinstance(row.get(f), str) or not row[f].strip():
            e.append(f"'{f}' must be a non-empty string")
    for f, allowed in (("lang", LANGS), ("type", TYPES), ("difficulty", DIFFICULTIES), ("split", SPLITS)):
        if row.get(f) not in allowed:
            e.append(f"'{f}' must be one of {sorted(allowed)}, got {row.get(f)!r}")
    kf = row.get("key_facts")
    if not (isinstance(kf, list) and all(isinstance(x, list) and x and all(isinstance(s, str) and s for s in x) for x in kf)):
        e.append("'key_facts' must be a list of non-empty lists of strings")
    ga = row.get("gold_articles")
    if not (isinstance(ga, list) and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in ga)):
        e.append("'gold_articles' must be a list of positive integers")
    if not isinstance(row.get("answerable"), bool):
        e.append("'answerable' must be true or false")
    elif not e:
        if row["answerable"] == (row["type"] == "trap"):
            e.append("'answerable' must be false exactly when type is 'trap'")
        if row["answerable"] and not (kf and ga):
            e.append("answerable questions need non-empty 'key_facts' and 'gold_articles'")
        if not row["answerable"] and (kf or ga):
            e.append("trap questions need empty 'key_facts' and 'gold_articles'")
    return e


def load_questions(path: str | Path) -> list[Question]:
    path = Path(path)
    if not path.is_file():
        raise QuestionError(f"{path}: question file not found")
    errors: list[str] = []
    rows: list[tuple[int, dict]] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as ex:
            errors.append(f"{path}:{n}: invalid JSON ({ex.msg})")
            continue
        if not isinstance(row, dict):
            errors.append(f"{path}:{n}: expected a JSON object")
            continue
        errors += [f"{path}:{n}: {m}" for m in _check(row)]
        rows.append((n, row))
    seen: dict[tuple, int] = {}
    by_qid: dict[str, dict[str, dict]] = {}
    for n, row in rows:
        key = (row.get("qid"), row.get("lang"))
        if key in seen:
            errors.append(f"{path}:{n}: duplicate (qid, lang) {key}, first at line {seen[key]}")
        seen[key] = n
        by_qid.setdefault(str(row.get("qid")), {})[str(row.get("lang"))] = row
    for qid, langs in by_qid.items():
        if set(langs) != LANGS:
            errors.append(f"{path}: qid {qid} must exist in both 'en' and 'pl' (found {sorted(langs)})")
        else:
            for f in _CONSISTENT:
                if langs["en"].get(f) != langs["pl"].get(f):
                    errors.append(f"{path}: qid {qid} differs between en and pl in '{f}'")
    if errors:
        raise QuestionError("\n".join(errors))
    if not rows:
        raise QuestionError(f"{path}: no questions found")
    fields = Question.__dataclass_fields__
    return [Question(**{k: v for k, v in row.items() if k in fields}) for _, row in rows]


def check_questions(questions: list[Question]) -> list[str]:
    """Scorer sanity warnings (not errors): the reference answer must score as correct under the deterministic scorer, and key
    facts that already appear in the question are ignored when scoring. Fix the key_facts forms in the question file."""
    from src.bench.normalize import fact_found, key_fact_recall, normalize, trap_label

    out = []
    for q in questions:
        tag = f"{q.qid}/{q.lang}"
        if not q.answerable:
            if trap_label(q.reference_answer, q.reference_answer) != "rejection":
                out.append(f"{tag}: trap reference_answer is not recognised as a rejection by the scorer")
            continue
        r = key_fact_recall(q.key_facts, q.reference_answer, "", q.lang)
        if r != 1.0:
            out.append(f"{tag}: reference_answer matches only {r:.2f} of its key_facts (add the reference wording as a form)")
        qn = normalize(q.question)
        out += [f"{tag}: key fact {i} appears in the question and is ignored when scoring" for i, f in enumerate(q.key_facts) if fact_found(f, qn, q.lang)]
    return out
