"""Load and validate data/eval/questions.jsonl (schema in README). Owner: Karol.

One record per question (the PL and EN versions share the record, the reference answer and the gold units):
    id            "Q001".."Q150" (in scope), "T001".."T050" (trap: no answer in the Regulation)
    type          "in_scope" | "trap"
    section       "A".."L" for in-scope questions, "T" for traps
    category      e.g. "Single-Article / Exact Scope"
    refs          source provisions as written, e.g. "Art. 5(1)(h), Annex II"
    gold_units    unit ids parsed from refs, e.g. ["art_5", "anx_II"] (used for recall@k)
    question_en, question_pl
    answer_en     reference answer (traps: why the premise is false; expected behaviour = refuse or correct)
    answerable    False for traps
The txt files (data/eval/*.txt) are generated from the JSONL with `write_txt`, so the two never diverge.
"""
from __future__ import annotations

import re

from .utils import read_jsonl

ROMAN = {"I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII"}
FIELDS = ["id", "type", "section", "category", "refs", "gold_units", "question_en", "question_pl",
          "answer_en", "answerable"]


def gold_units(refs):
    """'Art. 5(1)(h), Annex II' -> ['art_5', 'anx_II'] (order kept, no duplicates)."""
    units = [f"art_{n}" for n in re.findall(r"Art\.\s*(\d+)", refs or "")]
    units += [f"anx_{r}" for r in re.findall(r"Annex\s+([IVX]+)\b", refs or "")]
    return list(dict.fromkeys(units))


def load_questions(file):
    qs = read_jsonl(file)
    problems = validate(qs)
    if problems:
        raise ValueError(f"{file}: " + "; ".join(problems[:10]))
    return qs


def validate(questions, units=None):
    """Schema and consistency problems; with `units` (unit_id set) also unknown gold units."""
    out, seen = [], set()
    for q in questions:
        i = q.get("id", "?")
        if missing := [f for f in FIELDS if f not in q]:
            out.append(f"{i}: missing {missing}")
            continue
        if i in seen:
            out.append(f"{i}: duplicate id")
        seen.add(i)
        if not q["question_en"].strip() or not q["question_pl"].strip():
            out.append(f"{i}: empty question")
        if not q["answer_en"].strip():
            out.append(f"{i}: no reference answer")
        if q["answerable"] != (q["type"] == "in_scope"):
            out.append(f"{i}: answerable does not match type")
        if q["answerable"] and q["gold_units"] != gold_units(q["refs"]):
            out.append(f"{i}: gold_units do not match refs")
        if q["answerable"] and not q["gold_units"]:
            out.append(f"{i}: answerable but no gold units")
        if units is not None:
            out += [f"{i}: unknown unit {u}" for u in q["gold_units"] if u not in units]
    return out


def parse_txt(file):
    """Read the original txt format ([Q001] | category | refs / EN: ... / PL: ...)."""
    qs, cur, section = [], None, ""
    for line in open(file, encoding="utf-8"):
        line = line.rstrip("\n")
        if m := re.match(r"^--- SECTION ([A-Z]):", line):
            section = m.group(1)
        elif m := re.match(r"^\[([QT]\d{3})\]\s*\|\s*([^|]+?)\s*(?:\|\s*(.+))?$", line):
            trap = m.group(1).startswith("T")
            cur = {"id": m.group(1), "type": "trap" if trap else "in_scope", "section": "T" if trap else section,
                   "category": m.group(2).strip(), "refs": (m.group(3) or "").strip()}
            qs.append(cur)
        elif cur and line.startswith("EN: "):
            cur["question_en"] = line[4:].strip()
        elif cur and line.startswith("PL: "):
            cur["question_pl"] = line[4:].strip()
        elif cur and line.startswith("ANSWER: "):
            cur["answer_en"] = line[8:].strip()
    for q in qs:
        q["gold_units"] = gold_units(q["refs"]) if q["type"] == "in_scope" else []
        q["answerable"] = q["type"] == "in_scope"
        q.setdefault("answer_en", "")
    return qs


def write_txt(questions, file, with_answers):
    """Human-readable file in the original layout; with_answers adds an ANSWER line."""
    head = "=" * 80
    lines = [head, "EU AI ACT (REGULATION (EU) 2024/1689) - RAG EVALUATION "
             + ("ANSWER KEY (EN / PL)" if with_answers else "DATASET (EN / PL)"), head,
             "Generated from data/eval/questions.jsonl. Do not edit by hand.", head, "", "1: IN-SCOPE QUESTIONS", ""]
    section = None
    for q in questions:
        if q["type"] == "trap" and section != "T":
            lines += ["", head, "2: TRAP / UNANSWERABLE QUESTIONS (expected: refusal or correction of the premise)",
                      head, ""]
            section = "T"
        elif q["type"] == "in_scope" and q["section"] != section:
            section = q["section"]
            lines += [f"--- SECTION {section} ---", ""]
        tail = f" | {q['refs']}" if q["refs"] else ""
        lines += [f"[{q['id']}] | {q['category']}{tail}", f"EN: {q['question_en']}", f"PL: {q['question_pl']}"]
        if with_answers:
            lines.append(f"ANSWER: {q['answer_en']}")
        lines.append("")
    with open(file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
