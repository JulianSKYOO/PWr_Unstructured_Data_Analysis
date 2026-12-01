"""Prompt building and the RAG pipeline: question -> retrieve -> generate (with and without retrieval). Owner: Julian.

One command (all settings in configs/config.yaml, any of them overridable):

    python -m aiact_rag.rag                                   # build everything, evaluate retrieval, answer
    python -m aiact_rag.rag --set llm.default=qwen_local --set run.limit=null
    python -m aiact_rag.rag -q "Jakie praktyki w zakresie AI są zakazane?" --doc-lang en

Output: results/rag/run_<timestamp>/ with retrieval.csv (per question), retrieval_summary.csv,
answers.jsonl (one record per question x language x chunk set x document language x mode), manifest.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re

import pandas as pd

from .chunking import Tokens, chunk_stats, make_chunks
from .data import build_corpus
from .llms import make_llm
from .questions import load_questions
from .retrieval import Retriever, evaluate_retrieval, make_encoder, summary_table
from .utils import load_config, path, set_seed, write_jsonl, write_manifest

LANG = {"en": "English", "pl": "Polish"}

SYSTEM_RAG = (
    "You answer questions about Regulation (EU) 2024/1689 (the EU AI Act).\n"
    "1. Use ONLY the numbered passages. No outside knowledge.\n"
    "2. Answer in {lang}, even if the passages are in another language.\n"
    "3. Cite passage numbers like [1] or [2][3] after each statement and name the article or annex.\n"
    "4. If the passages do not contain the answer, or the question rests on a false premise, reply exactly: \"{refusal}\"\n"
    "5. At most 5 sentences.")
SYSTEM_NO_RAG = (
    "You answer questions about Regulation (EU) 2024/1689 (the EU AI Act).\n"
    "1. Answer in {lang}. Name the article or annex you rely on.\n"
    "2. If the Regulation does not answer the question, or it rests on a false premise, reply exactly: \"{refusal}\"\n"
    "3. At most 5 sentences.")


def detect_language(text):
    """pl if Polish diacritics or more Polish than English function words, else en."""
    low = text.lower()
    if re.search(r"[ąćęłńóśźż]", low):
        return "pl"
    words = re.findall(r"[a-z]+", low)
    pl = sum(w in {"czy", "jakie", "jaki", "jest", "nie", "się", "dla", "oraz", "lub", "przez", "kto", "ile", "w", "z", "czym", "jak", "jakie", "które", "co"} for w in words)
    en = sum(w in {"the", "what", "which", "is", "are", "does", "of", "for", "under", "must", "can", "and", "or", "in", "who", "how"} for w in words)
    return "pl" if pl > en else "en"


def format_context(hits, max_tokens):
    blocks, used = [], 0
    for i, h in enumerate(hits, 1):
        block = f"[{i}] {h['chunk']['text'].strip()}"
        n = len(block.split())
        if blocks and used + n > max_tokens:
            break
        blocks.append(block)
        used += n
    return "\n\n".join(blocks)


def build_messages(question, cfg, hits=None, answer_lang=None, doc_lang=None):
    lang = answer_lang or detect_language(question)
    refusal = cfg["prompt"]["refusal"][lang]
    if hits is None:
        return [{"role": "system", "content": SYSTEM_NO_RAG.format(lang=LANG[lang], refusal=refusal)},
                {"role": "user", "content": question.strip()}]
    context = format_context(hits, cfg["prompt"]["max_context_tokens"])
    return [{"role": "system", "content": SYSTEM_RAG.format(lang=LANG[lang], refusal=refusal)},
            {"role": "user", "content": f"Passages ({LANG[doc_lang]}):\n\n{context}\n\nQuestion: {question.strip()}"}]


def is_refusal(text, cfg):
    return text is not None and any(r.lower() in text.lower() for r in cfg["prompt"]["refusal"].values())


class RAGPipeline:
    def __init__(self, cfg, method=None, llm=None, encoder=None):
        self.cfg = cfg
        self.method = method or cfg["retrieval"]["method"]
        self._llm, self._encoder = llm, encoder
        self.units, self.chunks, self.retriever = {}, {}, None

    @property
    def llm(self):
        if self._llm is None:
            self._llm = make_llm(self.cfg)
        return self._llm

    def build(self):
        self.units = build_corpus(self.cfg)
        tokens = Tokens(self.cfg["chunking"]["tokenizer"])
        for cs in self.cfg["run"]["chunk_sets"]:
            for lang, units in self.units.items():
                self.chunks[cs, lang] = make_chunks(units, tokens, lang, cs, self.cfg)
                write_jsonl(self.chunks[cs, lang], path(self.cfg, "processed") / f"chunks_{cs}_{lang}.jsonl")
        if self.method == "dense" and self._encoder is None:
            self._encoder = make_encoder(self.cfg)
        self.retriever = Retriever(self.chunks, self.method, self.cfg, self._encoder)
        return pd.DataFrame({f"{cs}/{lang}": chunk_stats(c) for (cs, lang), c in self.chunks.items()}).T

    def retrieve(self, questions, chunk_set, doc_lang, k=None):
        return self.retriever.search(questions, chunk_set, doc_lang, k or self.cfg["retrieval"]["top_k"])

    def answer(self, question, mode="rag", chunk_set=None, doc_lang=None, k=None, hits=None, answer_lang=None):
        """mode 'rag': retrieve top-k chunks of `chunk_set` in `doc_lang`, then generate; 'no_rag': the LLM alone."""
        if mode == "rag" and hits is None:
            hits = self.retrieve([question], chunk_set, doc_lang, k)[0]
        msgs = build_messages(question, self.cfg, hits if mode == "rag" else None, answer_lang, doc_lang)
        out = self.llm.generate(msgs)
        return {"question": question, "q_lang": detect_language(question), "mode": mode,
                "chunk_set": chunk_set if mode == "rag" else None, "doc_lang": doc_lang if mode == "rag" else None,
                "retrieved": [{"rank": h["rank"], "score": round(h["score"], 4), "chunk_id": h["chunk"]["chunk_id"],
                               "unit_ids": h["chunk"]["unit_ids"]} for h in hits or []] if mode == "rag" else [],
                "answer": out["text"], "refused": is_refusal(out["text"], self.cfg), "llm": out["model"],
                "prompt_tokens": out["prompt_tokens"], "completion_tokens": out["completion_tokens"],
                "latency_s": out["latency_s"], "messages": msgs if out["text"] is None else None}


# --------------------------------------------------------------------------- command line

def run(cfg, verbose=True):
    """Build -> retrieval metrics on all questions -> answers for run.limit questions. Returns the output folder."""
    set_seed(cfg["seed"])
    r = cfg["run"]
    pipe = RAGPipeline(cfg)
    stats = pipe.build()
    questions = load_questions(path(cfg, "questions"))
    out = path(cfg, "results") / "rag" / f"run_{dt.datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)

    ks = tuple(cfg["retrieval"]["ks"])
    ret = evaluate_retrieval(pipe.retriever, questions, r["chunk_sets"], r["question_languages"], r["doc_languages"], ks)
    summ = summary_table(ret, ks)
    ret.to_csv(out / "retrieval.csv", index=False)
    summ.to_csv(out / "retrieval_summary.csv")
    stats.to_csv(out / "chunk_stats.csv")

    records = []
    for q in questions[: r["limit"]] if r["limit"] else questions:
        for ql in r["question_languages"]:
            text = q[f"question_{ql}"]
            if "no_rag" in r["modes"]:
                records.append({"id": q["id"], **pipe.answer(text, "no_rag", answer_lang=ql)})
            if "rag" in r["modes"]:
                for cs in r["chunk_sets"]:
                    for dl in r["doc_languages"]:
                        records.append({"id": q["id"], **pipe.answer(text, "rag", cs, dl, answer_lang=ql)})
    write_jsonl(records, out / "answers.jsonl")
    write_manifest(out, inputs=[path(cfg, "questions")], outputs=[out / "answers.jsonl", out / "retrieval.csv"],
                   extra={"step": "rag", "llm": pipe.llm.name, "method": pipe.method,
                          "config": {k: v for k, v in cfg.items() if k != "_root"}})
    if verbose:
        print(stats.to_string(), "\n")
        print(summ.to_string(), "\n")
        print(f"{len(records)} answers ({pipe.llm.name}) -> {out}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bilingual RAG over the EU AI Act")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("-q", "--question")
    ap.add_argument("--doc-lang", default="en", choices=["en", "pl"])
    ap.add_argument("--chunk-set", default="article", choices=["article", "fixed"])
    ap.add_argument("--mode", default="rag", choices=["rag", "no_rag"])
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    if not a.question:
        run(cfg)
        return 0
    pipe = RAGPipeline(cfg)
    pipe.build()
    rec = pipe.answer(a.question, a.mode, a.chunk_set, a.doc_lang)
    for h in rec["retrieved"]:
        print(f"  [{h['rank']}] {h['score']:.3f} {', '.join(h['unit_ids'])}")
    print("\n" + (rec["answer"] or "(llm 'none': no answer)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
