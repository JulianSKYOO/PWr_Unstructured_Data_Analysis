"""Two chunking strategies: fixed-size token windows (with overlap) and one chunk per Article (long articles
split by paragraph). Owner: Marysia.

* Lengths are counted with the tokenizer of the embedding model (XLM-R pieces for multilingual E5), not
  tiktoken: a chunk must fit the encoder's 512-token window, or its tail is silently truncated.
* Chunks are cut on character offsets of tokens, so no multi-byte Polish character is broken.
* fixed:   the included units are concatenated and cut into windows of `size_tokens` with `overlap_tokens`
           overlap, blind to structure (a window may span two articles).
* article: one chunk per Article / Annex. A unit longer than `max_tokens` is packed by paragraphs; a
           paragraph that is itself too long is packed by points ("(a)", "(1)", ...) and, last, by token
           windows. Every piece repeats the header "Article 5 - Prohibited AI practices".
Each chunk records the units (and paragraph numbers) it overlaps: the gold labels for recall@k.
"""
from __future__ import annotations

import re

import numpy as np


class Tokens:
    """Character spans of tokens: HuggingFace fast tokenizer, or whitespace as an offline fallback."""

    def __init__(self, name="whitespace"):
        self.name, self.tok = name, None
        if name != "whitespace":
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(name)

    def spans(self, text):
        if self.tok is None:
            return [m.span() for m in re.finditer(r"\S+", text)]
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        return [(s, e) for s, e in enc["offset_mapping"] if e > s]

    def count(self, text):
        return len(self.spans(text))


def windows(n, size, overlap):
    if n == 0:
        return []
    step = max(1, size - overlap)
    return [(s, min(s + size, n)) for s in range(0, max(n - overlap, 1), step)]


def header(u):
    return f"{u['label']} - {u['title']}" if u["title"] else u["label"]


def _chunk(chunk_set, lang, i, text, unit_ids, paras, n_tokens):
    return {"chunk_id": f"{chunk_set}:{lang}:{i:05d}", "chunk_set": chunk_set, "lang": lang, "text": text,
            "unit_ids": list(dict.fromkeys(unit_ids)), "paragraphs": paras, "n_tokens": n_tokens}


# --------------------------------------------------------------------------- article

def _pieces(u, tokens, budget, overlap):
    """(paragraph number, text, n_tokens) pieces of a unit, each <= budget tokens."""
    out = []
    for p in u["paragraphs"]:
        n = tokens.count(p["text"])
        if n <= budget:
            out.append((p["num"], p["text"], n))
            continue
        for line in p["text"].split("\n"):                    # points (a), (b), ... are on their own lines
            sp = tokens.spans(line)
            if len(sp) <= budget:
                out.append((p["num"], line, len(sp)))
                continue
            for a, b in windows(len(sp), budget, overlap):
                out.append((p["num"], line[sp[a][0]:sp[b - 1][1]], b - a))
    return out


def article_chunks(units, tokens, lang, max_tokens=480, overlap_tokens=64, header_line=True,
                   include=("article", "annex")):
    chunks = []
    for u in units:
        if u["kind"] not in include:
            continue
        head = header(u) if header_line else ""
        budget = max_tokens - (tokens.count(head) if head else 0)
        packs, cur, size = [], [], 0
        for piece in _pieces(u, tokens, budget, overlap_tokens):
            if cur and size + piece[2] > budget:
                packs.append(cur)
                cur, size = [], 0
            cur.append(piece)
            size += piece[2]
        if cur:
            packs.append(cur)
        for pack in packs:
            body = "\n".join(x[1] for x in pack)
            text = f"{head}\n{body}" if head else body
            chunks.append(_chunk("article", lang, len(chunks), text, [u["unit_id"]],
                                 [x[0] for x in pack if x[0] is not None], sum(x[2] for x in pack)))
    return chunks


# --------------------------------------------------------------------------- fixed

def flatten(units, include):
    """Plain text of the included units + character range of every unit and paragraph."""
    parts, unit_ranges, para_ranges, pos = [], [], [], 0
    for u in units:
        if u["kind"] not in include:
            continue
        start = pos
        for line in [u["label"], u["title"]] if u["title"] else [u["label"]]:
            parts.append(line + "\n")
            pos += len(line) + 1
        for p in u["paragraphs"]:
            para_ranges.append((pos, pos + len(p["text"]), u["unit_id"], p["num"]))
            parts.append(p["text"] + "\n")
            pos += len(p["text"]) + 1
        unit_ranges.append((start, pos, u["unit_id"]))
    return "".join(parts), unit_ranges, para_ranges


def fixed_chunks(units, tokens, lang, size_tokens=480, overlap_tokens=64, include=("article", "annex")):
    doc, unit_ranges, para_ranges = flatten(units, include)
    sp = tokens.spans(doc)
    chunks = []
    for a, b in windows(len(sp), size_tokens, overlap_tokens):
        s, e = sp[a][0], sp[b - 1][1]
        ov = sorted(((min(e, ue) - max(s, us), uid) for us, ue, uid in unit_ranges if us < e and ue > s),
                    reverse=True)                              # largest overlap first = primary unit
        paras = [f"{uid}.{n}" for ps, pe, uid, n in para_ranges if ps < e and pe > s and n is not None]
        chunks.append(_chunk("fixed", lang, len(chunks), doc[s:e], [u for _, u in ov], paras, b - a))
    return chunks


# --------------------------------------------------------------------------- driver

def make_chunks(units, tokens, lang, chunk_set, cfg):
    c, include = cfg["chunking"], tuple(cfg["chunking"]["include"])
    if chunk_set == "fixed":
        return fixed_chunks(units, tokens, lang, c["fixed"]["size_tokens"], c["fixed"]["overlap_tokens"], include)
    if chunk_set == "article":
        a = c["article"]
        return article_chunks(units, tokens, lang, a["max_tokens"], a["overlap_tokens"], a["header"], include)
    raise ValueError(f"unknown chunk set {chunk_set!r}")


def chunk_stats(chunks):
    n = np.array([c["n_tokens"] for c in chunks])
    return {"chunks": len(chunks), "mean tokens": round(float(n.mean()), 1), "max tokens": int(n.max()),
            "share spanning >1 unit": round(float(np.mean([len(c["unit_ids"]) > 1 for c in chunks])), 3)}
