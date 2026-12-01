"""Load the raw PL/EN PDFs, clean the text, parse structure (recitals, articles, annexes), align PL<->EN,
write data/interim and data/processed. Owner: Marysia.

Pipeline:  PDF --extract_lines--> data/interim/text_{lang}.txt --parse_lines--> data/processed/units_{lang}.jsonl

* extract_lines: crop page header/footer, drop spans in a smaller font than the body (footnotes and
  footnote markers; in the Official Journal they are numbered "(1)", "(2)" like recitals), drop
  running-head lines.
* parse_lines: one pass with a state machine. Recitals, articles and annexes are accepted only in
  sequence ((1),(2),... / Article 1, 2, ... / ANNEX I, II, ...), so a cross-reference that happens to
  start a line ("Article 6") can no longer open a false unit.
* Article and annex text is split into numbered paragraphs ("1.", "2.", ...). Paragraph counts must
  agree between EN and PL: `alignment_table` is the parsing check.

A unit: {unit_id: "art_5" | "anx_III" | "rct_12", kind, number, lang, chapter, title, label,
         paragraphs: [{num, label, text}], text}. unit_ids are the same in both languages.
"""
from __future__ import annotations

import re
from collections import Counter

import pandas as pd

from .utils import path, read_jsonl, write_jsonl, write_manifest

KW = {
    "en": dict(chapter="CHAPTER", section="SECTION", article="Article", annex="ANNEX",
               whereas=r"^Whereas:?$", enacting=r"HAVE ADOPTED THIS REGULATION",
               end=r"^(Done at Brussels|For the European Parliament)", art_label="Article {n}",
               para_label="Article {n}({p})", annex_label="Annex {n}", recital_label="Recital {n}"),
    "pl": dict(chapter="ROZDZIAŁ", section="SEKCJA", article="Artykuł", annex="ZAŁĄCZNIK",
               whereas=r"mając na uwadze, co następuje:?$", enacting=r"PRZYJMUJĄ NINIEJSZE ROZPORZĄDZENIE",
               end=r"^(Sporządzono w Brukseli|W imieniu Parlamentu Europejskiego)", art_label="Artykuł {n}",
               para_label="Art. {n} ust. {p}", annex_label="Załącznik {n}", recital_label="Motyw {n}"),
}
EXPECTED = {"recital": 180, "article": 113, "annex": 13}
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV"]
RUNNING_HEAD = re.compile(
    r"^(\d+/\d+|EN|PL|OJ L.*|Dz\.\s?U\. L.*|ELI: .*|L series|Seria L|Official Journal of the European Union|"
    r"Dziennik Urzędowy Unii Europejskiej|\d{4}/\d{3,4}|\d{1,2}\.\d{1,2}\.\d{4})$")
MARKER_ONLY = re.compile(r"^(\d+\.|\([a-z]{1,3}\)|\(\d+\)|[ivx]+\))$")      # "1." alone on a line
POINT = re.compile(r"^(\([a-z]{1,3}\)|\(\d+\)|[ivx]+\)|—|-)\s")


# --------------------------------------------------------------------------- PDF -> lines

def extract_lines(pdf_file, top=55, bottom=55, min_font_ratio=0.85):
    """Body text lines of an Official Journal PDF (needs PyMuPDF)."""
    import pymupdf                                    # `fitz` is the deprecated name

    doc = pymupdf.open(pdf_file)
    pages = []
    for page in doc:
        clip = pymupdf.Rect(0, top, page.rect.width, page.rect.height - bottom)
        pages.append(page.get_text("dict", clip=clip)["blocks"])
    sizes = Counter()                                 # body font = size carrying most characters
    for blocks in pages:
        for b in blocks:
            for line in b.get("lines", []):
                for s in line["spans"]:
                    sizes[round(s["size"], 1)] += len(s["text"].strip())
    body = sizes.most_common(1)[0][0]
    lines = []
    for blocks in pages:
        for b in blocks:
            for line in b.get("lines", []):
                text = "".join(s["text"] for s in line["spans"] if s["size"] >= min_font_ratio * body)
                text = text.replace(" ", " ").strip()
                if text and not RUNNING_HEAD.match(text):
                    lines.append(text)
    return lines


# --------------------------------------------------------------------------- lines -> units

def merge_markers(lines):
    """'1.' / '(a)' on its own line + next line -> one line."""
    out = []
    for line in lines:
        if out and MARKER_ONLY.match(out[-1]):
            out[-1] = f"{out[-1]} {line}"
        else:
            out.append(line)
    return out


def unwrap(lines):
    """Join PDF line wraps; keep enumerated points on their own lines; undo end-of-line hyphenation."""
    text = ""
    for line in lines:
        if not text:
            text = line
        elif POINT.match(line):
            text += "\n" + line
        elif text.endswith(("-", "­")) and line[:1].islower():
            text = text[:-1] + line
        else:
            text += " " + line
    return re.sub(r"[ \t]+", " ", text).strip()


def split_paragraphs(lines):
    """Numbered paragraphs '1. ...', '2. ...' (accepted only in sequence); text before '1.' = paragraph None."""
    paras, expected = [], 1
    for line in merge_markers(lines):
        m = re.match(r"^(\d+)\.\s+(.*)$", line)
        if m and int(m.group(1)) == expected:
            paras.append({"num": expected, "lines": [line]})
            expected += 1
        elif paras:
            paras[-1]["lines"].append(line)
        else:
            paras.append({"num": None, "lines": [line]})
    return [{"num": p["num"], "text": unwrap(p["lines"])} for p in paras]


def make_unit(kind, number, lang, chapter, title, body_lines):
    kw = KW[lang]
    uid = {"recital": f"rct_{number}", "article": f"art_{number}", "annex": f"anx_{number}"}[kind]
    label = {"recital": kw["recital_label"], "article": kw["art_label"], "annex": kw["annex_label"]}[kind]
    label = label.format(n=number)
    if kind == "recital":
        paras = [{"num": None, "text": unwrap(body_lines)}]
    else:
        paras = split_paragraphs(body_lines)
    for p in paras:
        p["label"] = kw["para_label"].format(n=number, p=p["num"]) if kind == "article" and p["num"] else label
    return {"unit_id": uid, "kind": kind, "number": str(number), "lang": lang, "chapter": chapter,
            "title": title, "label": label, "paragraphs": paras,
            "text": "\n".join(p["text"] for p in paras)}


def parse_lines(lines, lang):
    kw = KW[lang]
    re_chapter = re.compile(rf"^{kw['chapter']}\s+([IVXL]+)$")
    re_section = re.compile(rf"^{kw['section']}\s+(\d+|[A-Z])$")
    re_article = re.compile(rf"^{kw['article']}\s+(\d+)$")
    re_annex = re.compile(rf"^{kw['annex']}\s+([IVXL]+)$")
    re_recital = re.compile(r"^\((\d+)\)\s*(.*)$")

    units, state, cur = [], "preamble", None
    chapter, expect = "", {"recital": 1, "article": 1, "annex": 0}
    take_title = skip_next = False

    def close():
        if cur:
            units.append(make_unit(cur["kind"], cur["number"], lang, cur["chapter"], cur["title"], cur["lines"]))

    for line in lines:
        if skip_next:                                   # title line of a CHAPTER / SECTION heading
            skip_next = False
            if state == "body":
                chapter = f"{chapter}: {line}" if chapter and ":" not in chapter else chapter
            continue
        if take_title:
            cur["title"], take_title = line, False
            continue
        if state == "preamble":
            if re.search(kw["whereas"], line):
                state = "recitals"
            continue
        if state == "recitals":
            if re.search(kw["enacting"], line):
                close(); cur, state = None, "body"
                continue
            m = re_recital.match(line)
            if m and int(m.group(1)) == expect["recital"]:
                close(); expect["recital"] += 1
                cur = {"kind": "recital", "number": int(m.group(1)), "chapter": "", "title": "",
                       "lines": [m.group(2)] if m.group(2) else []}
            elif cur:
                cur["lines"].append(line)
            continue
        if re.search(kw["end"], line):                  # signatures after the last article
            close(); cur = None
            state = "after_body" if state == "body" else state
            continue
        m = re_annex.match(line)
        after_articles = state in ("after_body", "annexes") or expect["article"] > EXPECTED["article"]
        if m and after_articles and m.group(1) in ROMAN and ROMAN.index(m.group(1)) == expect["annex"]:
            close(); expect["annex"] += 1; state = "annexes"
            cur = {"kind": "annex", "number": m.group(1), "chapter": "ANNEXES", "title": "", "lines": []}
            take_title = True
            continue
        if state == "body":
            if m := re_chapter.match(line):
                chapter, skip_next = f"{kw['chapter']} {m.group(1)}", True
                continue
            if re_section.match(line):
                skip_next = True
                continue
            m = re_article.match(line)
            if m and int(m.group(1)) == expect["article"]:
                close(); expect["article"] += 1
                cur = {"kind": "article", "number": int(m.group(1)), "chapter": chapter, "title": "", "lines": []}
                take_title = True
                continue
        if cur:
            cur["lines"].append(line)
    close()
    return units


# --------------------------------------------------------------------------- checks

def unit_counts(units_by_lang):
    df = pd.DataFrame({lang: pd.Series([u["kind"] for u in us]).value_counts() for lang, us in units_by_lang.items()})
    df["expected"] = pd.Series(EXPECTED)
    return df.loc[["recital", "article", "annex"]]


def alignment_table(units_by_lang):
    """One row per unit id: lengths and paragraph counts in EN and PL. `ok` = same id set, same paragraphs."""
    en = {u["unit_id"]: u for u in units_by_lang["en"]}
    pl = {u["unit_id"]: u for u in units_by_lang["pl"]}
    rows = []
    for uid in list(dict.fromkeys([*en, *pl])):
        e, p = en.get(uid), pl.get(uid)
        rows.append({"unit_id": uid, "kind": (e or p)["kind"],
                     "chars_en": len(e["text"]) if e else 0, "chars_pl": len(p["text"]) if p else 0,
                     "paras_en": len(e["paragraphs"]) if e else 0, "paras_pl": len(p["paragraphs"]) if p else 0})
    df = pd.DataFrame(rows)
    df["char_ratio_pl_en"] = (df.chars_pl / df.chars_en.where(df.chars_en > 0)).round(2)
    df["ok"] = (df.paras_en == df.paras_pl) & df.char_ratio_pl_en.between(0.7, 1.6)
    return df


# --------------------------------------------------------------------------- driver

def build_corpus(cfg, rebuild=False):
    """units per language. Cached in data/processed; the PDF is read only if data/interim has no text."""
    out = {}
    for lang in cfg["data"]["languages"]:
        units_file = path(cfg, "processed") / f"units_{lang}.jsonl"
        text_file = path(cfg, "interim") / f"text_{lang}.txt"
        pdf_file = path(cfg, "raw") / cfg["data"]["pdf"][lang]
        if units_file.exists() and not rebuild:
            out[lang] = read_jsonl(units_file)
            continue
        if not text_file.exists() or (rebuild and pdf_file.exists()):
            m = cfg["data"]["margins_pt"]
            lines = extract_lines(pdf_file, m["top"], m["bottom"], cfg["data"]["min_font_ratio"])
            text_file.parent.mkdir(parents=True, exist_ok=True)
            text_file.write_text("\n".join(lines), encoding="utf-8")
        lines = text_file.read_text(encoding="utf-8").splitlines()
        out[lang] = parse_lines(lines, lang)
        write_jsonl(out[lang], units_file)
        write_manifest(units_file.parent, inputs=[pdf_file, text_file], outputs=[units_file],
                       extra={"step": "data", "lang": lang})
    return out
