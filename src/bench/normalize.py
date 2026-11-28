"""Text normalisation, key-fact matching, citation parsing and refusal detection."""
from __future__ import annotations

import re
import unicodedata

SENTINEL = "[NO_ANSWER]"

_THOUSANDS = re.compile(r"(?<![\w.,])(\d{1,3})((?:[ .,]\d{3})+)(?![\d])")
_PCT = re.compile(r"(\d)\s*(?:%|per\s?cent|procent\w*)")
_CURRENCY = re.compile(r"€|\b(?:eur|euros?)\b")
_MILLIONS = re.compile(r"(?<![\w.,])(\d+(?:[.,]\d+)?)\s?(?:m|mln|mn|million\w*|milion\w*)(?!\w)")
_THINK = re.compile(r"<think>.*?</think>|<think>.*\Z|\A.*?</think>", re.S)  # closed block, cut-off block, bare </think> prefix
_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_QUOTES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "“": '"', "”": '"', "„": '"'})
_MONTHS = {m: i for i, ms in enumerate(
    ["january jan stycznia", "february feb lutego", "march mar marca", "april apr kwietnia", "may maja", "june jun czerwca",
     "july jul lipca", "august aug sierpnia", "september sep sept września", "october oct października",
     "november nov listopada", "december dec grudnia"], 1) for m in ms.split()}
_MON = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DATE_DMY = re.compile(rf"(?<![\w.,])(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MON})\.?,?\s+(\d{{4}})(?!\d)")
_DATE_MDY = re.compile(rf"\b({_MON})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})(?!\d)")
_DATE_DOTTED = re.compile(r"(?<![\w.,])(\d{1,2})[./](\d{1,2})[./](\d{4})(?!\d)")
_EXPONENT = re.compile(r"(?<![\w.])(?:10\s*(?:\^|\*\*)\s*\{?|10 to the (?:power of )?|10?e\+?)(\d{1,3})\}?(?:th)?(?!\d)")


def strip_think(text: str) -> str:
    return _THINK.sub("", text).strip()


def _iso(y, m, d) -> str:
    return f"{int(y):04d}-{int(m):02d}-{int(d):02d}"


def normalize(text: str) -> str:
    """NFKC, lowercase, drop soft hyphens, unify quotes/NBSP/line breaks, thousands separators, '35 million'/'35m' -> 35000000,
    percentages, dates (-> ISO), 10^n forms, currency."""
    t = re.sub(r"10([⁰¹²³⁴⁵⁶⁷⁸⁹]+)", lambda m: "10^" + m.group(1).translate(_SUPERSCRIPT), text)  # before NFKC flattens them
    t = unicodedata.normalize("NFKC", t).replace("­", "").translate(_QUOTES).lower()
    t = re.sub(r"\s+", " ", t.replace(" ", " "))
    t = _DATE_DMY.sub(lambda m: _iso(m[3], _MONTHS[m[2]], m[1]), t)
    t = _DATE_MDY.sub(lambda m: _iso(m[3], _MONTHS[m[1]], m[2]), t)
    t = _DATE_DOTTED.sub(lambda m: _iso(m[3], m[2], m[1]), t)
    t = _THOUSANDS.sub(lambda m: m.group(1) + re.sub(r"[ .,]", "", m.group(2)), t)
    t = _MILLIONS.sub(lambda m: str(round(float(m.group(1).replace(",", ".")) * 1_000_000)), t)
    t = _EXPONENT.sub(r"10^\1", t)
    t = _PCT.sub(r"\1%", t).replace("whichever is greater", "whichever is higher")
    t = _CURRENCY.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


_POLARITY = {"yes", "no", "tak", "nie"}  # bare yes/no forms only count at the start of the answer ('no' must not match 'note')


def fact_found(forms: list[str], answer_norm: str, lang: str = "en") -> bool:
    """True if any surface form occurs in the normalised answer.

    Forms are matched on word boundaries on both sides (digit-initial forms must not follow '.'/',' - '0.7 %' is not '7 %';
    digit-ending forms must not run into '.5' or '/2012'). For lang='pl', words of 6+ letters match as stems (the last 3 letters
    are free, 4 kept) to absorb case endings. shortcut: no negation handling; use the judge for polarity-sensitive claims.
    """
    for form in forms:
        f = normalize(form)
        if not f:
            continue
        if f in _POLARITY:
            pat = r"^\W*" + f + r"(?!\w)"
        else:
            words = [re.escape(w[:max(4, len(w) - 3)]) + r"\w*" if lang == "pl" and w.isalpha() and len(w) >= 6 else re.escape(w)
                     for w in f.split(" ")]
            pat = (r"(?<![\w.,])" if f[0].isdigit() else r"(?<!\w)") + " ".join(words) + r"(?!\w)" + (r"(?![.,]\d|/\d)" if f[-1].isdigit() else "")
        if re.search(pat, answer_norm):
            return True
    return False


def key_fact_recall(key_facts: list[list[str]], answer: str, question: str = "", lang: str = "en") -> float | None:
    """Share of key facts found in the answer. A fact with any form already in the question is ignored (echoing the question
    proves nothing) and leaves the denominator, unless that would drop every fact."""
    if not key_facts:
        return None
    a, qn = normalize(answer), normalize(question)
    facts = [f for f in key_facts if not (qn and fact_found(f, qn, lang))] or key_facts
    return sum(fact_found(forms, a, lang) for forms in facts) / len(facts)


_LANG_WORDS = {
    "en": set("the of and is to in that for must shall be are with by as or an on from not".split()),
    "pl": set("i w z na do nie się oraz jest że przez dla lub od po są to jak ma być może".split()),
}


def answer_language(text: str) -> str | None:
    """Crude stop-word vote: 'en', 'pl' or None when the text is too short or ambiguous to tell."""
    words = re.findall(r"\w+", text.lower())
    en, pl = (sum(w in s for w in words) for s in _LANG_WORDS.values())
    return None if max(en, pl) < 3 or en == pl else ("en" if en > pl else "pl")


# --- citations -----------------------------------------------------------------------------
_NUM = r"\d{1,3}(?:\s*\(\w{1,3}\))*"
_SEP = r"(?:\s*(?:,|;|&|\band\b|\bor\b|\boraz\b|\bi\b|\blub\b)\s*|\s*[-–—]\s*|\s+(?:to|do)\s+)"
# A number after a separator is another Article only if no unit, '%', month or digit group follows ('Article 51, 2 weeks').
_UNIT = (r"(?:%|\d|h\b|hours?|hrs?|weeks?|days?|months?|years?|eur|euros?|million|mln|godzin\w*|dni\b|dzie\w*|tygod\w*|miesi\w*|lat\b|lata\b|"
         r"rok\w*|" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")")
_NUM_NEXT = _NUM + r"(?!\s*" + _UNIT + r")"
_CITE = re.compile(
    r"\b(?:articles?|artt?\.?|artyku(?:ł|l)(?:u|y|ów|ach|ami|em|om|e)?)\s*(" + _NUM + r"(?:" + _SEP + _NUM_NEXT + r")*)",
    re.I,
)
_RANGE = re.compile(r"^(?:[-–—]|to|do)$", re.I)


def cited_articles(text: str, max_article: int = 113) -> set[int]:
    """Article numbers cited as 'Article N', 'Art. N', 'Artykuł N', lists ('5 and 6') and ranges ('5-7')."""
    out: set[int] = set()
    t = unicodedata.normalize("NFKC", text).replace("­", "")
    for m in _CITE.finditer(t):
        parts = re.split(r"(" + _SEP + r")", re.sub(r"\(\w{1,3}\)", "", m.group(1)))
        nums, seps = parts[0::2], parts[1::2]
        ints = [int(re.sub(r"\D", "", n)) for n in nums if re.search(r"\d", n)]
        out.update(i for i in ints if 1 <= i <= max_article)
        for lo, hi, sep in zip(ints, ints[1:], seps):
            if _RANGE.match(sep.strip()) and lo < hi <= max_article and hi - lo <= 30:
                out.update(range(lo, hi + 1))
    return out


# --- refusal ---------------------------------------------------------------------------------
# Only the sentinel at the start counts as a refusal. Phrases are weaker evidence: they set a 'suspected' flag for review.
_REFUSAL_PHRASES = [
    "i don't know", "i do not know", "i cannot answer", "i can't answer", "cannot be answered",
    "does not contain", "do not contain", "no information", "not mentioned in the context",
    "not provided in the context", "unable to answer", "not specified in the provided",
    "nie wiem", "nie mogę odpowiedzieć", "nie można odpowiedzieć", "brak informacji",
    "nie zawiera", "nie zawierają", "nie ma informacji", "nie podano", "nie jest wymienion",
]
# Prose that says the Regulation does not address / regulate the point (a correct answer to a trap question).
_REJECTION_PHRASES = _REFUSAL_PHRASES + [
    "does not regulate", "do not regulate", "does not address", "does not answer", "does not provide", "does not prescribe",
    "does not define", "does not specify", "does not set", "does not lay down", "does not establish", "does not determine",
    "does not decide", "does not cover", "does not mention", "does not state", "not regulated", "not addressed", "not covered by",
    "no minimum", "no maximum", "no imprisonment", "no rules", "no provision", "sets no", "lays down no", "prescribes no",
    "provides no", "contains no", "defines no", "there is no",
    "nie reguluje", "nie przewiduje", "nie przewidują", "nie rozstrzyga", "nie określa", "nie ustanawia", "nie odpowiada na to",
    "nie wskazuje", "nie definiuje", "nie ustala", "nie wprowadza", "nie podaje", "nie dotyczy", "nie jest uregulowan",
    "brak przepisów", "nie ma przepisów",
]
_CONTRAST = r"\b(?:but|however|although|though|yet|jednak|ale|natomiast|lecz|choć|chociaż)\b"
_REJECTION_THEN_CONTRAST = re.compile("(?:" + "|".join(map(re.escape, _REJECTION_PHRASES)) + ")[^.;!?]*" + _CONTRAST)


def is_refusal(answer: str) -> bool:
    """The sentinel at the start of the answer (sentinel + reason). A sentinel later in the text is a partial refusal."""
    return answer.lstrip(" \t\r\n*_\"'`").lower().startswith(SENTINEL.lower())


def partial_refusal(answer: str) -> bool:
    return SENTINEL.lower() in answer.lower() and not is_refusal(answer)


def _head(answer: str) -> str:
    return normalize(answer)[:300]


def refusal_suspected(answer: str) -> bool:
    """No sentinel, but a refusal phrase in the first 300 characters: flagged for manual or judge review, not scored as a refusal."""
    return not is_refusal(answer) and any(p in _head(answer) for p in _REFUSAL_PHRASES)


# Sentences that state a limit or correct a false premise may quote its figures ('sets only an upper limit: ... 35 000 000 EUR').
_CORRECTIVE = re.compile(r"upper limit|ceiling|only amounts?|sets only|górn\w+ granic\w*|jedyn\w+ kwot\w*|ustala jedynie")
_REFNUM = re.compile(r"\b\d{4}/\d{3,4}\b|\b(?:ust|lit|pkt|paragraph|para|point)\.?\s*\d*")  # '2024/1689', 'ust. 3', 'paragraph 2'
_OBLIGATION = re.compile(r"\b(?:must|shall|is required to|are required to|is obliged|are obliged|has to|have to|musi|muszą|należy|jest obowiązan\w+|są obowiązan\w+)\b")
_ABBR = re.compile(r"\b(?:np|tj|tzw|art|ust|lit|pkt|nr|ok|poz|e\.g|i\.e|cf|no)\.")


def _sentences(text: str) -> list[str]:
    t = _ABBR.sub(lambda m: m.group(0).replace(".", "\0"), text.strip())
    return [s.replace("\0", ".") for s in re.split(r"(?<=[.!?])\s+(?=[A-ZĄĆĘŁŃÓŚŹŻ\[(])", t) if s.strip()]


def _numbers(text_norm: str) -> set[str]:
    """Digit groups outside Article references, e.g. {'35000000', '7'}."""
    return set(re.findall(r"\d+(?:[.,]\d+)?", _REFNUM.sub(" ", _CITE.sub(" ", text_norm))))


def _specific_claim(sentence_norm: str, allowed: set[str] | None = None) -> bool:
    """A number, amount, date or obligation outside Article references.

    A sentence that states a limit (see _CORRECTIVE) is exempt only if every figure in it also appears in the reference answer
    (`allowed`), so quoting the Act's real ceilings is fine but an invented ceiling is still a claim.
    """
    t = _REFNUM.sub(" ", _CITE.sub(" ", sentence_norm))
    if allowed is not None and _CORRECTIVE.search(sentence_norm) and _numbers(sentence_norm) <= allowed:
        return False
    return bool(re.search(r"\d", t) or _OBLIGATION.search(t))


def trap_label(answer: str, reference: str | None = None) -> str:
    """Heuristic 3-way label for a trap answer.

    'rejection': the sentinel first, or a rejection phrase in the FIRST sentence with no contrast ('but'/'jednak') after it and no
    specific claim anywhere (number, amount, date or obligation outside Article references; a sentence stating a limit may quote
    figures only if they also appear in `reference`, the question's reference answer).
    'hallucinated': no rejection phrase at all. 'unclear': everything else (a phrase only later, a contrast, or a claim next to the
    refusal): report it separately and resolve it with the judge or by hand. shortcut: spelled-out numbers ('two percent') are not
    seen as claims; upgrade to the judge for those.
    """
    if is_refusal(answer):
        return "rejection"
    n = normalize(answer)
    if not any(p in n for p in _REJECTION_PHRASES):
        return "hallucinated"
    sents = [normalize(s) for s in _sentences(answer)] or [n]
    allowed = _numbers(normalize(reference)) if reference else None
    if (not any(p in sents[0] for p in _REJECTION_PHRASES) or _REJECTION_THEN_CONTRAST.search(n)
            or any(_specific_claim(s, allowed) for s in sents)):
        return "unclear"
    return "rejection"
