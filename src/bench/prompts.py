"""Fixed prompt templates (language-matched to the question). Bump PROMPT_VERSION on any change."""
from __future__ import annotations

PROMPT_VERSION = "v2"

# Identical in both modes, so the refusal instruction cannot favour RAG (RQ1).
_REFUSE = {
    "en": "If the Regulation does not address the question, or you cannot answer it reliably, reply with exactly [NO_ANSWER] followed by a short reason.",
    "pl": "Jeśli rozporządzenie nie reguluje tej kwestii lub nie potrafisz odpowiedzieć na pytanie w wiarygodny sposób, odpowiedz dokładnie [NO_ANSWER], a po tym podaj krótki powód.",
}

_SYSTEM = {
    "en": {
        "no_rag": (
            "You are an expert on Regulation (EU) 2024/1689 (the EU Artificial Intelligence Act). "
            "Answer from your own knowledge of the Regulation, concisely, in English. "
            "Cite the Articles you rely on as 'Article N' if you can. "
            + _REFUSE["en"]
        ),
        "rag": (
            "You are an expert on Regulation (EU) 2024/1689 (the EU Artificial Intelligence Act). "
            "Answer ONLY from the numbered context passages provided, concisely, in English. "
            "Cite the Articles you rely on as 'Article N'. "
            + _REFUSE["en"] + " Do not use outside knowledge."
        ),
    },
    "pl": {
        "no_rag": (
            "Jesteś ekspertem od rozporządzenia (UE) 2024/1689 (unijnego aktu w sprawie sztucznej inteligencji). "
            "Odpowiadaj zwięźle, po polsku, na podstawie własnej wiedzy o rozporządzeniu. "
            "Jeśli potrafisz, powołuj się na artykuły w formie 'art. N'. "
            + _REFUSE["pl"]
        ),
        "rag": (
            "Jesteś ekspertem od rozporządzenia (UE) 2024/1689 (unijnego aktu w sprawie sztucznej inteligencji). "
            "Odpowiadaj WYŁĄCZNIE na podstawie podanych ponumerowanych fragmentów kontekstu, zwięźle, po polsku. "
            "Powołuj się na artykuły, na których opierasz odpowiedź, w formie 'art. N'. "
            + _REFUSE["pl"] + " Nie korzystaj z wiedzy spoza kontekstu."
        ),
    },
}
_USER_NO_RAG = {"en": "Question: {question}", "pl": "Pytanie: {question}"}
_USER_RAG = {
    "en": "Context passages:\n\n{context}\n\nQuestion: {question}",
    "pl": "Fragmenty kontekstu:\n\n{context}\n\nPytanie: {question}",
}


def format_context(passages: list[dict], max_chars: int = 6000) -> str:
    """passages: dicts with article, title (optional), text. Each passage is capped at max_chars."""
    blocks = []
    for i, p in enumerate(passages, 1):
        head = f"[{i}] Article {p['article']}" + (f": {p['title']}" if p.get("title") else "")
        blocks.append(f"{head}\n{p['text'][:max_chars].strip()}")
    return "\n\n".join(blocks)


def build_messages(question: str, lang: str, passages: list[dict] | None = None, max_chars: int = 6000) -> list[dict]:
    mode = "no_rag" if passages is None else "rag"
    user = (
        _USER_NO_RAG[lang].format(question=question)
        if passages is None
        else _USER_RAG[lang].format(context=format_context(passages, max_chars), question=question)
    )
    return [{"role": "system", "content": _SYSTEM[lang][mode]}, {"role": "user", "content": user}]
