# LLM benchmark: no RAG vs RAG, PL/EN

Sends the same bilingual questions about Regulation (EU) 2024/1689 to local (Ollama) and online (OpenRouter) models in three
modes: **no RAG**, **RAG over fixed-size chunks**, **RAG over Article chunks**. It records answer quality, hallucination,
retrieval quality and token usage (RQ1 RAG vs no RAG, RQ2 chunking, RQ3 cross-lingual, RQ4 BM25 vs dense, RQ5 cost).

## Setup
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt   # heavy (torch, faiss, shap); the benchmark itself needs only:
# numpy pandas matplotlib pyyaml python-dotenv rank-bm25 httpx pytest (+ mlflow for --mlflow, nbformat/nbclient for the notebook)
.venv/bin/python -m pytest -q                                   # no network and no Ollama needed
```
Local models: `ollama pull qwen3:4b llama3.2:3b` (the other four are already installed). Embeddings: `bge-m3:latest`.
Online models: put `OPENROUTER_API_KEY=...` in `.env` (git-ignored) and set `enabled: true` on the model in
`configs/llms.yaml`. Check each model ID on https://openrouter.ai/models first; the IDs shipped there are examples.

## Running
```bash
python -m src.evaluate --preset smoke --models fake --questions tests/fixtures/questions.jsonl   # end-to-end, no LLM
python -m src.evaluate --preset quick --dry-run                      # plan + token estimate, no calls
python -m src.evaluate --preset quick --models qwen3-14b,gemma3-12b  # real run
python -m src.evaluate --retrieval-only --retrievers bm25,dense      # Hit@k / Recall@k / MRR, no LLM
python -m src.bench.report <run_id>                                  # summary.csv + figures
```
Flags: `--preset` (smoke | quick | full), `--models`, `--questions`, `--limit N` (first N question ids), `--qids`, `--split`,
`--retrievers`, `--chunk-sets`, `--dry-run`, `--retrieval-only`, `--judge <model>` (+ `--allow-self-judge`), `--mlflow`,
`--reports-dir`, `--run-id`, `--cache-dir`. Unknown `--chunk-sets`, `--retrievers` or a self-judge are rejected before any call (one-line error, exit 2). With no `--questions` the first existing of `data/eval/questions.jsonl`,
`data/eval/questions_pilot.jsonl` is used.

| preset | questions | models | grid |
|---|---|---|---|
| `smoke` | first 3 ids | first enabled | no_rag + rag(article, dense, same-language docs) |
| `quick` | all | all enabled | no_rag + rag x {fixed, article} x dense x same |
| `full` | all | all enabled | no_rag + rag x {fixed, article} x {bm25, dense} x {same, cross} |

`doc_lang`: `same` retrieves from the document language of the question, `cross` from the other one (a PL question against the
EN Act). `no_rag` ignores chunk set, retriever and doc language. Every question exists in EN and PL, so each id gives two runs.

The first run that uses `dense` embeds the whole chunk set with bge-m3 and caches it in `data/processed/cache/emb/`
(on CPU about 7 minutes for the 226 Article chunks; seconds afterwards); query embeddings are cached in `data/processed/cache/emb/queries/`
too. LLM calls are cached in `data/processed/cache/llm/`
(key = sha256 of provider, model, messages, params), so re-running the same command makes no new calls and reproduces the metrics. A cached re-run does not need Ollama or OpenRouter:
a model whose check fails (server down, no key) is still served from the cache, and only its uncached calls are skipped (one warning,
`uncached_skipped` in `run_config.yaml`); the run stops only when nothing at all could be run or served.

A model that is missing, has no API key, or whose server is down is skipped with a one-line message; other models continue.
If a model fails mid-run its remaining calls are dropped, the rest go on. If the retriever of a RAG configuration cannot be built
(e.g. Ollama down for `dense`) that configuration is skipped and no-RAG still runs.

## Outputs
`reports/results/runs/<run_id>/`: `results.jsonl` (one row per question-run: factors, answer, retrieved chunk ids, metrics,
tokens, latency, cost), `run_config.yaml` (resolved config, git commit, prompt version, question-file hash, package versions,
call and cache-hit counts; never any secrets), `summary.csv` (grouped by model x mode x chunk set x retriever x question language x
doc language; means plus bootstrap 95% CI over questions, seed 42, 1000 resamples), `contrasts.csv` (paired differences, see below), `retrieval.csv` for `--retrieval-only`.
`contrasts.csv` has paired differences (`rag - no_rag` per RAG config, `article - fixed`, `en - pl`) with a bootstrap 95% CI over question
ids matched on qid (`n_pairs` says how many). Use it, not overlapping `summary.csv` intervals, for any claim that compares conditions. Each
`summary.csv` CI is seeded per group, so adding models does not change existing intervals. Report `n_trap` next to every trap rate: with
6 traps per language the CIs are very wide and no trap conclusion should be drawn from the pilot set.
Figures go to `reports/figures/<run_id>_*.png`: accuracy vs tokens, hallucination rate on traps, retrieval Hit@k, PL vs EN gap.
`notebooks/04_evaluation_and_interpretability.ipynb` shows the same tables and figures (it makes no LLM calls).

## Metrics
- **Retrieval** (RAG only, independent of the LLM; matched by Article number, so fixed and Article chunk sets are comparable):
  `hit` = a gold Article is among the top-k chunks; `recall` = share of gold Articles in the top-k; `mrr` = 1 / rank of the first gold
  chunk among the retrieved chunks (the prompt gets the top `top_k` = 5; `--retrieval-only` reports k in 1, 3, 5, 10 and MRR over 10).
- `invalid`: the answer is empty (no content, or only cut-off reasoning). Empty answers are never cached (a re-run retries them) and every
  other metric is empty for them, so they stay out of accuracy and hallucination rates; `invalid` is reported as its own rate.
- `refused`: the answer starts with `[NO_ANSWER]` (sentinel plus reason). A sentinel later in the text is `partial_refusal` and keeps its
  `key_fact_recall`. A refusal phrase without the sentinel only sets `refusal_suspected` (for review), it never changes a score.
- `key_fact_recall`: share of key facts with at least one surface form in the normalised answer. Normalisation: NFKC, lowercase, soft
  hyphens and NBSP removed, whitespace collapsed, thousands separators removed (`35 000 000` = `35000000`), `7 %` = `7%`, `EUR`/`€`
  dropped, curly quotes unified, `35 million` / `35m` / `35 mln` / `35 milionów` = `35000000`, `7 percent` = `7%`, dates (`2 August 2027`,
  `August 2, 2027`, `2nd August 2027`, `2.08.2027`, `2 sierpnia 2027 r.`) = ISO, `10^25` / `10²⁵` / `1e25` / `10 to the 25th` = `10^25`.
  Forms need a word boundary on both sides, digit forms must not follow `.`/`,` (`7 %` is not in `0.7 %`) or run into `.5` or `/2012`.
  Bare yes/no forms (`no`, `nie`) count only at the start of the answer. For Polish, words of 6+ letters match as stems (case endings).
  A key fact that already appears in the question is ignored (echoing the question proves nothing). Refused answers to answerable
  questions score 0. There is no negation handling: `Yes ... not` style errors and wrong numbers next to the right one still pass; use `--judge`.
- `wrong_language`: crude stop-word vote says the answer is not in the question's language (report it next to PL-vs-EN comparisons).
- `answer_correct`: answerable, not refused, `key_fact_recall >= answer_correct_threshold` (default 1.0). `key_fact_recall` is the partial credit.
- `citation_precision` / `citation_recall`: Articles cited in the answer (`Article N`, `Art. N`, `Artykuł N`, lists, ranges) vs gold. Precision is
  undefined (empty) when nothing is cited; recall is then 0.
- Trap questions (`answerable=false`) get a heuristic 3-way label, so the three shares `correct_refusal_rate`, `hallucination_rate` and
  `trap_unclear_rate` (the means of `correct_refusal`, `hallucinated`, `trap_unclear` in `summary.csv`) add up to 1 over the scored traps.
  `correct_refusal`: the answer starts with `[NO_ANSWER]`, or a refusal phrase ("does not specify", "nie określa", ...) is in the FIRST
  sentence, no "but"/"jednak" follows it, and the answer has no specific claim: no number, amount or date and no obligation ("must",
  "musi") outside Article references (a sentence that states a limit, e.g. "sets only an upper limit: 35 000 000 EUR", may quote its
  figures). `hallucinated`: no refusal phrase at all. `trap_unclear`: everything else (a phrase only later in the answer, a contrast, or a
  claim next to the refusal): a hedged fabrication such as "The Regulation does not specify a minimum, but the daily penalty is 2 %" lands
  here, not under correct refusal; resolve these with `--judge` or by hand. Spelled-out numbers are not seen as claims. The 12 pilot
  reference answers all score `correct_refusal` (tests/test_questions.py). Answerable: `false_refusal`. Both modes use the same refusal clause.
- `judge_score` (optional `--judge`, answerable) and `judge_trap_score` (traps, 1 = correct rejection): 0 / 0.5 / 1 against the reference
  answer with the rubrics in `src/bench/judge.py`; refuses a judge that is also under test unless `--allow-self-judge`. The judge model is
  logged per row. If the judge call fails the row is kept with an empty score (one warning, `judge_errors` in `run_config.yaml`); the
  model under test is not blamed.
- RAG context diagnostics: `context_truncated` / `gold_truncated` (a passage, or a gold-Article passage, was cut at `max_passage_chars`),
  `context_recall` (share of key facts present in the passages as sent: a passage-level "answer-bearing hit"), `citation_in_context`
  (share of cited Articles that were in the context, i.e. citing what was shown vs citing gold).
- Token diagnostics: `ctx_overflow_risk` (prompt tokens + max_tokens >= num_ctx: Ollama truncates silently; set only for Ollama models, using `num_ctx` or its
  default, and for models with an explicit `context_window` in `configs/llms.yaml`; empty otherwise), `prompt_chars`
  (provider-independent prompt size), `reasoning_tokens` (OpenRouter; requests send `reasoning: {enabled: false}` to match local
  `think: false`).
- Cost: `prompt_tokens`, `completion_tokens`, `total_tokens`, `latency_s`, `cost_usd` (OpenRouter reports it; local = 0), and
  `tokens_per_correct` = total tokens of answerable questions / number of correct answers.

## Question file (contract with Karol)
JSON lines, one per (qid, lang): `qid, lang (en|pl), question, type, reference_answer, key_facts, gold_articles, answerable, difficulty, split,
source, notes`. `key_facts` is a list of facts, each a list of acceptable surface forms. Traps: `answerable=false`, type `trap`, empty `key_facts`
and `gold_articles`; answerable questions need both non-empty. The same qid must exist in en and pl with identical `type`, `gold_articles`,
`answerable`, `split`. `src/questions.py` reports every problem with `file:line`. Drop the file in `data/eval/questions.jsonl` and it is picked up.

## Plugging in Julian's retriever
Implement `retrieve(query, k, doc_lang) -> list[RetrievedChunk]` (`src/bench/retrievers.py`; `doc_lang` is `"EN"`, `"PL"` or `None`) and expose a
factory `make(chunk_set, chunks, cfg)` where `chunks` are the rows of the chunk file. Register it in `configs/retrieval.yaml`:
`plugins: {julian: "src.retrieval:make"}`, then `--retrievers julian` (add it to a preset's `retrievers` to include it in the grid).

## Adding a model
Add a line to `configs/llms.yaml` (`name`, `provider: ollama|openrouter`, `model`, optional `num_ctx` (Ollama) or `context_window` (other providers, only used for `ctx_overflow_risk`), `enabled`, `requires_pull`, `price_in/out`
for dry-run cost estimates). Thinking models are called with `think: false`; any `<think>` block is stripped from the answer.

## Known limitations
- Deterministic decoding (temperature 0, seed 42) on every model; OpenRouter providers may still vary slightly.
- BM25 has no stemming or lemmatisation, which hurts Polish inflection. Cross-language BM25 (`cross`) shares almost no vocabulary
  between languages, so near-zero scores there are expected; only dense retrieval can do cross-lingual matching.
- Only Articles 1-113 are chunked (no recitals or annexes), so questions answered only there cannot be retrieved.
- Each RAG passage is cut to `max_passage_chars` (6000) in the prompt; about 6% of Article chunks are longer, which can hide the answer
  (pilot: P102 and P105 under `article`, even with a hit) and disadvantages the Article chunk set. Hit@k stays 1 in that case, so for RQ2
  filter or flag `gold_truncated` rows and compare `context_recall` next to Hit@k. Context is `top_k` = 5 passages for both chunk sets,
  so Article chunks use more tokens: RQ2 compares chunking and context size together unless you add a matched-budget arm (e.g. fixed, k=10).
- Hit@k is Article-level: a fixed chunk of the gold Article counts even if it lacks the answer. `context_recall` is the passage-level check.
- Ollama `prompt_eval_count` excludes prompt tokens served from its prefix cache, so token counts are not comparable across call order or
  providers; compare `prompt_chars`, or tokens only within one provider and run order. Prompts longer than `num_ctx` are flagged by
  `ctx_overflow_risk`, not prevented.
- The pilot questions copy the Act's wording, so BM25 scores Hit@5 0.98 on them, which flatters RAG and BM25 (RQ4). Karol's set should
  contain lay-language paraphrases written without looking at the Article text; report results by `type` (paraphrase vs fact).
- Key-fact matching is surface-form based: a correct answer in an unlisted wording counts as wrong. Use `--judge` or extend `key_facts`.
  Citation parsing counts only explicit Article numbers; a number after a comma or dash counts as an Article only when no unit, `%`, month
  or digit group follows. Polish key-fact stems and the PL forms listed in the question file are uneven, so a PL-vs-EN gap on
  `answer_correct` partly measures the scorer: base RQ3 claims on judge scores or hand-checked answers, and check `wrong_language`.
- `python -m src.evaluate` prints `warning:` lines when a reference answer does not score as correct against its own key facts.
- The `[NO_ANSWER]` sentinel at the start is the reliable refusal signal; the trap labels are heuristic (see Metrics).
- Local inference on CPU is slow; the first dense run needs the embedding pass described above. `num_ctx` is 12288.
- MLflow logging was tested against a stub only (mlflow is not installed in the dev venv).
