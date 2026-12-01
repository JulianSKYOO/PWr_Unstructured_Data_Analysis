# Bilingual Question Answering over the EU AI Act (PL / EN RAG)

Project for *Analysis of Unstructured Data*: a retrieval-augmented question-answering system over Regulation (EU) 2024/1689 (the AI Act) [1] in Polish and English. A question in either language is answered from the text in either language (PL→EN, EN→PL, PL→PL, EN→EN).

Retrieval (recall@k) and answer quality are evaluated separately. Two chunking strategies (fixed-size tokens vs one chunk per Article) and several online and local LLMs are compared, with and without retrieval, including hallucinations on trap questions.

### Resources

* [EUR-Lex: Regulation (EU) 2024/1689, OJ L 12.7.2024](https://eur-lex.europa.eu/eli/reg/2024/1689/oj) [1], EN and PL PDFs (EUR-Lex re-use policy, Commission Decision 2011/833/EU)

* Encoder `intfloat/multilingual-e5-base` [2]; readers: any OpenAI-compatible API, or a HuggingFace model on a local GPU

python version = 3.11+

required libraries to install: `pyproject.toml` (with `uv`)

```bash
uv sync                                  # core: pymupdf, torch, transformers, scikit-learn, ...
uv sync --extra faiss --extra check      # FAISS + sentence-transformers (reference check in notebook 03)
uv sync --extra faiss --extra check --extra quant   # + 4-bit local models (CUDA only)
```

**Before you run**

* Put `OJ_L_202401689_EN_TXT.pdf` and `OJ_L_202401689_PL_TXT.pdf` into `data/raw/`.

* Online readers need an API key in the environment, e.g. `export OPENAI_API_KEY=...` or `GROQ_API_KEY=...`. Without a key and without a GPU, the pipeline runs retrieval only and saves the prompts.

* ! macOS: torch and faiss-cpu each ship an OpenMP runtime and crash when both run in one process (`OMP: Error #15`). Use `--set retrieval.vector_store=numpy` (identical results); FAISS is checked separately with `scripts/check_faiss.py`.

* All settings are in `configs/config.yaml`; any value can be overridden with `--set key=value`. Every step writes a `manifest.json` with the environment and the SHA-256 of its inputs and outputs. `seed: 42`.

**One command** (Steps 1–2 end to end):

```bash
uv run python -m aiact_rag.rag                     # parse -> chunk -> index -> recall@k on all questions -> answers
uv run python -m aiact_rag.rag --set llm.default=qwen_local --set run.limit=null --set "run.modes=[rag, no_rag]"
uv run python -m aiact_rag.rag -q "Jakie kary grożą za zakazane praktyki?" --doc-lang en
uv run python -m aiact_rag.rag --set retrieval.vector_store=numpy   # on macOS
uv run pytest -q                                   # offline tests, no PDF or model needed
```

# Experiments

Notebooks are in `notebooks/`, the helper package is `src/aiact_rag`, and results are in `results/`.

| Step | Owner | Notebook / module | Content |
|---|---|---|---|
| 1 | Marysia | `01_data_exploration.ipynb`, `data.py`, `chunking.py` | PDF extraction, structure, PL↔EN alignment, two chunk sets, EDA |
| 2a | Julian | `02_lexical_retrieval_baselines.ipynb`, `features.py` | TF-IDF and BM25 baselines |
| 2b | Julian | `03_multi_RAG.ipynb`, `retrieval.py`, `scripts/check_faiss.py`, `llms.py`, `rag.py` | multilingual dense retrieval, FAISS, prompt, swappable LLMs, one command |
| 3 | Karol | `data/eval/questions.jsonl`, `questions.py` | 150 questions + 50 traps, PL and EN, reference answers and sources |
| 4 | Michał | `04_evaluation_and_interpretability.ipynb`, `evaluate.py`, `interpret.py` | no-RAG vs RAG, scores, hallucinations, tokens (to do) |
| 5 | all | `05_final_report.ipynb` | final report (to do) |

## Step 1 Data Preparation and EDA

The act is read from the Official Journal PDFs and parsed into units with the same ids in both languages (`rct_12`, `art_5`, `anx_III`).

**Method**

1. Extraction (PyMuPDF): crop the page header and footer; drop text spans set in a smaller font than the body (footnotes and footnote markers, which are numbered "(1)" like recitals); undo end-of-line hyphenation.

2. Parsing: recitals, chapters, articles and annexes are accepted only in sequence, so a cross-reference at the start of a line ("Article 6") cannot open a false unit. Articles and annexes are split into numbered paragraphs; enumerated points stay on separate lines.

3. Alignment check: every unit must have the same number of paragraphs in EN and PL, with a PL/EN length ratio of 0.7–1.6.

4. Chunk sets (lengths in tokens of the encoder, cut on character offsets):

* **fixed**: 480-token windows with 64 overlap over the whole act, blind to structure

* **article**: one chunk per Article or Annex; units longer than 480 tokens are split by paragraph, then by point; header "Article 5 - Prohibited AI practices" on every piece

Annexes are included, because 26 of the 150 questions cite one; recitals are optional (`chunking.include`).

### Code
* [Step 1 Data exploration](notebooks/01_data_exploration.ipynb), [data.py](src/aiact_rag/data.py), [chunking.py](src/aiact_rag/chunking.py)

### Results
* v1 (before review): 180 recitals, 113 articles, 13 annexes in both languages; PL needs 1.91× more `cl100k_base` tokens than EN; 37 % (EN) and 64 % (PL) of articles exceed 512 cl100k tokens.

* ! Review: v1's counts were partly forced by a "keep the longest duplicate" step, its alignment check could not fail, annexes were not chunked, and the 512-token analysis used the LLM tokenizer instead of the encoder's. All ten issues and their fixes are listed at the top of the notebook.

* Re-run with the fixed parser: counts, alignment table, chunk statistics → `data/processed/`, [notebook](notebooks/01_data_exploration.ipynb) *(to fill)*

## Step 2 RAG Pipeline

**Method**

1. Encoder: `intfloat/multilingual-e5-base` [2] (XLM-R [3], 768 dimensions, 512 tokens), mean pooling, `query:` / `passage:` prefixes. One space for Polish and English.

2. Store: FAISS `IndexFlatIP` [4] on unit vectors (exact cosine search). On macOS torch and faiss-cpu cannot share
   a process (two OpenMP runtimes), so the notebooks use the numpy backend there; a torch-free check
   (`scripts/check_faiss.py`) confirms identical neighbours.

3. Baselines: TF-IDF and BM25 [5] (sparse-matrix implementation, checked against the formula).

4. Retriever: top-k (k = 5) per chunk set and document language; recall@k and MRR against the gold units of Step 3.

5. Prompt: answer only from numbered passages, in the language of the question, cite passages and articles, one fixed refusal sentence (makes refusals countable in Step 4). A no-RAG prompt with the same rules is the baseline.

6. Readers (`llm.models`): `gpt4o_mini`, `groq_llama` (OpenAI-compatible APIs), `qwen_local` (Qwen2.5-3B), `bielik_local` (Bielik-11B, Polish, 4-bit). Every call returns the text, the prompt and completion tokens, and the latency.

### Code
* [Step 2a Lexical baselines](notebooks/02_lexical_retrieval_baselines.ipynb), [Step 2b Dense retrieval and RAG](notebooks/03_multi_RAG.ipynb)

* [features.py](src/aiact_rag/features.py), [retrieval.py](src/aiact_rag/retrieval.py), [llms.py](src/aiact_rag/llms.py), [rag.py](src/aiact_rag/rag.py), [check_faiss.py](scripts/check_faiss.py)

### Results
recall@5 on the 150 answerable questions (traps excluded), k = 5:

| Pair | Dense (article) | Dense (fixed) | BM25 (article) | BM25 (fixed) | TF-IDF (article) |
|---|---|---|---|---|---|
| EN→EN | 0.925 | 0.860 | 0.927 | 0.908 | 0.918 |
| PL→PL | 0.903 | 0.823 | 0.855 | 0.819 | 0.829 |
| PL→EN | **0.868** | 0.805 | 0.398 | 0.384 | 0.365 |
| EN→PL | **0.831** | 0.749 | 0.362 | 0.392 | 0.370 |

* Full tables (recall@1/3/5/10, MRR, per category): [notebook 02](notebooks/02_lexical_retrieval_baselines.ipynb), [notebook 03](notebooks/03_multi_RAG.ipynb); csv files in `results/` (not versioned)

* **Cross-lingual retrieval needs the shared space**: dense retrieval gains +0.47 recall@5 over BM25 on PL→EN and EN→PL. Within one language BM25 is as good in English (0.927 vs 0.925) and slightly worse in Polish (0.855 vs 0.903; inflection).

* Dense, article chunks: the right article is usually ranked first or second (MRR 0.80–0.91); at k = 10 recall is ≥ 0.92 for all pairs. A cross-lingual gap of 0.06–0.07 recall@5 remains.

* **Article chunks beat fixed windows** by 0.06–0.08 recall@5 for dense retrieval (a window spanning two articles blurs one vector); for lexical retrieval the difference is ≤ 0.04. Largest gain on definitions inside the long Article 3 (BM25 0.75 vs 0.50, small group).

* Hardest categories (same-language pairs): annex, cross-reference and multi-article questions (recall@5 0.59–0.70); long-article questions are always found.

* Checks: BM25 sparse = formula (max diff 7e-15); pooling = sentence-transformers (max diff 1.1e-4); EN↔PL translation found as nearest article for 95.6 % (EN→PL) / 97.3 % (PL→EN) of 113 articles (cos 0.886 vs 0.813 for non-translations); FAISS IndexFlatIP = numpy (same neighbours 1.000, max |Δscore| 9.5e-7, checked in a torch-free process on macOS).

* Reader demo (Qwen2.5-3B, local MPS): it refuses too often (5 of 6, correctly only for the trap T005) and answered an English question in the passage language (Polish). RAG prompts are 1.8–3.0k tokens vs 115–164 without retrieval (10–20×). Retrieval finds the right article; the bottleneck is the reader, which Step 4 compares.

* ! 96 of 150 questions name their article ("under Article 13(3)"). This helps BM25 across languages (shared numbers) and possibly the article headers ("Article 5 - Prohibited AI practices"); ablation `chunking.article.header=false` open. A fair test also needs questions without article numbers.

## Step 3 Test Questions

`data/eval/questions.jsonl` is the single source; the two txt files are generated from it (`questions.write_txt`).

**Schema**: `id`, `type` (in_scope / trap), `section`, `category`, `refs`, `gold_units`, `question_en`, `question_pl`, `answer_en`, `answerable`

* 150 in-scope questions (single article, definitions, numbers, annexes, multi-article) and 50 traps (false premises, non-existent provisions, other laws, post-Act events)

* Traps: the reference answer says why the premise is false; the expected behaviour is a refusal or a correction.

### Review
* ! The answer file contained no answers (it was a copy of the question file). Reference answers were added for all 200 questions.

* 24 questions corrected (references or wording), e.g.:

| Question | Was | Now |
|---|---|---|
| Q001 | "six areas" in Art. 1(2) | seven, (a)–(g) |
| Q008 | Art. 3(14), 3(15) (safety component, instructions for use) | Art. 3(35), 3(36) |
| Q055 | Art. 34 | Art. 33 (subsidiaries and subcontracting) |
| Q083 | Art. 60(4)(j) | Art. 60(4)(f) |
| Q095 | Art. 74(8) | Art. 74(6) (financial institutions) |
| Q096 | Art. 75(1) | Art. 88(1) (Commission's exclusive powers) |
| Q115 | Art. 3(13), 3(68) | Art. 3(39), 5(1)(f), Annex III 1(c), 50(3) |
| Q144 | Art. 39 | Art. 44(3) (appeal procedure) |

The others: Q009, Q020, Q064, Q080, Q087, Q094, Q110, Q112, Q118, Q119, Q123, Q125, Q126, Q127, Q136, Q139. Q142: Art. 13 sets no language for the instructions; the reference answer says so.

* ! Reference answers are short summaries. Before scoring, check them against the parsed text of the cited units.

### Code
* [questions.py](src/aiact_rag/questions.py), [questions.jsonl](data/eval/questions.jsonl), [answer key (txt)](data/eval/eu_ai_act_rag_evaluation_answer_en_pl.txt)

## Step 4 No-RAG vs RAG (to do, Michał)

Inputs are ready: `RAGPipeline.answer(question, mode, chunk_set, doc_lang)` returns the answer, `refused`, tokens, latency and retrieved units; `llm.models` lists the readers; reference answers and trap flags are in `questions.jsonl`. Ablations are config values (`retrieval.top_k`, `chunking.*.size_tokens / max_tokens`, `chunking.article.header`, `chunking.include`, `retrieval.method`, `llm.default`).

Open points from Step 2: readers stronger than Qwen2.5-3B (over-refusal, answer language), token cost of RAG (10–20× longer prompts), header ablation, questions without article numbers.

## References

1. Regulation (EU) 2024/1689 of the European Parliament and of the Council of 13 June 2024 laying down harmonised rules on artificial intelligence (Artificial Intelligence Act). OJ L, 2024/1689, 12.7.2024.

2. Wang, L., Yang, N., Huang, X., Yang, L., Majumder, R., & Wei, F. (2024). Multilingual E5 text embeddings: A technical report. arXiv:2402.05672.

3. Conneau, A., et al. (2020). Unsupervised cross-lingual representation learning at scale. *ACL 2020*, 8440–8451.

4. Johnson, J., Douze, M., & Jégou, H. (2019). Billion-scale similarity search with GPUs. *IEEE Transactions on Big Data*, 7(3), 535–547.

5. Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in Information Retrieval*, 3(4), 333–389.

6. Lewis, P., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *NeurIPS 33*, 9459–9474.

7. Karpukhin, V., et al. (2020). Dense passage retrieval for open-domain question answering. *EMNLP 2020*, 6769–6781.

8. Liu, N. F., et al. (2024). Lost in the middle: How language models use long contexts. *TACL*, 12, 157–173.
