"""Run all experiment combinations, score answers, hallucination checks, token and latency accounting, MLflow logging. Owner: Michal.

TODO (Step 4). Inputs already provided by Steps 1-3:
  * rag.RAGPipeline(cfg).answer(question, mode="rag"|"no_rag", chunk_set, doc_lang) -> record with
    answer, refused, prompt_tokens, completion_tokens, latency_s, retrieved unit ids
  * llms.make_llm(cfg, name) for every model in configs/config.yaml -> llm.models
  * questions.load_questions(...) -> answer_en (reference), gold_units, answerable (False = trap)
"""
