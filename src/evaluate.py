"""CLI for the LLM benchmark: python -m src.evaluate --preset quick --models qwen3-14b. Owner: Michal.

Thin wrapper; the logic lives in src/bench/runner.py. See docs/benchmark.md.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from src import llms
from src.bench import judge as judge_mod
from src.bench import runner
from src.bench.retrievers import known_retrievers
from src.llms import ROOT, DiskCache
from src.questions import QuestionError, check_questions, load_questions


def _csv(v: str) -> list[str]:
    return [x for x in v.replace(" ", ",").split(",") if x]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark LLMs on EU AI Act questions: no-RAG vs RAG, PL/EN")
    ap.add_argument("--preset", help="smoke | quick | full (default quick; full with --retrieval-only)")
    ap.add_argument("--models", type=_csv, help="comma-separated names from configs/llms.yaml ('fake' = built-in test model)")
    ap.add_argument("--questions", type=Path, help="question file (default: first existing of evaluation.yaml question_files)")
    ap.add_argument("--limit", type=int, help="use only the first N question ids")
    ap.add_argument("--qids", type=_csv, help="comma-separated question ids")
    ap.add_argument("--split", choices=["pilot", "dev", "test"])
    ap.add_argument("--retrievers", type=_csv, help="override the preset's retrievers, e.g. bm25,dense,hybrid")
    ap.add_argument("--chunk-sets", type=_csv, help="override the preset's chunk sets: fixed,article")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and a token estimate; make no LLM calls")
    ap.add_argument("--retrieval-only", action="store_true", help="only compute Hit@k / Recall@k / MRR (no LLM)")
    ap.add_argument("--judge", help="LLM judge model name (must not be under test unless --allow-self-judge)")
    ap.add_argument("--allow-self-judge", action="store_true")
    ap.add_argument("--mlflow", action="store_true", help="also log to MLflow (file store ./mlruns)")
    ap.add_argument("--reports-dir", type=Path, default=ROOT / "reports", help="results go to <dir>/results/runs/<run_id>")
    ap.add_argument("--run-id")
    ap.add_argument("--cache-dir", type=Path, default=llms.DEFAULT_CACHE)
    a = ap.parse_args(argv)

    cfg = runner.load_config()
    preset = a.preset or ("full" if a.retrieval_only else "quick")
    if preset not in cfg["presets"]:
        ap.error(f"unknown preset '{preset}' (known: {sorted(cfg['presets'])})")
    qpath = a.questions or next((ROOT / f for f in cfg["question_files"] if (ROOT / f).is_file()), None)
    try:
        if qpath is None:
            raise QuestionError(f"no question file found; tried {cfg['question_files']} (use --questions)")
        questions = runner.select_questions(load_questions(qpath), a.qids, a.limit or cfg["presets"][preset].get("limit"), a.split)
        for w in check_questions(questions):
            print(f"warning: {w}")
        registry, settings = llms.load_registry()
        models = runner.resolve_models(registry, a.models, cfg["presets"][preset].get("max_models"))
        if a.judge and a.judge not in registry:
            raise ValueError(f"unknown judge model '{a.judge}'")
        if a.judge:
            judge_mod.check_judge(a.judge, models, a.allow_self_judge)
        for name, given, known in (("chunk set", a.chunk_sets, cfg["retrieval"]["chunk_files"]), ("retriever", a.retrievers, known_retrievers(cfg["retrieval"]))):
            if bad := [x for x in given or [] if x not in known]:
                raise ValueError(f"unknown {name}(s) {bad}; known: {sorted(known)}")
        if a.retrieval_only and not any(q.answerable for q in questions):
            raise ValueError("no answerable questions selected (retrieval-only skips traps)")
    except (QuestionError, ValueError) as ex:
        print(f"error: {ex}")
        return 2
    if not questions:
        print("error: no questions selected")
        return 2
    run_id = a.run_id or f"{datetime.now():%Y%m%d-%H%M%S}-{'retrieval' if a.retrieval_only else preset}"
    if a.retrieval_only:
        runner.run_retrieval_only(cfg, preset, questions, a.retrievers, a.chunk_sets, a.reports_dir, run_id)
        return 0
    if not models:
        print("error: no enabled model in configs/llms.yaml; pass --models")
        return 2
    runner.run_benchmark(
        cfg, preset, questions, models, registry=registry, settings=settings, retrievers=a.retrievers, chunk_sets=a.chunk_sets,
        dry_run=a.dry_run, judge=a.judge, allow_self_judge=a.allow_self_judge, use_mlflow=a.mlflow, reports_dir=a.reports_dir,
        run_id=run_id, cache=DiskCache(a.cache_dir), questions_path=qpath,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
