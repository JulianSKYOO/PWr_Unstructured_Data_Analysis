"""Benchmark runner: plans the experiment grid, retrieves, calls the models, scores, writes results."""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import itertools
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import yaml

from src import llms
from src.bench import judge as judge_mod
from src.bench import report
from src.bench.metrics import retrieval_metrics, score_answer
from src.bench.normalize import key_fact_recall
from src.bench.prompts import PROMPT_VERSION, build_messages
from src.bench.retrievers import load_chunks, make_retriever
from src.llms import ROOT, DiskCache, LLMError
from src.questions import Question, load_questions

PACKAGES = ["numpy", "pandas", "matplotlib", "pyyaml", "httpx", "rank-bm25", "python-dotenv", "mlflow"]
FACTOR_NONE = "-"


@dataclass(frozen=True)
class Task:
    model: str
    mode: str  # no_rag | rag
    chunk_set: str
    retriever: str
    qlang: str
    doc_lang: str  # same | cross | "-"
    qid: str


def load_config(root: Path = ROOT) -> dict:
    cfg = yaml.safe_load((root / "configs" / "evaluation.yaml").read_text(encoding="utf-8"))
    cfg["retrieval"] = yaml.safe_load((root / "configs" / "retrieval.yaml").read_text(encoding="utf-8"))
    return cfg


def doc_language(qlang: str, doc_lang: str) -> str:
    """Index language (EN/PL) for a question language and a 'same'/'cross' setting."""
    return (qlang if doc_lang == "same" else {"en": "pl", "pl": "en"}[qlang]).upper()


def build_plan(cfg: dict, preset: str, models: list[str], questions: list[Question],
               retrievers: list[str] | None = None, chunk_sets: list[str] | None = None) -> list[Task]:
    p = cfg["presets"][preset]
    modes = p["modes"]
    rts, css = retrievers or p["retrievers"], chunk_sets or p["chunk_sets"]
    tasks = []
    for model in models:
        for q in questions:
            if "no_rag" in modes:
                tasks.append(Task(model, "no_rag", FACTOR_NONE, FACTOR_NONE, q.lang, FACTOR_NONE, q.qid))
            if "rag" in modes:
                for cs, rt, dl in itertools.product(css, rts, p["doc_langs"]):
                    tasks.append(Task(model, "rag", cs, rt, q.lang, dl, q.qid))
    return tasks


def select_questions(qs: list[Question], qids: list[str] | None, limit: int | None, split: str | None) -> list[Question]:
    if qids:
        missing = set(qids) - {q.qid for q in qs}
        if missing:
            raise ValueError(f"unknown qid(s): {sorted(missing)}")
        qs = [q for q in qs if q.qid in qids]
    if split:
        qs = [q for q in qs if q.split == split]
    keep = list(dict.fromkeys(q.qid for q in qs))[:limit]
    return [q for q in qs if q.qid in keep]


def resolve_models(registry: dict, names: list[str] | None, max_models: int | None) -> list[str]:
    if names:
        bad = [n for n in names if n not in registry]
        if bad:
            raise ValueError(f"unknown model(s) {bad}; known: {sorted(registry)}")
        return names
    enabled = [n for n, s in registry.items() if s.enabled and s.provider != "fake"]
    return enabled[:max_models]


def estimate(tasks: list[Task], qmap: dict, cfg: dict, registry: dict) -> dict:
    """Rough prompt/completion token and cost estimate (chars/4); no retrieval or LLM call is made."""
    r = cfg["retrieval"]
    cap = cfg["max_passage_chars"]
    avg = {}
    for cs, f in r["chunk_files"].items():
        try:
            rows = load_chunks(f)
            avg[cs] = sum(min(len(x["text"]), cap) for x in rows) / len(rows)
        except FileNotFoundError:
            avg[cs] = cap / 2
    comp = cfg["dry_run"]["est_completion_tokens"]
    per_model: dict[str, dict] = {}
    for t in tasks:
        q = qmap[(t.qid, t.qlang)]
        chars = sum(len(m["content"]) for m in build_messages(q.question, q.lang, [] if t.mode == "rag" else None))
        if t.mode == "rag":
            chars += r["top_k"] * (avg[t.chunk_set] + 20)
        d = per_model.setdefault(t.model, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
        d["calls"] += 1
        d["prompt_tokens"] += int(chars / 4)
        d["completion_tokens"] += comp
    for m, d in per_model.items():
        s = registry[m]
        d["cost_usd"] = (d["prompt_tokens"] * s.price_in + d["completion_tokens"] * s.price_out) / 1e6 if s.price_in is not None and s.price_out is not None else None
    return per_model


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def _versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            pass
    return out


def _write_config(run_dir: Path, info: dict) -> None:
    (run_dir / "run_config.yaml").write_text(yaml.safe_dump(info, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _retrievals(cfg: dict):
    """Memoised retriever construction and queries. Build failures are remembered so each is reported once."""
    built: dict = {}
    results: dict = {}

    def get(cs: str, rt: str):
        if (cs, rt) not in built:
            try:
                built[(cs, rt)] = make_retriever(rt, cs, cfg["retrieval"])
            except (LLMError, FileNotFoundError, ValueError, ImportError) as ex:
                built[(cs, rt)] = ex
        if isinstance(built[(cs, rt)], Exception):
            raise built[(cs, rt)]
        return built[(cs, rt)]

    def retrieve(cs, rt, q: Question, dl: str, k: int):
        key = (cs, rt, q.qid, q.lang, dl)
        if key not in results:
            results[key] = get(cs, rt).retrieve(q.question, k, doc_language(q.lang, dl))
        return results[key]

    return retrieve, built


def run_retrieval_only(cfg, preset, questions, retrievers, chunk_sets, reports_dir, run_id, out=print) -> Path:
    import pandas as pd

    p = cfg["presets"][preset]
    ks = cfg["retrieval"]["ks"]
    qs = [q for q in questions if q.answerable]
    retrieve, _ = _retrievals(cfg)
    run_dir = reports_dir / "results" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], []
    for cs, rt, dl in itertools.product(chunk_sets or p["chunk_sets"], retrievers or p["retrievers"], p["doc_langs"]):
        for lang in ("en", "pl"):
            sel = [q for q in qs if q.lang == lang]
            if not sel:
                continue
            try:
                got = [(q, retrieve(cs, rt, q, dl, max(ks))) for q in sel]
            except (LLMError, FileNotFoundError, ValueError, ImportError) as ex:
                if (cs, rt) not in skipped:
                    skipped.append((cs, rt))
                    out(f"SKIP retrieval {cs}/{rt}: {ex}")
                continue
            row = {"chunk_set": cs, "retriever": rt, "qlang": lang, "doc_lang": dl, "n": len(sel)}
            for k in ks:
                ms = [retrieval_metrics([c.article for c in r], q.gold_articles, k) for q, r in got]
                row.update({f"hit@{k}": sum(m["hit"] for m in ms) / len(ms), f"recall@{k}": sum(m["recall"] for m in ms) / len(ms)})
            row["mrr"] = sum(retrieval_metrics([c.article for c in r], q.gold_articles, 1)["mrr"] for q, r in got) / len(got)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "retrieval.csv", index=False)
    _write_config(run_dir, {"run_id": run_id, "kind": "retrieval_only", "git_commit": _git("rev-parse", "HEAD"),
                            "preset": preset, "retrieval": cfg["retrieval"], "n_questions": len({q.qid for q in qs}),
                            "skipped": [list(s) for s in skipped], "package_versions": _versions()})
    out(df.round(3).to_string(index=False) if len(df) else "no retrieval configuration could run")
    out(f"wrote {run_dir / 'retrieval.csv'}")
    return run_dir


def run_benchmark(cfg: dict, preset: str, questions: list[Question], model_names: list[str], *, registry: dict, settings: dict,
                  retrievers=None, chunk_sets=None, dry_run=False, judge: str | None = None, allow_self_judge=False,
                  use_mlflow=False, reports_dir: Path, run_id: str, cache: DiskCache | None, questions_path="", out=print) -> Path | None:
    qmap = {(q.qid, q.lang): q for q in questions}
    tasks = build_plan(cfg, preset, model_names, questions, retrievers, chunk_sets)
    if dry_run:
        est = estimate(tasks, qmap, cfg, registry)
        out(f"DRY RUN preset={preset}: {len(tasks)} planned calls, {len({q.qid for q in questions})} questions x 2 languages, no LLM calls made")
        for m, d in est.items():
            cost = f", est. cost ${d['cost_usd']:.4f}" if d["cost_usd"] is not None else ""
            out(f"  {m}{' (not pulled yet)' if registry[m].requires_pull else ''}: {d['calls']} calls, ~{d['prompt_tokens']} prompt + ~{d['completion_tokens']} completion tokens{cost}")
        out(f"  total: ~{sum(d['prompt_tokens'] for d in est.values())} prompt + ~{sum(d['completion_tokens'] for d in est.values())} completion tokens (chars/4 estimate)")
        return None
    if judge:
        judge_mod.check_judge(judge, model_names, allow_self_judge)
    clients, skipped_models = {}, {}
    for name in dict.fromkeys(model_names + ([judge] if judge else [])):
        c = llms.build_client(registry[name], cache, settings)
        try:
            c.check()
            clients[name] = c
        except LLMError as ex:  # keep the client: calls already in the cache are still served, a miss is skipped
            c.unavailable, clients[name], skipped_models[name] = ex, c, str(ex)
            out(f"SKIP model {ex} (only cached answers are used)")
    tasks = [t for t in tasks if t.model in clients]
    if not tasks:
        raise SystemExit("no model available to run")
    run_dir = reports_dir / "results" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    info = {
        "run_id": run_id, "started_at": datetime.now().isoformat(timespec="seconds"), "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")), "prompt_version": PROMPT_VERSION, "preset": preset,
        "questions_file": str(questions_path), "questions_sha256": hashlib.sha256(Path(questions_path).read_bytes()).hexdigest() if questions_path else "",
        "n_questions": len({q.qid for q in questions}), "models": {n: asdict(registry[n]) for n in clients}, "skipped_models": skipped_models,
        "judge": judge, "generation": cfg["generation"], "answer_correct_threshold": cfg["answer_correct_threshold"],
        "max_passage_chars": cfg["max_passage_chars"], "retrieval": cfg["retrieval"], "grid": cfg["presets"][preset],
        "retriever_override": retrievers, "chunk_set_override": chunk_sets, "package_versions": _versions(),
    }
    _write_config(run_dir, info)
    retrieve, _ = _retrievals(cfg)
    k, ks, bad_cfg, dead = cfg["retrieval"]["top_k"], cfg["retrieval"]["ks"], set(), set()
    n_calls = n_cached = judge_errors = 0
    uncached: dict[str, int] = {}
    with open(run_dir / "results.jsonl", "w", encoding="utf-8") as fh:
        for i, t in enumerate(tasks, 1):
            if t.model in dead or (t.chunk_set, t.retriever) in bad_cfg:
                continue
            q = qmap[(t.qid, t.qlang)]
            retrieved, passages = [], None
            if t.mode == "rag":
                try:
                    retrieved = retrieve(t.chunk_set, t.retriever, q, t.doc_lang, max(ks + [k]))
                except (LLMError, FileNotFoundError, ValueError, ImportError) as ex:
                    bad_cfg.add((t.chunk_set, t.retriever))
                    out(f"SKIP rag {t.chunk_set}/{t.retriever}: {ex}")
                    continue
                passages = [{"article": c.article, "title": c.title, "text": c.text} for c in retrieved[:k]]
            msgs = build_messages(q.question, q.lang, passages, cfg["max_passage_chars"])
            try:
                r = clients[t.model].chat(msgs, **cfg["generation"])
            except LLMError as ex:
                if clients[t.model].unavailable:  # not cached and the model cannot be called
                    uncached[t.model] = uncached.get(t.model, 0) + 1
                    continue
                dead.add(t.model)
                out(f"ERROR {ex}; skipping the remaining calls of this model")
                continue
            js = None
            if judge and r.text:  # a judge failure must not blame or stop the model under test
                try:
                    js = judge_mod.judge_answer(clients[judge], q, r.text)
                except LLMError as ex:
                    judge_errors += 1
                    if judge_errors == 1:
                        out(f"WARNING judge {judge} failed ({ex}); judge_score stays empty for the affected rows")
            n_calls, n_cached = n_calls + 1, n_cached + r.cached
            cap, scored = cfg["max_passage_chars"], score_answer(q, r.text, cfg["answer_correct_threshold"])
            ctx = {}
            if t.mode == "rag":  # what the LLM actually saw: passages are cut at max_passage_chars
                sent = retrieved[:k]
                dq = qmap.get((q.qid, doc_language(q.lang, t.doc_lang).lower()), q)  # key facts in the language of the documents
                cited, arts = set(scored["cited_articles"]), {c.article for c in sent}
                ctx = {
                    "context_truncated": any(len(c.text) > cap for c in sent),
                    "gold_truncated": any(len(c.text) > cap for c in sent if c.article in q.gold_articles) if q.answerable else None,
                    "context_recall": key_fact_recall(dq.key_facts, "\n".join(c.text[:cap] for c in sent), lang=dq.lang),
                    "citation_in_context": len(cited & arts) / len(cited) if cited else None,
                }
            spec = registry[t.model]  # the limit is known for Ollama (num_ctx, or its default) or from an explicit context_window
            limit = (spec.num_ctx or llms.DEFAULT_PARAMS["num_ctx"]) if spec.provider == "ollama" else spec.context_window
            row = {
                "run_id": run_id, "qid": q.qid, "lang": q.lang, "type": q.type, "difficulty": q.difficulty, "split": q.split,
                "model": t.model, "provider": r.provider, "mode": t.mode, "chunk_set": t.chunk_set, "retriever": t.retriever,
                "qlang": t.qlang, "doc_lang": t.doc_lang, "k": k if t.mode == "rag" else None, "answer": r.text,
                "retrieved": [{"chunk_id": c.chunk_id, "article": c.article, "score": round(c.score, 5)} for c in retrieved[:k]],
                **{"hit": None, "recall": None, "mrr": None},
                **(retrieval_metrics([c.article for c in retrieved], q.gold_articles, k) if t.mode == "rag" else {}),
                **scored, **ctx,
                "prompt_chars": sum(len(m["content"]) for m in msgs),
                "ctx_overflow_risk": None if limit is None else r.prompt_tokens + cfg["generation"]["max_tokens"] >= limit,  # Ollama truncates silently past num_ctx
                "reasoning_tokens": (r.raw_usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                "total_tokens": r.prompt_tokens + r.completion_tokens, "latency_s": round(r.latency_s, 3),
                "cost_usd": r.cost_usd, "cached": r.cached,
                **({"judge_score": js if q.answerable else None, "judge_trap_score": None if q.answerable else js, "judge_model": judge} if judge else {}),
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 10 == 0 or i == len(tasks):
                out(f"  {i}/{len(tasks)} calls done ({n_cached} from cache)")
    for m, n in uncached.items():
        out(f"WARNING {m}: {n} call(s) skipped (unavailable and not in the cache)")
    if not n_calls and all(m in skipped_models for m in model_names):
        raise SystemExit("no model available to run and nothing in the cache")
    info.update(finished_at=datetime.now().isoformat(timespec="seconds"), llm_calls=n_calls, cache_hits=n_cached,
                aborted_models=sorted(dead), uncached_skipped=uncached, judge_errors=judge_errors, skipped_rag_configs=[list(c) for c in sorted(bad_cfg)])
    _write_config(run_dir, info)
    summary = report.write_summary(run_dir, cfg)
    out(f"run {run_id}: {n_calls} calls ({n_cached} cache hits) -> {run_dir / 'results.jsonl'}")
    if summary is not None:
        out(report.brief(summary))
        if use_mlflow:
            report.log_mlflow(run_dir, summary, cfg)
    return run_dir
