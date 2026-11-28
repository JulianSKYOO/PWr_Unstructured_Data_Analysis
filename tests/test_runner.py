import json

import httpx
import pandas as pd
import pytest

from src import evaluate, llms
from src.bench import report, runner
from src.bench.judge import check_judge, judge_answer
from src.llms import DiskCache, LLMResponse, ModelSpec
from src.questions import load_questions
from tests.conftest import FIX

QS = load_questions(FIX / "questions.jsonl")


def _run(cfg, tmp_path, cache, preset="smoke", models=("fake",), **kw):
    reg, settings = llms.load_registry()
    lines = []
    d = runner.run_benchmark(cfg, preset, runner.select_questions(QS, None, kw.pop("limit", None), None), list(models), registry=reg,
                             settings=settings, reports_dir=tmp_path / "reports", run_id=kw.pop("run_id", "t1"), cache=cache,
                             questions_path=FIX / "questions.jsonl", out=lines.append, **kw)
    return d, lines


def _rows(d):
    return [json.loads(l) for l in (d / "results.jsonl").read_text(encoding="utf-8").splitlines()]


def test_end_to_end_fake_bm25(cfg, tmp_path, cache):
    d, _ = _run(cfg, tmp_path, cache, retrievers=["bm25"], limit=3)
    rows = _rows(d)
    assert len(rows) == 3 * 2 * 2  # 3 qids x 2 langs x (no_rag + one rag config)
    rag = [r for r in rows if r["mode"] == "rag" and r["qid"] == "F001" and r["qlang"] == "en"][0]
    assert rag["hit"] == 1.0 and rag["retrieved"][0]["article"] == 99 and rag["answer_correct"] is True
    nr = [r for r in rows if r["mode"] == "no_rag"][0]
    assert nr["refused"] is True and nr["chunk_set"] == "-" and nr["total_tokens"] > 0
    assert (d / "summary.csv").is_file()
    conf = (d / "run_config.yaml").read_text()
    assert "prompt_version: v2" in conf and "OPENROUTER" not in conf and "git_commit" in conf


def test_rerun_hits_cache_and_reproduces_metrics(cfg, tmp_path, cache):
    d1, _ = _run(cfg, tmp_path, cache, retrievers=["bm25"], run_id="a")
    d2, _ = _run(cfg, tmp_path, cache, retrievers=["bm25"], run_id="b")
    r1, r2 = _rows(d1), _rows(d2)
    assert not any(r["cached"] for r in r1) and all(r["cached"] for r in r2)
    keys = ["answer", "answer_correct", "key_fact_recall", "hit", "mrr", "total_tokens"]
    assert [{k: r[k] for k in keys} for r in r1] == [{k: r[k] for k in keys} for r in r2]
    assert "cache_hits: 16" in (d2 / "run_config.yaml").read_text()


def test_dry_run_makes_no_calls(cfg, tmp_path, monkeypatch, cache):
    monkeypatch.setattr(llms._Base, "chat", lambda *a, **k: pytest.fail("LLM called in dry run"))
    d, lines = _run(cfg, tmp_path, cache, preset="quick", dry_run=True)
    assert d is None and "DRY RUN" in lines[0] and "planned calls" in lines[0]
    assert not (tmp_path / "reports").exists()
    assert "24 planned calls" in lines[0]  # 8 question rows x (no_rag + 2 chunk sets x dense)


def _patch_clients(monkeypatch, **by_name):
    orig = llms.build_client
    monkeypatch.setattr(llms, "build_client", lambda spec, c=None, s=None: by_name[spec.name](spec, c) if spec.name in by_name else orig(spec, c, s))


def test_missing_models_are_skipped_not_fatal(cfg, tmp_path, cache, monkeypatch):
    reg, settings = llms.load_registry()
    reg["ghost"] = ModelSpec("ghost", "ollama", "no-such:1b", requires_pull=True)
    reg["nokey"] = ModelSpec("nokey", "openrouter", "x/y")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(llms, "load_dotenv", lambda *a, **k: None)
    _patch_clients(monkeypatch, ghost=lambda spec, c: llms.OllamaClient(spec, c, transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"models": []}))))
    lines = []
    d = runner.run_benchmark(cfg, "smoke", QS, ["ghost", "nokey", "fake"], registry=reg, settings=settings, retrievers=["bm25"],
                             reports_dir=tmp_path / "r", run_id="x", cache=cache, out=lines.append)
    assert any("ghost: model 'no-such:1b' is not installed" in l and "requires_pull" in l for l in lines)
    assert any("OPENROUTER_API_KEY is not set" in l for l in lines)
    assert {r["model"] for r in _rows(d)} == {"fake"}


def test_model_dying_mid_run_does_not_stop_others(cfg, tmp_path, cache, monkeypatch):
    reg, settings = llms.load_registry()
    reg["flaky"] = ModelSpec("flaky", "fake", "flaky")

    class Flaky(llms.FakeClient):
        n = 0

        def _call(self, messages, p):
            Flaky.n += 1
            if Flaky.n > 2:
                raise llms.LLMError("flaky: boom")
            return super()._call(messages, p)

    _patch_clients(monkeypatch, flaky=Flaky)
    lines = []
    d = runner.run_benchmark(cfg, "smoke", QS, ["flaky", "fake"], registry=reg, settings=settings, retrievers=["bm25"],
                             reports_dir=tmp_path / "r", run_id="x", cache=cache, out=lines.append)
    models = [r["model"] for r in _rows(d)]
    assert models.count("flaky") == 2 and models.count("fake") > 2 and any("flaky: boom" in l for l in lines)


def test_unavailable_retriever_skips_rag_but_keeps_no_rag(cfg, tmp_path, cache):
    cfg["retrieval"]["ollama_host"] = "http://127.0.0.1:9"  # nothing listens here
    cfg["retrieval"]["cache_dir"] = str(tmp_path / "emb")
    cfg["retrieval"]["embedding_model"] = "none"
    d, lines = _run(cfg, tmp_path, cache, retrievers=["dense"])
    assert {r["mode"] for r in _rows(d)} == {"no_rag"} and any(l.startswith("SKIP rag article/dense") for l in lines)


def test_retrieval_only(cfg, tmp_path):
    lines = []
    d = runner.run_retrieval_only(cfg, "full", QS, ["bm25"], ["article"], tmp_path / "r", "ret", out=lines.append)
    import pandas as pd
    df = pd.read_csv(d / "retrieval.csv")
    assert len(df) == 1 * 1 * 2 * 2  # chunk set x retriever x qlang x doc_lang
    same = df[(df.doc_lang == "same") & (df.qlang == "en")].iloc[0]
    assert same["hit@5"] == 1.0 and same["mrr"] > 0.5
    cross = df[(df.doc_lang == "cross") & (df.qlang == "en")].iloc[0]
    assert cross["hit@1"] < same["hit@1"] or cross["mrr"] < same["mrr"]


def test_report_figures_and_bootstrap_is_seeded(cfg, tmp_path, cache):
    d, _ = _run(cfg, tmp_path, cache, retrievers=["bm25"])
    df = report.load_results(d)
    a, b = report.summarize(df), report.summarize(df)
    assert a.equals(b) and {"answer_correct_lo", "answer_correct_hi", "tokens_per_correct"} <= set(a.columns)
    assert (a["answer_correct_lo"].dropna() <= a["answer_correct"].dropna() + 1e-9).all()
    assert report.main(["t1", "--reports-dir", str(tmp_path / "reports")]) == 0
    assert list((tmp_path / "reports" / "figures").glob("t1_*.png"))


def test_judge_guard_and_scoring(cfg):
    with pytest.raises(ValueError, match="allow-self-judge"):
        check_judge("a", ["a", "b"])
    check_judge("a", ["a"], allow_self=True)

    class J:
        def chat(self, msgs, **k):
            return LLMResponse('{"score": 0.5, "reason": "x"}', 1, 1, 0, "j", "fake")

    assert judge_answer(J(), QS[0], "answer") == 0.5


def test_judge_in_run(cfg, tmp_path, cache):
    d, _ = _run(cfg, tmp_path, cache, retrievers=["bm25"], judge="fake", allow_self_judge=True, limit=1)
    assert all(r["judge_model"] == "fake" and "judge_score" in r for r in _rows(d))


def test_mlflow_is_lazy(cfg, tmp_path, cache, monkeypatch):
    import sys
    calls = []
    stub = type(sys)("mlflow")
    stub.set_tracking_uri = stub.set_experiment = lambda *a: None
    stub.log_params = lambda p: calls.append(("p", p))
    stub.log_metrics = lambda m: calls.append(("m", m))
    stub.log_artifact = lambda p: calls.append(("a", p))

    class Run:
        def __enter__(self): return self
        def __exit__(self, *a): return False

    stub.start_run = lambda **k: Run()
    monkeypatch.setitem(sys.modules, "mlflow", stub)
    _run(cfg, tmp_path, cache, retrievers=["bm25"], use_mlflow=True, limit=1)
    assert {c[0] for c in calls} == {"p", "m", "a"}


def test_cli_smoke_and_errors(tmp_path, capsys, monkeypatch):
    base = ["--questions", str(FIX / "questions.jsonl"), "--reports-dir", str(tmp_path / "r"), "--cache-dir", str(tmp_path / "c")]
    assert evaluate.main(["--preset", "smoke", "--models", "nope", *base]) == 2
    assert "unknown model" in capsys.readouterr().out
    assert evaluate.main(["--preset", "quick", "--models", "fake", "--dry-run", *base]) == 0
    assert "DRY RUN" in capsys.readouterr().out


def test_judge_failure_does_not_blame_the_model_under_test(cfg, tmp_path, cache, monkeypatch):
    reg, settings = llms.load_registry()
    reg["jb"] = ModelSpec("jb", "fake", "jb")

    class BrokenJudge(llms.FakeClient):
        def _call(self, messages, p):
            if messages[0]["content"].startswith("You grade"):
                raise llms.LLMError("jb: HTTP 500")
            return super()._call(messages, p)

    _patch_clients(monkeypatch, jb=BrokenJudge)
    lines = []
    d = runner.run_benchmark(cfg, "smoke", QS, ["fake"], registry=reg, settings=settings, retrievers=["bm25"], judge="jb",
                             reports_dir=tmp_path / "r", run_id="x", cache=cache, out=lines.append)
    rows = _rows(d)
    assert len(rows) == 16 and all(r["answer"] and r["judge_score"] is None and r["judge_trap_score"] is None for r in rows)
    assert sum("WARNING judge jb failed" in l for l in lines) == 1 and not any("skipping the remaining" in l for l in lines)
    assert "aborted_models: []" in (d / "run_config.yaml").read_text() and "judge_errors: 16" in (d / "run_config.yaml").read_text()


def test_empty_answer_is_invalid_and_not_cached(cfg, tmp_path, cache, monkeypatch):
    reg, settings = llms.load_registry()
    reg["empty"] = ModelSpec("empty", "fake", "empty")

    class Empty(llms.FakeClient):
        def _call(self, messages, p):
            r = super()._call(messages, p)
            r.text = ""
            return r

    _patch_clients(monkeypatch, empty=Empty)
    d = runner.run_benchmark(cfg, "smoke", QS, ["empty"], registry=reg, settings=settings, retrievers=["bm25"],
                             reports_dir=tmp_path / "r", run_id="x", cache=cache, out=lambda l: None)
    rows = _rows(d)
    assert len(rows) == 16 and all(r["invalid"] and r["hallucinated"] is None and r["answer_correct"] is None for r in rows)
    assert not list(cache.dir.glob("*.json")) and (d / "summary.csv").is_file()


def test_both_modes_share_the_refusal_clause():
    from src.bench.prompts import _REFUSE, build_messages
    for lang in ("en", "pl"):
        for passages in (None, [{"article": 1, "text": "t"}]):
            assert _REFUSE[lang] in build_messages("q", lang, passages)[0]["content"]


def test_truncation_and_context_recall_are_logged(cfg, tmp_path, cache):
    d, _ = _run(cfg, tmp_path, cache, retrievers=["bm25"], run_id="full_ctx")
    r = [r for r in _rows(d) if r["mode"] == "rag" and r["qid"] == "F001" and r["qlang"] == "en"][0]
    assert r["gold_truncated"] is False and r["context_recall"] == 1.0 and r["citation_in_context"] == 1.0 and r["prompt_chars"] > 0
    cfg["max_passage_chars"] = 20
    d, _ = _run(cfg, tmp_path, cache, retrievers=["bm25"], run_id="cut_ctx")
    r = [r for r in _rows(d) if r["mode"] == "rag" and r["qid"] == "F001" and r["qlang"] == "en"][0]
    assert r["gold_truncated"] is True and r["context_truncated"] is True and r["context_recall"] < 1.0 and r["hit"] == 1.0


def test_paired_contrasts_and_group_seeded_ci(cfg, tmp_path, cache):
    d, _ = _run(cfg, tmp_path, cache, retrievers=["bm25"], chunk_sets=["fixed", "article"])
    df = report.load_results(d)
    c = report.paired_contrasts(df)
    assert {"rag/article/bm25/same - no_rag", "article - fixed", "en - pl"} <= set(c["contrast"])
    r = c[(c.contrast == "rag/article/bm25/same - no_rag") & (c.metric == "answer_correct") & (c.context == "fake/en")].iloc[0]
    assert r.n_pairs == 3 and r.lo <= r.mean_diff <= r.hi and r.mean_diff > 0  # fake model answers RAG, refuses no_rag
    assert (d / "contrasts.csv").is_file() and report.write_figures(report.summarize(df), tmp_path / "f", "t", c)
    # a group's CI must not change when another model is added to the dataframe
    alone = report.summarize(df).set_index(report.FACTORS)
    both = report.summarize(pd.concat([df.assign(model="a0"), df])).set_index(report.FACTORS)
    fake = both.index.get_level_values("model") == "fake"
    for col in ("answer_correct_lo", "answer_correct_hi", "key_fact_recall_lo"):
        assert alone[col].fillna(-1).tolist() == both.loc[fake, col].fillna(-1).tolist()


def test_cached_rerun_needs_no_backend(cfg, tmp_path, cache, monkeypatch):
    """Every call is a cache hit: a model whose check() fails (server down) is still served from the cache, and nothing is called."""
    reg, settings = llms.load_registry()
    reg["srv"] = ModelSpec("srv", "fake", "srv")
    down = {"on": False}

    class Srv(llms.FakeClient):
        def check(self):
            if down["on"]:
                raise llms.ModelUnavailable("srv: Ollama not reachable")

        def _call(self, messages, p):
            assert not down["on"], "backend must not be called"
            return super()._call(messages, p)

    _patch_clients(monkeypatch, srv=Srv)
    kw = dict(registry=reg, settings=settings, retrievers=["bm25"], reports_dir=tmp_path / "r", cache=cache)
    d1 = runner.run_benchmark(cfg, "smoke", QS, ["srv"], run_id="a", out=lambda l: None, **kw)
    down["on"], lines = True, []
    d2 = runner.run_benchmark(cfg, "smoke", QS, ["srv"], run_id="b", out=lines.append, **kw)
    keys = ["answer", "answer_correct", "hit", "total_tokens"]
    assert [{k: r[k] for k in keys} for r in _rows(d1)] == [{k: r[k] for k in keys} for r in _rows(d2)] and all(r["cached"] for r in _rows(d2))
    # a miss on the unavailable model is skipped with one warning, it does not abort the run
    lines.clear()
    with pytest.raises(SystemExit, match="nothing in the cache"):
        runner.run_benchmark(cfg, "smoke", QS, ["srv"], run_id="c", out=lines.append, **{**kw, "cache": DiskCache(tmp_path / "empty")})
    assert any("SKIP model srv" in l for l in lines) and any("WARNING srv: 16 call(s) skipped" in l for l in lines)


def test_ctx_overflow_risk_only_where_the_limit_is_known(cfg, tmp_path, cache):
    reg, settings = llms.load_registry()
    reg["small"] = ModelSpec("small", "fake", "small", context_window=10)
    reg["ollama-like"] = ModelSpec("ollama-like", "fake", "x")
    rows = _rows(runner.run_benchmark(cfg, "smoke", QS, ["fake", "small"], registry=reg, settings=settings, retrievers=["bm25"],
                                      reports_dir=tmp_path / "r", run_id="x", cache=cache, out=lambda l: None))
    by = {m: {r["ctx_overflow_risk"] for r in rows if r["model"] == m} for m in ("fake", "small")}
    assert by["fake"] == {None} and by["small"] == {True}  # no limit known -> null; explicit context_window -> flagged


def test_retrieval_only_with_traps_only_does_not_crash(cfg, tmp_path):
    traps = [q for q in QS if not q.answerable]
    d = runner.run_retrieval_only(cfg, "full", traps, ["bm25"], ["article"], tmp_path / "r", "t", out=lambda l: None)
    assert (d / "retrieval.csv").is_file()


def test_cli_validates_inputs_up_front(tmp_path, capsys):
    base = ["--questions", str(FIX / "questions.jsonl"), "--reports-dir", str(tmp_path / "r"), "--cache-dir", str(tmp_path / "c"), "--models", "fake"]
    for extra, msg in ((["--chunk-sets", "articles"], "unknown chunk set(s) ['articles']"), (["--retrievers", "bm26"], "unknown retriever(s) ['bm26']"),
                       (["--judge", "fake"], "also under test"), (["--retrieval-only", "--qids", "F004"], "no answerable questions")):
        assert evaluate.main(["--preset", "smoke", *base, *extra]) == 2
        out = [l for l in capsys.readouterr().out.splitlines() if not l.startswith("warning")]
        assert len(out) == 1 and out[0].startswith("error:") and msg in out[0]
    assert not (tmp_path / "r").exists() and not (tmp_path / "c").exists()  # nothing ran before the error


def test_report_on_empty_results_is_a_one_line_message(tmp_path, capsys):
    d = tmp_path / "results" / "runs" / "e"
    d.mkdir(parents=True)
    (d / "results.jsonl").write_text("")
    assert report.main(["e", "--reports-dir", str(tmp_path)]) == 1
    assert "is empty" in capsys.readouterr().out


def test_judge_score_parsing():
    from src.bench.judge import parse_score
    ok = {'{"score": 1, "reason": "x"}': 1.0, '{"score": 1.0}': 1.0, '{"score": 0.0}': 0.0, '{"score": 0.50}': 0.5, '{"score": "1"}': 1.0,
          '```json\n{"score": "0.5", "reason": "r"}\n```': 0.5, "{'score': 0}": 0.0}
    assert {k: parse_score(k) for k in ok} == ok
    assert parse_score('{"score": 0.7}') is None and parse_score('{"score": 10}') is None and parse_score("no json") is None
