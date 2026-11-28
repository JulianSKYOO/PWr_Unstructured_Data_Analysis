import json

import httpx
import pytest

from src.llms import FakeClient, LLMError, ModelSpec, ModelUnavailable, OllamaClient, OpenRouterClient, load_registry, ollama_embed

MSGS = [{"role": "user", "content": "hi"}]


def _ollama(handler, cache=None, model="m:1b"):
    return OllamaClient(ModelSpec("m", "ollama", model), cache, transport=httpx.MockTransport(handler))


def test_ollama_parses_usage_and_sends_options(cache):
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"message": {"content": "<think>x</think>ok"}, "prompt_eval_count": 7, "eval_count": 3})

    c = _ollama(handler, cache)
    r = c.chat(MSGS)
    assert (r.text, r.prompt_tokens, r.completion_tokens, r.cached, r.cost_usd) == ("ok", 7, 3, False, 0.0)
    assert seen[0]["think"] is False and seen[0]["options"]["temperature"] == 0 and seen[0]["options"]["seed"] == 42
    r2 = c.chat(MSGS)  # same call -> served from disk, no HTTP
    assert r2.cached and r2.text == "ok" and r2.prompt_tokens == 7 and len(seen) == 1
    c.chat(MSGS, max_tokens=5)  # different params -> new key
    assert len(seen) == 2


def test_ollama_check_missing_model_and_server_down():
    tags = lambda req: httpx.Response(200, json={"models": [{"name": "other:1b"}]})
    with pytest.raises(ModelUnavailable, match="not installed"):
        _ollama(tags).check()
    _ollama(lambda r: httpx.Response(200, json={"models": [{"name": "m:1b"}]})).check()

    def down(req):
        raise httpx.ConnectError("refused")

    with pytest.raises(ModelUnavailable, match="not reachable"):
        _ollama(down).check()


def test_openrouter_retries_then_succeeds(monkeypatch, cache):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    n, sleeps = [], []

    def handler(req):
        n.append(1)
        assert req.headers["authorization"] == "Bearer test-key"
        if len(n) < 3:
            return httpx.Response(429 if len(n) == 1 else 503, headers={"retry-after": "2"} if len(n) == 1 else {})
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}], "usage": {"prompt_tokens": 4, "completion_tokens": 2, "cost": 0.0001}})

    c = OpenRouterClient(ModelSpec("o", "openrouter", "x/y"), cache, transport=httpx.MockTransport(handler), sleep=sleeps.append)
    r = c.chat(MSGS)
    assert (r.text, r.cost_usd, r.prompt_tokens) == ("hello", 0.0001, 4) and sleeps == [2.0, 2.0]


def test_openrouter_gives_up_and_reports_missing_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-secret-123")
    c = OpenRouterClient(ModelSpec("o", "openrouter", "x/y"), transport=httpx.MockTransport(lambda r: httpx.Response(500)),
                         max_retries=1, sleep=lambda s: None)
    with pytest.raises(LLMError, match="failed after 2 attempts") as ex:
        c.chat(MSGS)
    assert "sk-secret-123" not in str(ex.value)
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setattr("src.llms.load_dotenv", lambda *a, **k: None)
    with pytest.raises(ModelUnavailable, match="OPENROUTER_API_KEY is not set"):
        OpenRouterClient(ModelSpec("o", "openrouter", "x/y")).check()
    bad = OpenRouterClient(ModelSpec("o", "openrouter", "x/y"), transport=httpx.MockTransport(lambda r: httpx.Response(401, text="no")))
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    with pytest.raises(LLMError, match="HTTP 401"):
        bad.chat(MSGS)


def test_fake_client_is_deterministic():
    c = FakeClient(ModelSpec("fake", "fake"))
    ctx = [{"role": "user", "content": "Context passages:\n\n[1] Article 99: Penalties\nFines up to X.\n\n[2] Article 5\nzzz\n\nQuestion: q"}]
    assert c.chat(ctx).text == c.chat(ctx).text and c.chat(ctx).text.startswith("According to Article 99: Fines up to X.")
    assert c.chat(MSGS).text.startswith("[NO_ANSWER]")


def test_registry_and_embed(tmp_path):
    specs, settings = load_registry()
    assert "fake" in specs and specs["qwen3-4b"].requires_pull and not specs["or-gpt-4o-mini"].enabled
    assert settings["ollama_host"].startswith("http")
    t = httpx.MockTransport(lambda r: httpx.Response(200, json={"embeddings": [[1, 2], [3, 4]]}))
    assert ollama_embed(["a", "b"], "bge-m3", transport=t).shape == (2, 2)


@pytest.mark.live
def test_live_ollama_and_embeddings():
    """Opt-in (--run-live): one tiny chat call and one embedding call against the local Ollama."""
    from src.llms import build_client
    c = build_client(ModelSpec("live", "ollama", "qwen2.5-coder:3b"))
    c.check()
    assert c.chat(MSGS, max_tokens=8).completion_tokens > 0
    assert ollama_embed(["hello"], "bge-m3:latest").shape[0] == 1


def test_empty_answers_are_not_cached_and_retried(cache):
    n = []

    def handler(req):
        n.append(1)
        text = "<think>cut off" if len(n) == 1 else "real answer"
        return httpx.Response(200, json={"message": {"content": text}, "prompt_eval_count": 1, "eval_count": 1})

    c = _ollama(handler, cache)
    assert c.chat(MSGS).text == ""
    r = c.chat(MSGS)  # the empty answer was not cached: it is retried
    assert r.text == "real answer" and not r.cached and len(n) == 2
    assert c.chat(MSGS).cached


def test_openrouter_error_body_and_null_content(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")

    def client(body):
        return OpenRouterClient(ModelSpec("o", "openrouter", "x/y"), transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body)))

    with pytest.raises(LLMError, match="error in response"):
        client({"error": {"code": 502, "message": "upstream"}}).chat(MSGS)
    assert client({"choices": [{"message": {"content": None}}]}).chat(MSGS).text == ""
    seen = []
    c = OpenRouterClient(ModelSpec("o", "openrouter", "x/y"), transport=httpx.MockTransport(
        lambda r: seen.append(json.loads(r.content)) or httpx.Response(200, json={"choices": [{"message": {"content": "a"}}]})))
    c.chat(MSGS)
    assert seen[0]["reasoning"] == {"enabled": False}
