"""One interface for every LLM (local Ollama, OpenRouter, deterministic fake) with disk cache and retries.

Every client returns an LLMResponse with answer text and token counts. Owner: Julian + Michal.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np
import yaml
from dotenv import load_dotenv

from src.bench.normalize import strip_think

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = ROOT / "configs" / "llms.yaml"
DEFAULT_CACHE = ROOT / "data" / "processed" / "cache" / "llm"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_PARAMS = {"temperature": 0, "seed": 42, "max_tokens": 512, "num_ctx": 12288}


class LLMError(RuntimeError):
    """A call failed; the message is one line and safe to print (never contains secrets)."""


class ModelUnavailable(LLMError):
    """Model not installed / API key missing / server down."""


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    model: str
    provider: str
    cost_usd: float | None = None
    cached: bool = False
    raw_usage: dict = field(default_factory=dict)


@dataclass
class ModelSpec:
    name: str
    provider: str  # ollama | openrouter | fake
    model: str = ""
    enabled: bool = True
    requires_pull: bool = False
    num_ctx: int | None = None  # Ollama only: the context size sent with every call
    context_window: int | None = None  # other providers: the model's limit, only used to flag ctx_overflow_risk
    price_in: float | None = None  # USD per 1M tokens, used for dry-run estimates only
    price_out: float | None = None
    notes: str = ""


class LLMClient(Protocol):
    name: str
    provider: str

    def check(self) -> None: ...
    def chat(self, messages: list[dict], **params) -> LLMResponse: ...


class DiskCache:
    """One JSON file per call, keyed by sha256(provider, model, messages, params)."""

    def __init__(self, directory: str | Path = DEFAULT_CACHE):
        self.dir = Path(directory)

    @staticmethod
    def key(provider: str, model: str, messages: list[dict], params: dict) -> str:
        blob = json.dumps([provider, model, messages, params], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def get(self, key: str) -> dict | None:
        f = self.dir / f"{key}.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None

    def put(self, key: str, value: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / f"{key}.tmp"
        tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.dir / f"{key}.json")


class _Base:
    provider = ""
    unavailable: LLMError | None = None  # set by the runner when check() failed: only cached answers can still be served

    def __init__(self, spec: ModelSpec, cache: DiskCache | None = None, transport: httpx.BaseTransport | None = None):
        self.spec, self.name, self.cache, self.transport = spec, spec.name, cache, transport
        self.model = spec.model or spec.name

    def check(self) -> None:
        """Raise ModelUnavailable if the model cannot be called right now."""

    def chat(self, messages: list[dict], **params) -> LLMResponse:
        p = {**DEFAULT_PARAMS, **({"num_ctx": self.spec.num_ctx} if self.spec.num_ctx else {}), **params}
        key = DiskCache.key(self.provider, self.model, messages, p)
        if self.cache and (hit := self.cache.get(key)) and hit.get("text"):  # an empty answer is never served from cache
            return LLMResponse(**{**hit, "cached": True})
        if self.unavailable:
            raise self.unavailable
        r = self._call(messages, p)
        r.text = strip_think(r.text)
        if self.cache and r.text:  # empty answers (no content, or only cut-off reasoning) are not cached, so a re-run retries them
            self.cache.put(key, asdict(r))
        return r

    def _call(self, messages: list[dict], p: dict) -> LLMResponse:
        raise NotImplementedError


class OllamaClient(_Base):
    provider = "ollama"

    def __init__(self, spec, cache=None, transport=None, host: str = DEFAULT_OLLAMA_HOST, timeout_s: float = 3600):
        super().__init__(spec, cache, transport)
        self.host, self.timeout = host.rstrip("/"), timeout_s

    def _http(self, method: str, path: str, **kw) -> httpx.Response:
        try:
            with httpx.Client(transport=self.transport, timeout=self.timeout) as c:
                r = c.request(method, self.host + path, **kw)
        except httpx.TransportError as ex:
            raise ModelUnavailable(f"{self.name}: Ollama not reachable at {self.host} ({type(ex).__name__})") from ex
        if r.status_code != 200:
            raise LLMError(f"{self.name}: Ollama HTTP {r.status_code}: {r.text[:200]}")
        return r

    def check(self) -> None:
        names = {m["name"] for m in self._http("GET", "/api/tags").json().get("models", [])}
        want = self.model if ":" in self.model else self.model + ":latest"
        if want not in names:
            hint = " (requires_pull: run `ollama pull`)" if self.spec.requires_pull else ""
            raise ModelUnavailable(f"{self.name}: model '{self.model}' is not installed in Ollama{hint}")

    def _call(self, messages, p):
        body = {
            "model": self.model, "messages": messages, "stream": False, "think": False,
            "options": {"temperature": p["temperature"], "seed": p["seed"], "num_ctx": p["num_ctx"], "num_predict": p["max_tokens"]},
        }
        t0 = time.perf_counter()
        d = self._http("POST", "/api/chat", json=body).json()
        dt = time.perf_counter() - t0
        usage = {k: d.get(k) for k in ("prompt_eval_count", "eval_count", "total_duration")}
        return LLMResponse(
            text=(d.get("message") or {}).get("content") or "", prompt_tokens=d.get("prompt_eval_count") or 0,
            completion_tokens=d.get("eval_count") or 0, latency_s=dt, model=self.model, provider=self.provider,
            cost_usd=0.0, raw_usage=usage,
        )


def ollama_embed(texts: list[str], model: str, host: str = DEFAULT_OLLAMA_HOST, transport=None,
                 num_ctx: int = 8192, timeout_s: float = 3600) -> np.ndarray:
    """Embed texts with Ollama /api/embed; returns an (n, dim) float32 array (rows are not normalised)."""
    try:
        with httpx.Client(transport=transport, timeout=timeout_s) as c:
            r = c.post(host.rstrip("/") + "/api/embed", json={"model": model, "input": texts, "options": {"num_ctx": num_ctx}})
    except httpx.TransportError as ex:
        raise ModelUnavailable(f"embeddings: Ollama not reachable at {host} ({type(ex).__name__})") from ex
    if r.status_code != 200:
        raise LLMError(f"embeddings: Ollama HTTP {r.status_code}: {r.text[:200]}")
    return np.asarray(r.json()["embeddings"], dtype=np.float32)


class OpenRouterClient(_Base):
    provider = "openrouter"
    URL = "https://openrouter.ai/api/v1/chat/completions"
    KEY_VAR = "OPENROUTER_API_KEY"

    def __init__(self, spec, cache=None, transport=None, max_retries: int = 5, timeout_s: float = 300, sleep=time.sleep):
        super().__init__(spec, cache, transport)
        load_dotenv(ROOT / ".env")
        self.max_retries, self.timeout, self._sleep = max_retries, timeout_s, sleep

    def check(self) -> None:
        if not os.environ.get(self.KEY_VAR):
            raise ModelUnavailable(f"{self.name}: {self.KEY_VAR} is not set (put it in .env)")

    def _call(self, messages, p):
        self.check()
        body = {"model": self.model, "messages": messages, "temperature": p["temperature"], "seed": p["seed"],
                "max_tokens": p["max_tokens"], "usage": {"include": True},
                "reasoning": {"enabled": False}}  # same no-thinking regime as local think:false; reasoning tokens are reported in raw_usage
        headers = {"Authorization": f"Bearer {os.environ[self.KEY_VAR]}"}
        t0 = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            wait = min(2.0**attempt, 30)
            try:
                with httpx.Client(transport=self.transport, timeout=self.timeout) as c:
                    r = c.post(self.URL, json=body, headers=headers)
            except httpx.TransportError as ex:
                err = f"network error ({type(ex).__name__})"
            else:
                if r.status_code == 200:
                    break
                if r.status_code != 429 and r.status_code < 500:
                    raise LLMError(f"{self.name}: OpenRouter HTTP {r.status_code}: {r.text[:200]}")
                err = f"HTTP {r.status_code}"
                ra = r.headers.get("retry-after", "")
                wait = min(float(ra), 60) if ra.replace(".", "", 1).isdigit() else wait
            if attempt == self.max_retries:
                raise LLMError(f"{self.name}: OpenRouter failed after {self.max_retries + 1} attempts ({err})")
            self._sleep(wait)
        d = r.json()
        if d.get("error"):  # HTTP 200 with an error object in the body
            raise LLMError(f"{self.name}: OpenRouter error in response: {str(d['error'])[:200]}")
        u = d.get("usage") or {}
        return LLMResponse(
            text=(d.get("choices") or [{}])[0].get("message", {}).get("content") or "",
            prompt_tokens=u.get("prompt_tokens", 0), completion_tokens=u.get("completion_tokens", 0),
            latency_s=time.perf_counter() - t0, model=self.model, provider=self.provider, cost_usd=u.get("cost"), raw_usage=u,
        )


class FakeClient(_Base):
    """Deterministic stand-in: quotes the top RAG passage, otherwise refuses. For tests and smoke runs."""

    provider = "fake"

    def _call(self, messages, p):
        user = messages[-1]["content"]
        m = re.search(r"^\[1\] Article (\d+)[^\n]*\n(.*?)(?:\n\n|\Z)", user, re.S | re.M)
        text = f"According to Article {m.group(1)}: {m.group(2)[:300]}" if m else "[NO_ANSWER] The fake model has no knowledge."
        pt = sum(len(x["content"].split()) for x in messages)
        return LLMResponse(text=text, prompt_tokens=pt, completion_tokens=len(text.split()), latency_s=0.0,
                           model="fake", provider=self.provider, cost_usd=0.0)


_CLIENTS = {"ollama": OllamaClient, "openrouter": OpenRouterClient, "fake": FakeClient}


def load_registry(path: str | Path = DEFAULT_REGISTRY) -> tuple[dict[str, ModelSpec], dict]:
    """Return ({name: ModelSpec}, top-level settings). 'fake' is always registered."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    specs = {"fake": ModelSpec("fake", "fake", "fake")}
    for m in cfg.get("models") or []:
        spec = ModelSpec(**m)
        if spec.provider not in _CLIENTS:
            raise ValueError(f"{path}: model '{spec.name}' has unknown provider '{spec.provider}'")
        specs[spec.name] = spec
    return specs, {k: v for k, v in cfg.items() if k != "models"}


def build_client(spec: ModelSpec, cache: DiskCache | None = None, settings: dict | None = None) -> LLMClient:
    if spec.provider == "ollama":
        return OllamaClient(spec, cache, host=(settings or {}).get("ollama_host", DEFAULT_OLLAMA_HOST))
    return _CLIENTS[spec.provider](spec, cache)
