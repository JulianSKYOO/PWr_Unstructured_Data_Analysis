"""One interface for every LLM (online API or local), returning answer text and token counts. Owner: Julian + Michal.

    llm.generate(messages) -> {"text", "prompt_tokens", "completion_tokens", "latency_s", "model"}

* openai   - any OpenAI-compatible /chat/completions endpoint (OpenAI, Groq, Together, OpenRouter, a local
             vLLM or Ollama server). Token counts from the API's `usage`. Retries 408/409/429/5xx with
             exponential backoff + full jitter, honouring Retry-After.
* hf_local - a HuggingFace instruct model on the local GPU (CUDA, else MPS, else CPU); optional 4-bit
             (bitsandbytes, CUDA only); greedy decoding at temperature 0. Tokens counted by its tokenizer.
* none     - no generation (retrieval-only runs); text is None.
"""
from __future__ import annotations

import os
import random
import time

from .utils import dtype_kwarg, get_device, half_dtype


def _result(model, text=None, pt=None, ct=None, t0=None):
    return {"model": model, "text": text, "prompt_tokens": pt, "completion_tokens": ct,
            "latency_s": None if t0 is None else round(time.perf_counter() - t0, 3)}


class NoLLM:
    name = "none"

    def generate(self, messages):
        return _result(self.name)


class OpenAICompatibleLLM:
    def __init__(self, model, base_url, api_key_env, temperature=0.0, max_tokens=400, timeout=60, max_retries=6):
        self.api_key = os.environ.get(api_key_env, "")
        if not self.api_key:
            raise RuntimeError(f"environment variable {api_key_env} is not set")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.timeout, self.max_retries = timeout, max_retries
        self.name, self.rng = model, random.Random(0)

    def generate(self, messages):
        import requests
        payload = {"model": self.model, "messages": messages, "temperature": self.temperature,
                   "max_tokens": self.max_tokens}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        t0 = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            try:
                r = requests.post(self.url, json=payload, headers=headers, timeout=self.timeout)
            except requests.RequestException:
                r = None
            if r is not None and r.status_code == 200:
                js = r.json()
                u = js.get("usage") or {}
                return _result(self.name, js["choices"][0]["message"]["content"].strip(),
                               u.get("prompt_tokens"), u.get("completion_tokens"), t0)
            if r is not None and r.status_code not in (408, 409, 429) and r.status_code < 500:
                raise RuntimeError(f"LLM API error {r.status_code}: {r.text[:300]}")
            if attempt < self.max_retries:
                ra = r.headers.get("Retry-After") if r is not None else None
                time.sleep(float(ra) if ra and ra.replace(".", "").isdigit()
                           else self.rng.random() * min(30.0, 2.0 ** attempt))
        raise RuntimeError("LLM API: giving up after repeated failures")


class HFLocalLLM:
    def __init__(self, model, temperature=0.0, max_tokens=400, load_in_4bit=False, device="auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.device = torch, get_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        kw = dtype_kwarg(half_dtype(self.device))
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                             bnb_4bit_compute_dtype=half_dtype(self.device)),
                      device_map="auto")
        self.model = AutoModelForCausalLM.from_pretrained(model, **kw)
        if not load_in_4bit:
            self.model.to(self.device)
        self.model.eval()
        self.temperature, self.max_tokens, self.name = temperature, max_tokens, model.split("/")[-1]

    def generate(self, messages):
        t0 = time.perf_counter()
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        kw = dict(max_new_tokens=self.max_tokens, do_sample=self.temperature > 0,
                  pad_token_id=self.tokenizer.eos_token_id if self.tokenizer.pad_token_id is None else self.tokenizer.pad_token_id)
        kw.update(temperature=self.temperature) if self.temperature > 0 else kw.update(temperature=None, top_p=None, top_k=None)
        with self.torch.inference_mode():
            out = self.model.generate(**enc, **kw)
        n_in = enc["input_ids"].shape[1]
        new = out[0, n_in:]
        return _result(self.name, self.tokenizer.decode(new, skip_special_tokens=True).strip(), n_in, len(new), t0)


def _accelerator():
    try:
        import torch
        return torch.cuda.is_available() or torch.backends.mps.is_available()
    except ImportError:
        return False


def make_llm(cfg, name=None):
    c = cfg["llm"]
    name = name or c["default"]
    if name == "auto":
        api = [n for n, m in c["models"].items() if m["backend"] == "openai" and os.environ.get(m["api_key_env"])]
        local = [n for n, m in c["models"].items() if m["backend"] == "hf_local"]
        name = api[0] if api else local[0] if (local and _accelerator()) else "none"
        print(f"  [llm] auto -> {name}")
    if name == "none":
        return NoLLM()
    m = c["models"][name]
    if m["backend"] == "openai":
        return OpenAICompatibleLLM(m["model"], m["base_url"], m["api_key_env"], c["temperature"], c["max_tokens"])
    if m["backend"] == "hf_local":
        return HFLocalLLM(m["model"], c["temperature"], c["max_tokens"], m.get("load_in_4bit", False))
    raise ValueError(f"unknown backend {m['backend']!r}")
