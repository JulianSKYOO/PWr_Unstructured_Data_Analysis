"""set_seed, device selection, config loading, paths, manifests."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]          # repo root (src/aiact_rag/utils.py -> ../..)


# --------------------------------------------------------------------------- config

def load_config(path=None, overrides=()):
    """YAML config plus dotted overrides, e.g. ["retrieval.top_k=10", "llm.default=none"]."""
    path = Path(path or ROOT / "configs" / "config.yaml")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like a.b=value, got {item!r}")
        node = cfg
        *parents, leaf = key.strip().split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)               # "8" -> 8, "true" -> True, "[en]" -> list
    cfg.setdefault("_root", str(ROOT))
    return cfg


def path(cfg, name):
    """Paths in the config are relative to the repo root."""
    p = Path(cfg["paths"][name])
    return p if p.is_absolute() else Path(cfg["_root"]) / p


def fingerprint(obj, n=12):
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:n]


# --------------------------------------------------------------------------- reproducibility

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def get_device(preference="auto"):
    """cuda, else mps, else cpu."""
    import torch
    if preference not in (None, "auto"):
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device):
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def half_dtype(device):
    import torch
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float16 if device.type == "mps" else torch.float32


def dtype_kwarg(dtype):
    """transformers renamed `torch_dtype` to `dtype` in 4.56."""
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


# --------------------------------------------------------------------------- io

def sha256(file):
    h = hashlib.sha256()
    with open(file, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_jsonl(rows, file):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(file):
    with open(file, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_manifest(folder, inputs=(), outputs=(), extra=None):
    """manifest.json: environment and SHA-256 of inputs and outputs."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    m = {"created": dt.datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(),
         "platform": platform.platform(),
         "inputs": {str(p): sha256(p) for p in inputs if Path(p).exists()},
         "outputs": {str(p): sha256(p) for p in outputs if Path(p).exists()}}
    m.update(extra or {})
    (folder / "manifest.json").write_text(json.dumps(m, indent=2, ensure_ascii=False))
    return m
