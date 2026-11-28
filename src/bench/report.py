"""Summaries and figures for a run: python -m src.bench.report <run_id> [--reports-dir DIR]."""
from __future__ import annotations

import argparse
import json
import os
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.llms import ROOT

FACTORS = ["model", "mode", "chunk_set", "retriever", "qlang", "doc_lang"]
METRICS = ["answer_correct", "key_fact_recall", "refused", "hallucinated", "correct_refusal", "false_refusal",
           "citation_precision", "citation_recall", "hit", "recall", "mrr", "judge_score", "judge_trap_score",
           "invalid", "trap_unclear", "partial_refusal", "refusal_suspected", "wrong_language", "gold_truncated", "context_truncated",
           "context_recall", "citation_in_context", "ctx_overflow_risk", "reasoning_tokens", "prompt_chars",
           "total_tokens", "prompt_tokens", "completion_tokens", "latency_s", "cost_usd"]


def load_results(run_dir: Path) -> pd.DataFrame:
    df = pd.DataFrame([json.loads(l) for l in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
    for c in METRICS:
        if c in df:
            df[c] = pd.to_numeric(df[c].map(lambda v: np.nan if v is None else float(v)))
    return df


def _ci(v: np.ndarray, n: int, seed: int, label: str) -> tuple[float, float]:
    """Bootstrap 95% CI of the mean. The RNG is seeded per (seed, label), so a group's CI does not change when other groups are added."""
    if len(v) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng([seed, zlib.crc32(label.encode())])
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(df: pd.DataFrame, boot_n: int = 1000, seed: int = 42) -> pd.DataFrame:
    """One row per factor combination: means, bootstrap 95% CI over questions (unpaired; see paired_contrasts for comparisons)."""
    rows = []
    for key, g in df.groupby(FACTORS, sort=True):
        row = dict(zip(FACTORS, key), n=len(g), n_answerable=int(g["answer_correct"].notna().sum()), n_trap=int(g["hallucinated"].notna().sum()))
        for m in (m for m in METRICS if m in g):
            v = g[m].dropna().to_numpy()
            row[m] = float(v.mean()) if len(v) else np.nan
            row[m + "_lo"], row[m + "_hi"] = _ci(v, boot_n, seed, f"{key}|{m}")
        ok = g["answer_correct"].sum()
        row["tokens_per_correct"] = float(g.loc[g["answer_correct"].notna(), "total_tokens"].sum() / ok) if ok else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def paired_contrasts(df: pd.DataFrame, boot_n: int = 1000, seed: int = 42, metrics=("answer_correct", "key_fact_recall", "hallucinated")) -> pd.DataFrame:
    """Paired differences with bootstrap 95% CI over question ids (the same questions are asked in every condition).

    Contrasts: 'rag - no_rag' (per RAG config), 'article - fixed' (chunk sets), 'en - pl' (question language). Pairs are matched on qid
    within the same model and all other factors; qids missing in either condition are dropped (n_pairs says how many remain).
    """
    df = df.assign(config=_label(df))
    rows = []

    def add(contrast, ctx, g, col, a, b):
        for m in metrics:
            if m not in g:
                continue
            p = g.pivot_table(index="qid", columns=col, values=m, aggfunc="mean")
            if a not in p or b not in p:
                continue
            d = (p[a] - p[b]).dropna().to_numpy()
            lo, hi = _ci(d, boot_n, seed, f"{contrast}|{ctx}|{m}")
            rows.append({"contrast": contrast, "context": ctx, "metric": m, "n_pairs": len(d),
                         "mean_diff": float(d.mean()) if len(d) else np.nan, "lo": lo, "hi": hi})

    for (model, qlang), g in df.groupby(["model", "qlang"]):
        for c in sorted(set(g["config"]) - {"no_rag"}):
            add(f"{c} - no_rag", f"{model}/{qlang}", g[g["config"].isin([c, "no_rag"])], "config", c, "no_rag")
    rag = df[df["mode"] == "rag"]
    for key, g in rag.groupby(["model", "retriever", "qlang", "doc_lang"]):
        add("article - fixed", "/".join(key), g, "chunk_set", "article", "fixed")
    for key, g in df.groupby(["model", "config"]):
        add("en - pl", "/".join(key), g, "qlang", "en", "pl")
    return pd.DataFrame(rows, columns=["contrast", "context", "metric", "n_pairs", "mean_diff", "lo", "hi"])


def brief(s: pd.DataFrame) -> str:
    cols = [c for c in FACTORS + ["n", "answer_correct", "hallucinated", "correct_refusal", "trap_unclear", "hit", "total_tokens"] if c in s]
    return s[cols].round(3).to_string(index=False)


def write_summary(run_dir: Path, cfg: dict | None = None) -> pd.DataFrame | None:
    b = (cfg or {}).get("bootstrap", {})
    if not (run_dir / "results.jsonl").is_file() or not (run_dir / "results.jsonl").stat().st_size:
        return None
    df = load_results(run_dir)
    s = summarize(df, b.get("n", 1000), b.get("seed", 42))
    s.to_csv(run_dir / "summary.csv", index=False)
    paired_contrasts(df, b.get("n", 1000), b.get("seed", 42)).to_csv(run_dir / "contrasts.csv", index=False)
    return s


def _label(s: pd.DataFrame) -> pd.Series:
    return s["mode"] + np.where(s["mode"] == "rag", "/" + s["chunk_set"] + "/" + s["retriever"] + "/" + s["doc_lang"], "")


def write_figures(s: pd.DataFrame, fig_dir: Path, run_id: str, contrasts: pd.DataFrame | None = None) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    s = s.assign(config=_label(s))
    out = []

    def save(fig, name):
        p = fig_dir / f"{run_id}_{name}.png"
        fig.tight_layout()
        fig.savefig(p, dpi=130)
        plt.close(fig)
        out.append(p)

    a = s.dropna(subset=["answer_correct"])
    if len(a):
        fig, ax = plt.subplots(figsize=(7, 5))
        for model, g in a.groupby("model"):
            ax.scatter(g["total_tokens"], g["answer_correct"], label=model, s=40)
        ax.set(xlabel="mean total tokens per call", ylabel="answer_correct (mean)", title="Accuracy vs token usage")
        ax.legend(fontsize=7)
        save(fig, "accuracy_vs_tokens")
    t = s.dropna(subset=["hallucinated"])
    if len(t):
        fig, ax = plt.subplots(figsize=(7, 4))
        t.groupby(["config", "model"])["hallucinated"].mean().unstack().plot.bar(ax=ax)
        ax.set(ylabel="hallucination rate on trap questions", title="Answering unanswerable questions", ylim=(0, 1.05))
        ax.tick_params(axis="x", labelsize=7)
        save(fig, "hallucination_by_mode")
    h = s[(s["mode"] == "rag")].dropna(subset=["hit"])
    if len(h):
        fig, ax = plt.subplots(figsize=(7, 4))
        h.assign(c=h["config"] + "/" + h["qlang"]).groupby("c")["hit"].mean().plot.bar(ax=ax)
        ax.set(ylabel="Hit@k", title="Retrieval Hit@k by configuration", ylim=(0, 1.05))
        ax.tick_params(axis="x", labelsize=6)
        save(fig, "retrieval_hit")
    g = None if contrasts is None else contrasts[(contrasts["contrast"] == "en - pl") & (contrasts["metric"] == "answer_correct")]
    if g is not None and len(g):  # paired EN-PL difference per question, with bootstrap 95% CI
        fig, ax = plt.subplots(figsize=(7, 4))
        x = np.arange(len(g))
        ax.bar(x, g["mean_diff"], yerr=[g["mean_diff"] - g["lo"], g["hi"] - g["mean_diff"]], capsize=3)
        ax.set_xticks(x, g["context"], rotation=90)
        ax.set(ylabel="answer_correct EN minus PL (paired, 95% CI)", title="PL vs EN gap")
        ax.tick_params(axis="x", labelsize=6)
        save(fig, "pl_vs_en_gap")
    return out


def log_mlflow(run_dir: Path, s: pd.DataFrame, cfg: dict | None = None) -> None:
    """One MLflow run per summary row (model x config). mlflow is imported lazily."""
    try:
        import mlflow
    except ImportError:
        print("mlflow is not installed; skipping --mlflow (pip install mlflow)")
        return
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI") or f"file:{ROOT / 'mlruns'}")
    mlflow.set_experiment("rag-benchmark")
    for _, r in s.iterrows():
        with mlflow.start_run(run_name=f"{run_dir.name}:{r['model']}:{r['mode']}"):
            mlflow.log_params({**{f: r[f] for f in FACTORS}, "run_id": run_dir.name})
            mlflow.log_metrics({m: float(r[m]) for m in METRICS + ["tokens_per_correct"] if m in r and pd.notna(r[m])})
            mlflow.log_artifact(str(run_dir / "results.jsonl"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Write summary.csv and figures for a benchmark run")
    ap.add_argument("run_id")
    ap.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    a = ap.parse_args(argv)
    run_dir = a.reports_dir / "results" / "runs" / a.run_id
    if not (run_dir / "results.jsonl").is_file():
        print(f"no results.jsonl in {run_dir}")
        return 1
    cfg = yaml.safe_load((ROOT / "configs" / "evaluation.yaml").read_text(encoding="utf-8"))
    s = write_summary(run_dir, cfg)
    if s is None:
        print(f"results.jsonl in {run_dir} is empty (no call succeeded)")
        return 1
    print(brief(s))
    print(f"wrote {run_dir / 'summary.csv'} and contrasts.csv")
    for p in write_figures(s, a.reports_dir / "figures", a.run_id, pd.read_csv(run_dir / "contrasts.csv")):
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
