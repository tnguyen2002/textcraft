"""Deduplicate generated prompts and split off a frozen, stratified eval set.

Steps:
  1. exact dedup (case/whitespace/punctuation-insensitive)
  2. near-duplicate removal by embedding cosine similarity (greedy, exact)
  3. stratified eval split by category x size
Writes train.jsonl, eval.jsonl and stats.json next to --out-dir.

Usage:
    uv run python -m prompts.finalize --inp data/prompts/raw.jsonl --out-dir data/prompts
    uv run python -m prompts.finalize ... --embedder tfidf   # no model download, rougher
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", re.sub(r"\s+", " ", text.lower())).strip()


def embed(texts: list[str], method: str) -> np.ndarray:
    if method == "st":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        vecs = model.encode(texts, batch_size=256, show_progress_bar=True, normalize_embeddings=True)
        return np.asarray(vecs, dtype=np.float32)
    if method == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize as l2

        mat = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2).fit_transform(texts)
        # dense is fine up to ~100k short prompts with SVD; keep sparse otherwise
        from sklearn.decomposition import TruncatedSVD

        dense = TruncatedSVD(n_components=256, random_state=0).fit_transform(mat)
        return l2(dense).astype(np.float32)
    raise ValueError(method)


def greedy_near_dedup(vecs: np.ndarray, threshold: float, block: int = 2048) -> list[int]:
    """Keep item i unless it is >= threshold similar to an already-kept item."""
    kept_idx: list[int] = []
    kept = np.zeros((0, vecs.shape[1]), dtype=np.float32)
    for start in range(0, len(vecs), block):
        chunk = vecs[start : start + block]
        if len(kept):
            drop = (chunk @ kept.T).max(axis=1) >= threshold
        else:
            drop = np.zeros(len(chunk), dtype=bool)
        new_rows: list[int] = []
        for j in range(len(chunk)):
            if drop[j]:
                continue
            if new_rows and float((vecs[new_rows] @ chunk[j]).max()) >= threshold:
                continue
            new_rows.append(start + j)
        kept_idx += new_rows
        kept = np.vstack([kept, vecs[new_rows]])
    return kept_idx


def stratified_split(rows: list[dict], n_eval: int, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        strata[(r["category"], r["size"])].append(r)
    total = len(rows)
    eval_rows: list[dict] = []
    for group in strata.values():
        rng.shuffle(group)
        k = max(1, round(n_eval * len(group) / total))
        eval_rows += group[:k]
    rng.shuffle(eval_rows)
    eval_rows = eval_rows[:n_eval]
    eval_ids = {r["id"] for r in eval_rows}
    train_rows = [r for r in rows if r["id"] not in eval_ids]
    return train_rows, eval_rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inp", default="data/prompts/raw.jsonl")
    p.add_argument("--out-dir", default="data/prompts")
    p.add_argument("--embedder", default="st", choices=["st", "tfidf"])
    p.add_argument("--threshold", type=float, default=0.96, help="cosine similarity at/above which a prompt is a near-dup")
    p.add_argument("--n-eval", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rows = [json.loads(l) for l in Path(args.inp).read_text().splitlines() if l.strip()]
    n_raw = len(rows)

    seen: set[str] = set()
    exact = []
    for r in rows:
        key = normalize(r["prompt"])
        if key and key not in seen:
            seen.add(key)
            exact.append(r)

    # numpy 2.x on macOS (Accelerate) emits spurious matmul warnings; check results explicitly instead
    with np.errstate(all="ignore"):
        vecs = embed([r["prompt"] for r in exact], args.embedder)
        if not np.isfinite(vecs).all():
            raise RuntimeError("non-finite embeddings")
        keep = greedy_near_dedup(vecs, args.threshold)
    deduped = [exact[i] for i in keep]

    train, evals = stratified_split(deduped, args.n_eval, args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "eval.jsonl", evals)

    stats = {
        "raw": n_raw,
        "after_exact_dedup": len(exact),
        "after_near_dedup": len(deduped),
        "train": len(train),
        "eval": len(evals),
        "embedder": args.embedder,
        "threshold": args.threshold,
        "by_category": dict(Counter(r["category"] for r in deduped).most_common()),
        "by_size": dict(Counter(r["size"] for r in deduped).most_common()),
        "by_phrasing": dict(Counter(r["phrasing"] for r in deduped).most_common()),
        "by_style": dict(Counter(r["style"] for r in deduped).most_common()),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if not k.startswith("by_")}, indent=2))


if __name__ == "__main__":
    main()
