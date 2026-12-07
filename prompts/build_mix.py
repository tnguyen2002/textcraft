"""Assemble the distillation prompt set from the mix in prompts.taxonomy.MIX_V2.

The five new kinds come from --new (prompts.generate --mix v2), after exact and near-duplicate removal. The
"structure" kind is drawn from the existing pool (--pool), which is already deduplicated. For each (kind, size)
cell the mix's count goes to train.jsonl; what is left over of the new kinds, and a draw from --pool-eval for
structures, makes eval.jsonl, in the same proportions. Train and eval never share a prompt.

Usage:
    uv run python -m prompts.build_mix --new data/prompts/v2_raw.jsonl --out-dir data/prompts/v2
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from prompts.finalize import embed, greedy_near_dedup, normalize, write_jsonl
from prompts.taxonomy import MIX_V2, PHRASING_V2


def read(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def by_phrasing(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    """n rows with phrasings in PHRASING_V2's proportions (the pool has its own, older proportions)."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["phrasing"]].append(r)
    out: list[dict] = []
    for name, w in PHRASING_V2.items():
        rng.shuffle(groups[name])
        out += groups[name][: round(n * w)]
    rest = [r for r in rows if r["id"] not in {x["id"] for x in out}]
    rng.shuffle(rest)
    return (out + rest)[:n] if len(out) < n else out[:n]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--new", default="data/prompts/v2_raw.jsonl")
    p.add_argument("--pool", default="data/prompts/train.jsonl")
    p.add_argument("--pool-eval", default="data/prompts/eval.jsonl")
    p.add_argument("--out-dir", default="data/prompts/v2")
    p.add_argument("--n-eval", type=int, default=500)
    p.add_argument("--embedder", default="st", choices=["st", "tfidf"])
    p.add_argument("--threshold", type=float, default=0.96)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = random.Random(args.seed)

    raw = read(args.new)
    seen: set[str] = set()
    exact = []
    for r in raw:
        key = normalize(r["prompt"])
        if key and key not in seen:
            seen.add(key)
            exact.append(r)
    with np.errstate(all="ignore"):
        vecs = embed([r["prompt"] for r in exact], args.embedder)
        new = [exact[i] for i in greedy_near_dedup(vecs, args.threshold)]

    total = sum(sum(sizes.values()) for sizes in MIX_V2.values())
    train, evals, short = [], [], {}
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for r in new:
        cells[(r["kind"], r["size"])].append(r)
    for kind, sizes in MIX_V2.items():
        for size, n in sizes.items():
            n_eval = max(1, round(args.n_eval * n / total))
            if kind == "structure":
                pool = [{**r, "kind": "structure"} for r in read(args.pool) if r["size"] == size]
                got = by_phrasing(pool, n, rng)
                ev = [{**r, "kind": "structure"} for r in read(args.pool_eval) if r["size"] == size]
                rng.shuffle(ev)
                train += got
                evals += ev[:n_eval]
            else:
                rows = cells[(kind, size)]
                rng.shuffle(rows)
                got = rows[:n]
                train += got
                evals += rows[n:n + n_eval]
            if len(got) < n:
                short[f"{kind}/{size}"] = n - len(got)
    rng.shuffle(train)
    rng.shuffle(evals)
    assert not {r["id"] for r in train} & {r["id"] for r in evals}

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "eval.jsonl", evals)

    def table(rows: list[dict]) -> dict:
        return {"n": len(rows),
                "by_kind": dict(Counter(r["kind"] for r in rows).most_common()),
                "by_size": dict(Counter(r["size"] for r in rows).most_common()),
                "by_phrasing": dict(Counter(r["phrasing"] for r in rows).most_common())}

    stats = {"new_raw": len(raw), "new_after_exact_dedup": len(exact), "new_after_near_dedup": len(new),
             "short_cells": short, "train": table(train), "eval": table(evals)}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
