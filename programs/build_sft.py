"""Build the SFT dataset from a teacher run: filtered, judge-scored programs -> chat rows for Halo.

Keeps programs that executed and passed the filters, then the top --keep fraction by judge score (ties broken
by fewer repair attempts). Each row is one conversation in Halo's SFT format:

    {"prompt": [{"role": "user", "content": <user_message>}, {"role": "assistant", "content": "```python\\n...\\n```"}]}

No system prompt: the SFT'd student writes DSL programs without the spec in context (programs.student
--no-system). The user turn is exactly programs.generate.user_message, so sampling matches training.
A small held-out split is written for eval loss.

Usage:
    uv run python -m programs.build_sft data/programs/sft_v1.jsonl --scores data/programs/sft_v1_scores.jsonl \\
        --out data/sft/sft_v1
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from programs.generate import user_message


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--keep", type=float, default=0.6, help="fraction of scored builds to keep")
    ap.add_argument("--min-score", type=int, default=4, help="never keep builds scored below this")
    ap.add_argument("--val", type=int, default=200, help="rows held out for eval loss")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    runs = {r["id"]: r for r in map(json.loads, args.run.open())}
    filtered = {r["id"]: r for r in map(json.loads, args.run.with_name(args.run.stem + "_filtered.jsonl").open())}
    scores = {r["id"]: r["score"] for r in map(json.loads, args.scores.open()) if r["score"] is not None}

    cands = [i for i in scores if filtered.get(i, {}).get("passed") and runs[i]["ok"]]
    cands.sort(key=lambda i: (-scores[i], len(runs[i]["attempts"])))
    n_keep = int(len(cands) * args.keep)
    kept = [i for i in cands[:n_keep] if scores[i] >= args.min_score]
    cutoff = scores[kept[-1]] if kept else None

    rows = []
    for i in kept:
        r = runs[i]
        rows.append({"id": i, "category": r["category"], "size": r["size"], "score": scores[i],
                     "prompt": [{"role": "user", "content": user_message(r)},
                                {"role": "assistant", "content": f"```python\n{r['program'].strip()}\n```"}]})
    random.Random(args.seed).shuffle(rows)
    val, train = rows[: args.val], rows[args.val:]
    args.out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val)):
        (args.out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in part))

    print(f"{len(runs)} programs, {len(cands)} passed filters and were scored, kept {len(kept)} "
          f"(top {args.keep:.0%}, score >= {cutoff})")
    print("score distribution (all scored):", dict(sorted(Counter(scores[i] for i in cands).items())))
    print("kept by size:", dict(Counter(runs[i]["size"] for i in kept)))
    print("kept by category:", dict(Counter(runs[i]["category"] for i in kept).most_common()))
    print(f"wrote {args.out}/train.jsonl ({len(train)}) and val.jsonl ({len(val)})")


if __name__ == "__main__":
    main()
