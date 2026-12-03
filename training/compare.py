"""Head-to-head eval of two models on the same prompts: GLM pairwise judge, both orders.

Inputs are two reviewed eval runs (training.eval_samples + programs.review with --render-dir). Per prompt:
  both builds valid  -> judge both orders; win/loss if they agree, tie otherwise
  one valid          -> the valid one wins (no judge call)
  neither valid      -> tie
Reports A's win rate as (wins + ties/2) / prompts.

Usage:
    uv run python -m training.compare data/eval/dpo_r1.jsonl render/out/eval_dpo_r1 \\
        data/eval/sft_v1_200.jsonl render/out/eval_sft_v1_200 --out data/eval/dpo_r1_vs_sft_v1.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from judge.run import OpenRouterJudge, parse_verdict, prepared_jpeg


def load(run: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, run.with_name(run.stem + "_filtered.jsonl").open())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a", type=Path)
    ap.add_argument("render_a", type=Path)
    ap.add_argument("run_b", type=Path)
    ap.add_argument("render_b", type=Path)
    ap.add_argument("--judge", default="z-ai/glm-5.3-flash")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    a, b = load(args.run_a), load(args.run_b)
    ids = sorted(set(a) & set(b))
    res = {"win": 0, "loss": 0, "tie": 0, "a_only": 0, "b_only": 0, "neither": 0, "judged": 0, "cost": 0.0}
    both = []
    for i in ids:
        va = a[i]["passed"] and (args.render_a / f"{i}.png").exists()
        vb = b[i]["passed"] and (args.render_b / f"{i}.png").exists()
        if va and vb:
            both.append(i)
        elif va:
            res["win"] += 1
            res["a_only"] += 1
        elif vb:
            res["loss"] += 1
            res["b_only"] += 1
        else:
            res["tie"] += 1
            res["neither"] += 1

    cache = Path("render/out/judge_cache")
    cache.mkdir(parents=True, exist_ok=True)

    async def go() -> None:
        judge = OpenRouterJudge(args.judge, 2000, "low")
        sem = asyncio.Semaphore(args.concurrency)

        async def one(i: str) -> None:
            ia = prepared_jpeg(args.render_a / f"{i}.png", 1536, cache)
            ib = prepared_jpeg(args.render_b / f"{i}.png", 1536, cache)
            votes = []
            for x, y, a_label in ((ia, ib, "A"), (ib, ia, "B")):
                async with sem:
                    try:
                        r = await judge.judge(a[i]["prompt"], x, y)
                    except Exception as e:  # noqa: BLE001
                        print(f"  {i}: {e}", file=sys.stderr)
                        votes.append(None)
                        continue
                res["cost"] += r["cost"]
                w = parse_verdict(r["raw"])["winner"]
                votes.append(None if w not in ("A", "B") else w == a_label)
            res["judged"] += 1
            if votes == [True, True]:
                res["win"] += 1
            elif votes == [False, False]:
                res["loss"] += 1
            else:
                res["tie"] += 1

        await asyncio.gather(*(one(i) for i in both))

    asyncio.run(go())
    n = len(ids)
    res["prompts"] = n
    res["win_rate_a"] = round((res["win"] + res["tie"] / 2) / max(n, 1), 4)
    res["cost"] = round(res["cost"], 4)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
