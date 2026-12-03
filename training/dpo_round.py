"""One on-policy DPO round, local half: pick prompts, then turn sampled candidate pairs into preference data.

  prompts   pick --n training prompts not used for SFT or earlier rounds -> <round>/prompts.jsonl
            (then sample on Modal: training/modal_sample.py ... --out <round>/samples.jsonl)
  pairs     execute both candidates, run the filters, render, judge the survivors pairwise in both orders,
            and write <round>/dpo.jsonl in Halo's DPO format plus <round>/stats.json

Pair rules (PLAN.md §8):
  - both candidates fail (no code / crash / filters)          -> dropped
  - exactly one fails                                          -> the valid one is chosen, no judge call
  - both valid                                                 -> GLM judge, both orders; kept only if
                                                                  the two orders agree
chosen/rejected are the raw sampled replies (the exact text the policy produced), so DPO scores on-policy
tokens. --max-fail-frac caps the share of "one failed" pairs so format errors don't swamp build quality.

Usage:
    uv run python -m training.dpo_round prompts data/dpo/r1 --n 4000 --exclude data/sft/sft_v1/train.jsonl
    uv run python -m training.dpo_round pairs data/dpo/r1
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from collections import Counter
from pathlib import Path

from dsl import execute_many
from filters import check_build
from programs.generate import extract_program, stratified_sample, user_message
from render.client import render_builds


def cmd_prompts(args) -> None:
    used: set[str] = set()
    for path in args.exclude:
        for r in map(json.loads, open(path)):
            used.add(r["id"])
    for prev in Path(args.round).parent.glob("*/prompts.jsonl"):
        if prev.parent != Path(args.round):
            used |= {json.loads(l)["id"] for l in prev.open()}
    rows = [r for r in map(json.loads, open(args.source)) if r["id"] not in used]
    sample = stratified_sample(rows, args.n, args.seed)
    out = Path(args.round) / "prompts.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in sample))
    print(f"{len(rows)} unused prompts; wrote {len(sample)} to {out}")


def cmd_pairs(args) -> None:
    from judge.run import OpenRouterJudge, parse_verdict, prepared_jpeg

    rd = Path(args.round)
    rows = [json.loads(l) for l in (rd / "samples.jsonl").open()]
    builds_dir, render_dir = rd / "builds", Path("render/out") / f"dpo_{rd.name}"
    builds_dir.mkdir(exist_ok=True)

    # 1. execute + filter every candidate
    cands = [(r, k, t) for r in rows for k, t in enumerate(r["samples"][:2])]
    programs = [extract_program(t) or "" for _, _, t in cands]
    results = execute_many(programs)
    status: dict[tuple[str, int], str] = {}
    reasons = Counter()
    for (r, k, _), prog, res in zip(cands, programs, results):
        key = (r["id"], k)
        if not prog:
            status[key] = "nocode"
        elif not res["ok"]:
            status[key] = "error"
            reasons[f"exec: {res['error']['type']}"] += 1
        else:
            chk = check_build(res["build"], r["max_edge"], res["stats"].get("clipped", 0))
            if chk["pass"]:
                status[key] = "ok"
                (builds_dir / f"{r['id']}_{k}.json").write_text(json.dumps(res["build"]))
            else:
                status[key] = "filtered"
                reasons.update(f"filter: {x.split(':')[0][:40]}" for x in chk["reasons"])

    # 2. render candidates of prompts where both are valid
    both = [r for r in rows if status.get((r["id"], 0)) == "ok" and status.get((r["id"], 1)) == "ok"]
    paths = [builds_dir / f"{r['id']}_{k}.json" for r in both for k in (0, 1)]
    failed_render = set(render_builds(paths, render_dir, workers=args.workers))
    both = [r for r in both if not {f"{r['id']}_0", f"{r['id']}_1"} & failed_render]

    # 3. judge both orders
    verdicts: dict[str, list[str | None]] = {}
    cache = Path("render/out/judge_cache")
    cache.mkdir(parents=True, exist_ok=True)
    cost = [0.0]

    async def judge_all() -> None:
        judge = OpenRouterJudge(args.judge, 2000, args.effort)
        sem = asyncio.Semaphore(args.concurrency)

        async def one(r: dict) -> None:
            a = prepared_jpeg(render_dir / f"{r['id']}_0.png", 1536, cache)
            b = prepared_jpeg(render_dir / f"{r['id']}_1.png", 1536, cache)
            out = []
            for x, y, flip in ((a, b, False), (b, a, True)):
                async with sem:
                    try:
                        res = await judge.judge(r["prompt"], x, y)
                    except Exception as e:  # noqa: BLE001
                        print(f"  {r['id']}: {type(e).__name__}: {e}", file=sys.stderr)
                        out.append(None)
                        continue
                cost[0] += res["cost"]
                w = parse_verdict(res["raw"])["winner"]
                out.append({"A": "B", "B": "A"}.get(w, w) if flip else w)  # normalize: "A" = candidate 0
            verdicts[r["id"]] = out

        await asyncio.gather(*(one(r) for r in both))

    asyncio.run(judge_all())

    # 4. build pairs
    rng = random.Random(0)
    judged, onefail, kinds = [], [], Counter()
    for r in rows:
        s0, s1 = status.get((r["id"], 0)), status.get((r["id"], 1))
        if s0 == "ok" and s1 == "ok":
            v = verdicts.get(r["id"], [])
            if len(v) == 2 and v[0] == v[1] and v[0] in ("A", "B"):
                c = 0 if v[0] == "A" else 1
                judged.append((r, c, 1 - c))
                kinds["judged"] += 1
            else:
                kinds["judge_inconsistent"] += 1
        elif (s0 == "ok") != (s1 == "ok"):
            c = 0 if s0 == "ok" else 1
            onefail.append((r, c, 1 - c))
            kinds["one_failed"] += 1
        else:
            kinds["both_failed"] += 1
    cap = int(args.max_fail_frac * len(judged) / (1 - args.max_fail_frac)) if args.max_fail_frac < 1 else len(onefail)
    rng.shuffle(onefail)
    pairs = judged + onefail[:cap]
    rng.shuffle(pairs)
    with (rd / "dpo.jsonl").open("w") as f:
        for r, c, x in pairs:
            f.write(json.dumps({"id": r["id"],
                                "prompt": [{"role": "user", "content": user_message(r)}],
                                "chosen": [{"role": "assistant", "content": r["samples"][c]}],
                                "rejected": [{"role": "assistant", "content": r["samples"][x]}]}) + "\n")
    cand_status = Counter(status.values())
    stats = {"prompts": len(rows), "candidates": dict(cand_status),
             "valid_rate": cand_status["ok"] / max(len(cands), 1), "pairs": dict(kinds),
             "written": len(pairs), "one_failed_used": min(cap, len(onefail)), "judge_cost": round(cost[0], 4),
             "failure_reasons": dict(reasons.most_common(15))}
    (rd / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("round")
    p.add_argument("--n", type=int, default=4000)
    p.add_argument("--source", default="data/prompts/train.jsonl")
    p.add_argument("--exclude", nargs="*", default=[])
    p.add_argument("--seed", type=int, default=0)
    q = sub.add_parser("pairs")
    q.add_argument("round")
    q.add_argument("--judge", default="z-ai/glm-5.3-flash")
    q.add_argument("--effort", default="low")
    q.add_argument("--concurrency", type=int, default=24)
    q.add_argument("--workers", type=int, default=6)
    q.add_argument("--max-fail-frac", type=float, default=0.3)
    args = ap.parse_args()
    {"prompts": cmd_prompts, "pairs": cmd_pairs}[args.cmd](args)


if __name__ == "__main__":
    main()
