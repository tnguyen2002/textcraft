"""The DPO round (one, on the SFT model; PLAN.md §8), local half: pick prompts, then turn sampled candidate
pairs into preference data.

  prompts   pick --n training prompts not used for SFT (or by other runs under data/dpo/) -> <round>/prompts.jsonl
            (then sample from the SFT model on Modal: training/modal_sample.py --model checkpoints/sft_v1
             ... --out <round>/samples.jsonl)
  pairs     execute both candidates, render, judge the survivors pairwise in both orders,
            and write <round>/dpo.jsonl in Halo's DPO format plus <round>/stats.json

Pair rules (PLAN.md §8):
  - with 2 candidates: both valid -> GLM pairwise judge, both orders, kept only if the orders agree
  - with >2 candidates: valid ones get absolute 1-10 scores; best vs worst (if their scores differ) then
    goes to the pairwise judge as above (larger quality gaps give a clearer signal)
  - some valid, some failed (and no judged pair) -> best valid vs a failed one, no judge call
  - all failed -> dropped
chosen/rejected are the raw sampled replies (the exact text the SFT policy produced), so DPO scores on-policy
tokens. --max-fail-frac caps the share of "one failed" pairs so format errors don't swamp build quality.

Usage:
    uv run python -m training.dpo_round prompts data/dpo/r1 --n 4000 --exclude data/sft/sft_v1/train.jsonl
    uv run python -m training.dpo_round prompts data/dpo/m1 --n 2500 --source data/prompts/v2/train_detailed.jsonl --mix dataset
    uv run python -m training.dpo_round pairs data/dpo/r1
    modal run training/modal_dpo.py --round r1 --out dpo_r1        # trains checkpoints/sft_v1 on the pairs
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
from mc.server import grid_of, request_text, time_limit_of
from programs.generate import extract_program, stratified_sample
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
    if args.mix == "dataset":  # a plain random sample keeps the source's own mixture (prompt set v2's kinds and sizes)
        sample = random.Random(args.seed).sample(rows, min(args.n, len(rows)))
    else:  # even over (category, size) groups
        sample = stratified_sample(rows, args.n, args.seed)
    out = Path(args.round) / "prompts.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in sample))
    print(f"{len(rows)} unused prompts; wrote {len(sample)} to {out}")


def cmd_pairs(args) -> None:
    from judge.run import OpenRouterJudge, parse_verdict, prepared_jpeg
    from judge.score import Scorer

    rd = Path(args.round)
    rows = [json.loads(l) for l in (rd / "samples.jsonl").open()]
    n_cand = max(len(r["samples"]) for r in rows)
    builds_dir, render_dir = rd / "builds", Path("render/out") / f"dpo_{rd.name}"
    builds_dir.mkdir(exist_ok=True)
    cache = Path("render/out/judge_cache")
    cache.mkdir(parents=True, exist_ok=True)
    cost = {"score": 0.0, "pair": 0.0}

    # 1. execute + filter every candidate, each on its request's grid (64, or 128 for xlarge)
    cands = [(r, k, t) for r in rows for k, t in enumerate(r["samples"])]
    programs = [extract_program(t) or "" for _, _, t in cands]
    grids = [grid_of(r.get("max_edge", 64)) for r, _, _ in cands]
    results = [None] * len(cands)
    for grid in sorted(set(grids)):
        idx = [i for i, g in enumerate(grids) if g == grid]
        for i, res in zip(idx, execute_many([programs[i] for i in idx], size=grid, time_limit=time_limit_of(grid))):
            results[i] = res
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
            status[key] = "ok"
            (builds_dir / f"{r['id']}_{k}.json").write_text(json.dumps(res["build"]))

    def valid(r: dict) -> list[int]:
        return [k for k in range(len(r["samples"])) if status.get((r["id"], k)) == "ok"]

    # 2. render every valid candidate of prompts with >= 2 valid candidates
    multi = [r for r in rows if len(valid(r)) >= 2]
    paths = [builds_dir / f"{r['id']}_{k}.json" for r in multi for k in valid(r)]
    for name in render_builds(paths, render_dir, workers=args.workers):
        rid, k = name.rsplit("_", 1)
        status[(rid, int(k))] = "render_failed"

    # 3. with more than 2 candidates: absolute scores pick best vs worst
    scores: dict[tuple[str, int], int | None] = {}
    saved_path = rd / "judgments.json"  # GLM scores + verdicts, so pairs can be rebuilt with new settings for free
    saved = json.loads(saved_path.read_text()) if saved_path.exists() else None
    if saved:
        scores = {(k.rsplit("_", 1)[0], int(k.rsplit("_", 1)[1])): v for k, v in saved["scores"].items()}
        print(f"reusing {len(scores)} saved scores and {len(saved['verdicts'])} verdicts from {saved_path}")
    if n_cand > 2 and not saved:
        async def score_all() -> None:
            scorer = Scorer(args.judge, args.effort, 2000)
            sem = asyncio.Semaphore(args.concurrency)

            async def one(r: dict, k: int) -> None:
                async with sem:
                    try:
                        res = await scorer.score(r["prompt"], prepared_jpeg(render_dir / f"{r['id']}_{k}.png", 1536, cache))
                    except Exception as e:  # noqa: BLE001
                        print(f"  {r['id']}_{k}: {type(e).__name__}: {e}", file=sys.stderr)
                        return
                cost["score"] += res["cost"]
                scores[(r["id"], k)] = res["score"]

            await asyncio.gather(*(one(r, k) for r in multi for k in valid(r)))

        asyncio.run(score_all())
    picks: dict[str, tuple[int, int]] = {}  # prompt -> (candidate a, candidate b) to compare pairwise
    for r in multi:
        v = valid(r)
        if len(v) < 2:
            continue
        if n_cand <= 2:
            picks[r["id"]] = (v[0], v[1])
            continue
        sv = sorted((scores[(r["id"], k)], k) for k in v if scores.get((r["id"], k)) is not None)
        if len(sv) >= 2 and sv[-1][0] > sv[0][0]:
            picks[r["id"]] = (sv[-1][1], sv[0][1])  # best by score, worst by score

    # 4. pairwise judge both orders on the picked pair
    verdicts: dict[str, list[str | None]] = {}

    async def judge_all() -> None:
        judge = OpenRouterJudge(args.judge, 2000, args.effort, system=Path(args.judge_prompt).read_text())
        sem = asyncio.Semaphore(args.concurrency)
        byid = {r["id"]: r for r in rows}

        async def one(rid: str, ka: int, kb: int) -> None:
            a = prepared_jpeg(render_dir / f"{rid}_{ka}.png", 1536, cache)
            b = prepared_jpeg(render_dir / f"{rid}_{kb}.png", 1536, cache)
            out = []
            for x, y, flip in ((a, b, False), (b, a, True)):
                async with sem:
                    try:
                        res = await judge.judge(byid[rid]["prompt"], x, y)
                    except Exception as e:  # noqa: BLE001
                        print(f"  {rid}: {type(e).__name__}: {e}", file=sys.stderr)
                        out.append(None)
                        continue
                cost["pair"] += res["cost"]
                w = parse_verdict(res["raw"])["winner"]
                out.append({"A": "B", "B": "A"}.get(w, w) if flip else w)  # normalize: "A" = candidate ka
            verdicts[rid] = out

        await asyncio.gather(*(one(rid, ka, kb) for rid, (ka, kb) in picks.items()))

    if saved:
        verdicts = saved["verdicts"]
    else:
        asyncio.run(judge_all())
        saved_path.write_text(json.dumps({"scores": {f"{a}_{b}": v for (a, b), v in scores.items()},
                                          "verdicts": verdicts}))

    # 5. build pairs
    rng = random.Random(0)
    judged, onefail, kinds = [], [], Counter()
    for r in rows:
        v = valid(r)
        bad = [k for k in range(len(r["samples"])) if status.get((r["id"], k)) in ("nocode", "error", "filtered")]
        if r["id"] in picks:
            ka, kb = picks[r["id"]]
            vv = verdicts.get(r["id"], [])
            if len(vv) == 2 and vv[0] == vv[1] and vv[0] in ("A", "B"):
                c, x = (ka, kb) if vv[0] == "A" else (kb, ka)
                # counter DPO's drift toward longer replies: skip wins by a much longer program
                if args.max_len_ratio and len(r["samples"][c]) > args.max_len_ratio * len(r["samples"][x]):
                    kinds["too_long_chosen"] += 1
                    continue
                judged.append((r, c, x))
                kinds["judged"] += 1
                continue
            kinds["judge_neither" if vv and all(v == "neither" for v in vv)  # both builds miss the request: dropped
                  else "judge_inconsistent" if len(vv) == 2 else "not_judged"] += 1
        elif len(v) >= 2:
            kinds["scores_tied"] += 1
        if v and bad and r["id"] not in picks:
            best = max(v, key=lambda k: scores.get((r["id"], k)) or 0)
            onefail.append((r, best, rng.choice(bad)))
            kinds["valid_vs_failed"] += 1
        elif not v:
            kinds["all_failed"] += 1
    cap = int(args.max_fail_frac * len(judged) / (1 - args.max_fail_frac)) if args.max_fail_frac < 1 else len(onefail)
    rng.shuffle(onefail)
    pairs = judged + onefail[:cap]
    rng.shuffle(pairs)
    with (rd / "dpo.jsonl").open("w") as f:
        for r, c, x in pairs:
            f.write(json.dumps({"id": r["id"],
                                "prompt": ([{"role": "system", "content": r["system"]}] if r.get("system") else [])
                                          + [{"role": "user", "content": request_text(r)}],
                                "chosen": [{"role": "assistant", "content": r["samples"][c]}],
                                "rejected": [{"role": "assistant", "content": r["samples"][x]}]}) + "\n")
    cand_status = Counter(status.values())
    stats = {"prompts": len(rows), "candidates_per_prompt": n_cand, "candidates": dict(cand_status),
             "valid_rate": cand_status["ok"] / max(len(cands), 1), "pairs": dict(kinds),
             "written": len(pairs), "valid_vs_failed_used": min(cap, len(onefail)),
             "score_cost": round(cost["score"], 4), "judge_cost": round(cost["pair"], 4),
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
    p.add_argument("--mix", choices=("even", "dataset"), default="even",
                   help="even over (category, size) groups, or the source's own mixture")
    q = sub.add_parser("pairs")
    q.add_argument("round")
    q.add_argument("--judge", default="z-ai/glm-5.3-flash")
    q.add_argument("--judge-prompt", default="judge/prompts/dpo_judge.txt",
                   help="the pairwise judge's system prompt: the DPO judge, tuned on hand picks; it answers \"neither\" "
                        "when both builds miss the request, which drops the pair (judge/run.py's SYSTEM is untouched)")
    q.add_argument("--effort", default="low")
    q.add_argument("--concurrency", type=int, default=24)
    q.add_argument("--workers", type=int, default=6)
    q.add_argument("--max-fail-frac", type=float, default=0.3)
    q.add_argument("--max-len-ratio", type=float, default=0,
                   help="drop judged pairs whose chosen reply is more than this many times longer than the rejected "
                        "(0 = off; 1.3 cost quality in the old round 4)")
    args = ap.parse_args()
    {"prompts": cmd_prompts, "pairs": cmd_pairs}[args.cmd](args)


if __name__ == "__main__":
    main()
