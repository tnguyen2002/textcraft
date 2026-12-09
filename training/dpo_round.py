"""The DPO round (one, on the SFT model; PLAN.md §8), local half: pick prompts, then turn sampled candidate
pairs into preference data.

  prompts   pick --n training prompts not used for SFT (or by other runs under data/dpo/) -> <round>/prompts.jsonl
            (then sample from the SFT model on Modal: training/modal_sample.py --model checkpoints/sft_v1
             ... --out <round>/samples.jsonl)
  pairs     execute the candidates, grade the ones that run with the GRPO grader (judge/grade.py),
            and write <round>/dpo.jsonl in Halo's DPO format plus <round>/stats.json

Pair rules (PLAN.md §8):
  - 2 or more valid candidates: each is graded 0-100 by judge/grade.py (the same grader as GRPO's reward);
    best vs worst becomes a pair if their grades differ by at least --min-gap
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dsl import execute_many
from programs.generate import extract_program, stratified_sample
from mc.server import grid_of, request_text, time_limit_of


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
    from judge.grade import Judge, grade

    rd = Path(args.round)
    rows = [json.loads(l) for l in (rd / "samples.jsonl").open()]
    n_cand = max(len(r["samples"]) for r in rows)
    builds_dir = rd / "builds"
    builds_dir.mkdir(exist_ok=True)
    cost = {"grade": 0.0}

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

    # 2. grade every valid candidate of prompts with >= 2 valid candidates with the GRPO grader (judge/grade.py):
    #    it looks at the build (five pictures, then up to --looks more views it asks for) and scores it 0-100
    multi = [r for r in rows if len(valid(r)) >= 2]
    scores: dict[tuple[str, int], float | None] = {}
    saved_path = rd / "grades.json"  # grader scores, so pairs can be rebuilt with new settings for free
    if saved_path.exists():
        scores = {(k.rsplit("_", 1)[0], int(k.rsplit("_", 1)[1])): v
                  for k, v in json.loads(saved_path.read_text())["scores"].items()}
        print(f"reusing {len(scores)} saved grades from {saved_path}")
    todo = [(r, k) for r in multi for k in valid(r) if (r["id"], k) not in scores]
    if todo:
        judge = Judge(args.judge, args.effort)
        grades_dir = rd / "grades"  # each grading's pictures, trace.json and trace.html (browse: python -m judge.viewer)

        def one(item: tuple[dict, int]) -> None:
            r, k = item
            build = json.loads((builds_dir / f"{r['id']}_{k}.json").read_text())
            try:
                res = grade(judge, r["prompt"], build, extract_program(r["samples"][k]) or "",
                            grades_dir / f"{r['id']}_{k}", looks=args.looks, grid=grid_of(r.get("max_edge", 64)))
            except Exception as e:  # noqa: BLE001
                print(f"  {r['id']}_{k}: {type(e).__name__}: {e}", file=sys.stderr)
                return
            cost["grade"] += res.get("cost") or 0.0
            scores[(r["id"], k)] = res.get("score")

        print(f"grading {len(todo)} builds with {args.judge} ({args.looks} looks each at most)")
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(one, todo))
        saved_path.write_text(json.dumps({"scores": {f"{a}_{b}": v for (a, b), v in scores.items()}}))

    # 3. pick best vs worst by grade, when the gap is wide enough to trust
    picks: dict[str, tuple[int, int]] = {}  # prompt -> (chosen, rejected)
    for r in multi:
        sv = sorted((scores[(r["id"], k)], k) for k in valid(r) if scores.get((r["id"], k)) is not None)
        if len(sv) >= 2 and sv[-1][0] - sv[0][0] >= args.min_gap:
            picks[r["id"]] = (sv[-1][1], sv[0][1])

    # 5. build pairs
    rng = random.Random(0)
    judged, onefail, kinds = [], [], Counter()
    for r in rows:
        v = valid(r)
        bad = [k for k in range(len(r["samples"])) if status.get((r["id"], k)) in ("nocode", "error", "filtered")]
        if r["id"] in picks:
            c, x = picks[r["id"]]
            # counter DPO's drift toward longer replies: skip wins by a much longer program
            if args.max_len_ratio and len(r["samples"][c]) > args.max_len_ratio * len(r["samples"][x]):
                kinds["too_long_chosen"] += 1
                continue
            judged.append((r, c, x))
            kinds["graded"] += 1
            continue
        if len(v) >= 2:
            kinds["grades_close" if all(scores.get((r["id"], k)) is not None for k in v) else "not_graded"] += 1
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
             "grade_cost": round(cost["grade"], 4),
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
    q.add_argument("--judge", default="z-ai/glm-5.3-flash", help="the grader's model (judge/grade.py)")
    q.add_argument("--effort", default="low")
    q.add_argument("--looks", type=int, default=4, help="extra views the grader may ask for per build")
    q.add_argument("--min-gap", type=float, default=10,
                   help="keep best vs worst only if their grades (0-100) differ by at least this much")
    q.add_argument("--workers", type=int, default=8, help="builds graded at once")
    q.add_argument("--max-fail-frac", type=float, default=0.3)
    q.add_argument("--max-len-ratio", type=float, default=0,
                   help="drop judged pairs whose chosen reply is more than this many times longer than the rejected "
                        "(0 = off; 1.3 cost quality in the old round 4)")
    args = ap.parse_args()
    {"prompts": cmd_prompts, "pairs": cmd_pairs}[args.cmd](args)


if __name__ == "__main__":
    main()
