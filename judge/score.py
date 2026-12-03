"""Absolute (pointwise) VLM scores for single builds: 1-10 against the build request.

Used to rank teacher programs for SFT (PLAN.md §5: keep the top ~50-60%). Each build is its rendered 5-view
sheet. Results are appended to --out (resumable), one row per build id.

Modes:
  --run RUN.jsonl      score every build from a programs.generate run that passed the filters
                       (needs RUN_filtered.jsonl from programs.review and sheets in --render-dir)
  --pairs PAIRS.jsonl  validation: score both builds of each known-winner pair and report how often the
                       good build gets the higher score (ties counted separately)

Usage:
    uv run python -m judge.score --pairs data/judge/pairs_v1/pairs.jsonl --out data/judge/results/score_glm.jsonl
    uv run python -m judge.score --run data/programs/sft_v1.jsonl --render-dir render/out/sft_v1 \\
        --out data/programs/sft_v1_scores.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

from judge.run import b64, find_sheet, prepared_jpeg

SYSTEM = """You rate Minecraft builds that were made from a player's text request. You will see one build as a single image with 5 views of it: four angled corner views and one top-down view.

The build is automatically framed to fill its views, so how large it looks on screen tells you nothing about its real size. A bigger or busier build is not better by itself.

Judge in this order of importance:
1. Prompt adherence: does it build what was asked (the right structure, features, materials, colors and counts)?
2. Structural coherence: does it look like a real, intact build? Penalize holes, missing pieces, floating blocks, broken or distorted proportions, and random clashing materials.
3. Detail and craft: depth in walls, sensible material choices, stairs/slabs/fences/windows used for shape and trim.
4. Aesthetics.

Score from 1 to 10:
1-2  not what was asked, or broken/garbled
3-4  recognizably the right kind of thing, but crude (a plain box or blob) or clearly damaged
5-6  right structure with the main requested features, plain or with noticeable flaws
7-8  clearly matches the request, coherent, with good detail and materials
9-10 excellent: matches every part of the request with real craft; rare

Reply with JSON only, no other text:
{"reasoning": "<1-3 short sentences>", "score": <integer 1-10>}"""


def parse_score(text: str) -> int | None:
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text, re.DOTALL))):
        try:
            s = json.loads(m.group(0)).get("score")
        except (json.JSONDecodeError, AttributeError):
            continue
        if isinstance(s, (int, float)) and 1 <= s <= 10:
            return int(round(s))
    m = re.search(r'score"?\s*[:=]\s*(\d+)', text)
    return int(m.group(1)) if m and 1 <= int(m.group(1)) <= 10 else None


class Scorer:
    def __init__(self, model: str, effort: str, max_tokens: int) -> None:
        import openai

        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            sys.exit("OPENROUTER_API_KEY is not set")
        self.client = openai.AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, max_retries=5,
                                         timeout=600)
        self.model, self.effort, self.max_tokens = model, effort, max_tokens

    async def score(self, prompt: str, img: Path) -> dict:
        content = [{"type": "text", "text": f"Build request: {prompt}\n\nRate this build."},
                   {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64(img)}"}}]
        resp = await self.client.chat.completions.create(
            model=self.model, max_tokens=self.max_tokens, temperature=0.0,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
            extra_body={"reasoning": {"effort": self.effort}, "usage": {"include": True}},
        )
        if not resp.choices:
            raise RuntimeError(f"empty response: {getattr(resp, 'error', None)}")
        raw = resp.choices[0].message.content or ""
        return {"raw": raw, "score": parse_score(raw), "cost": float(getattr(resp.usage, "cost", 0.0) or 0.0)}


def jobs_from_pairs(path: Path, image_dirs: list[Path]) -> list[dict]:
    jobs, seen = [], set()
    for p in map(json.loads, path.open()):
        for build in (p["good"], p["bad"]):
            key = Path(build).stem
            if key not in seen:
                seen.add(key)
                jobs.append({"id": key, "prompt": p["prompt"], "sheet": find_sheet(build, image_dirs)})
    return jobs


def jobs_from_run(run: Path, render_dir: Path) -> list[dict]:
    filtered = run.with_name(run.stem + "_filtered.jsonl")
    jobs = []
    for r in map(json.loads, filtered.open()):
        sheet = render_dir / f"{r['id']}.png"
        if r["passed"] and sheet.exists():
            jobs.append({"id": r["id"], "prompt": r["prompt"], "sheet": sheet})
    return jobs


def pair_report(pairs_path: Path, scores: dict[str, int | None]) -> None:
    by = {}
    for p in map(json.loads, pairs_path.open()):
        g, b = scores.get(Path(p["good"]).stem), scores.get(Path(p["bad"]).stem)
        k = p["type"] if p["type"] != "degradation" else f"degradation/{p['level']}"
        d = by.setdefault(k, [0, 0, 0, 0])  # higher, tie, lower, missing
        d[3 if g is None or b is None else 0 if g > b else 1 if g == b else 2] += 1
    print(f"{'group':22s} good>bad   tie  good<bad")
    tot = [0, 0, 0, 0]
    for k in sorted(by):
        d = by[k]
        n = max(d[0] + d[1] + d[2], 1)
        tot = [a + b for a, b in zip(tot, d)]
        print(f"{k:22s} {d[0] / n:7.0%} {d[1] / n:6.0%} {d[2] / n:8.0%}  (n={n})")
    n = max(tot[0] + tot[1] + tot[2], 1)
    print(f"{'all':22s} {tot[0] / n:7.0%} {tot[1] / n:6.0%} {tot[2] / n:8.0%}  (n={n}, missing {tot[3]})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pairs", type=Path)
    src.add_argument("--run", type=Path)
    ap.add_argument("--render-dir", type=Path)
    ap.add_argument("--image-dirs", type=Path, nargs="+",
                    default=[Path("render/out/teacher_deepseek"), Path("render/out/pairs_v1")])
    ap.add_argument("--model", default="z-ai/glm-5.3-flash")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--image-width", type=int, default=1536)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--budget", type=float, default=None, help="stop starting new requests after this many $")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    jobs = jobs_from_pairs(args.pairs, args.image_dirs) if args.pairs else jobs_from_run(args.run, args.render_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"]: json.loads(l)["score"] for l in args.out.open()} if args.out.exists() else {}
    todo = [j for j in jobs if j["id"] not in done]
    print(f"{args.model}: {len(jobs)} builds, {len(todo)} to score", flush=True)

    cache = Path("render/out/judge_cache")
    cache.mkdir(parents=True, exist_ok=True)
    stats = {"n": 0, "cost": 0.0, "unparsed": 0, "err": 0}
    t0 = time.time()

    async def go() -> None:
        scorer = Scorer(args.model, args.effort, args.max_tokens)
        sem = asyncio.Semaphore(args.concurrency)

        async def one(job: dict) -> None:
            async with sem:
                if args.budget is not None and stats["cost"] >= args.budget:
                    return
                img = prepared_jpeg(job["sheet"], args.image_width, cache)
                try:
                    res = await scorer.score(job["prompt"], img)
                except Exception as e:  # noqa: BLE001 - log and continue; resumable
                    stats["err"] += 1
                    print(f"  {job['id']}: {type(e).__name__}: {e}", file=sys.stderr)
                    return
            done[job["id"]] = res["score"]
            with args.out.open("a") as f:
                f.write(json.dumps({"id": job["id"], "score": res["score"], "judge": args.model,
                                    "raw": res["raw"][-1500:], "cost": round(res["cost"], 6)}) + "\n")
            stats["n"] += 1
            stats["cost"] += res["cost"]
            stats["unparsed"] += int(res["score"] is None)
            if stats["n"] % 100 == 0:
                print(f"  {stats['n']}/{len(todo)}  ${stats['cost']:.3f}  unparsed {stats['unparsed']}  "
                      f"{(time.time() - t0) / stats['n']:.2f}s/build", flush=True)

        await asyncio.gather(*(one(j) for j in todo))

    if todo:
        asyncio.run(go())
    n = max(stats["n"], 1)
    print(f"done: {stats['n']} scored, {stats['err']} errors, {stats['unparsed']} unparsed, ${stats['cost']:.3f} "
          f"(${stats['cost'] / n * 1000:.2f} per 1k)")
    if args.pairs:
        pair_report(args.pairs, done)


if __name__ == "__main__":
    main()
