"""Have Claude write DSL build programs for prompts; execute each one, with an optional repair turn.

One request per prompt. The system prompt (instructions + dsl/spec.md) is identical across requests and
marked for caching. If a program fails to execute, the error is sent back for up to --repair fix attempts.
Output is appended to JSONL (resumable: prompts already in --out are skipped); successful builds are
written to <out stem>_builds/<id>.json.

Usage:
    uv run python -m programs.generate --prompts data/prompts/eval.jsonl --n 100 --out data/programs/trial.jsonl
    uv run python -m programs.generate --n 3 --dry-run     # print one request, no API call
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import anthropic

from dsl import execute

MODEL = "claude-opus-5-5"
# USD per 1M tokens: input, output, cache read, cache write (5-min TTL). Thinking bills as output.
PRICES = {"claude-opus-5-5": (4.0, 20.0, 0.20, 5.0)}
SPEC = (Path(__file__).resolve().parent.parent / "dsl" / "spec.md").read_text()

SYSTEM = f"""You are an expert Minecraft builder. You turn a player's build request into a short Python program in the building DSL documented below. The program is executed to produce the build, which is then rendered and judged on:
1. Prompt adherence: the right structure, features, materials, colors and counts.
2. Structural coherence: it looks like a real, sturdy build. Everything connects to the ground or to the structure, proportions are sensible, and enclosed spaces are enclosed.
3. Detail and craft: depth in walls (not flat planes), varied but harmonious materials, stairs/slabs/fences/trapdoors used for shape and trim, windows, doors, lighting.
4. Aesthetics.

Rules:
- The whole build must fit inside the size limit given with the request (its maximum edge, in blocks, on every axis). Use most of that space for large requests; keep small requests small.
- Center the footprint near x = 32, z = 32, and start at y = 0 (y = 0 is the first layer above the ground). Nothing should float: every part should rest on the ground or attach to the structure.
- Use only functions, blocks and block states from the reference. Prefer loops and helper functions over long lists of place() calls.
- Keep the program under ~200 lines.

Reply with brief notes on your plan (a few lines at most), then the complete program in a single ```python code block. Nothing after the code block.

{SPEC}"""

CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


def user_message(rec: dict) -> str:
    return (f"Build request: {rec['prompt']}\n\n"
            f"Size limit: {rec['size']} build, maximum edge {rec['max_edge']} blocks "
            f"(the build must fit in a {rec['max_edge']}×{rec['max_edge']}×{rec['max_edge']} box).")


def extract_program(text: str) -> str | None:
    blocks = CODE_RE.findall(text)
    return blocks[-1].strip() if blocks else None


def stratified_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Round-robin over (category, size) groups so a small sample covers the taxonomy evenly."""
    rng = random.Random(seed)
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["category"], r["size"])].append(r)
    keys = sorted(groups)
    for k in keys:
        rng.shuffle(groups[k])
    rng.shuffle(keys)
    out: list[dict] = []
    while len(out) < n and any(groups[k] for k in keys):
        for k in keys:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    return out


class Usage:
    def __init__(self) -> None:
        self.input = self.output = self.cache_read = self.cache_write = 0

    def add(self, u) -> dict:
        d = {"input": u.input_tokens, "output": u.output_tokens,
             "cache_read": u.cache_read_input_tokens or 0, "cache_write": u.cache_creation_input_tokens or 0}
        self.input += d["input"]
        self.output += d["output"]
        self.cache_read += d["cache_read"]
        self.cache_write += d["cache_write"]
        return d

    def cost(self) -> float:
        pi, po, pr, pw = PRICES[MODEL]
        return (self.input * pi + self.output * po + self.cache_read * pr + self.cache_write * pw) / 1e6


async def generate_one(client, rec: dict, args, usage: Usage) -> dict:
    messages = [{"role": "user", "content": user_message(rec)}]
    attempts = []
    t0 = time.time()
    for attempt in range(args.repair + 1):
        async with client.beta.messages.stream(
            model=MODEL,
            max_tokens=64000,
            system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
            messages=messages,
            output_config={"effort": args.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ) as stream:
            resp = await stream.get_final_message()
        u = usage.add(resp.usage)
        if resp.stop_reason in ("refusal", "max_tokens"):
            attempts.append({"usage": u, "error": {"type": resp.stop_reason, "message": "", "line": None}})
            break
        text = "".join(b.text for b in resp.content if b.type == "text")
        program = extract_program(text)
        if program is None:
            result = {"ok": False, "error": {"type": "NoCode", "message": "no ```python block in reply", "line": None},
                      "stats": {}}
        else:
            result = await asyncio.to_thread(execute, program)
        attempts.append({"usage": u, "program": program, "error": result["error"], "stats": result["stats"],
                         "model": resp.model})
        if result["ok"]:
            return {**rec, "ok": True, "program": program, "attempts": attempts, "build": result["build"],
                    "seconds": round(time.time() - t0, 1)}
        e = result["error"]
        where = f" on line {e['line']}" if e.get("line") else ""
        messages += [
            {"role": "assistant", "content": resp.content},  # full content, so thinking blocks are preserved
            {"role": "user", "content": f"The program failed: {e['type']}{where}: {e['message']}\n"
                                        "Fix it and reply with the complete corrected program in one ```python block."},
        ]
    return {**rec, "ok": False, "program": attempts[-1].get("program"), "attempts": attempts, "build": None,
            "seconds": round(time.time() - t0, 1)}


async def run(args) -> None:
    rows = [json.loads(l) for l in open(args.prompts)]
    sample = stratified_sample(rows, args.n, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    builds_dir = out.with_name(out.stem + "_builds")
    builds_dir.mkdir(exist_ok=True)
    done_ids = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
    todo = [r for r in sample if r["id"] not in done_ids]
    print(f"{len(sample)} sampled, {len(sample) - len(todo)} already done, generating {len(todo)}")
    if not todo:
        return

    usage = Usage()
    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    stats = {"ok": 0, "first_try": 0, "fail": 0, "error": 0}

    async with anthropic.AsyncAnthropic(max_retries=5) as client:

        async def worker(rec: dict) -> None:
            async with sem:
                try:
                    r = await generate_one(client, rec, args, usage)
                except anthropic.BadRequestError as e:
                    print(f"  {rec['id']}: bad request (not retried): {e.message}", file=sys.stderr)
                    stats["error"] += 1
                    return
                except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
                    print(f"  {rec['id']}: failed after retries: {e}", file=sys.stderr)
                    stats["error"] += 1
                    return
            build = r.pop("build")
            async with lock:
                if build is not None:
                    (builds_dir / f"{r['id']}.json").write_text(json.dumps(build))
                with out.open("a") as f:
                    f.write(json.dumps(r) + "\n")
                stats["ok" if r["ok"] else "fail"] += 1
                stats["first_try"] += int(r["ok"] and len(r["attempts"]) == 1)
                n = stats["ok"] + stats["fail"]
                tag = "ok " if r["ok"] else "FAIL"
                last = r["attempts"][-1]
                info = (f"{last['stats'].get('blocks')} blocks" if r["ok"]
                        else f"{last['error']['type']}: {last['error']['message'][:80]}")
                print(f"  [{n:3d}/{len(todo)}] {tag} {r['id']} {r['size']:6s} attempts={len(r['attempts'])} "
                      f"{info}  (${usage.cost():.2f} so far)")

        await asyncio.gather(*(worker(r) for r in todo))

    n = stats["ok"] + stats["fail"]
    cost = usage.cost()
    print(f"\ndone: {stats['ok']}/{n} executed ({stats['first_try']} on first try), "
          f"{stats['fail']} failed, {stats['error']} API errors")
    print(f"tokens: {usage.input:,} in, {usage.output:,} out, {usage.cache_read:,} cache read, "
          f"{usage.cache_write:,} cache write")
    print(f"cost: ${cost:.2f}  ->  ${cost / max(n, 1) * 1000:.0f} per 1k prompts "
          f"(${cost / max(stats['ok'], 1) * 1000:.0f} per 1k executed programs)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompts", default="data/prompts/eval.jsonl")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--out", default="data/programs/trial.jsonl")
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--repair", type=int, default=1, help="fix attempts after a failed execution")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.dry_run:
        rows = [json.loads(l) for l in open(args.prompts)]
        s = stratified_sample(rows, args.n, args.seed)
        print("SYSTEM:\n" + SYSTEM + "\n\nUSER:\n" + user_message(s[0]))
        print("\nsample:", [(r["category"], r["size"]) for r in s])
        return
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
