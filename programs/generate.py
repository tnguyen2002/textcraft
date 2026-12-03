"""Have a teacher model write DSL build programs for prompts; execute each one, with an optional repair turn.

The teacher is an open-weight model served through OpenRouter's OpenAI-compatible API (default: DeepSeek
V4.1 Flash). Needs OPENROUTER_API_KEY. Cost is taken from OpenRouter's per-response usage accounting.

One request per prompt. The system prompt (instructions + dsl/spec.md) is identical across requests. If a
program fails to execute, the error is sent back for up to --repair fix attempts. Output is appended to
JSONL (resumable: prompts already in --out are skipped); successful builds go to <out stem>_builds/<id>.json.

Usage:
    uv run python -m programs.generate --model deepseek/deepseek-v4.1-flash-1017 \\
        --n 100 --out data/programs/teacher_deepseek-v4.1-flash.jsonl
    uv run python -m programs.generate --n 3 --dry-run     # print one request, no API call
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

from dsl import execute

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


def repair_message(err: dict) -> str:
    where = f" on line {err['line']}" if err.get("line") else ""
    return (f"The program failed: {err['type']}{where}: {err['message']}\n"
            "Fix it and reply with the complete corrected program in one ```python block.")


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


# --- backends -------------------------------------------------------------------------------------------
# Each backend's call() takes the conversation so far (list of {"role", "content"} after the system prompt)
# and returns a Reply. `history_item` is what to append as the assistant turn for a repair round.

class Reply:
    def __init__(self, text, usage, cost, model, stop, history_item, provider=None):
        self.text, self.usage, self.cost, self.model = text, usage, cost, model
        self.stop, self.history_item, self.provider = stop, history_item, provider


class OpenRouterBackend:
    def __init__(self, model: str, effort: str, quantizations: list[str] | None = None) -> None:
        import openai

        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            sys.exit("OPENROUTER_API_KEY is not set")
        self.openai = openai
        self.client = openai.AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, max_retries=5,
                                         timeout=900)
        self.model, self.effort = model, effort
        # route only to providers serving the native precision (V4.1 Flash ships FP8 with FP4 experts),
        # cheapest first; "unknown"-quantization providers are excluded
        self.provider = {"quantizations": quantizations, "sort": "price"} if quantizations else None
        self.retryable = (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError)
        self.fatal = (openai.BadRequestError, openai.AuthenticationError, openai.PermissionDeniedError,
                      openai.NotFoundError)

    async def call(self, messages: list[dict]) -> Reply:
        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": SYSTEM}, *messages],
            max_tokens=64000,
            extra_body={"reasoning": {"enabled": False} if self.effort == "none" else {"effort": self.effort},
                        "usage": {"include": True},
                        **({"provider": self.provider} if self.provider else {})},
        )
        if not resp.choices:
            raise RuntimeError(f"empty response: {getattr(resp, 'error', None)}")
        choice = resp.choices[0]
        text = choice.message.content or ""
        u = resp.usage
        reasoning = getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", None) or 0
        usage = {"input": u.prompt_tokens, "output": u.completion_tokens, "reasoning": reasoning}
        cost = float(getattr(u, "cost", 0.0) or 0.0)
        stop = {"length": "max_tokens", "content_filter": "refusal"}.get(choice.finish_reason, "end_turn")
        return Reply(text, usage, cost, resp.model, stop, {"role": "assistant", "content": text},
                     provider=getattr(resp, "provider", None))


# --- generation -----------------------------------------------------------------------------------------

async def generate_one(backend, rec: dict, args) -> tuple[dict, float]:
    messages = [{"role": "user", "content": user_message(rec)}]
    attempts, total_cost = [], 0.0
    t0 = time.time()
    for _ in range(args.repair + 1):
        reply = await backend.call(messages)
        total_cost += reply.cost
        base = {"usage": reply.usage, "cost": round(reply.cost, 6), "model": reply.model, "provider": reply.provider}
        if reply.stop in ("refusal", "max_tokens"):
            attempts.append({**base, "program": None, "stats": {},
                             "error": {"type": reply.stop, "message": "", "line": None}})
            break
        program = extract_program(reply.text)
        if program is None:
            result = {"ok": False, "stats": {},
                      "error": {"type": "NoCode", "message": "no ```python block in reply", "line": None}}
        else:
            result = await asyncio.to_thread(execute, program)
        attempts.append({**base, "program": program, "error": result["error"], "stats": result["stats"]})
        if result["ok"]:
            return ({**rec, "ok": True, "teacher": args.model, "program": program, "attempts": attempts,
                     "build": result["build"], "seconds": round(time.time() - t0, 1)}, total_cost)
        messages += [reply.history_item, {"role": "user", "content": repair_message(result["error"])}]
    return ({**rec, "ok": False, "teacher": args.model, "program": attempts[-1].get("program"),
             "attempts": attempts, "build": None, "seconds": round(time.time() - t0, 1)}, total_cost)


async def run(args) -> None:
    backend = OpenRouterBackend(args.model, args.effort, args.quantizations.split(",") if args.quantizations else None)
    rows = [json.loads(l) for l in open(args.prompts)]
    sample = stratified_sample(rows, args.n, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    builds_dir = out.with_name(out.stem + "_builds")
    builds_dir.mkdir(exist_ok=True)
    done_ids = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
    todo = [r for r in sample if r["id"] not in done_ids]
    print(f"{args.model}  {len(sample)} sampled, {len(sample) - len(todo)} already done, "
          f"generating {len(todo)}")
    if not todo:
        return

    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    stats = {"ok": 0, "first_try": 0, "fail": 0, "error": 0, "cost": 0.0, "out_tokens": 0}

    async def worker(rec: dict) -> None:
        async with sem:
            if args.budget is not None and stats["cost"] >= args.budget:
                stats["skipped"] = stats.get("skipped", 0) + 1
                return
            try:
                r, cost = await generate_one(backend, rec, args)
            except backend.fatal as e:
                print(f"  {rec['id']}: request rejected (not retried): {e}", file=sys.stderr)
                stats["error"] += 1
                return
            except (*backend.retryable, RuntimeError) as e:
                print(f"  {rec['id']}: failed after retries: {e}", file=sys.stderr)
                stats["error"] += 1
                return
        build = r.pop("build")
        async with lock:
            if build is not None:
                (builds_dir / f"{r['id']}.json").write_text(json.dumps(build))
            with out.open("a") as f:
                f.write(json.dumps(r) + "\n")
            stats["cost"] += cost
            stats["out_tokens"] += sum(a["usage"]["output"] for a in r["attempts"])
            stats["ok" if r["ok"] else "fail"] += 1
            stats["first_try"] += int(r["ok"] and len(r["attempts"]) == 1)
            n = stats["ok"] + stats["fail"]
            last = r["attempts"][-1]
            info = (f"{last['stats'].get('blocks')} blocks" if r["ok"]
                    else f"{last['error']['type']}: {last['error']['message'][:80]}")
            print(f"  [{n:3d}/{len(todo)}] {'ok ' if r['ok'] else 'FAIL'} {r['id']} {r['size']:6s} "
                  f"attempts={len(r['attempts'])} {info}  (${stats['cost']:.3f} so far)")

    await asyncio.gather(*(worker(r) for r in todo))

    n = stats["ok"] + stats["fail"]
    print(f"\ndone: {stats['ok']}/{n} executed ({stats['first_try']} on first try), "
          f"{stats['fail']} failed, {stats['error']} API errors")
    print(f"output tokens: {stats['out_tokens']:,} ({stats['out_tokens'] / max(n, 1):,.0f} per prompt)")
    if stats.get("skipped"):
        print(f"budget ${args.budget} reached: {stats['skipped']} prompts not started")
    print(f"cost: ${stats['cost']:.3f}  ->  ${stats['cost'] / max(n, 1) * 1000:.2f} per 1k prompts")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="deepseek/deepseek-v4.1-flash-1017")
    p.add_argument("--prompts", default="data/prompts/eval.jsonl")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--out", required=False)
    p.add_argument("--effort", default="medium", choices=["none", "low", "medium", "high", "xhigh", "max"])
    p.add_argument("--repair", type=int, default=1, help="fix attempts after a failed execution")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quantizations", default="fp8,fp4",
                   help="comma list of provider quantizations to allow ('' = any provider)")
    p.add_argument("--budget", type=float, default=None, help="stop starting new prompts after this many $")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.dry_run:
        rows = [json.loads(l) for l in open(args.prompts)]
        s = stratified_sample(rows, args.n, args.seed)
        print("SYSTEM:\n" + SYSTEM + "\n\nUSER:\n" + user_message(s[0]))
        return
    if not args.out:
        p.error("--out is required")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
