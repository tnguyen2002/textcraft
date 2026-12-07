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
    uv run python -m programs.generate --model claude-opus-5-5 --effort low --batch --n 10000 \\
        --prompts data/prompts/v2/train.jsonl --out data/programs/opus_low_v2.jsonl   # half price, resumable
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

SYSTEM = f"""You are an expert Minecraft builder. You turn a player's build request into a short Python program in the building DSL documented below. The program is executed to produce the build, which is then placed in the game, rendered and judged on:
1. Prompt adherence: the right structure, features, materials, colors and counts.
2. Function: whatever the request says should work does work in the game. A piston door opens and closes, a lamp answers its switch, a trap fires, a farm runs. A mechanism that looks right and does nothing fails the request.
3. Structural coherence: it looks like a real, sturdy build. Everything connects to the ground or to the structure, proportions are sensible, and enclosed spaces are enclosed.
4. Detail and craft: depth in walls (not flat planes), varied but harmonious materials, stairs/slabs/fences/trapdoors used for shape and trim, windows, doors, lighting.
5. Aesthetics.

Weigh these by the request. For a building, a statue or a landscape there is nothing to operate, and looks carry it. For a request that names a mechanism (redstone, pistons, a working door, trap, farm, lift or light switch), function comes first and looks second, and both still count: a working machine in a bare box is half a build, and a handsome shell around a dead circuit is none.

Rules:
- The whole build must fit inside the size limit given with the request (its maximum edge, in blocks, on every axis). Use most of that space for large requests; keep small requests small.
- Center the footprint near x = 32, z = 32, and start at y = 0 (y = 0 is the first layer above the ground). Nothing should float: every part should rest on the ground or attach to the structure.
- Use only functions, blocks and block states from the reference. Prefer loops and helper functions over long lists of safeSetBlock() calls.
- When the request names a mechanism, build it first and by the Redstone section of the reference: lay out the parts, trace the power from the source to every powered part, and only then add the casing. Scale the casing to the machine: enough to look finished and to hide the wiring, never so much that it crowds, covers or breaks the moving parts, and leave the lever, button or plate where the player can reach it. Do not spend most of the program on scenery around a small machine. Blocks that are part of the mechanism are chosen for function; the texture rule below is for the casing.
- No flat, untextured walls. Any wall or other large face more than about 5 blocks across must not be a single block type in a single plane: mix in two or three related blocks (for example stone_bricks with cracked_stone_bricks, mossy_stone_bricks and andesite, picked with a seeded random), and break the plane with depth: windows and doors set one block in, pillars or buttresses standing one block proud, a plinth at the base, a trim band or cornice at the top.
- Keep the program under ~300 lines.

Reply with a plan, then the complete program in a single ```python code block. Nothing after the code block.

The plan is what you settle before writing code. Keep it under about 150 words, as these plain lines in this order, each one specific to this request (names, numbers and coordinates, not general advice):
Parts: the main parts of the build, most important first.
Layout: the footprint and height, and where each part sits (x, y, z ranges or centre and size).
Palette: the main blocks and what each is used for.
Details: the few touches that will make it read well (depth, trim, texture, lighting, surroundings).
Mechanism: only when the request names one: the parts and the power path from the source to each powered part.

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


class AnthropicBackend:
    """Claude through the Anthropic API (mc.server.ClaudeBackend: same system prompt, effort, prompt caching)."""

    def __init__(self, model: str, effort: str) -> None:
        import anthropic

        from mc.server import ClaudeBackend  # imported here: mc.server imports this module

        self.backend, self.model = ClaudeBackend(model, effort), model
        self.retryable = (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError)
        self.fatal = (anthropic.BadRequestError, anthropic.AuthenticationError, anthropic.PermissionDeniedError,
                      anthropic.NotFoundError)

    async def call(self, messages: list[dict]) -> Reply:
        r = await asyncio.to_thread(self.backend.generate, messages, 1, 1.0, 0.05, 0)
        text = r["texts"][0]
        usage = {"input": None, "output": r["tokens"][0], "reasoning": None}  # thinking is inside "output"
        return Reply(text, usage, r["cost_usd"], self.model, "end_turn",
                     {"role": "assistant", "content": r.get("content") or text})


# --- generation -----------------------------------------------------------------------------------------
EXEC = asyncio.Semaphore(4)  # sandboxes at once: more than the machine has cores for makes good programs time out


async def generate_one(backend, rec: dict, args) -> tuple[dict, float]:
    from mc.server import grid_of, request_text, time_limit_of  # imported here: mc.server imports this module

    grid = grid_of(rec["max_edge"])
    messages = [{"role": "user", "content": request_text(rec)}]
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
            async with EXEC:
                result = await asyncio.to_thread(execute, program, size=grid, time_limit=time_limit_of(grid))
            if result["ok"] and not result["build"]["blocks"]:
                result = {**result, "ok": False,
                          "error": {"type": "Empty", "message": "the program placed no blocks", "line": None}}
        attempts.append({**base, "program": program, "error": result["error"], "stats": result["stats"]})
        if result["ok"]:
            return ({**rec, "ok": True, "teacher": args.model, "program": program, "attempts": attempts,
                     "build": result["build"], "seconds": round(time.time() - t0, 1)}, total_cost)
        messages += [reply.history_item, {"role": "user", "content": repair_message(result["error"])}]
    return ({**rec, "ok": False, "teacher": args.model, "program": attempts[-1].get("program"),
             "attempts": attempts, "build": None, "seconds": round(time.time() - t0, 1)}, total_cost)


# --- batch inference (Claude only) ------------------------------------------------------------------------
# The Message Batches API runs the same requests asynchronously at half price. One request per prompt, no
# repair turn. Batches are recorded in <out stem>_batches.json, so a rerun with the same arguments picks up
# where the last one stopped: it collects finished batches, and resubmits only prompts with no result.
BATCH_DISCOUNT = 0.5
BATCH_PRICE = {"input": 4.0, "output": 20.0, "cache_write_1h": 8.0, "cache_read": 0.2}  # $ per MTok before discount


def batch_cost(usage) -> float:
    return BATCH_DISCOUNT * (usage.input_tokens * BATCH_PRICE["input"] + usage.output_tokens * BATCH_PRICE["output"]
                             + (usage.cache_creation_input_tokens or 0) * BATCH_PRICE["cache_write_1h"]
                             + (usage.cache_read_input_tokens or 0) * BATCH_PRICE["cache_read"]) / 1e6


def batch_request(rec: dict, args) -> dict:
    from mc.server import request_text

    # no `fallbacks` here: batch requests cannot set it, so a request the classifiers decline is a failure
    return {"custom_id": rec["id"],
            "params": {"model": args.model, "max_tokens": 32000,
                       "system": [{"type": "text", "text": SYSTEM,
                                   "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
                       "output_config": {"effort": args.effort},
                       "messages": [{"role": "user", "content": request_text(rec)}]}}


async def execute_reply(rec: dict, text: str, stop: str, base: dict, model: str) -> dict:
    """Run one reply's program and make the output row (the same shape generate_one writes)."""
    from mc.server import grid_of, time_limit_of

    grid = grid_of(rec["max_edge"])
    if stop in ("refusal", "max_tokens"):
        attempt = {**base, "program": None, "stats": {}, "error": {"type": stop, "message": "", "line": None}}
        return {**rec, "ok": False, "teacher": model, "program": None, "attempts": [attempt], "build": None}
    program = extract_program(text)
    if program is None:
        result = {"ok": False, "stats": {}, "build": None,
                  "error": {"type": "NoCode", "message": "no ```python block in reply", "line": None}}
    else:
        async with EXEC:
            result = await asyncio.to_thread(execute, program, size=grid, time_limit=time_limit_of(grid))
        if result["ok"] and not result["build"]["blocks"]:
            result = {**result, "ok": False,
                      "error": {"type": "Empty", "message": "the program placed no blocks", "line": None}}
    attempt = {**base, "program": program, "error": result["error"], "stats": result["stats"]}
    # "reply" is the whole visible answer (the plan before the code included), kept for training with reasoning
    return {**rec, "ok": result["ok"], "teacher": model, "program": program, "reply": text, "attempts": [attempt],
            "build": result["build"] if result["ok"] else None}


async def run_batch(args) -> None:
    import anthropic

    from mc.server import load_env_file

    load_env_file()
    client = anthropic.AsyncAnthropic(max_retries=5)
    rows = [json.loads(l) for l in open(args.prompts)]
    sample = stratified_sample(rows, args.n, args.seed)
    by_id = {r["id"]: r for r in sample}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    builds_dir = out.with_name(out.stem + "_builds")
    builds_dir.mkdir(exist_ok=True)
    state_path = out.with_name(out.stem + "_batches.json")
    state = json.loads(state_path.read_text()) if state_path.exists() else {"batches": []}

    def save_state() -> None:
        state_path.write_text(json.dumps(state, indent=1))

    done_ids = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
    spent = sum(b.get("cost", 0.0) for b in state["batches"])
    pending_ids = {i for b in state["batches"] if not b.get("collected") for i in b["ids"]}
    todo = [r for r in sample if r["id"] not in done_ids and r["id"] not in pending_ids]
    print(f"{args.model} (batch)  {len(sample)} sampled, {len(done_ids)} done, {len(pending_ids)} in open batches, "
          f"{len(todo)} to submit")
    for i in range(0, len(todo), args.batch_size):
        chunk = todo[i:i + args.batch_size]
        batch = await client.messages.batches.create(requests=[batch_request(r, args) for r in chunk])
        state["batches"].append({"id": batch.id, "ids": [r["id"] for r in chunk], "collected": False, "cost": 0.0})
        save_state()
        print(f"  submitted {batch.id}: {len(chunk)} requests")

    stats = {"ok": 0, "fail": 0, "error": 0, "out_tokens": 0}
    lock = asyncio.Lock()

    async def handle(entry: dict, res) -> None:
        rec = by_id.get(res.custom_id)
        if rec is None:
            return
        if res.result.type != "succeeded":
            detail = getattr(getattr(res.result, "error", None), "error", None)
            print(f"  {res.custom_id}: {res.result.type} {getattr(detail, 'message', '') or ''}"[:200], file=sys.stderr)
            stats["error"] += 1
            return
        msg = res.result.message
        cost = batch_cost(msg.usage)
        u = msg.usage
        base = {"usage": {"input": u.input_tokens, "output": u.output_tokens, "reasoning": None,
                          "cache_write": u.cache_creation_input_tokens or 0,
                          "cache_read": u.cache_read_input_tokens or 0},
                "cost": round(cost, 6), "model": msg.model, "provider": "anthropic-batch"}
        text = "".join(b.text for b in msg.content if b.type == "text")
        r = await execute_reply(rec, text, msg.stop_reason, base, args.model)
        build = r.pop("build")
        async with lock:
            if build is not None:
                (builds_dir / f"{r['id']}.json").write_text(json.dumps(build))
            with out.open("a") as f:
                f.write(json.dumps(r) + "\n")
            entry["cost"] = entry.get("cost", 0.0) + cost
            stats["ok" if r["ok"] else "fail"] += 1
            stats["out_tokens"] += u.output_tokens
            n = stats["ok"] + stats["fail"]
            if n % 50 == 0:
                total = sum(b.get("cost", 0.0) for b in state["batches"])
                print(f"  [{n}] {stats['ok']} ok, {stats['fail']} failed, {stats['error']} API errors  "
                      f"(${total:.2f} so far)", flush=True)

    while True:
        open_batches = [b for b in state["batches"] if not b.get("collected")]
        if not open_batches:
            break
        waiting = 0
        for entry in open_batches:
            batch = await client.messages.batches.retrieve(entry["id"])
            c = batch.request_counts
            if batch.processing_status != "ended":
                waiting += 1
                print(f"  {entry['id']}: {batch.processing_status}, {c.processing} processing, {c.succeeded} "
                      f"succeeded, {c.errored} errored", flush=True)
                continue
            already = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
            tasks = []
            async for res in await client.messages.batches.results(entry["id"]):
                if res.custom_id not in already:  # a rerun after a crash mid-collection skips what was written
                    tasks.append(asyncio.create_task(handle(entry, res)))
            await asyncio.gather(*tasks)
            entry["collected"] = True
            save_state()
            print(f"  collected {entry['id']}: {c.succeeded} succeeded, {c.errored} errored, {c.expired} expired, "
                  f"{c.canceled} canceled  (${entry['cost']:.2f})", flush=True)
        if waiting:
            await asyncio.sleep(args.poll)

    n = stats["ok"] + stats["fail"]
    total = sum(b.get("cost", 0.0) for b in state["batches"])
    print(f"\ndone this run: {stats['ok']}/{n} executed, {stats['fail']} failed, {stats['error']} API errors "
          f"(rerun to resubmit those)")
    print(f"output tokens: {stats['out_tokens']:,} ({stats['out_tokens'] / max(n, 1):,.0f} per prompt)")
    print(f"cost, all batches for {out.name}: ${total:.2f} (${spent:.2f} before this run)  ->  "
          f"${total / max(len(done_ids) + n, 1) * 1000:.2f} per 1k prompts")


async def run(args) -> None:
    if args.model.startswith("claude"):
        backend = AnthropicBackend(args.model, args.effort)
    else:
        backend = OpenRouterBackend(args.model, args.effort,
                                    args.quantizations.split(",") if args.quantizations else None)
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
    p.add_argument("--model", default="deepseek/deepseek-v4.1-flash-1017",
                   help="an OpenRouter model id, or a claude-* id for the Anthropic API (ANTHROPIC_API_KEY)")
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
    p.add_argument("--batch", action="store_true",
                   help="claude-* only: use the Message Batches API (half price, results within a day, no repair turn)")
    p.add_argument("--batch-size", type=int, default=2000, help="requests per batch")
    p.add_argument("--poll", type=float, default=60, help="seconds between checks on open batches")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.dry_run:
        rows = [json.loads(l) for l in open(args.prompts)]
        s = stratified_sample(rows, args.n, args.seed)
        print("SYSTEM:\n" + SYSTEM + "\n\nUSER:\n" + user_message(s[0]))
        return
    if not args.out:
        p.error("--out is required")
    if args.batch:
        if not args.model.startswith("claude"):
            p.error("--batch needs a claude-* model")
        asyncio.run(run_batch(args))
        return
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
