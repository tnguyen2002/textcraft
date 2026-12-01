"""Generate text-to-Minecraft build prompts with Claude.

Each API call receives a batch of sampled specs (category / style / size /
phrasing) and writes one prompt per spec. Output is appended to a JSONL file,
so the run is resumable: re-running tops up to --target.

Usage:
    uv run python -m prompts.generate --target 60000 --out data/prompts/raw.jsonl
    uv run python -m prompts.generate --target 50 --dry-run   # print one request, no API call
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import uuid
from pathlib import Path

import anthropic

from prompts.taxonomy import PHRASINGS, Spec, sample_specs

MODEL = "claude-opus-5-5"
# USD per 1M tokens (input, output) for cost estimates; thinking tokens bill as output
PRICES = {"claude-opus-5-5": (4.0, 20.0)}
USAGE = {"input": 0, "output": 0}

SYSTEM = """You write prompts for a dataset that trains a model to turn text into Minecraft builds.

Each prompt is something a real player might type to request a build. For every spec you are given, write exactly one prompt that:
- requests the spec's category; you may use the subject hint or a close, more specific variant of it,
- reflects the style (if style is "none", don't mention a style),
- is buildable within the given max bounding-box edge in blocks (don't ask for a sprawling city in 16 blocks),
- follows the requested phrasing length and form,
- only mentions blocks and features that exist in vanilla Minecraft when naming materials,
- describes a single structure or scene, not instructions, lore or questions.

Make the prompts in a batch clearly different from one another: vary subjects, wording, sentence openings and details. Don't start prompts with "Build" or "Create" more than occasionally. Return them in the same order as the specs, with the matching spec index."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "prompts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "text": {"type": "string"},
                },
                "required": ["index", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["prompts"],
    "additionalProperties": False,
}


def build_user_message(specs: list[Spec]) -> str:
    lines = ["Phrasing guide:"]
    lines += [f"- {name}: {desc}" for name, desc in PHRASINGS.items()]
    lines.append("\nSpecs:")
    for i, s in enumerate(specs):
        lines.append(
            f"{i}. category={s.category}, subject_hint={s.subject_hint}, style={s.style}, "
            f"size={s.size} (max edge {s.max_edge} blocks), phrasing={s.phrasing}"
        )
    return "\n".join(lines)


async def generate_batch(
    client: anthropic.AsyncAnthropic, specs: list[Spec], effort: str
) -> list[dict]:
    response = await client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        messages=[{"role": "user", "content": build_user_message(specs)}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    USAGE["input"] += response.usage.input_tokens
    USAGE["output"] += response.usage.output_tokens
    if response.stop_reason in ("refusal", "max_tokens"):
        print(f"  batch skipped: stop_reason={response.stop_reason}", file=sys.stderr)
        return []
    text = next(b.text for b in response.content if b.type == "text")
    items = json.loads(text)["prompts"]

    records = []
    for item in items:
        idx = item["index"]
        if not (0 <= idx < len(specs)):
            continue
        prompt = item["text"].strip()
        if not prompt or len(prompt) > 600:
            continue
        records.append({"id": uuid.uuid4().hex[:12], "prompt": prompt, **specs[idx].to_dict(), "model": response.model})
    return records


def count_existing(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open() as f:
        return sum(1 for line in f if line.strip())


async def run(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    have = count_existing(out)
    need = max(0, args.target - have)
    print(f"{have} prompts already in {out}; generating {need} more")
    if need == 0:
        return

    rng = random.Random(args.seed + have)  # different stream when resuming
    n_batches = -(-need // args.batch_size)
    batches = [sample_specs(args.batch_size, rng) for _ in range(n_batches)]

    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    done = 0

    async with anthropic.AsyncAnthropic(max_retries=5) as client:

        async def worker(specs: list[Spec]) -> None:
            nonlocal done
            async with sem:
                try:
                    records = await generate_batch(client, specs, args.effort)
                except anthropic.BadRequestError as e:
                    print(f"  bad request (not retried): {e.message}", file=sys.stderr)
                    return
                except (anthropic.RateLimitError, anthropic.APIStatusError, anthropic.APIConnectionError) as e:
                    print(f"  batch failed after retries: {e}", file=sys.stderr)
                    return
                except (json.JSONDecodeError, KeyError, StopIteration) as e:
                    print(f"  unparseable response: {e!r}", file=sys.stderr)
                    return
            async with lock:
                with out.open("a") as f:
                    for r in records:
                        f.write(json.dumps(r) + "\n")
                done += len(records)
                print(f"  +{len(records):3d}  ({have + done}/{args.target})")

        await asyncio.gather(*(worker(b) for b in batches))

    print(f"done: {have + done} prompts in {out}")
    pin, pout = PRICES[MODEL]
    cost = USAGE["input"] / 1e6 * pin + USAGE["output"] / 1e6 * pout
    print(f"tokens: {USAGE['input']:,} in / {USAGE['output']:,} out  ->  est ${cost:.2f} "
          f"(${cost / max(done, 1) * 1000:.2f} per 1k prompts)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target", type=int, default=60000, help="total prompts wanted in --out (before dedup)")
    p.add_argument("--out", default="data/prompts/raw.jsonl")
    p.add_argument("--batch-size", type=int, default=25, help="specs per API call")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry-run", action="store_true", help="print one example request and exit")
    args = p.parse_args()

    if args.dry_run:
        specs = sample_specs(args.batch_size, random.Random(args.seed))
        print("SYSTEM:\n" + SYSTEM + "\n\nUSER:\n" + build_user_message(specs))
        return
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
