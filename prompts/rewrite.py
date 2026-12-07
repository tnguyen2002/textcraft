"""Rewrite short build prompts into detailed ones, with the build server's rewriter (mc.server.IMPROVE_SYSTEM
and IMPROVE_MODEL, through OpenRouter). Rows whose phrasing is in --phrasings are rewritten; the rest are
copied. A rewritten row keeps its id, gets the new text as "prompt", the old text as "prompt_original" and
"rewritten": true. Resumable: rows already in --out are skipped.

    uv run python -m prompts.rewrite --inp data/prompts/v2/train.jsonl --out data/prompts/v2/train_detailed.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from mc.server import IMPROVE_MODEL, IMPROVE_SYSTEM, clean_rewrite, improve_request, load_env_file


async def main_async(args) -> None:
    import openai

    load_env_file()
    client = openai.AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"],
                                max_retries=5, timeout=180)
    rows = [json.loads(l) for l in open(args.inp)]
    if args.limit:
        rows = rows[: args.limit]
    out = Path(args.out)
    done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    want = set(args.phrasings.split(","))
    print(f"{len(rows)} rows, {len(done)} done, {sum(r['phrasing'] in want for r in todo)} to rewrite with {args.model}")
    sem, lock = asyncio.Semaphore(args.concurrency), asyncio.Lock()
    stats = {"n": 0, "cost": 0.0, "kept_original": 0, "failed": 0}

    async def one(r: dict) -> None:
        row = dict(r)
        if r["phrasing"] in want:
            async with sem:
                try:
                    resp = await client.chat.completions.create(
                        model=args.model, max_tokens=4000,
                        messages=[{"role": "system", "content": IMPROVE_SYSTEM},
                                  {"role": "user", "content": improve_request(r["prompt"], r["size"], r["max_edge"])}],
                        extra_body={"reasoning": {"effort": "low"}, "usage": {"include": True}})
                except openai.OpenAIError as e:
                    stats["failed"] += 1
                    print(f"  {r['id']}: {e}"[:200], file=sys.stderr)
                    return  # not written, so a rerun retries it
            text = clean_rewrite(resp.choices[0].message.content if resp.choices else "", r["prompt"])
            stats["cost"] += float(getattr(resp.usage, "cost", 0.0) or 0.0)
            stats["n"] += 1
            if text == r["prompt"]:
                stats["kept_original"] += 1
            else:
                row.update(prompt=text, prompt_original=r["prompt"], rewritten=True, rewriter=args.model)
        async with lock:
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            if stats["n"] and stats["n"] % 500 == 0:
                print(f"  {stats['n']} rewritten (${stats['cost']:.2f})", flush=True)

    await asyncio.gather(*(one(r) for r in todo))
    print(f"rewrote {stats['n']} (${stats['cost']:.2f}), {stats['kept_original']} unusable replies kept the "
          f"original, {stats['failed']} API failures (rerun to retry)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--phrasings", default="terse,short", help="comma list of phrasings to rewrite")
    p.add_argument("--model", default=IMPROVE_MODEL)
    p.add_argument("--concurrency", type=int, default=24)
    p.add_argument("--limit", type=int, default=0)
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
