"""Run what training/modal_sample.py sampled: execute the first sample of each prompt at the prompt's grid size
and print the run rate by size, kind and phrasing, the failure types and the median blocks and lines.

Writes one programs.generate-style row per prompt to --out (with "reply": the whole sample, and "has_plan")
and the builds of the programs that ran to <out stem>_builds/.

Usage:
    uv run python -m training.eval_samples data/eval/sft_v3_r2_samples.jsonl --out data/eval/sft_v3_r2.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import statistics
from pathlib import Path

from programs.generate import execute_reply


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("samples", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = [json.loads(l) for l in args.samples.open()]
    builds = args.out.with_name(args.out.stem + "_builds")
    builds.mkdir(parents=True, exist_ok=True)

    async def one(r: dict) -> dict:
        text, fin = r["samples"][0], (r.get("finish") or [""])[0]
        rec = {k: v for k, v in r.items() if k not in ("samples", "finish")}
        row = await execute_reply(rec, text, "max_tokens" if fin == "length" else "stop", {}, r["model"])
        row["reply"], row["has_plan"] = text, "</think>" in text
        build = row.pop("build", None)
        if build:
            (builds / f"{r['id']}.json").write_text(json.dumps(build))
        return row

    async def run() -> list[dict]:
        return await asyncio.gather(*(one(r) for r in rows))

    res = asyncio.run(run())
    args.out.write_text("".join(json.dumps(r) + "\n" for r in res))
    ok = [r for r in res if r["ok"]]
    print(f"ran {len(ok)}/{len(res)} ({100 * len(ok) / len(res):.1f}%)  with plan {sum(r['has_plan'] for r in res)}")
    for key in ("size", "kind", "phrasing"):
        d = collections.defaultdict(lambda: [0, 0])
        for r in res:
            d[r.get(key)][0] += r["ok"]
            d[r.get(key)][1] += 1
        print(key, {str(k): f"{a}/{b}" for k, (a, b) in sorted(d.items(), key=lambda kv: str(kv[0]))})
    print("failures", collections.Counter((r["attempts"][0]["error"] or {}).get("type") for r in res if not r["ok"]).most_common())
    print("skipped calls in", sum(1 for r in ok if (r["attempts"][0]["stats"].get("warnings") or 0) > 0), "working programs")
    for s in ("small", "medium", "large", "xlarge"):
        rs = [r for r in ok if r["size"] == s]
        if rs:
            print(s, "blocks median", statistics.median(r["attempts"][0]["stats"]["blocks"] for r in rs),
                  "lines median", statistics.median(len(r["program"].splitlines()) for r in rs))


if __name__ == "__main__":
    main()
