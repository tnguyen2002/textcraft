"""Build the SFT dataset from a teacher run: plan + program -> chat rows for Halo.

Keeps every program that executed (and, unless --keep-skipped, made no invalid building call). Each row is one
conversation in Halo's SFT format:

    {"prompt": [{"role": "user", "content": <request_text>},
                {"role": "assistant", "content": "<think>\\n<plan>\\n</think>\\n\\n```python\\n...\\n```"}]}

The teacher's visible plan (Parts / Layout / Palette / Details / Mechanism) becomes the student's reasoning:
Qwen's chat template lifts the <think> block out of the content and renders it as the turn's thinking, so the
student is trained, and must be sampled, with thinking on. --plan plain keeps the plan as ordinary text before
the code block (the teacher's own reply shape), for models whose chat template has no thinking block
(Ministral); --plan none writes the program alone. No function reference in context: the SFT'd student writes
programs without the spec. --system adds one short system message to every row (Ministral's template otherwise
inserts its long default one, with the date in it); sample with the same message (STUDENT_SYSTEM). The user turn is exactly
mc.server.request_text, so sampling matches training. A small held-out split is written for eval loss.

Usage:
    uv run python -m programs.build_sft data/programs/opus_low_v3.jsonl --out data/sft/sft_v3
    uv run python -m programs.build_sft data/programs/opus_low_v3.jsonl --out data/sft/sft_v3_plain --plan plain --system
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from mc.server import STUDENT_SYSTEM, request_text  # the system message of rows built with --system


def plan_of(reply: str) -> str:
    """The text the teacher wrote before its code block."""
    return reply.split("```", 1)[0].strip()


def assistant_text(plan: str, program: str, how: str = "think") -> str:
    code = f"```python\n{program.strip()}\n```"
    if not plan or how == "none":
        return code
    return f"<think>\n{plan}\n</think>\n\n{code}" if how == "think" else f"{plan}\n\n{code}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--keep-skipped", action="store_true", help="keep programs with skipped building calls")
    ap.add_argument("--plan", choices=["think", "plain", "none"], default="think",
                    help="where the teacher's plan goes: a <think> block, plain text before the code, or nowhere")
    ap.add_argument("--system", action="store_true", help="start every row with STUDENT_SYSTEM")
    ap.add_argument("--val", type=int, default=200, help="rows held out for eval loss")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    runs = [json.loads(l) for l in args.run.open()]
    dropped, rows = Counter(), []
    for r in runs:
        plan = plan_of(r.get("reply") or "")
        if not r["ok"]:
            dropped["did not run"] += 1
        elif not args.keep_skipped and (r["attempts"][-1]["stats"].get("warnings") or 0) > 0:
            dropped["skipped calls"] += 1
        elif args.plan != "none" and (not plan or "</think>" in plan):
            dropped["no plan"] += 1
        else:
            rows.append({"id": r["id"], "kind": r.get("kind") or r["category"], "size": r["size"],
                         "prompt": [*([{"role": "system", "content": STUDENT_SYSTEM}] if args.system else []),
                                    {"role": "user", "content": request_text(r)},
                                    {"role": "assistant", "content": assistant_text(plan, r["program"], args.plan)}]})
    random.Random(args.seed).shuffle(rows)
    val, train = rows[: args.val], rows[args.val:]
    args.out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val)):
        (args.out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in part))

    print(f"{len(runs)} programs, kept {len(rows)}; dropped: {dict(dropped)}")
    print("kept by size:", dict(Counter(r["size"] for r in rows)))
    print("kept by kind:", dict(Counter(r["kind"] for r in rows).most_common()))
    print(f"wrote {args.out}/train.jsonl ({len(train)}) and val.jsonl ({len(val)})")


if __name__ == "__main__":
    main()
