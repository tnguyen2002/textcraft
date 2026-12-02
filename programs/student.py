"""Sample build programs from a local student model (mlx-lm) and execute them. No repair turn.

Uses the same prompts, system prompt and output format as programs.generate, so programs.review and the
contact-sheet tooling work unchanged. Used for the zero-shot student comparison (PLAN.md step 4) and later
for sampling candidates.

Usage:
    uv run python -m programs.student --model mlx-community/granite-4.1-3b-4bit --n 100 \\
        --out data/programs/student_zeroshot_granite-4.1-3b.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from dsl import execute_many
from programs.generate import SYSTEM, extract_program, stratified_sample, user_message


def chat_prompt(tokenizer, rec: dict, system: bool) -> list[int]:
    messages = ([{"role": "system", "content": SYSTEM}] if system else []) + \
               [{"role": "user", "content": user_message(rec)}]
    try:  # Qwen3.5-style templates: turn thinking off, the student writes the program directly
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", default="data/prompts/eval.jsonl")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--no-system", action="store_true", help="omit the DSL system prompt (for SFT'd models)")
    args = ap.parse_args()

    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler

    rows = [json.loads(l) for l in open(args.prompts)]
    sample = stratified_sample(rows, args.n, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    builds_dir = args.out.with_name(args.out.stem + "_builds")
    builds_dir.mkdir(exist_ok=True)
    done = {json.loads(l)["id"] for l in args.out.open()} if args.out.exists() else set()
    todo = [r for r in sample if r["id"] not in done]
    print(f"{args.model}: {len(sample)} sampled, generating {len(todo)}", flush=True)
    if not todo:
        return

    model, tokenizer = load(args.model)
    sampler = make_sampler(temp=args.temp, min_p=args.min_p)
    stats = {"ok": 0, "n": 0, "tokens": 0}
    t0 = time.time()
    for i in range(0, len(todo), args.batch):
        batch = todo[i:i + args.batch]
        prompts = [chat_prompt(tokenizer, r, not args.no_system) for r in batch]
        resp = batch_generate(model, tokenizer, prompts, max_tokens=args.max_tokens, sampler=sampler)
        texts = resp.texts
        programs = [extract_program(t) for t in texts]
        results = execute_many([p or "" for p in programs])
        with args.out.open("a") as f:
            for rec, text, prog, res in zip(batch, texts, programs, results):
                if prog is None:
                    res = {"ok": False, "build": None, "stats": {},
                           "error": {"type": "NoCode", "message": "no ```python block in reply", "line": None}}
                ntok = len(tokenizer.encode(text))
                stats["tokens"] += ntok
                if res["ok"]:
                    (builds_dir / f"{rec['id']}.json").write_text(json.dumps(res["build"]))
                attempt = {"usage": {"output": ntok}, "cost": 0.0, "model": args.model, "program": prog,
                           "error": res["error"], "stats": res["stats"], "text": text[-4000:]}
                f.write(json.dumps({**rec, "ok": res["ok"], "teacher": args.model, "program": prog,
                                    "attempts": [attempt]}) + "\n")
                stats["n"] += 1
                stats["ok"] += int(res["ok"])
        el = time.time() - t0
        print(f"  {stats['n']}/{len(todo)}  executed {stats['ok']}/{stats['n']}  "
              f"{stats['tokens'] / el:.0f} tok/s  {el / 60:.1f} min", flush=True)
    print(f"done: {stats['ok']}/{stats['n']} executed, {stats['tokens'] / max(stats['n'], 1):.0f} tokens/prompt")


if __name__ == "__main__":
    main()
