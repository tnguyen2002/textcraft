"""Turn modal_sample.py output into a programs.generate-style run so programs.review can filter and render it.

Executes the first sample of each prompt (or --k samples, written as separate rows <id>_<k>).

Usage:
    uv run python -m training.eval_samples data/eval/sft_v1_samples.jsonl --out data/eval/sft_v1.jsonl
    uv run python -m programs.review data/eval/sft_v1.jsonl --render-dir render/out/eval_sft_v1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dsl import execute_many
from programs.generate import extract_program


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("samples", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=1)
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.samples.open()]
    items = [(r, k, r["samples"][k]) for r in rows for k in range(min(args.k, len(r["samples"])))]
    programs = [extract_program(t) for _, _, t in items]
    results = execute_many([p or "" for p in programs])
    builds = args.out.with_name(args.out.stem + "_builds")
    builds.mkdir(parents=True, exist_ok=True)
    ok = 0
    with args.out.open("w") as f:
        for (r, k, text), prog, res in zip(items, programs, results):
            if prog is None:
                res = {"ok": False, "build": None, "stats": {},
                       "error": {"type": "NoCode", "message": "no ```python block in reply", "line": None}}
            rid = r["id"] if args.k == 1 else f"{r['id']}_{k}"
            if res["ok"]:
                (builds / f"{rid}.json").write_text(json.dumps(res["build"]))
                ok += 1
            base = {k2: r[k2] for k2 in ("prompt", "category", "style", "size", "max_edge", "phrasing")}
            f.write(json.dumps({**base, "id": rid, "ok": res["ok"], "teacher": r.get("model"), "program": prog,
                                "attempts": [{"program": prog, "error": res["error"], "stats": res["stats"],
                                              "text": text[-4000:]}]}) + "\n")
    print(f"{len(items)} samples, {ok} executed ({ok / max(len(items), 1):.0%}); wrote {args.out}")


if __name__ == "__main__":
    main()
