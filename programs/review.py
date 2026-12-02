"""Filter and render the builds from a programs.generate run.

Runs the §7 filters on every executed build, writes <out stem>_filtered.jsonl (one row per prompt with
pass/fail, reasons and metrics), and renders all executed builds into --render-dir in one renderer process.

Usage:
    uv run python -m programs.review data/programs/trial.jsonl --render-dir render/out/trial
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

from dsl.executor import REPO
from filters import check_build


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path, help="JSONL written by programs.generate")
    ap.add_argument("--render-dir", type=Path)
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.run.open()]
    builds_dir = args.run.with_name(args.run.stem + "_builds")
    out_rows, reasons, by_size = [], Counter(), Counter()
    to_render = []
    for r in rows:
        row = {k: r[k] for k in ("id", "prompt", "category", "style", "size", "max_edge", "phrasing")}
        row["executed"] = r["ok"]
        row["attempts"] = len(r["attempts"])
        if r["ok"]:
            build = json.loads((builds_dir / f"{r['id']}.json").read_text())
            res = check_build(build, r["max_edge"], r["attempts"][-1]["stats"].get("clipped", 0))
            row.update(passed=res["pass"], reasons=res["reasons"], metrics=res["metrics"])
            for reason in res["reasons"]:
                reasons[_reason_key(reason)] += 1
            to_render.append(builds_dir / f"{r['id']}.json")
        else:
            row.update(passed=False, reasons=[f"execution: {r['attempts'][-1]['error']['type']}"], metrics={})
            reasons[f"execution: {r['attempts'][-1]['error']['type']}"] += 1
        by_size[(r["size"], row["passed"])] += 1
        out_rows.append(row)

    out = args.run.with_name(args.run.stem + "_filtered.jsonl")
    out.write_text("".join(json.dumps(r) + "\n" for r in out_rows))
    n = len(out_rows)
    n_exec = sum(r["executed"] for r in out_rows)
    n_pass = sum(r["passed"] for r in out_rows)
    print(f"{n} prompts: {n_exec} executed ({n_exec / n:.0%}), {n_pass} passed filters ({n_pass / n:.0%})")
    for size in ("small", "medium", "large"):
        p, f = by_size[(size, True)], by_size[(size, False)]
        if p + f:
            print(f"  {size:6s}: {p}/{p + f} passed")
    print("failure reasons:")
    for k, v in reasons.most_common():
        if v:
            print(f"  {v:3d}  {k}")
    print(f"wrote {out}")

    if args.render_dir and to_render:
        args.render_dir.mkdir(parents=True, exist_ok=True)
        node = os.environ.get("TEXTCRAFT_NODE", "node")
        subprocess.run([node, "render.js", "--out", str(args.render_dir.resolve()), *(str(p.resolve()) for p in to_render)],
                       cwd=REPO / "render" / "viewer", check=True)


def _reason_key(reason: str) -> str:
    for key in ("too few blocks", "exceeds max edge", "floating junk", "hovering parts", "nothing touches the ground",
                "solid blob", "fewer than 2 block types", "clipped"):
        if key in reason:
            return key
    return reason


if __name__ == "__main__":
    main()
