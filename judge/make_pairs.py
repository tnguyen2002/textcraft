"""Build the known-winner judge-validation set from teacher builds (PLAN.md §6).

Pair types (the "good" build always wins):
    degradation   original vs. a degraded copy; 5 degradation kinds x 3 levels, balanced
    mismatch      the prompt's own build vs. a build made for a prompt in a different category (same size class
                  when possible)
    size_trap     original vs. a damaged copy padded with plain walls so it is BIGGER (tests size bias)

Writes <out>/pairs.jsonl and <out>/builds/<pair_id>_bad.json; optionally renders the bad builds.

Usage:
    uv run python -m judge.make_pairs --run data/programs/teacher_deepseek.jsonl --out data/judge/pairs_v1 \\
        --render-dir render/out/pairs_v1
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from judge.degrade import DEGRADATIONS, LEVELS, size_trap
from render.client import render_builds


# minimum fraction of blocks (relative to the original) that must differ for a degradation pair to be kept;
# below this the damage is often invisible in the renders (e.g. flattening a build with few stairs/slabs)
MIN_CHANGE = {"mild": 0.02, "medium": 0.05, "severe": 0.10}


def changed_fraction(good: dict, bad: dict) -> float:
    a = {(x, y, z): good["palette"][i] for x, y, z, i in good["blocks"]}
    b = {(x, y, z): bad["palette"][i] for x, y, z, i in bad["blocks"]}
    diff = sum(1 for p in a.keys() | b.keys() if a.get(p) != b.get(p))
    return diff / max(1, len(a))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="programs.generate JSONL (its _filtered.jsonl must exist)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-build", type=int, default=2, help="degradation pairs per source build")
    ap.add_argument("--n-mismatch", type=int, default=50)
    ap.add_argument("--n-trap", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--render-dir", type=Path)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    filtered = args.run.with_name(args.run.stem + "_filtered.jsonl")
    builds_dir = args.run.with_name(args.run.stem + "_builds")
    sources = [r for r in map(json.loads, filtered.open()) if r["passed"]]
    for r in sources:
        r["build_path"] = str(builds_dir / f"{r['id']}.json")
    print(f"{len(sources)} source builds")

    out_builds = args.out / "builds"
    out_builds.mkdir(parents=True, exist_ok=True)
    pairs = []

    def add(kind: str, src: dict, bad: dict | None, good_path: str, bad_path: str | None = None, **extra):
        pid = f"{kind[:3]}_{len(pairs):04d}"
        if bad is not None:
            bad_path = str(out_builds / f"{pid}_bad.json")
            Path(bad_path).write_text(json.dumps(bad))
        good_n = len(json.loads(Path(good_path).read_text())["blocks"])
        bad_n = len(json.loads(Path(bad_path).read_text())["blocks"])
        pairs.append({"pair_id": pid, "type": kind, "prompt_id": src["id"], "prompt": src["prompt"],
                      "category": src["category"], "size": src["size"], "max_edge": src["max_edge"],
                      "good": good_path, "bad": bad_path, "good_blocks": good_n, "bad_blocks": bad_n, **extra})

    # degradations: balanced over (kind, level); no build gets the same kind twice
    combos = [(k, l) for k in DEGRADATIONS for l in LEVELS]
    slots = (combos * (len(sources) * args.per_build // len(combos) + 1))[: len(sources) * args.per_build]
    rng.shuffle(slots)
    per_src = defaultdict(list)
    for i, slot in enumerate(slots):
        per_src[i % len(sources)].append(slot)
    swapped = 0
    for i, src in enumerate(sources):
        build = json.loads(Path(src["build_path"]).read_text())
        used = set()
        for kind, level in per_src[i]:
            # try the assigned kind first, then the others; keep the first whose damage is big enough to see
            others = [k for k in DEGRADATIONS if k != kind]
            rng.shuffle(others)  # random fallback order keeps the kinds balanced
            order = [kind] + others
            for k in order:
                if k in used:
                    continue
                bad = DEGRADATIONS[k](build, level, random.Random(rng.random()))
                frac = changed_fraction(build, bad)
                if frac >= MIN_CHANGE[level]:
                    break
            else:
                continue  # nothing visible enough for this build at this level
            swapped += int(k != kind)
            used.add(k)
            add("degradation", src, bad, src["build_path"], degradation=k, level=level, changed_frac=round(frac, 3))
    print(f"degradations: {swapped} reassigned to another kind because the damage was too small to see")

    # prompt mismatch
    by_size = defaultdict(list)
    for s in sources:
        by_size[s["size"]].append(s)
    for src in rng.sample(sources, min(args.n_mismatch, len(sources))):
        others = [o for o in by_size[src["size"]] if o["category"] != src["category"]] or \
                 [o for o in sources if o["category"] != src["category"]]
        other = rng.choice(others)
        add("mismatch", src, None, src["build_path"], bad_path=other["build_path"], other_prompt_id=other["id"],
            other_prompt=other["prompt"])

    # size traps: damage level alternates mild / medium (mild damage + bigger is the harder trap)
    for j, src in enumerate(rng.sample(sources, min(args.n_trap, len(sources)))):
        level = "mild" if j % 2 == 0 else "medium"
        build = json.loads(Path(src["build_path"]).read_text())
        bad = size_trap(build, level, random.Random(rng.random()))
        add("size_trap", src, bad, src["build_path"], level=level)

    (args.out / "pairs.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
    c = Counter((p["type"], p.get("degradation", ""), p.get("level", "")) for p in pairs)
    print(f"{len(pairs)} pairs -> {args.out / 'pairs.jsonl'}")
    for k in sorted(c):
        print(f"  {c[k]:3d}  {' / '.join(x for x in k if x)}")
    traps = [p for p in pairs if p["type"] == "size_trap"]
    if traps:
        ratio = sum(p["bad_blocks"] / p["good_blocks"] for p in traps) / len(traps)
        print(f"size traps: bad build has {ratio:.2f}x the blocks of the good one on average")

    if args.render_dir:
        failed = render_builds(sorted(out_builds.glob("*.json")), args.render_dir)
        print(f"rendered bad builds into {args.render_dir}" + (f"; FAILED: {failed}" if failed else ""))


if __name__ == "__main__":
    main()
