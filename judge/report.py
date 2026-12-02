"""Score judge results on the known-winner pairs.

Per pair, a judge is run twice (good build shown as A, then as B):
  correct       both orders pick the good build
  wrong         both orders pick the bad build
  inconsistent  the orders disagree, or either is a tie / unparsed (in training this pair is dropped)

Reported per judge: strict accuracy (correct / all pairs), kept rate (consistent / all), accuracy among kept
pairs, position bias (share of single judgments answering "A"; 50% is unbiased), and size bias (on size
traps, share of single judgments picking the bigger build). Targets (PLAN.md §6): >= 90% on medium/severe
degradations and mismatches, clearly > 50% on mild, no preference for the bigger build.

Usage:
    uv run python -m judge.report data/judge/results/*.jsonl [--pairs data/judge/pairs_v1/pairs.jsonl]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def score(results: list[dict], pairs: dict[str, dict]) -> dict:
    by_pair = defaultdict(dict)
    for r in results:
        by_pair[r["pair_id"]][r["order"]] = r
    groups = defaultdict(lambda: {"n": 0, "correct": 0, "wrong": 0, "inconsistent": 0})
    singles = {"n": 0, "A": 0, "tie": 0, "none": 0}
    trap = {"n": 0, "picked_bigger": 0}
    cost = sum(r.get("cost", 0) for r in results)
    for pid, orders in by_pair.items():
        if len(orders) < 2 or pid not in pairs:
            continue
        p = pairs[pid]
        verdicts = [o["winner"] == o["good_label"] for o in orders.values()]
        clean = all(o["winner"] in ("A", "B") for o in orders.values())
        if clean and all(verdicts):
            outcome = "correct"
        elif clean and not any(verdicts):
            outcome = "wrong"
        else:
            outcome = "inconsistent"
        keys = ["all", p["type"]]
        if p["type"] == "degradation":
            keys += [f"degradation/{p['level']}", f"{p['degradation']}/{p['level']}"]
        elif p["type"] == "size_trap":
            keys.append(f"size_trap/{p['level']}")
        for k in keys:
            groups[k]["n"] += 1
            groups[k][outcome] += 1
        for o in orders.values():
            singles["n"] += 1
            singles["A"] += int(o["winner"] == "A")
            singles["tie"] += int(o["winner"] == "tie")
            singles["none"] += int(o["winner"] is None)
            if p["type"] == "size_trap" and o["winner"] in ("A", "B"):
                trap["n"] += 1
                trap["picked_bigger"] += int(o["winner"] != o["good_label"])  # the bad build is the bigger one
    return {"groups": groups, "singles": singles, "trap": trap, "cost": cost, "pairs": len(by_pair)}


def fmt(g: dict) -> str:
    n = g["n"]
    kept = g["correct"] + g["wrong"]
    acc_kept = g["correct"] / kept if kept else float("nan")
    return f"{g['correct'] / n:6.0%}  {kept / n:6.0%}  {acc_kept:8.0%}  (n={n})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path, nargs="+")
    ap.add_argument("--pairs", type=Path, default=Path("data/judge/pairs_v1/pairs.jsonl"))
    args = ap.parse_args()
    pairs = {p["pair_id"]: p for p in map(json.loads, args.pairs.open())}
    order = ["all", "degradation/mild", "degradation/medium", "degradation/severe", "mismatch",
             "size_trap/mild", "size_trap/medium"]
    for path in args.results:
        rows = [json.loads(l) for l in path.open()]
        s = score(rows, pairs)
        print(f"\n=== {path.stem}  ({rows[0]['judge'] if rows else '?'})  pairs={s['pairs']}  cost=${s['cost']:.2f}")
        print(f"{'group':28s} {'strict':>6s}  {'kept':>6s}  {'acc|kept':>8s}")
        for k in order:
            if k in s["groups"]:
                print(f"{k:28s} {fmt(s['groups'][k])}")
        print("  by degradation kind:")
        for k in sorted(k for k in s["groups"] if "/" in k and not k.startswith(("degradation/", "size_trap/"))):
            print(f"    {k:24s} {fmt(s['groups'][k])}")
        sg = s["singles"]
        print(f"position bias: answered A in {sg['A'] / max(sg['n'], 1):.0%} of single judgments "
              f"(50% = unbiased); ties {sg['tie']}, unparsed {sg['none']}")
        t = s["trap"]
        if t["n"]:
            print(f"size bias: picked the bigger (worse) build in {t['picked_bigger'] / t['n']:.0%} of size-trap judgments")


if __name__ == "__main__":
    main()
