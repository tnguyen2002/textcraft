"""Online DPO: iterations of fresh prompts, each sampled from the newest checkpoint, judged, then trained on.

A run lives in data/dpo/<name>/. `prepare` splits a prompt file into iterations of --chunk prompts
(<name>/<name>_iNN/prompts.jsonl). `run` then works through the iterations in order; for iteration k:

  1. sample 2 candidates per prompt from the current checkpoint (training/modal_sample.py on Modal; iteration 1 uses
     --start, iteration k uses checkpoints/<name>_i(k-1))
  2. execute, render and judge them into pairs (training/dpo_round.py pairs, with the DPO judge)
  3. one DPO epoch from the current checkpoint, which is also the reference (training/modal_dpo.py) ->
     checkpoints/<name>_iNN on the `textcraft` volume

Every step leaves a file behind (samples.jsonl, dpo.jsonl, trained.json), so `run` can be stopped and started
again and picks up where it left off. `status` prints each iteration's numbers: the policy's valid rate and how many of
its pairs the judge kept or called "neither" (both builds miss the request) give a progress curve across iterations for
free. Past multi-round DPO here regressed in some rounds, so every iteration's checkpoint is kept: compare them before
picking one.

Needs OPENROUTER_API_KEY (the judge) and the renderer; Modal runs under MODAL_PROFILE (default textcraft2).

Usage:
    uv run python -m training.online_dpo prepare online1 --source data/dpo/base_v2/prompts.jsonl --chunk 1000
    uv run python -m training.online_dpo run online1 --iters 3      # the next 3 iterations that are not done
    uv run python -m training.online_dpo status online1
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("data/dpo")
START = "checkpoints/sft_v3_ministral8b"


def iterations(name: str) -> list[Path]:
    return sorted(p for p in (ROOT / name).glob(f"{name}_i[0-9][0-9]") if (p / "prompts.jsonl").exists())


def cmd_prepare(args) -> None:
    run = ROOT / args.name
    if iterations(args.name):
        raise SystemExit(f"{run} already has iterations")
    rows = [l for l in Path(args.source).read_text().splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    chunks = [rows[i:i + args.chunk] for i in range(0, len(rows), args.chunk)]
    for k, chunk in enumerate(chunks, 1):
        d = run / f"{args.name}_i{k:02d}"
        d.mkdir(parents=True)
        (d / "prompts.jsonl").write_text("\n".join(chunk) + "\n")
    (run / "run.json").write_text(json.dumps({"source": args.source, "chunk": args.chunk, "start": args.start,
                                              "iterations": len(chunks)}, indent=1))
    print(f"{len(chunks)} iterations of up to {args.chunk} prompts in {run}")


def sh(cmd: list[str], log: Path) -> None:
    print("  $ " + " ".join(cmd), flush=True)
    t = time.time()
    with log.open("a") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=os.environ, check=False).returncode
    print(f"    {'done' if rc == 0 else f'FAILED ({rc})'} in {(time.time() - t) / 60:.1f} min (log: {log})", flush=True)
    if rc != 0:
        raise SystemExit(rc)


def cmd_run(args) -> None:
    os.environ.setdefault("MODAL_PROFILE", "textcraft2")
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("OPENROUTER_API_KEY is not set (the judge needs it)")
    run = ROOT / args.name
    cfg = json.loads((run / "run.json").read_text())
    modal = ["uv", "run", "modal", "run"]
    todo = 0
    for k, d in enumerate(iterations(args.name), 1):
        tag = d.name
        if (d / "trained.json").exists():
            continue
        if todo == args.iters:
            break
        todo += 1
        prev = cfg["start"] if k == 1 else f"checkpoints/{args.name}_i{k - 1:02d}"
        if k > 1 and not (run / f"{args.name}_i{k - 1:02d}" / "trained.json").exists():
            raise SystemExit(f"iteration {k - 1} is not trained yet")
        print(f"{tag}: policy {prev}", flush=True)
        t0 = time.time()
        if not (d / "samples.jsonl").exists():
            sh(modal + ["training/modal_sample.py", "--model", prev, "--student-system", "--prompts",
                        str(d / "prompts.jsonl"), "--out", str(d / "samples.jsonl"), "--n", "2",
                        "--max-tokens", "8192", "--seed", str(k)], d / "sample.log")
        if not (d / "dpo.jsonl").exists():
            sh([sys.executable, "-m", "training.dpo_round", "pairs", str(d), *shlex.split(args.pairs_args)], d / "pairs.log")
        n = sum(1 for _ in (d / "dpo.jsonl").open())
        if n == 0:
            raise SystemExit(f"{tag}: no pairs to train on")
        out = f"{args.name}_i{k:02d}"
        train = ["training/modal_dpo.py", "--round", f"{args.name}/{tag}", "--base", prev, "--out", out]
        if args.max_steps:
            train += ["--max-steps", str(args.max_steps)]
        sh(modal + train + shlex.split(args.dpo_args), d / "train.log")
        (d / "trained.json").write_text(json.dumps({"base": prev, "checkpoint": f"checkpoints/{out}", "pairs": n,
                                                    "max_steps": args.max_steps,
                                                    "minutes": round((time.time() - t0) / 60, 1)}))
        if args.max_steps:  # a smoke step saves no checkpoint, so nothing can follow it
            print("  --max-steps saves no checkpoint: stopping after this iteration")
            break
    cmd_status(args)


def cmd_status(args) -> None:
    print(f"{'iteration':<16}{'prompts':>8}{'valid':>8}{'pairs':>7}{'kept':>6}{'neither':>9}{'unsure':>8}"
          f"{'judge $':>9}{'min':>7}  checkpoint")
    for d in iterations(args.name):
        prompts = sum(1 for _ in (d / "prompts.jsonl").open())
        st = json.loads((d / "stats.json").read_text()) if (d / "stats.json").exists() else {}
        tr = json.loads((d / "trained.json").read_text()) if (d / "trained.json").exists() else {}
        p = st.get("pairs", {})
        cost = st.get("score_cost", 0) + st.get("judge_cost", 0)
        print(f"{d.name:<16}{prompts:>8}{st.get('valid_rate', float('nan')):>8.2f}{st.get('written', '-'):>7}"
              f"{p.get('judged', '-'):>6}{p.get('judge_neither', '-'):>9}{p.get('judge_inconsistent', '-'):>8}"
              f"{cost:>9.2f}{tr.get('minutes', '-'):>7}  {tr.get('checkpoint', '')}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("name")
    p.add_argument("--source", default="data/dpo/base_v2/prompts.jsonl")
    p.add_argument("--chunk", type=int, default=1000)
    p.add_argument("--limit", type=int, help="only the first N prompts (smoke runs)")
    p.add_argument("--start", default=START, help="the checkpoint iteration 1 samples from and trains")
    p.set_defaults(fn=cmd_prepare)
    r = sub.add_parser("run")
    r.add_argument("name")
    r.add_argument("--iters", type=int, default=1, help="how many iterations that are not done yet to run")
    r.add_argument("--max-steps", type=int, default=0, help="smoke: train only this many steps, save nothing")
    r.add_argument("--pairs-args", default="", help='passed on to dpo_round pairs, e.g. "--max-fail-frac 0.2"')
    r.add_argument("--dpo-args", default="", help='passed on to modal_dpo.py, e.g. "--beta 0.1 --lr 1e-6"')
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("status")
    s.add_argument("name")
    s.set_defaults(fn=cmd_status)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
