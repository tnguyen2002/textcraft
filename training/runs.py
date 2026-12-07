"""Training curves: the SFT and DPO jobs (training/modal_sft.py, modal_dpo.py) write TensorBoard event files to
runs/<checkpoint name>/ on the Modal volume `textcraft`. This pulls them here, shows them, and shares them.

    uv run python -m training.runs list                       # runs on the volume
    uv run python -m training.runs pull [NAME ...]            # -> data/runs/<name>/ (all runs when no name is given)
    uv run python -m training.runs view                       # TensorBoard on http://127.0.0.1:6006 over data/runs/
    uv run python -m training.runs share NAME --repo USER/textcraft-runs
        # uploads data/runs/NAME to a Hugging Face model repo (created private; needs `hf auth login`). The repo's
        # "Training metrics" tab then draws the curves; make the repo public, or add people, to share it.

The volume saves while a job runs, so `pull` mid-run gets the curves so far. Uses MODAL_PROFILE as set (textcraft2).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

VOLUME = "textcraft"
LOCAL = Path("data/runs")


def modal(*args: str, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "modal", *args], check=True, text=True, capture_output=capture)


def remote_runs() -> list[str]:
    try:
        out = modal("volume", "ls", VOLUME, "runs", capture=True).stdout
    except subprocess.CalledProcessError:  # no runs/ folder until the first logged job
        return []
    return sorted(Path(line.strip()).name for line in out.splitlines() if line.strip().startswith("runs/"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p = sub.add_parser("pull")
    p.add_argument("names", nargs="*")
    p = sub.add_parser("view")
    p.add_argument("--port", type=int, default=6006)
    p = sub.add_parser("share")
    p.add_argument("name")
    p.add_argument("--repo", required=True, help="a Hugging Face repo id, e.g. you/textcraft-runs")
    args = ap.parse_args()

    if args.cmd == "list":
        print("\n".join(remote_runs()) or "no runs yet")
    elif args.cmd == "pull":
        for name in args.names or remote_runs():
            dst = LOCAL / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            modal("volume", "get", "--force", VOLUME, f"runs/{name}", str(LOCAL))
            print(f"{name} -> {dst}")
    elif args.cmd == "view":
        subprocess.run(["uvx", "--from", "tensorboard", "--with", "setuptools<81", "tensorboard",
                        "--logdir", str(LOCAL), "--port", str(args.port), "--host", "127.0.0.1"])
    elif args.cmd == "share":
        src = LOCAL / args.name
        if not src.is_dir():
            raise SystemExit(f"no {src}: pull it first")
        subprocess.run(["uvx", "--from", "huggingface_hub", "hf", "upload", args.repo, str(src), f"runs/{args.name}",
                        "--repo-type", "model", "--private"], check=True)
        print(f"curves: https://huggingface.co/{args.repo}/tensorboard  (the repo is private until you change it)")


if __name__ == "__main__":
    main()
